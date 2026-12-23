// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"

#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/operations/eltwise/binary_ng/device/kernels/compute/eltwise_utils_common.hpp"
#include "ttnn/operations/eltwise/binary_ng/device/kernels/compute/eltwise_utils.hpp"

void kernel_main() {
    uint32_t num_tiles = get_arg(args::num_tiles);

    constexpr uint32_t num_tiles_per_cycle = get_arg(args::num_tiles_per_cycle);
    constexpr auto cb_out = dfb::out;
    DataflowBuffer exp_cb_out(cb_out);

#if SRC_BCAST
    constexpr auto cb_bcast = dfb::in_a;
    constexpr auto cb_llk_post = dfb::bcast_a;
    constexpr auto cb_pre_lhs = cb_llk_post;
    [[maybe_unused]]     constexpr auto cb_pre_rhs = dfb::in_b;
#if HAS_ACTIVATIONS(LHS)
    constexpr auto cb_post_lhs = dfb::lhs;
#else
    constexpr auto cb_post_lhs = cb_llk_post;
#endif
#if HAS_ACTIVATIONS(RHS)
    constexpr auto cb_post_rhs = dfb::rhs;
#else
    constexpr auto cb_post_rhs = dfb::in_b;
#endif
#endif
#if SRC_BCAST_B
    constexpr auto cb_bcast = dfb::in_b;
    constexpr auto cb_llk_post = dfb::bcast_b;
    constexpr auto cb_pre_lhs = dfb::in_a;
    [[maybe_unused]]     constexpr auto cb_pre_rhs = cb_llk_post;
#if HAS_ACTIVATIONS(LHS)
    constexpr auto cb_post_lhs = dfb::lhs;
#else
    constexpr auto cb_post_lhs = dfb::in_a;
#endif
#if HAS_ACTIVATIONS(RHS)
    constexpr auto cb_post_rhs = dfb::rhs;
#else
    constexpr auto cb_post_rhs = cb_llk_post;
#endif
#endif

    // One DataflowBuffer per DFB; the pre/post names that stand for the same DFB are references to it.
    DataflowBuffer exp_cb_bcast(cb_bcast);
    DataflowBuffer exp_cb_llk_post(cb_llk_post);
#if SRC_BCAST
    auto& exp_cb_pre_lhs = exp_cb_llk_post;
    DataflowBuffer exp_cb_pre_rhs(cb_pre_rhs);
#elif SRC_BCAST_B
    DataflowBuffer exp_cb_pre_lhs(cb_pre_lhs);
    auto& exp_cb_pre_rhs = exp_cb_llk_post;
#endif
#if HAS_ACTIVATIONS(LHS)
    DataflowBuffer exp_cb_post_lhs(cb_post_lhs);
#else
    auto& exp_cb_post_lhs = exp_cb_pre_lhs;
#endif
#if HAS_ACTIVATIONS(RHS)
    DataflowBuffer exp_cb_post_rhs(cb_post_rhs);
#else
    auto& exp_cb_post_rhs = exp_cb_pre_rhs;
#endif

    compute_kernel_hw_startup(cb_post_lhs, cb_post_rhs, cb_out);
#ifdef PACK_RELU
    pack_relu_config(ReluConfig::zero());
#endif

    for (uint32_t tile_id = 0; tile_id < num_tiles; ++tile_id) {
        exp_cb_bcast.wait_front(num_tiles_per_cycle);
        exp_cb_llk_post.reserve_back(num_tiles_per_cycle);
        pack_reconfig_data_format(cb_out, cb_llk_post);
        reconfig_data_format(cb_bcast, cb_bcast);
        unary_bcast_init<BroadcastType::ROW>(cb_bcast);

        tile_regs_acquire();
        unary_bcast<BroadcastType::ROW>(cb_bcast, 0, 0);
        tile_regs_commit();

        tile_regs_wait();
        pack_tile(0, cb_llk_post);
        exp_cb_llk_post.push_back(num_tiles_per_cycle);
        tile_regs_release();
        exp_cb_bcast.pop_front(num_tiles_per_cycle);
        // unary_bcast_uninit<BroadcastType::ROW>(cb_bcast);
        pack_reconfig_data_format(cb_llk_post, cb_out);

        PREPROCESS(LHS, exp_cb_pre_lhs, exp_cb_post_lhs, exp_cb_out, num_tiles_per_cycle);
        exp_cb_post_lhs.wait_front(num_tiles_per_cycle);

        PREPROCESS(RHS, exp_cb_pre_rhs, exp_cb_post_rhs, exp_cb_out, num_tiles_per_cycle);
        exp_cb_post_rhs.wait_front(num_tiles_per_cycle);

        binary_tiles_init<true, BINARY_OP_TYPE>(cb_post_lhs, cb_post_rhs);
        exp_cb_out.reserve_back(num_tiles_per_cycle);

        tile_regs_acquire();
        BINARY_OP(cb_post_lhs, cb_post_rhs, 0, 0, 0);
        PROCESS_POST_ACTIVATIONS(0);
        tile_regs_commit();

        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();

        exp_cb_out.push_back(num_tiles_per_cycle);
        exp_cb_post_lhs.pop_front(num_tiles_per_cycle);
        exp_cb_post_rhs.pop_front(num_tiles_per_cycle);
    }
}

// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/trigonometry.h"
#include "api/compute/bcast.h"

#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/operations/eltwise/binary_ng/device/kernels/compute/eltwise_utils_common.hpp"
#include "ttnn/operations/eltwise/binary_ng/device/kernels/compute/eltwise_utils.hpp"

// The DataflowBuffers are kernel_main's, by reference (each is its own type on Quasar). raw_other is the operand
// broadcast by row through the LLK into llk_post.
template <
    typename RawOtherDfb,
    typename LlkPostDfb,
    typename PreLhsDfb,
    typename PostLhsDfb,
    typename PreRhsDfb,
    typename PostRhsDfb,
    typename OutDfb>
ALWI void process_tile(
    RawOtherDfb& dfb_raw_other,
    LlkPostDfb& dfb_llk_post,
    PreLhsDfb& dfb_pre_lhs,
    PostLhsDfb& dfb_post_lhs,
    PreRhsDfb& dfb_pre_rhs,
    PostRhsDfb& dfb_post_rhs,
    OutDfb& dfb_out,
    uint32_t freq,
    uint32_t tile_start,
    uint32_t num_tiles_per_cycle) {
    using namespace ckernel;

#if BCAST_INPUT  // ROW_A_COL_B
#define DFB_PRE_BCAST dfb_pre_rhs
#define DFB_POST_BCAST dfb_post_rhs
#define DFB_POST_OTHER dfb_post_lhs
#else  // ROW_B_COL_A
#define DFB_PRE_BCAST dfb_pre_lhs
#define DFB_POST_BCAST dfb_post_lhs
#define DFB_POST_OTHER dfb_post_rhs
#endif

    PREPROCESS(BCAST_OP, DFB_PRE_BCAST, DFB_POST_BCAST, dfb_out, num_tiles_per_cycle);
    DFB_POST_BCAST.wait_front(num_tiles_per_cycle);

    for (uint32_t j = tile_start; j < freq; ++j) {
        dfb_raw_other.wait_front(num_tiles_per_cycle);
        dfb_llk_post.reserve_back(num_tiles_per_cycle);
        pack_reconfig_data_format(dfb_out.get_id(), dfb_llk_post.get_id());
        reconfig_data_format(dfb_raw_other.get_id(), dfb_raw_other.get_id());
        unary_bcast_init<BroadcastType::ROW>(dfb_raw_other.get_id());

        tile_regs_acquire();
        unary_bcast<BroadcastType::ROW>(dfb_raw_other.get_id(), 0, 0);
        tile_regs_commit();

        tile_regs_wait();
        pack_tile(0, dfb_llk_post.get_id());
        dfb_llk_post.push_back(num_tiles_per_cycle);
        tile_regs_release();
        dfb_raw_other.pop_front(num_tiles_per_cycle);
        // unary_bcast_uninit<BroadcastType::ROW>(cb_raw_other);
        pack_reconfig_data_format(dfb_llk_post.get_id(), dfb_out.get_id());

        PREPROCESS(OTHER_OP, dfb_llk_post, DFB_POST_OTHER, dfb_out, num_tiles_per_cycle);
        DFB_POST_OTHER.wait_front(num_tiles_per_cycle);

        binary_tiles_init<true, BINARY_OP_TYPE>(dfb_post_lhs.get_id(), dfb_post_rhs.get_id());
        dfb_out.reserve_back(num_tiles_per_cycle);

        tile_regs_acquire();
        BINARY_OP(dfb_post_lhs.get_id(), dfb_post_rhs.get_id(), 0, 0, 0);
        PROCESS_POST_ACTIVATIONS(0);
        tile_regs_commit();

        tile_regs_wait();
        pack_tile(0, dfb_out.get_id());
        tile_regs_release();

        dfb_out.push_back(num_tiles_per_cycle);
        DFB_POST_OTHER.pop_front(num_tiles_per_cycle);
    }
    DFB_POST_BCAST.pop_front(num_tiles_per_cycle);
}

void kernel_main() {
    uint32_t num_tiles = get_arg(args::num_tiles);
    uint32_t tile_freq = get_arg(args::tile_freq);
    uint32_t tile_start = get_arg(args::tile_start);

    constexpr uint32_t num_tiles_per_cycle = get_arg(args::num_tiles_per_cycle);

    if (num_tiles == 0) {
        return;
    }

    constexpr auto cb_out = dfb::out;

#if BCAST_INPUT  // ROW_A_COL_B: A=row bcast, B=col bcast
    constexpr auto cb_llk_post = dfb::bcast_a;
    constexpr auto cb_pre_lhs = cb_llk_post;
#if HAS_ACTIVATIONS(LHS)
    constexpr auto cb_post_lhs = dfb::lhs;
#else
    constexpr auto cb_post_lhs = cb_llk_post;
#endif
    constexpr auto cb_pre_rhs = dfb::in_b;
#if HAS_ACTIVATIONS(RHS)
    constexpr auto cb_post_rhs = dfb::rhs;
#else
    constexpr auto cb_post_rhs = dfb::in_b;
#endif
#else  // ROW_B_COL_A: B=row bcast, A=col bcast
    constexpr auto cb_llk_post = dfb::bcast_b;
    constexpr auto cb_pre_lhs = dfb::in_a;
#if HAS_ACTIVATIONS(LHS)
    constexpr auto cb_post_lhs = dfb::lhs;
#else
    constexpr auto cb_post_lhs = dfb::in_a;
#endif
    constexpr auto cb_pre_rhs = cb_llk_post;
#if HAS_ACTIVATIONS(RHS)
    constexpr auto cb_post_rhs = dfb::rhs;
#else
    constexpr auto cb_post_rhs = cb_llk_post;
#endif
#endif

    // One DataflowBuffer per DFB; the names that stand for the same DFB are references to it.
    DataflowBuffer dfb_in_a(dfb::in_a);
    DataflowBuffer dfb_in_b(dfb::in_b);
    DataflowBuffer dfb_llk_post(cb_llk_post);
    DataflowBuffer dfb_out(cb_out);
#if BCAST_INPUT
    auto& dfb_raw_other = dfb_in_a;
    auto& dfb_pre_lhs = dfb_llk_post;
    auto& dfb_pre_rhs = dfb_in_b;
#else
    auto& dfb_raw_other = dfb_in_b;
    auto& dfb_pre_lhs = dfb_in_a;
    auto& dfb_pre_rhs = dfb_llk_post;
#endif
#if HAS_ACTIVATIONS(LHS)
    DataflowBuffer dfb_post_lhs(cb_post_lhs);
#else
    auto& dfb_post_lhs = dfb_pre_lhs;
#endif
#if HAS_ACTIVATIONS(RHS)
    DataflowBuffer dfb_post_rhs(cb_post_rhs);
#else
    auto& dfb_post_rhs = dfb_pre_rhs;
#endif

    compute_kernel_hw_startup(cb_post_lhs, cb_post_rhs, cb_out);
#ifdef PACK_RELU
    pack_relu_config(ReluConfig::zero());
#endif

    uint32_t complete_iterations = (num_tiles + tile_start) / tile_freq;
    uint32_t remaining_iterations = (num_tiles + tile_start) % tile_freq;

    for (uint32_t i = 0; i < complete_iterations; ++i, tile_start = 0) {
        process_tile(
            dfb_raw_other,
            dfb_llk_post,
            dfb_pre_lhs,
            dfb_post_lhs,
            dfb_pre_rhs,
            dfb_post_rhs,
            dfb_out,
            tile_freq,
            tile_start,
            num_tiles_per_cycle);
    }

    if (remaining_iterations > 0) {
        process_tile(
            dfb_raw_other,
            dfb_llk_post,
            dfb_pre_lhs,
            dfb_post_lhs,
            dfb_pre_rhs,
            dfb_post_rhs,
            dfb_out,
            remaining_iterations,
            tile_start,
            num_tiles_per_cycle);
    }
}

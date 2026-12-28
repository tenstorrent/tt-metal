// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/trigonometry.h"

#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "eltwise_utils_common.hpp"
#include "eltwise_utils.hpp"

// The DataflowBuffers are kernel_main's, by reference (each is its own type on Quasar).
template <typename PreLhsDfb, typename PostLhsDfb, typename PreRhsDfb, typename PostRhsDfb, typename OutDfb>
ALWI void process_tile(
    PreLhsDfb& cb_pre_lhs,
    PostLhsDfb& cb_post_lhs,
    PreRhsDfb& cb_pre_rhs,
    PostRhsDfb& cb_post_rhs,
    OutDfb& cb_out,
    uint32_t freq,
    uint32_t tile_start,
    uint32_t num_tiles_per_cycle) {
    using namespace ckernel;

#if BCAST_INPUT
#define CB_PRE_BCAST cb_pre_rhs
#define CB_PRE_OTHER cb_pre_lhs
    auto& cb_post_bcast = cb_post_rhs;
    auto& cb_post_other = cb_post_lhs;
#else
#define CB_PRE_BCAST cb_pre_lhs
#define CB_PRE_OTHER cb_pre_rhs
    auto& cb_post_bcast = cb_post_lhs;
    auto& cb_post_other = cb_post_rhs;
#endif

    PREPROCESS(BCAST_OP, CB_PRE_BCAST, cb_post_bcast, cb_out, num_tiles_per_cycle);
    cb_post_bcast.wait_front(num_tiles_per_cycle);

    for (uint32_t j = tile_start; j < freq; ++j) {
        PREPROCESS(OTHER_OP, CB_PRE_OTHER, cb_post_other, cb_out, num_tiles_per_cycle);
        cb_post_other.wait_front(num_tiles_per_cycle);

        cb_out.reserve_back(num_tiles_per_cycle);

#if HAS_ACTIVATIONS(LHS) or HAS_ACTIVATIONS(RHS) or HAS_ACTIVATIONS(POST)
        binary_tiles_init<true, BINARY_OP_TYPE>(cb_post_lhs.get_id(), cb_post_rhs.get_id());
#endif
        tile_regs_acquire();
        BINARY_OP(cb_post_lhs.get_id(), cb_post_rhs.get_id(), 0, 0, 0);
        PROCESS_POST_ACTIVATIONS(0);
        tile_regs_commit();

        tile_regs_wait();
        pack_tile(0, cb_out.get_id());
        tile_regs_release();

        cb_out.push_back(num_tiles_per_cycle);
        cb_post_other.pop_front(num_tiles_per_cycle);
    }
    cb_post_bcast.pop_front(num_tiles_per_cycle);
}

void kernel_main() {
    uint32_t num_tiles = get_arg(args::num_tiles);
    uint32_t tile_freq = get_arg(args::tile_freq);
    uint32_t tile_start = get_arg(args::tile_start);

    constexpr uint32_t num_tiles_per_cycle = get_arg(args::num_tiles_per_cycle);

    if (num_tiles == 0) {
        return;
    }

    constexpr auto cb_pre_lhs_id = dfb::in_a;
    constexpr auto cb_pre_rhs_id = dfb::in_b;
    constexpr auto cb_out_id = dfb::out;

#if HAS_ACTIVATIONS(LHS)
    constexpr auto cb_post_lhs_id = dfb::lhs;
#else
    constexpr auto cb_post_lhs_id = cb_pre_lhs_id;
#endif
    static_assert(
        static_cast<uint32_t>(cb_post_lhs_id) == static_cast<uint32_t>(BINARY_FPU_SRCA_FORMAT_CB),
        "binary_ng: FPU SrcA startup operand disagrees with the preprocessing restore reference");
#if HAS_ACTIVATIONS(RHS)
    constexpr auto cb_post_rhs_id = dfb::rhs;
#else
    constexpr auto cb_post_rhs_id = cb_pre_rhs_id;
#endif

    DataflowBuffer cb_pre_lhs(cb_pre_lhs_id);
    DataflowBuffer cb_pre_rhs(cb_pre_rhs_id);
    DataflowBuffer cb_out(cb_out_id);
#if HAS_ACTIVATIONS(LHS)
    DataflowBuffer cb_post_lhs(cb_post_lhs_id);
#else
    auto& cb_post_lhs = cb_pre_lhs;
#endif
#if HAS_ACTIVATIONS(RHS)
    DataflowBuffer cb_post_rhs(cb_post_rhs_id);
#else
    auto& cb_post_rhs = cb_pre_rhs;
#endif

    compute_kernel_hw_startup(cb_post_lhs_id, cb_post_rhs_id, cb_out_id);
#ifdef PACK_RELU
    pack_relu_config(ReluConfig::zero());
#endif

#if not(HAS_ACTIVATIONS(LHS) or HAS_ACTIVATIONS(RHS) or HAS_ACTIVATIONS(POST))
    binary_tiles_init<true, BINARY_OP_TYPE>(cb_post_lhs_id, cb_post_rhs_id);
#endif

    uint32_t complete_iterations = (num_tiles + tile_start) / tile_freq;
    uint32_t remaining_iterations = (num_tiles + tile_start) % tile_freq;

    for (uint32_t i = 0; i < complete_iterations; ++i, tile_start = 0) {
        process_tile(
            cb_pre_lhs, cb_post_lhs, cb_pre_rhs, cb_post_rhs, cb_out, tile_freq, tile_start, num_tiles_per_cycle);
    }

    if (remaining_iterations > 0) {
        process_tile(
            cb_pre_lhs,
            cb_post_lhs,
            cb_pre_rhs,
            cb_post_rhs,
            cb_out,
            remaining_iterations,
            tile_start,
            num_tiles_per_cycle);
    }
}

// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"

#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "eltwise_utils_common.hpp"
#include "eltwise_utils.hpp"

// SCALAR_RHS_LLK_BCAST (set by the program factory for ADD / SUB with a scalar RHS and no activations): run the op
// through the LLK SCALAR broadcast, which unpacks only datum 0 of the scalar tile, instead of the element-wise op
// against the full scalar tile.
#if defined(SCALAR_RHS_LLK_BCAST) && SCALAR_RHS_LLK_BCAST
#if SCALAR_IS_LHS || HAS_ACTIVATIONS(LHS) || HAS_ACTIVATIONS(RHS) || HAS_ACTIVATIONS(POST)
#error "SCALAR_RHS_LLK_BCAST requires a scalar RHS and no activations"
#endif
#define USE_SCALAR_LLK_BCAST 1
#else
#define USE_SCALAR_LLK_BCAST 0
#endif

void kernel_main() {
    uint32_t num_tiles = get_arg(args::num_tiles);

    constexpr uint32_t num_tiles_per_cycle = get_arg(args::num_tiles_per_cycle);
    // DPRINT("num_tiles_per_cycle: {}\n", num_tiles_per_cycle);
    constexpr auto cb_pre_lhs_id = dfb::in_a;
    constexpr auto cb_pre_rhs_id = dfb::in_b;

#if HAS_ACTIVATIONS(LHS)
    constexpr auto cb_post_lhs_id = dfb::lhs;
#else
    [[maybe_unused]] constexpr auto cb_post_lhs_id = cb_pre_lhs_id;
#endif
#if HAS_ACTIVATIONS(RHS)
    constexpr auto cb_post_rhs_id = dfb::rhs;
#else
    [[maybe_unused]] constexpr auto cb_post_rhs_id = cb_pre_rhs_id;
#endif
    DataflowBuffer cb_pre_lhs(cb_pre_lhs_id);
    DataflowBuffer cb_pre_rhs(cb_pre_rhs_id);
    DataflowBuffer cb_out(dfb::out);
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

    // FPU operands are unpacked from these CBs straight into srcA/srcB, so the swapped
    // order has to hold for the format setup and the LLK init too, not just the op call.
    // Only the LLK's operand order changes: PREPROCESS and HAS_ACTIVATIONS stay on the physical
    // in_a/in_b because the host already swapped the activation lists before emitting the defines.
    // Swapping them here as well would apply each activation to the wrong operand.
#if SCALAR_IS_LHS
    static_assert(
        static_cast<uint32_t>(cb_post_rhs_id) == static_cast<uint32_t>(BINARY_FPU_SRCA_FORMAT_CB),
        "binary_ng: FPU SrcA startup operand disagrees with the preprocessing restore reference");
    auto& cb_op_a = cb_post_rhs;
    auto& cb_op_b = cb_post_lhs;
#else
    static_assert(
        static_cast<uint32_t>(cb_post_lhs_id) == static_cast<uint32_t>(BINARY_FPU_SRCA_FORMAT_CB),
        "binary_ng: FPU SrcA startup operand disagrees with the preprocessing restore reference");
    auto& cb_op_a = cb_post_lhs;
    auto& cb_op_b = cb_post_rhs;
#endif

    compute_kernel_hw_startup(cb_op_a.get_id(), cb_op_b.get_id(), cb_out.get_id());
#ifdef PACK_RELU
    pack_relu_config(ReluConfig::zero());
#endif

#if USE_SCALAR_LLK_BCAST
    bcast_init<BINARY_OP_TYPE, BroadcastType::SCALAR>(cb_op_a.get_id(), cb_op_b.get_id());
#elif not(HAS_ACTIVATIONS(LHS) or HAS_ACTIVATIONS(RHS) or HAS_ACTIVATIONS(POST))
    binary_tiles_init<true, BINARY_OP_TYPE>(cb_op_a.get_id(), cb_op_b.get_id());
#endif

    PREPROCESS(RHS, cb_pre_rhs, cb_post_rhs, cb_out, 1);
    cb_post_rhs.wait_front(1);

    // Inline lambda to process n tiles with the scalar value
    auto process_tiles = [&](uint32_t n) {
        PREPROCESS(LHS, cb_pre_lhs, cb_post_lhs, cb_out, n);
        cb_post_lhs.wait_front(n);

        cb_out.reserve_back(n);

#if HAS_ACTIVATIONS(LHS) or HAS_ACTIVATIONS(RHS) or HAS_ACTIVATIONS(POST)
        binary_tiles_init<true, BINARY_OP_TYPE>(cb_op_a.get_id(), cb_op_b.get_id());
#endif
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) {
#if SCALAR_IS_LHS
            BINARY_OP(cb_op_a.get_id(), cb_op_b.get_id(), 0, i, i);
#elif USE_SCALAR_LLK_BCAST
            any_tiles_bcast<BINARY_OP_TYPE, BroadcastType::SCALAR>(cb_op_a.get_id(), cb_op_b.get_id(), i, 0, i);
#else
            BINARY_OP(cb_op_a.get_id(), cb_op_b.get_id(), i, 0, i);
#endif
            PROCESS_POST_ACTIVATIONS(i);
        }
        tile_regs_commit();

        tile_regs_wait();
        for (uint32_t i = 0; i < n; ++i) {
            pack_tile(i, cb_out.get_id());
        }
        tile_regs_release();

        cb_post_lhs.pop_front(n);
        cb_out.push_back(n);
    };

    // Process full chunks
    uint32_t full_chunks = num_tiles / num_tiles_per_cycle;
    for (uint32_t chunk = 0; chunk < full_chunks; ++chunk) {
        process_tiles(num_tiles_per_cycle);
    }

    // Process remainder
    uint32_t remainder = num_tiles % num_tiles_per_cycle;
    if (remainder > 0) {
        process_tiles(remainder);
    }

    // Pop the scalar tile from the RHS DFB
    cb_post_rhs.pop_front(1);
}

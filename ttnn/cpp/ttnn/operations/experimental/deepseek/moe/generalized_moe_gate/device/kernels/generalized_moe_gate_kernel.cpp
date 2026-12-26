// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Deepseek MoE Gate unified kernel
// Single kernel file, compiles for all RISC cores
//
// Reader (MOE_GATE_READER): Sets up sharded DFBs (input, bias, indices)
// Writer (MOE_GATE_WRITER): Waits for output DFBs
// Compute (TRISC): Computes gate logic (sigmoid, bias add, sorting, normalization)

// MODE SELECT — moe_gate_ungrouped_top8 is a named compile-time arg set by the device op (NOT hardcoded here):
//   = 1: true global top-8 over all 256 experts (ungrouped). The proven 4-group merge runs twice
//        (topA=top8(groups 0-3) at cols {0,2}, topB=top8(groups 4-7) at {4,6}, with FPU copy4rows stashing
//        the idle half in rows 8-15), then finalize fully bitonic-sorts the 16 candidates -> global top-8.
//   = 0: the DeepSeek grouped gate (8 groups × 32 -> top-2-sum -> top-4 groups -> top-8).
// The program factory sets it from operation_attrs.grouped (false -> 1, true -> 0); it flows to the
// compute API as the defaultless `ungrouped_top8` template parameter of generalized_moe_gate<>.

#include <cstdint>
#include "../unified_kernels/kernel_op_api.hpp"
#include "../unified_kernels/kernel_utils.hpp"
#include "../unified_kernels/generalized_moe_gate.hpp"
#include "experimental/kernel_args.h"

// Compile-time role flag for dead code elimination via if constexpr
struct Core {
    static constexpr bool is_active_core = get_arg(args::moe_gate_is_active_core) == 1;
};

void kernel_main() {
// ============================================================================
// Define CTArgs per RISC
// ============================================================================
#if defined(MOE_GATE_READER)
    using MoeGateCTArgs = deepseek_v3_ops::GeneralizedMoeGate::ReaderCTArgs;

    constexpr std::uint32_t num_blocks = get_arg(args::moe_gate_num_blocks);
    DataflowBuffer input(dfb::moe_gate_input);
    DataflowBuffer bias(dfb::moe_gate_bias);
    DataflowBuffer input_indices(dfb::moe_gate_input_indices);

    // Setup sharded persistent buffers (all tensor-backed). input + bias each have num_blocks tiles/core
    // (one 256-expert block per tile); input_indices likewise has num_blocks tiles/core — block b's tile
    // holds that block's GLOBAL expert ids (arange + b*256), uploaded by the host.
    if constexpr (Core::is_active_core) {
        unified_kernels::setup_sharded_buffer(input, num_blocks);
        unified_kernels::setup_sharded_buffer(bias, num_blocks);
        unified_kernels::setup_sharded_buffer(input_indices, num_blocks);
    }

#elif defined(MOE_GATE_WRITER)
    using MoeGateCTArgs =
        deepseek_v3_ops::GeneralizedMoeGate::WriterCTArgs<dfb::moe_gate_output, dfb::moe_gate_output_indices>;
    DataflowBuffer output(dfb::moe_gate_output);
    DataflowBuffer output_indices(dfb::moe_gate_output_indices);

#elif defined(COMPILE_FOR_TRISC)
    using MoeGateCTArgs = deepseek_v3_ops::GeneralizedMoeGate::ComputeCTArgs<
        dfb::moe_gate_input,
        dfb::moe_gate_bias,
        dfb::moe_gate_input_indices,
        dfb::moe_gate_output,
        dfb::moe_gate_output_indices,
        get_arg(args::moe_gate_eps),
        get_arg(args::moe_gate_scaling_factor),
        get_arg(args::moe_gate_enable_sigmoid),
        get_arg(args::moe_gate_ungrouped_top8),
        get_arg(args::moe_gate_num_blocks),
        dfb::moe_gate_run_scores,
        dfb::moe_gate_run_idx,
        dfb::moe_gate_run_bias,
        dfb::moe_gate_tilize,
        dfb::moe_gate_tilize_idx,
        get_arg(args::moe_gate_topk),
        get_arg(args::moe_gate_softmax)>;
    DataflowBuffer input(dfb::moe_gate_input);
    DataflowBuffer bias(dfb::moe_gate_bias);
    DataflowBuffer input_indices(dfb::moe_gate_input_indices);
    DataflowBuffer output(dfb::moe_gate_output);
    DataflowBuffer output_indices(dfb::moe_gate_output_indices);
    DataflowBuffer run_scores(dfb::moe_gate_run_scores);
    DataflowBuffer run_idx(dfb::moe_gate_run_idx);
    DataflowBuffer run_bias(dfb::moe_gate_run_bias);
    DataflowBuffer cb_tilize(dfb::moe_gate_tilize);
    DataflowBuffer cb_tilize_idx(dfb::moe_gate_tilize_idx);
    deepseek_compute_kernel_init<false /* enable_math_reconfig_remap */>();
#endif

    // ========================================================================
    // Deepseek MoE Gate operation
    // ========================================================================
    deepseek_v3_ops::GeneralizedMoeGate::Op<MoeGateCTArgs, Core::is_active_core> moe_gate;
#if defined(MOE_GATE_READER)
    moe_gate();
#elif defined(MOE_GATE_WRITER)
    moe_gate(output, output_indices);
#elif defined(COMPILE_FOR_TRISC)
    moe_gate(
        input, bias, input_indices, output, output_indices, run_scores, run_idx, run_bias, cb_tilize, cb_tilize_idx);
#endif
}

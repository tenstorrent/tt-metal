// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <api/compile_time_args.h>

#include "api/dataflow/dataflow_api.h"
#include "tt-train/sources/ttml/metal/common/dataflow_utils.hpp"

// Which outputs to write. A skipped output has no CB and placeholder accessor args.
#ifdef COMPUTE_GRAD_QUERY
constexpr bool compute_grad_query = true;
#else
constexpr bool compute_grad_query = false;
#endif

#ifdef COMPUTE_U_SCALER
constexpr bool compute_u_scaler = true;
#else
constexpr bool compute_u_scaler = false;
#endif

#ifdef COMPUTE_GRAD_GATE
constexpr bool compute_grad_gate = true;
#else
constexpr bool compute_grad_gate = false;
#endif

#ifdef COMPUTE_GATED_GRAD_OUTPUT
constexpr bool compute_gated_grad_output = true;
#else
constexpr bool compute_gated_grad_output = false;
#endif

// With REBUILD_DOMINANT each query row's u_scaler is two tiles wide: u, then r = minus the dominant
// entry's dS (#66201).
#ifdef REBUILD_DOMINANT
constexpr bool rebuild_dominant = true;
#else
constexpr bool rebuild_dominant = false;
#endif
constexpr uint32_t u_scaler_tiles_per_row = rebuild_dominant ? 2U : 1U;

void kernel_main() {
    uint32_t runtime_args_counter = 0;
    const uint32_t grad_query_addr = get_arg_val<uint32_t>(runtime_args_counter++);
    const uint32_t u_scaler_output_addr = get_arg_val<uint32_t>(runtime_args_counter++);
    const uint32_t grad_gate_addr = get_arg_val<uint32_t>(runtime_args_counter++);          // 0 if no gate
    const uint32_t gated_grad_output_addr = get_arg_val<uint32_t>(runtime_args_counter++);  // 0 if no gate
    const uint32_t num_rows_to_process = get_arg_val<uint32_t>(runtime_args_counter++);
    const uint32_t start_row = get_arg_val<uint32_t>(runtime_args_counter++);

    // Circular buffer indices
    constexpr uint32_t cb_mat_mul_reduce = tt::CBIndex::c_7;             // Matmul row reduce tile
    constexpr uint32_t cb_grad_query = tt::CBIndex::c_13;                // Output: grad_Q
    constexpr uint32_t cb_u_scaler_output = tt::CBIndex::c_14;           // Output: u_scaler for KV kernel
    constexpr uint32_t cb_dominant_residual_output = tt::CBIndex::c_23;  // Output: r for KV kernel
#ifdef HAS_GATE
    constexpr uint32_t cb_grad_gate = tt::CBIndex::c_16;          // Output: grad_gate = dY * Y * (1 - sigmoid(G))
    constexpr uint32_t cb_gated_grad_output = tt::CBIndex::c_17;  // Output: dO = dY * sigmoid(G) for KV kernel
#endif

    // Get compile-time arguments
    constexpr uint32_t qWt = get_compile_time_arg_val(0);  // query width in tiles
    constexpr uint32_t Ht = get_compile_time_arg_val(1);   // sequence length in tiles
    constexpr uint32_t vWt = get_compile_time_arg_val(2);  // V/dO width in tiles (grad_gate / gated dO rows)

    // Generate helper tiles once at the start. The row-reduce tile is only consumed by the u reduction.
#ifdef COMPUTE_U
    generate_matmul_row_reduce_tile(cb_mat_mul_reduce);  // tile for matmul row reduce
#endif

#ifdef CAUSAL_MASK
    // Generate causal mask tile ONCE - will be reused for every diagonal
    constexpr uint32_t cb_attn_mask = tt::CBIndex::c_5;
    generate_causal_mask_tile(cb_attn_mask);
#endif

    // grad_Q, grad_gate and gated dO share a BF16 tile format; take the tile size from one that exists.
    constexpr bool writes_bf16_output = compute_grad_query || compute_grad_gate || compute_gated_grad_output;
#ifdef HAS_GATE
    constexpr uint32_t cb_bf16_output =
        compute_grad_query ? cb_grad_query : (compute_grad_gate ? cb_grad_gate : cb_gated_grad_output);
#else
    constexpr uint32_t cb_bf16_output = cb_grad_query;
#endif
    const uint32_t tile_bytes = writes_bf16_output ? get_tile_size(cb_bf16_output) : 0U;

    // TensorAccessor definitions
    constexpr auto grad_query_args = TensorAccessorArgs<3>();
    constexpr auto u_scaler_args = TensorAccessorArgs<grad_query_args.next_compile_time_args_offset()>();
    constexpr auto grad_gate_args = TensorAccessorArgs<u_scaler_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto gated_grad_output_args =
        TensorAccessorArgs<grad_gate_args.next_compile_time_args_offset()>();

    // Create TensorAccessor generators
    const auto grad_query_addr_generator = TensorAccessor(grad_query_args, grad_query_addr);
    const auto u_scaler_addr_generator = TensorAccessor(u_scaler_args, u_scaler_output_addr);
#ifdef HAS_GATE
    const auto grad_gate_addr_generator = TensorAccessor(grad_gate_args, grad_gate_addr);
    const auto gated_grad_output_addr_generator = TensorAccessor(gated_grad_output_args, gated_grad_output_addr);
#endif

    auto write_grad_query_for_row = [&](const uint32_t global_row_idx) {
        if constexpr (compute_grad_query) {
            const uint32_t q_start_idx = global_row_idx * qWt;
            write_tiles_by_row(cb_grad_query, grad_query_addr_generator, q_start_idx, qWt, tile_bytes, qWt);
        }
    };

    auto write_u_scaler_for_row = [&](const uint32_t global_row_idx) {
        if constexpr (compute_u_scaler) {
            // u_scaler tensor: u_scaler_tiles_per_row tiles per query row, indexed by global_row_idx
            const uint32_t u_page = global_row_idx * u_scaler_tiles_per_row;
            cb_wait_front(cb_u_scaler_output, onetile);
            uint32_t l1_read_addr = get_read_ptr(cb_u_scaler_output);
            noc_async_write_page(u_page, u_scaler_addr_generator, l1_read_addr);
            noc_async_write_barrier();
            cb_pop_front(cb_u_scaler_output, onetile);
            if constexpr (rebuild_dominant) {
                cb_wait_front(cb_dominant_residual_output, onetile);
                noc_async_write_page(u_page + 1U, u_scaler_addr_generator, get_read_ptr(cb_dominant_residual_output));
                noc_async_write_barrier();
                cb_pop_front(cb_dominant_residual_output, onetile);
            }
        }
    };

#ifdef HAS_GATE
    // grad_gate and gated dO both have grad_output's (B, H, S, vE) layout: one vWt-wide row per query row.
    auto write_gate_outputs_for_row = [&](const uint32_t global_row_idx) {
        const uint32_t vo_start_idx = global_row_idx * vWt;
        if constexpr (compute_grad_gate) {
            write_tiles_by_row(cb_grad_gate, grad_gate_addr_generator, vo_start_idx, vWt, tile_bytes, vWt);
        }
        if constexpr (compute_gated_grad_output) {
            write_tiles_by_row(
                cb_gated_grad_output, gated_grad_output_addr_generator, vo_start_idx, vWt, tile_bytes, vWt);
        }
    };
#endif

#ifdef BALANCED_PARALLELISM
    static_assert(compute_grad_query || rebuild_dominant, "Balanced pairing only balances the K/V loop");
    constexpr uint32_t pairs_per_seq = Ht / 2;

    // Runtime args reuse: num_rows_to_process = num_pairs, start_row = start_pair_idx
    for (uint32_t p = 0; p < num_rows_to_process; ++p) {
        const uint32_t global_pair_idx = start_row + p;

        const uint32_t seq_idx = global_pair_idx / pairs_per_seq;
        const uint32_t pair_in_seq = global_pair_idx % pairs_per_seq;

        const uint32_t light_row_in_seq = pair_in_seq;
        const uint32_t heavy_row_in_seq = Ht - 1 - pair_in_seq;

        const uint32_t light_global_row = seq_idx * Ht + light_row_in_seq;
        const uint32_t heavy_global_row = seq_idx * Ht + heavy_row_in_seq;

        // Write heavy row grad_query + u_scaler (+ gate outputs)
        write_grad_query_for_row(heavy_global_row);
        write_u_scaler_for_row(heavy_global_row);
#ifdef HAS_GATE
        write_gate_outputs_for_row(heavy_global_row);
#endif

        // Write light row grad_query + u_scaler (+ gate outputs)
        write_grad_query_for_row(light_global_row);
        write_u_scaler_for_row(light_global_row);
#ifdef HAS_GATE
        write_gate_outputs_for_row(light_global_row);
#endif
    }
#else
    const uint32_t end_row = start_row + num_rows_to_process;
    for (uint32_t r = start_row; r < end_row; ++r) {
        // Write grad_query row
        write_grad_query_for_row(r);

        // Write u_scaler tile for this row
        write_u_scaler_for_row(r);

#ifdef HAS_GATE
        // Write grad_gate and gated dO rows
        write_gate_outputs_for_row(r);
#endif
    }
#endif
}

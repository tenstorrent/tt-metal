// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <hostdevcommon/kernel_structs.h>

#include "api/dataflow/dataflow_api.h"
#include "tt-train/sources/ttml/metal/common/dataflow_utils.hpp"
#include "tt-train/sources/ttml/metal/common/sdpa_range_args.hpp"

// Q, the intermediates, K, V and the mask are only read for grad_Q's K/V loop. dY is always read.
#ifdef COMPUTE_GRAD_QUERY
constexpr bool compute_grad_query = true;
#else
constexpr bool compute_grad_query = false;
#endif

// Whether Y and G are read; the program factory derives both from the requested outputs.
#ifdef READ_ATTN_OUTPUT
constexpr bool read_attn_output = true;
#else
constexpr bool read_attn_output = false;
#endif

#ifdef READ_GATE
constexpr bool read_gate = true;
#else
constexpr bool read_gate = false;
#endif

void kernel_main() {
    uint32_t runtime_args_counter = 0;
    const uint32_t grad_output_addr = get_arg_val<uint32_t>(runtime_args_counter++);    // grad_output buffer address
    const uint32_t attn_output_addr = get_arg_val<uint32_t>(runtime_args_counter++);    // attn_output buffer address
    const uint32_t query_addr = get_arg_val<uint32_t>(runtime_args_counter++);          // query buffer address
    const uint32_t key_addr = get_arg_val<uint32_t>(runtime_args_counter++);            // key buffer address
    const uint32_t value_addr = get_arg_val<uint32_t>(runtime_args_counter++);          // value buffer address
    const uint32_t mask_addr = get_arg_val<uint32_t>(runtime_args_counter++);           // mask buffer address
    const uint32_t intermediates_addr = get_arg_val<uint32_t>(runtime_args_counter++);  // intermediates buffer address
    const uint32_t gate_addr = get_arg_val<uint32_t>(runtime_args_counter++);  // gate buffer address (0 if unused)
    const uint32_t num_rows_to_process =
        get_arg_val<uint32_t>(runtime_args_counter++);                         // rows to process in this kernel
    const uint32_t start_row = get_arg_val<uint32_t>(runtime_args_counter++);  // starting row for this core

    // Circular buffer indices
    constexpr uint32_t cb_grad_output = tt::CBIndex::c_0;
    constexpr uint32_t cb_attn_output = tt::CBIndex::c_1;
    constexpr uint32_t cb_query = tt::CBIndex::c_2;
    constexpr uint32_t cb_key = tt::CBIndex::c_3;
    constexpr uint32_t cb_value = tt::CBIndex::c_4;
#ifdef USE_ATTN_MASK
    constexpr uint32_t cb_attn_mask = tt::CBIndex::c_5;
#endif
#ifdef COMPUTE_GRAD_QUERY
    constexpr uint32_t cb_intermediates = tt::CBIndex::c_6;
#endif
#ifdef HAS_GATE
    constexpr uint32_t cb_gate = tt::CBIndex::c_15;
#endif

    // Get compile-time arguments
    constexpr uint32_t qWt = get_compile_time_arg_val(0);              // Q/K width in tiles
    constexpr uint32_t vWt = get_compile_time_arg_val(1);              // V/dO/O width in tiles
    constexpr uint32_t Ht = get_compile_time_arg_val(2);               // sequence length in tiles
    constexpr uint32_t q_heads = get_compile_time_arg_val(3);          // number of query heads
    constexpr uint32_t heads_per_group = get_compile_time_arg_val(4);  // heads per group
    constexpr uint32_t Kt = get_compile_time_arg_val(5);  // key/value sequence length in tiles; equals Ht for causal
    [[maybe_unused]] constexpr uint32_t heads_per_item =
        get_compile_time_arg_val(6);  // Q heads per item (1 unless balanced)

    // TensorAccessor definitions with chained offsets
    constexpr auto grad_output_args = TensorAccessorArgs<7>();
    constexpr auto attn_output_args = TensorAccessorArgs<grad_output_args.next_compile_time_args_offset()>();
    constexpr auto query_args = TensorAccessorArgs<attn_output_args.next_compile_time_args_offset()>();
    constexpr auto key_args = TensorAccessorArgs<query_args.next_compile_time_args_offset()>();
    constexpr auto value_args = TensorAccessorArgs<key_args.next_compile_time_args_offset()>();
    constexpr auto mask_args = TensorAccessorArgs<value_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto intermediates_args =
        TensorAccessorArgs<mask_args.next_compile_time_args_offset()>();
#ifdef HAS_GATE
    constexpr auto gate_args = TensorAccessorArgs<intermediates_args.next_compile_time_args_offset()>();
#endif

    const uint32_t tile_bytes = get_tile_size(cb_grad_output);

    // Create TensorAccessor generators for inputs
    const auto grad_output_addr_generator = TensorAccessor(grad_output_args, grad_output_addr, tile_bytes);
    const auto attn_output_addr_generator = TensorAccessor(attn_output_args, attn_output_addr, tile_bytes);
    const auto query_addr_generator = TensorAccessor(query_args, query_addr, tile_bytes);
    const auto key_addr_generator = TensorAccessor(key_args, key_addr, tile_bytes);
    const auto value_addr_generator = TensorAccessor(value_args, value_addr, tile_bytes);
#ifdef USE_ATTN_MASK
    const auto mask_addr_generator = TensorAccessor(mask_args, mask_addr, tile_bytes);
#endif
#ifdef COMPUTE_GRAD_QUERY
    const uint32_t interm_tile_bytes = get_tile_size(cb_intermediates);
    const auto intermediates_addr_generator = TensorAccessor(intermediates_args, intermediates_addr, interm_tile_bytes);
#endif
#ifdef HAS_GATE
    const auto gate_addr_generator = TensorAccessor(gate_args, gate_addr, tile_bytes);
#endif

    const uint32_t num_of_groups = q_heads / heads_per_group;
    const uint32_t num_of_interm_tiles = 1U;

#ifdef BALANCED_PARALLELISM
    // Pairs are over stacks of heads_per_item heads: seq_idx below is a stack.
    static_assert(compute_grad_query, "Balanced pairing only balances the grad_Q K/V loop");
    constexpr uint32_t pairs_per_seq = Ht / 2;

    // One work item: Q row q_row_tile of the heads_per_item consecutive heads of stack `stack`, one K/V group's
    // (global head = stack * heads_per_item + j, numbering heads as batch * q_heads + head). Each head's Y, dY, Q, G
    // and lse rows come first, in the order the compute kernel's per-head prologue consumes them, then the causal
    // K/V rows once for all heads.
    auto read_item = [&](const uint32_t stack, const uint32_t q_row_tile) {
        for (uint32_t j = 0; j < heads_per_item; ++j) {
            const uint32_t global_row_idx = (stack * heads_per_item + j) * Ht + q_row_tile;
            const uint32_t vo_start_idx = global_row_idx * vWt;
            read_tiles_by_row(cb_attn_output, attn_output_addr_generator, vo_start_idx, vWt, tile_bytes, vWt);
            read_tiles_by_row(cb_grad_output, grad_output_addr_generator, vo_start_idx, vWt, tile_bytes, vWt);

            const uint32_t q_start_idx = global_row_idx * qWt;
            read_tiles_by_row(cb_query, query_addr_generator, q_start_idx, qWt, tile_bytes, qWt);

#ifdef HAS_GATE
            // Gate row has the same (B, H, S, vE) layout as grad_output, so it shares vo_start_idx
            read_tiles_by_row(cb_gate, gate_addr_generator, vo_start_idx, vWt, tile_bytes, vWt);
#endif

            const uint32_t intermediates_idx = global_row_idx * num_of_interm_tiles;
            read_tiles_by_row(
                cb_intermediates,
                intermediates_addr_generator,
                intermediates_idx,
                num_of_interm_tiles,
                interm_tile_bytes,
                num_of_interm_tiles);
        }

        // (batch * q_heads + head) / heads_per_group = batch * num_of_groups + kv_group
        const uint32_t kv_seq_idx = stack * heads_per_item / heads_per_group;
        const uint32_t key_offset = kv_seq_idx * Kt * qWt;
        const uint32_t value_offset = kv_seq_idx * Kt * vWt;
        const uint32_t num_kv_tiles_to_read = q_row_tile + 1;

        for (uint32_t h = 0; h < num_kv_tiles_to_read; ++h) {
            read_tiles_by_row(cb_key, key_addr_generator, key_offset + h * qWt, qWt, tile_bytes, qWt);
            read_tiles_by_row(cb_value, value_addr_generator, value_offset + h * vWt, vWt, tile_bytes, vWt);
        }
    };

    // Runtime args reuse: num_rows_to_process = num_pairs, start_row = start_pair_idx
    for (uint32_t p = 0; p < num_rows_to_process; ++p) {
        const uint32_t global_pair_idx = start_row + p;

        const uint32_t seq_idx = global_pair_idx / pairs_per_seq;
        const uint32_t pair_in_seq = global_pair_idx % pairs_per_seq;

        read_item(seq_idx, Ht - 1 - pair_in_seq);  // heavy
        read_item(seq_idx, pair_in_seq);           // light
    }
#else
    for (uint32_t i = 0; i < num_rows_to_process; ++i) {
        const uint32_t global_row_idx = start_row + i;

        // Read attn_output and grad_output rows (V-dim width)
        const uint32_t vo_start_idx = global_row_idx * vWt;
        if constexpr (read_attn_output) {
            read_tiles_by_row(cb_attn_output, attn_output_addr_generator, vo_start_idx, vWt, tile_bytes, vWt);
        }
        read_tiles_by_row(cb_grad_output, grad_output_addr_generator, vo_start_idx, vWt, tile_bytes, vWt);

        if constexpr (compute_grad_query) {
            // Read query row (Q/K-dim width)
            const uint32_t q_start_idx = global_row_idx * qWt;
            read_tiles_by_row(cb_query, query_addr_generator, q_start_idx, qWt, tile_bytes, qWt);
        }

#ifdef HAS_GATE
        if constexpr (read_gate) {
            // Read gate row (V-dim width)
            read_tiles_by_row(cb_gate, gate_addr_generator, vo_start_idx, vWt, tile_bytes, vWt);
        }
#endif

        if constexpr (!compute_grad_query) {
            continue;  // the rest of the row feeds the K/V loop only
        }

        const uint32_t q_head_idx = (global_row_idx / Ht) % q_heads;  // which head of Q we are processing right now

        // which batch we are processing right now
        const uint32_t batch_idx = global_row_idx / (Ht * q_heads);
        // calculate which group of K and V we need to read for this head of Q
        const uint32_t kv_group_idx = q_head_idx / heads_per_group;

        // calculate the starting index of K and V to read (separate offsets due to different inner dims)
        const uint32_t key_offset = (batch_idx * num_of_groups + kv_group_idx) * Kt * qWt;
        const uint32_t value_offset = (batch_idx * num_of_groups + kv_group_idx) * Kt * vWt;

        // q_row_tile = position within sequence (0 to Ht-1)
        const uint32_t q_row_tile = global_row_idx % Ht;

#ifdef CAUSAL_MASK
        // For causal mask: only read K/V tiles up to and including the diagonal
        const uint32_t num_kv_tiles_to_read = q_row_tile + 1;
#else
        const uint32_t num_kv_tiles_to_read = Kt;
#endif

#ifdef USE_ATTN_MASK
        // Mask is (1, 1, Sq, Sk) - same mask for all batches/heads, indexed by sequence position only
        const uint32_t mask_offset = q_row_tile * Kt;
#endif

#ifdef COMPUTE_GRAD_QUERY
        // read intermediates for current row of Q
        // intermediates shape: (B, qNH, S, 32) -> (batch, heads, seq_len, 1 FP32 tile)
        const uint32_t intermediates_idx = global_row_idx * num_of_interm_tiles;
        read_tiles_by_row(
            cb_intermediates,
            intermediates_addr_generator,
            intermediates_idx,
            num_of_interm_tiles,
            interm_tile_bytes,
            num_of_interm_tiles);
#endif

        auto read_kv_tile = [&](const uint32_t h) {
            // Read one row of K (Q/K-dim width)
            read_tiles_by_row(cb_key, key_addr_generator, key_offset + h * qWt, qWt, tile_bytes, qWt);

#ifdef USE_ATTN_MASK
            // Read one tile of attn_mask for current row of K and V
            // Row of K defines the column in (QK^T) matrix, so it defines the column of attn_mask to read
            read_one_tile(cb_attn_mask, mask_addr_generator, mask_offset + h);
#endif
            // Note: For CAUSAL_MASK, the mask tile is generated once by writer and reused by compute

            // Read one row of V (V-dim width)
            read_tiles_by_row(cb_value, value_addr_generator, value_offset + h * vWt, vWt, tile_bytes, vWt);
        };
#ifdef KV_RANGES
        // Only this row's key tile ranges.
        const uint32_t range_arg = sdpa_range_args::kQReaderFixedArgs + sdpa_range_args::kValuesPerRow * i;
        for (uint32_t r = 0; r < 2U; ++r) {
            const uint32_t tile_end = get_arg_val<uint32_t>(range_arg + 2U * r + 1U);
            for (uint32_t h = get_arg_val<uint32_t>(range_arg + 2U * r); h < tile_end; ++h) {
                read_kv_tile(h);
            }
        }
#else
        for (uint32_t h = 0; h < num_kv_tiles_to_read; ++h) {
            read_kv_tile(h);
        }
#endif
    }
#endif
}

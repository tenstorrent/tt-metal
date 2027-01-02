// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <hostdevcommon/kernel_structs.h>

#include "api/dataflow/dataflow_api.h"
#include "tt-train/sources/ttml/metal/common/dataflow_utils.hpp"
#include "tt-train/sources/ttml/metal/common/sdpa_range_args.hpp"

// V (for dP = dO @ V^T) and u_scaler are only read for grad_K; grad_V only needs Q, K, the mask, lse and dO.
#ifdef COMPUTE_GRAD_KEY
constexpr bool compute_grad_key = true;
#else
constexpr bool compute_grad_key = false;
#endif

void kernel_main() {
    uint32_t runtime_args_counter = 0;
    const uint32_t grad_output_addr = get_arg_val<uint32_t>(runtime_args_counter++);
    const uint32_t query_addr = get_arg_val<uint32_t>(runtime_args_counter++);
    const uint32_t key_addr = get_arg_val<uint32_t>(runtime_args_counter++);
    const uint32_t value_addr = get_arg_val<uint32_t>(runtime_args_counter++);
    const uint32_t mask_addr = get_arg_val<uint32_t>(runtime_args_counter++);
    const uint32_t intermediates_addr = get_arg_val<uint32_t>(runtime_args_counter++);
    const uint32_t u_scaler_addr = get_arg_val<uint32_t>(runtime_args_counter++);
    const uint32_t num_rows_to_process = get_arg_val<uint32_t>(runtime_args_counter++);
    const uint32_t start_row = get_arg_val<uint32_t>(runtime_args_counter++);

    constexpr uint32_t cb_grad_output = tt::CBIndex::c_0;
    constexpr uint32_t cb_query = tt::CBIndex::c_2;
    constexpr uint32_t cb_key = tt::CBIndex::c_3;
    constexpr uint32_t cb_value = tt::CBIndex::c_4;
#ifdef USE_ATTN_MASK
    constexpr uint32_t cb_attn_mask = tt::CBIndex::c_5;
#endif
    constexpr uint32_t cb_intermediates = tt::CBIndex::c_6;
    constexpr uint32_t cb_u_scalar_row = tt::CBIndex::c_14;

    constexpr uint32_t qWt = get_compile_time_arg_val(0);              // Q/K width in tiles
    constexpr uint32_t kWt = get_compile_time_arg_val(1);              // key width in tiles (K read)
    constexpr uint32_t vWt = get_compile_time_arg_val(2);              // V/dO/O width in tiles
    constexpr uint32_t Ht = get_compile_time_arg_val(3);               // sequence length in tiles
    constexpr uint32_t q_heads = get_compile_time_arg_val(4);          // number of query heads
    constexpr uint32_t heads_per_group = get_compile_time_arg_val(5);  // heads per group
    constexpr uint32_t Kt = get_compile_time_arg_val(6);  // key/value sequence length in tiles; equals Ht for causal
    [[maybe_unused]] constexpr uint32_t kv_rows_per_item = get_compile_time_arg_val(7);  // 1 unless balanced

    constexpr auto grad_output_args = TensorAccessorArgs<8>();
    constexpr auto query_args = TensorAccessorArgs<grad_output_args.next_compile_time_args_offset()>();
    constexpr auto key_args = TensorAccessorArgs<query_args.next_compile_time_args_offset()>();
    constexpr auto value_args = TensorAccessorArgs<key_args.next_compile_time_args_offset()>();
    constexpr auto mask_args = TensorAccessorArgs<value_args.next_compile_time_args_offset()>();
    constexpr auto intermediates_args = TensorAccessorArgs<mask_args.next_compile_time_args_offset()>();
    constexpr auto u_scaler_args = TensorAccessorArgs<intermediates_args.next_compile_time_args_offset()>();

    constexpr uint32_t onetile = 1U;
    constexpr uint32_t num_of_interm_tiles = 1U;

    const uint32_t tile_bytes = get_tile_size(cb_grad_output);
    const uint32_t interm_tile_bytes = get_tile_size(cb_intermediates);

    const auto grad_output_address_generator = TensorAccessor(grad_output_args, grad_output_addr);
    const auto query_address_generator = TensorAccessor(query_args, query_addr);
    const auto key_address_generator = TensorAccessor(key_args, key_addr);
    const auto value_address_generator = TensorAccessor(value_args, value_addr);
#ifdef USE_ATTN_MASK
    const auto mask_address_generator = TensorAccessor(mask_args, mask_addr);
#endif
    const auto intermediates_address_generator =
        TensorAccessor(intermediates_args, intermediates_addr, interm_tile_bytes);
    const auto u_scaler_address_generator = TensorAccessor(u_scaler_args, u_scaler_addr);

    const uint32_t num_of_groups = q_heads / heads_per_group;

#ifdef BALANCED_PARALLELISM
    // A work item is kv_rows_per_item consecutive K/V rows of one (batch, kv_head) sequence: the rows first, then the
    // causal Q / lse / dO / u suffix from the item's first row on, once for all of them, for every Q head of the group.
    constexpr uint32_t items_per_seq = Kt / kv_rows_per_item;
    constexpr uint32_t pairs_per_seq = items_per_seq / 2;

    auto read_item = [&](const uint32_t seq_idx, const uint32_t item_in_seq) {
        const uint32_t k_row_tile = item_in_seq * kv_rows_per_item;  // the item's first K/V row
        const uint32_t first_kv_row = seq_idx * Kt + k_row_tile;     // global K/V tile row

        for (uint32_t r = 0; r < kv_rows_per_item; ++r) {
            read_tiles_by_row(cb_key, key_address_generator, (first_kv_row + r) * kWt, kWt, tile_bytes, kWt);
        }
        if constexpr (compute_grad_key) {
            for (uint32_t r = 0; r < kv_rows_per_item; ++r) {
                read_tiles_by_row(cb_value, value_address_generator, (first_kv_row + r) * vWt, vWt, tile_bytes, vWt);
            }
        }

        const uint32_t group_idx = seq_idx % num_of_groups;
        const uint32_t batch_idx = seq_idx / num_of_groups;

        const uint32_t first_q_head_idx = group_idx * heads_per_group;
        const uint32_t q_offset = (batch_idx * q_heads + first_q_head_idx) * Ht * qWt;
        const uint32_t vo_offset = (batch_idx * q_heads + first_q_head_idx) * Ht * vWt;

        const uint32_t q_start_tile = k_row_tile;
        const uint32_t num_q_tiles_to_read = Ht - k_row_tile;

        uint32_t intermediates_offset = (batch_idx * q_heads + first_q_head_idx) * Ht * num_of_interm_tiles;

        for (uint32_t q_head_idx = 0; q_head_idx < heads_per_group; ++q_head_idx) {
            const uint32_t u_scaler_head_offset = (batch_idx * q_heads + first_q_head_idx + q_head_idx) * Ht;

            for (uint32_t q_idx = 0; q_idx < num_q_tiles_to_read; ++q_idx) {
                const uint32_t h = q_start_tile + q_idx;

                const uint32_t q_start_idx = q_offset + (q_head_idx * Ht + h) * qWt;
                read_tiles_by_row(cb_query, query_address_generator, q_start_idx, qWt, tile_bytes, qWt);

                uint32_t intermediates_idx = intermediates_offset + h * num_of_interm_tiles;
                read_tiles_by_row(
                    cb_intermediates,
                    intermediates_address_generator,
                    intermediates_idx,
                    num_of_interm_tiles,
                    interm_tile_bytes,
                    num_of_interm_tiles);

                const uint32_t vo_start_idx = vo_offset + (q_head_idx * Ht + h) * vWt;
                read_tiles_by_row(cb_grad_output, grad_output_address_generator, vo_start_idx, vWt, tile_bytes, vWt);

                if constexpr (compute_grad_key) {
                    read_one_tile(cb_u_scalar_row, u_scaler_address_generator, u_scaler_head_offset + h);
                }
            }
            intermediates_offset += Ht * num_of_interm_tiles;
        }
    };

    for (uint32_t p = 0; p < num_rows_to_process; ++p) {
        const uint32_t global_pair_idx = start_row + p;

        const uint32_t seq_idx = global_pair_idx / pairs_per_seq;
        const uint32_t pair_in_seq = global_pair_idx % pairs_per_seq;

        // A late item (short causal Q suffix) and its early partner; the writer and compute kernels use this order.
        read_item(seq_idx, items_per_seq - 1 - pair_in_seq);
        read_item(seq_idx, pair_in_seq);
    }
#else
    // One K/V row: K (and V), then the Q-side rows of query heads [head_begin, head_end) that visit it. KV_RANGES:
    // the query tile ranges are the 4 runtime arguments from range_arg on.
    auto read_row = [&](const uint32_t global_row_idx,
                        const uint32_t head_begin,
                        const uint32_t head_end,
                        [[maybe_unused]] const uint32_t range_arg) {
        const uint32_t k_start_idx = global_row_idx * kWt;
        const uint32_t v_start_idx = global_row_idx * vWt;

        read_tiles_by_row(cb_key, key_address_generator, k_start_idx, kWt, tile_bytes, kWt);
        if constexpr (compute_grad_key) {
            read_tiles_by_row(cb_value, value_address_generator, v_start_idx, vWt, tile_bytes, vWt);
        }

        const uint32_t group_idx = (global_row_idx / Kt) % num_of_groups;
        const uint32_t batch_idx = global_row_idx / (Kt * num_of_groups);

        const uint32_t first_q_head_idx = group_idx * heads_per_group;
        const uint32_t q_offset = (batch_idx * q_heads + first_q_head_idx) * Ht * qWt;
        const uint32_t vo_offset = (batch_idx * q_heads + first_q_head_idx) * Ht * vWt;

        const uint32_t k_row_tile = global_row_idx % Kt;

#ifdef CAUSAL_MASK
        const uint32_t q_start_tile = k_row_tile;
        const uint32_t num_q_tiles_to_read = Ht - k_row_tile;
#else
        const uint32_t q_start_tile = 0;
        const uint32_t num_q_tiles_to_read = Ht;
#endif

#ifdef USE_ATTN_MASK
        const uint32_t mask_offset = k_row_tile;
#endif

        uint32_t intermediates_offset =
            (batch_idx * q_heads + first_q_head_idx + head_begin) * Ht * num_of_interm_tiles;

        for (uint32_t q_head_idx = head_begin; q_head_idx < head_end; ++q_head_idx) {
            const uint32_t u_scaler_head_offset = (batch_idx * q_heads + first_q_head_idx + q_head_idx) * Ht;

            auto read_q_tile = [&](const uint32_t h) {
                const uint32_t q_start_idx = q_offset + (q_head_idx * Ht + h) * qWt;
                read_tiles_by_row(cb_query, query_address_generator, q_start_idx, qWt, tile_bytes, qWt);

#ifdef USE_ATTN_MASK
                read_one_tile(cb_attn_mask, mask_address_generator, mask_offset + h * Kt);
#endif

                uint32_t intermediates_idx = intermediates_offset + h * num_of_interm_tiles;
                read_tiles_by_row(
                    cb_intermediates,
                    intermediates_address_generator,
                    intermediates_idx,
                    num_of_interm_tiles,
                    interm_tile_bytes,
                    num_of_interm_tiles);

                const uint32_t vo_start_idx = vo_offset + (q_head_idx * Ht + h) * vWt;
                read_tiles_by_row(cb_grad_output, grad_output_address_generator, vo_start_idx, vWt, tile_bytes, vWt);

                if constexpr (compute_grad_key) {
                    read_one_tile(cb_u_scalar_row, u_scaler_address_generator, u_scaler_head_offset + h);
                }
            };
#ifdef KV_RANGES
            // Only this key row's query tile ranges.
            for (uint32_t r = 0; r < 2U; ++r) {
                const uint32_t tile_end = get_arg_val<uint32_t>(range_arg + 2U * r + 1U);
                for (uint32_t h = get_arg_val<uint32_t>(range_arg + 2U * r); h < tile_end; ++h) {
                    read_q_tile(h);
                }
            }
#else
            for (uint32_t q_idx = 0; q_idx < num_q_tiles_to_read; ++q_idx) {
                read_q_tile(q_start_tile + q_idx);
            }
#endif
            intermediates_offset += Ht * num_of_interm_tiles;
        }
    };

#ifdef KV_RANGES
    // Units: first key row, key rows, query heads [head_begin, head_end), the rows' query tile ranges.
    for (uint32_t i = 0; i < num_rows_to_process; ++i) {
        const uint32_t unit_arg = sdpa_range_args::kKVReaderFixedArgs + sdpa_range_args::kKVReaderUnitArgs * i;
        const uint32_t first_row = get_arg_val<uint32_t>(unit_arg);
        const uint32_t end_row = first_row + get_arg_val<uint32_t>(unit_arg + 1U);
        const uint32_t head_begin = get_arg_val<uint32_t>(unit_arg + 2U);
        const uint32_t head_end = get_arg_val<uint32_t>(unit_arg + 3U);
        for (uint32_t row = first_row; row < end_row; ++row) {
            read_row(row, head_begin, head_end, unit_arg + 4U);
        }
    }
#else
    // process rows of K and V assigned to this core
    for (uint32_t i = 0; i < num_rows_to_process; ++i) {
        read_row(start_row + i, 0U, heads_per_group, 0U);
    }
#endif
#endif
}

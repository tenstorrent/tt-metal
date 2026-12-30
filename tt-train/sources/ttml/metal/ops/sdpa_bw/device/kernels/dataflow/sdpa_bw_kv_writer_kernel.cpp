// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <api/compile_time_args.h>

#include "api/dataflow/dataflow_api.h"
#include "tt-train/sources/ttml/metal/common/dataflow_utils.hpp"

// Which outputs to write. A skipped output has no CB and placeholder accessor args.
#ifdef COMPUTE_GRAD_KEY
constexpr bool compute_grad_key = true;
#else
constexpr bool compute_grad_key = false;
#endif

#ifdef COMPUTE_GRAD_VALUE
constexpr bool compute_grad_value = true;
#else
constexpr bool compute_grad_value = false;
#endif

void kernel_main() {
    uint32_t runtime_args_counter = 0;
    const uint32_t grad_key_addr = get_arg_val<uint32_t>(runtime_args_counter++);
    const uint32_t grad_value_addr = get_arg_val<uint32_t>(runtime_args_counter++);
    const uint32_t num_rows_to_process = get_arg_val<uint32_t>(runtime_args_counter++);
    const uint32_t start_row = get_arg_val<uint32_t>(runtime_args_counter++);

    // Circular buffer indices for gradients
    constexpr uint32_t cb_grad_key = tt::CBIndex::c_15;    // Output: grad_K
    constexpr uint32_t cb_grad_value = tt::CBIndex::c_16;  // Output: grad_V

    // Get compile-time arguments
    constexpr uint32_t kWt = get_compile_time_arg_val(0);              // key width in tiles (grad_K)
    constexpr uint32_t vWt = get_compile_time_arg_val(1);              // value width in tiles (grad_V)
    constexpr uint32_t Kt = get_compile_time_arg_val(2);               // key/value sequence length in tiles
    constexpr uint32_t q_heads = get_compile_time_arg_val(3);          // number of query heads
    constexpr uint32_t heads_per_group = get_compile_time_arg_val(4);  // heads per group
    [[maybe_unused]] constexpr uint32_t kv_rows_per_item = get_compile_time_arg_val(5);  // 1 unless balanced
    [[maybe_unused]] constexpr uint32_t slots = get_compile_time_arg_val(6);  // partial slots per KV head (KV_RANGES)

#ifdef CAUSAL_MASK
    // Generate causal mask tile ONCE - will be reused for every diagonal
    constexpr uint32_t cb_attn_mask = tt::CBIndex::c_5;
    generate_causal_mask_tile(cb_attn_mask);
#endif

    const uint32_t tile_bytes_k = compute_grad_key ? get_tile_size(cb_grad_key) : 0U;
    const uint32_t tile_bytes_v = compute_grad_value ? get_tile_size(cb_grad_value) : 0U;

    // TensorAccessor definitions with chained offsets
    constexpr auto grad_key_args = TensorAccessorArgs<7>();
    constexpr auto grad_value_args = TensorAccessorArgs<grad_key_args.next_compile_time_args_offset()>();

    // Create TensorAccessor generators for output gradients
    const auto grad_key_addr_generator = TensorAccessor(grad_key_args, grad_key_addr, tile_bytes_k);
    const auto grad_value_addr_generator = TensorAccessor(grad_value_args, grad_value_addr, tile_bytes_v);

    const uint32_t num_of_groups = q_heads / heads_per_group;

    // Writes grad_V and grad_K for one global row of the (B, num_of_groups, Kt) grid of K/V tile rows; each output has
    // the same shape as its input, (B, kNH, Sk, kEmbd) and (B, vNH, Sk, vEmbd).
    auto write_row = [&](const uint32_t global_row_idx) {
        const uint32_t batch_idx = global_row_idx / (num_of_groups * Kt);
        const uint32_t s_tile_idx = global_row_idx % Kt;                   // position in sequence (tile idx)
        const uint32_t group_idx = (global_row_idx / Kt) % num_of_groups;  // which group of K and V we are processing

        if constexpr (compute_grad_value) {
            const uint32_t grad_v_row_base_tiles = ((batch_idx * num_of_groups + group_idx) * Kt + s_tile_idx) * vWt;
            write_tiles_by_row(cb_grad_value, grad_value_addr_generator, grad_v_row_base_tiles, vWt, tile_bytes_v, vWt);
        }

        if constexpr (compute_grad_key) {
            const uint32_t grad_k_row_base_tiles = ((batch_idx * num_of_groups + group_idx) * Kt + s_tile_idx) * kWt;
            write_tiles_by_row(cb_grad_key, grad_key_addr_generator, grad_k_row_base_tiles, kWt, tile_bytes_k, kWt);
        }
    };

#ifdef BALANCED_PARALLELISM
    // A work item is kv_rows_per_item consecutive K/V rows; the compute kernel emits each row's grad_V and grad_K in
    // row order. The pair order is the reader's.
    constexpr uint32_t items_per_seq = Kt / kv_rows_per_item;
    constexpr uint32_t pairs_per_seq = items_per_seq / 2;

    auto write_item = [&](const uint32_t seq_idx, const uint32_t item_in_seq) {
        const uint32_t first_kv_row = seq_idx * Kt + item_in_seq * kv_rows_per_item;
        for (uint32_t r = 0; r < kv_rows_per_item; ++r) {
            write_row(first_kv_row + r);
        }
    };

    // Runtime args reuse: num_rows_to_process = num_pairs, start_row = start_pair_idx
    for (uint32_t p = 0; p < num_rows_to_process; ++p) {
        const uint32_t global_pair_idx = start_row + p;

        const uint32_t seq_idx = global_pair_idx / pairs_per_seq;
        const uint32_t pair_in_seq = global_pair_idx % pairs_per_seq;

        write_item(seq_idx, items_per_seq - 1 - pair_in_seq);
        write_item(seq_idx, pair_in_seq);
    }
#elif defined(KV_RANGES)
    // Units (first key row, key rows, query heads [h0, h1)): for each row, fp32 partial sums of each requested output
    // into slot h0 * slots / heads_per_group of the row's KV head in a [B, groups * slots, Kt, D] tensor, zeros into
    // the slots of the further pieces [h0, h1) covers, so every slot of every row is written once.
    constexpr uint32_t cb_zero = tt::CBIndex::c_17;
    const uint32_t zero_tile_bytes = get_tile_size(cb_zero);  // fp32, like both partial-sum outputs
    const uint32_t zero_l1 = get_write_ptr(cb_zero);
    fill_tile_zeros(zero_l1, zero_tile_bytes);
    noc_async_read_barrier();
    auto write_row_slots = [&](const uint32_t r, const uint32_t h0, const uint32_t h1) {
        const uint32_t batch_idx = r / (num_of_groups * Kt);
        const uint32_t s_tile_idx = r % Kt;
        const uint32_t group_idx = (r / Kt) % num_of_groups;
        const uint32_t slot = (batch_idx * num_of_groups + group_idx) * slots + h0 * slots / heads_per_group;
        const uint32_t slot_end = slot + (h1 - h0) * slots / heads_per_group;
        if constexpr (compute_grad_value) {
            write_tiles_by_row(
                cb_grad_value, grad_value_addr_generator, (slot * Kt + s_tile_idx) * vWt, vWt, tile_bytes_v, vWt);
        }
        if constexpr (compute_grad_key) {
            write_tiles_by_row(
                cb_grad_key, grad_key_addr_generator, (slot * Kt + s_tile_idx) * kWt, kWt, tile_bytes_k, kWt);
        }
        for (uint32_t z = slot + 1U; z < slot_end; ++z) {
            if constexpr (compute_grad_value) {
                for (uint32_t t = 0; t < vWt; ++t) {
                    noc_async_write(
                        zero_l1,
                        grad_value_addr_generator.get_noc_addr((z * Kt + s_tile_idx) * vWt + t),
                        zero_tile_bytes);
                }
            }
            if constexpr (compute_grad_key) {
                for (uint32_t t = 0; t < kWt; ++t) {
                    noc_async_write(
                        zero_l1,
                        grad_key_addr_generator.get_noc_addr((z * Kt + s_tile_idx) * kWt + t),
                        zero_tile_bytes);
                }
            }
        }
    };
    for (uint32_t i = 0; i < num_rows_to_process; ++i) {
        const uint32_t unit_arg = 4U + 4U * i;
        const uint32_t first_row = get_arg_val<uint32_t>(unit_arg);
        const uint32_t end_row = first_row + get_arg_val<uint32_t>(unit_arg + 1U);
        const uint32_t h0 = get_arg_val<uint32_t>(unit_arg + 2U);
        const uint32_t h1 = get_arg_val<uint32_t>(unit_arg + 3U);
        for (uint32_t r = first_row; r < end_row; ++r) {
            write_row_slots(r, h0, h1);
        }
    }
    noc_async_write_barrier();
#else
    const uint32_t end_row = start_row + num_rows_to_process;
    for (uint32_t r = start_row; r < end_row; r++) {
        write_row(r);
    }
#endif
}

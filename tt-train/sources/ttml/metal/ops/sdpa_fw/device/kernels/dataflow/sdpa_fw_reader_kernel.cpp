// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <hostdevcommon/kernel_structs.h>

#include <cstdint>
#include <cstring>

#include "api/dataflow/dataflow_api.h"
#include "tt-train/sources/ttml/metal/common/dataflow_utils.hpp"
#include "tt-train/sources/ttml/metal/common/sdpa_range_args.hpp"
#include "tt-train/sources/ttml/metal/ops/sdpa_fw/device/kernels/sdpa_fw_work_list.hpp"

void kernel_main() {
    uint32_t runtime_args_counter = 0;
    uint32_t query_address = get_arg_val<uint32_t>(runtime_args_counter++);  // query buffer address
    uint32_t key_address = get_arg_val<uint32_t>(runtime_args_counter++);    // key buffer address
    uint32_t value_address = get_arg_val<uint32_t>(runtime_args_counter++);  // value buffer address
    uint32_t mask_address = get_arg_val<uint32_t>(runtime_args_counter++);   // mask buffer address
    uint32_t gate_address = get_arg_val<uint32_t>(runtime_args_counter++);   // gate buffer address
    // With key ranges: the core's item count, then each item's two K/V step ranges [start0, end0, start1, end1) in
    // work-list order. Then the work list.
#ifdef KV_RANGES
    const uint32_t num_range_items = get_arg_val<uint32_t>(runtime_args_counter++);
    uint32_t range_arg = runtime_args_counter;  // the next item's ranges, advanced per item
    runtime_args_counter += sdpa_range_args::kValuesPerRow * num_range_items;
#endif
    const uint32_t work_list_arg_idx = runtime_args_counter;

    constexpr uint32_t cb_query = tt::CBIndex::c_0;
    constexpr uint32_t cb_key = tt::CBIndex::c_1;
    constexpr uint32_t cb_value = tt::CBIndex::c_2;
#ifdef USE_ATTN_MASK
    constexpr uint32_t cb_attn_mask = tt::CBIndex::c_3;
#endif
#ifdef HAS_GATE
    constexpr uint32_t cb_gate = tt::CBIndex::c_16;
#endif

    constexpr uint32_t qWt = get_compile_time_arg_val(0);      // num tile in inner dim in query/key (d_qk/TILE_W)
    constexpr uint32_t vWt = get_compile_time_arg_val(1);      // num tile in inner dim in value (d_v/TILE_W)
    constexpr uint32_t Ht = get_compile_time_arg_val(2);       // (query S / TILE_H)
    constexpr uint32_t q_heads = get_compile_time_arg_val(3);  // num of heads in query
    constexpr uint32_t heads_per_group = get_compile_time_arg_val(4);  // num of heads per group
    constexpr uint32_t Sk_chunk_t = get_compile_time_arg_val(5);       // K/V tiles per inner-loop step
    constexpr uint32_t Sq_chunk_t = get_compile_time_arg_val(6);       // query tile-rows per Q chunk
    constexpr uint32_t heads_per_item = get_compile_time_arg_val(7);   // Q heads stacked in one item
    constexpr uint32_t Kt = get_compile_time_arg_val(8);               // (key/value S / TILE_H); equals Ht when causal
    constexpr uint32_t q_num_chunks = Ht / Sq_chunk_t;
    constexpr uint32_t k_tiles = Sk_chunk_t * qWt;                             // K tiles of one step
    constexpr uint32_t v_tiles = Sk_chunk_t * vWt;                             // V tiles of one step
    [[maybe_unused]] constexpr uint32_t mask_tiles = Sq_chunk_t * Sk_chunk_t;  // arbitrary mask tiles of one step
    constexpr auto query_args = TensorAccessorArgs<9>();
    constexpr auto key_args = TensorAccessorArgs<query_args.next_compile_time_args_offset()>();
    constexpr auto value_args = TensorAccessorArgs<key_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto mask_args = TensorAccessorArgs<value_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto gate_args = TensorAccessorArgs<mask_args.next_compile_time_args_offset()>();

    const uint32_t tile_bytes = get_tile_size(cb_query);

    const auto query_address_generator = TensorAccessor(query_args, query_address);
    const auto key_address_generator = TensorAccessor(key_args, key_address);
    const auto value_address_generator = TensorAccessor(value_args, value_address);

#ifdef USE_ATTN_MASK
    const auto mask_address_generator = TensorAccessor(mask_args, mask_address);
#endif
#ifdef HAS_GATE
    const auto gate_address_generator = TensorAccessor(gate_args, gate_address);
#endif

    // The constant tiles (reduction scaler, matmul reduce, causal mask) come from the writer, so the
    // reader can start its DRAM reads at once.

    const uint32_t num_of_groups = q_heads / heads_per_group;

    // Sq_chunk_t tile-rows of each of the item's heads from a (B, H, S, Wt) tensor, stacked head after
    // head in the CB, pushed as one block.
    auto read_stacked_rows = [&](const uint32_t cb, const auto& addr_gen, const uint32_t Wt, const WorkItemCoords& w) {
        const uint32_t tiles_per_head = Sq_chunk_t * Wt;
        cb_reserve_back(cb, heads_per_item * tiles_per_head);
        uint32_t l1_addr = get_write_ptr(cb);
        for (uint32_t h = 0; h < heads_per_item; ++h) {
            const uint32_t start_idx = ((w.batch * q_heads + w.head0 + h) * Ht + w.first_row_tile) * Wt;
            for (uint32_t t = 0; t < tiles_per_head; ++t) {
                noc_async_read_page(start_idx + t, addr_gen, l1_addr);
                l1_addr += tile_bytes;
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb, heads_per_item * tiles_per_head);
    };

    // Reads one item's Q block and then its K/V steps of Sk_chunk_t tiles each: steps [0, num_kv_steps), or with key
    // ranges the item's two step ranges. The push order must match the cb_wait_front order in the compute kernel.
    auto read_q_chunk = [&](const uint32_t item, [[maybe_unused]] const uint32_t num_kv_steps) {
        const auto w = decode_work_item<q_num_chunks, Sq_chunk_t, q_heads, heads_per_item>(item);

        read_stacked_rows(cb_query, query_address_generator, qWt, w);

        const uint32_t kv_group_idx = w.head0 / heads_per_group;
        const uint32_t key_offset = (w.batch * num_of_groups + kv_group_idx) * qWt * Kt;
        const uint32_t value_offset = (w.batch * num_of_groups + kv_group_idx) * vWt * Kt;

        // Each step pushes K as soon as it lands, so the compute kernel starts QK^T while the step's mask
        // tiles and V are still in flight; those are issued together and waited for once.
        auto read_kv_step = [&](const uint32_t k_step) {
            const uint32_t h_start = k_step * Sk_chunk_t;
            const uint32_t key_start_idx = key_offset + h_start * qWt;
            // K lands feature-major in cb_key (all Sk_chunk_t tiles of feature 0, then feature 1, ...),
            // the order matmul_block walks when it multiplies by K^T.
            read_tile_block_transposed</* UseBarrier */ true>(
                cb_key, key_address_generator, key_start_idx, Sk_chunk_t, qWt, tile_bytes);

#ifdef USE_ATTN_MASK
            // Arbitrary mask: Sq_chunk_t x Sk_chunk_t tiles of this step, row-major, shared by the stacked
            // heads; the mask is (1, 1, Sq, Sk), so a row's Sk_chunk_t tiles are contiguous.
            cb_reserve_back(cb_attn_mask, mask_tiles);
            uint32_t mask_l1_addr = get_write_ptr(cb_attn_mask);
            for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                const uint32_t mask_start_idx = (w.first_row_tile + r) * Kt + h_start;
                for (uint32_t n = 0; n < Sk_chunk_t; ++n) {
                    noc_async_read_page(mask_start_idx + n, mask_address_generator, mask_l1_addr);
                    mask_l1_addr += tile_bytes;
                }
            }
#endif
            // Note: For CAUSAL_MASK, the two reusable mask tiles are generated once by the writer.
            const uint32_t value_start_idx = value_offset + h_start * vWt;
            read_tiles_by_row</* UseBarrier */ false>(
                cb_value, value_address_generator, value_start_idx, v_tiles, tile_bytes, v_tiles);

            noc_async_read_barrier();
#ifdef USE_ATTN_MASK
            cb_push_back(cb_attn_mask, mask_tiles);
#endif
            cb_push_back(cb_value, v_tiles);
        };
#ifdef KV_RANGES
        for (uint32_t r = 0; r < 2U; ++r) {
            const uint32_t step_end = get_arg_val<uint32_t>(range_arg + 2U * r + 1U);
            for (uint32_t k_step = get_arg_val<uint32_t>(range_arg + 2U * r); k_step < step_end; ++k_step) {
                read_kv_step(k_step);
            }
        }
        range_arg += sdpa_range_args::kValuesPerRow;
#else
        for (uint32_t k_step = 0; k_step < num_kv_steps; ++k_step) {
            read_kv_step(k_step);
        }
#endif
#ifdef HAS_GATE
        read_stacked_rows(cb_gate, gate_address_generator, vWt, w);
#endif
    };

    for_each_work_item(work_list_arg_idx, [&](uint32_t item) {
        const uint32_t first_row_tile = sdpa_items::first_row_tile_of(item, q_num_chunks, Sq_chunk_t);
        read_q_chunk(item, num_kv_steps_of_chunk<Kt, Sq_chunk_t, Sk_chunk_t>(first_row_tile));
    });
}

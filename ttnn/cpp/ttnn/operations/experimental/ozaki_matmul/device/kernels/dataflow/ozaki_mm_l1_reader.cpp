// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "ozaki_k_padding.hpp"

void kernel_main() {
    // Per-core workload and buffer addresses.
    const uint32_t input_addr = get_arg_val<uint32_t>(0);
    const uint32_t weight_addr = get_arg_val<uint32_t>(1);
    const uint32_t bias_addr = get_arg_val<uint32_t>(2);
    const uint32_t residual_addr = get_arg_val<uint32_t>(3);
    const uint32_t input_row_start = get_arg_val<uint32_t>(4);
    const uint32_t num_row_tiles = get_arg_val<uint32_t>(5);
    const uint32_t col_start = get_arg_val<uint32_t>(6);
    const uint32_t num_col_tiles = get_arg_val<uint32_t>(7);
#if USE_KSPLIT
    const uint32_t col_group_idx = get_arg_val<uint32_t>(8);
    const uint32_t num_col_groups = get_arg_val<uint32_t>(9);
#endif
#if HAS_RESID
    const uint32_t output_row_start = get_arg_val<uint32_t>(10);
#endif
    const uint32_t weight_batch_tile_base = get_arg_val<uint32_t>(11);
#if HAS_BIAS
    const uint32_t bias_batch_tile_base = get_arg_val<uint32_t>(12);
#endif

    // Shape and slicing parameters.
    constexpr uint32_t k_tiles_total = get_compile_time_arg_val(0);
    constexpr uint32_t n_tiles_total = get_compile_time_arg_val(1);
    constexpr uint32_t num_slices_a = get_compile_time_arg_val(2);
    constexpr uint32_t num_slices_b = get_compile_time_arg_val(3);
    constexpr uint32_t k_tiles_to_slice = get_compile_time_arg_val(4);
    constexpr uint32_t max_col_tiles = get_compile_time_arg_val(5);
    constexpr uint32_t m_block_tiles = get_compile_time_arg_val(6);
    constexpr uint32_t a_read_rows = get_compile_time_arg_val(7);
    constexpr uint32_t k_tail = get_compile_time_arg_val(8);

    constexpr auto input_accessor_args = TensorAccessorArgs<9>();
    constexpr auto weight_accessor_args = TensorAccessorArgs<input_accessor_args.next_compile_time_args_offset()>();
    const auto input_accessor = TensorAccessor(input_accessor_args, input_addr);
    const auto weight_accessor = TensorAccessor(weight_accessor_args, weight_addr);

#if HAS_BIAS
    constexpr auto bias_accessor_args = TensorAccessorArgs<weight_accessor_args.next_compile_time_args_offset()>();
    const auto bias_accessor = TensorAccessor(bias_accessor_args, bias_addr);
    constexpr uint32_t next_arg_offset = bias_accessor_args.next_compile_time_args_offset();
#else
    (void)bias_addr;
    constexpr uint32_t next_arg_offset = weight_accessor_args.next_compile_time_args_offset();
#endif

#if HAS_RESID
    constexpr auto residual_accessor_args = TensorAccessorArgs<next_arg_offset>();
    const auto residual_accessor = TensorAccessor(residual_accessor_args, residual_addr);
#else
    (void)residual_addr;
#endif

    // Circular buffer IDs matching OzakiMatmulL1ResidentProgramFactory.
    constexpr uint32_t cb_input_a = 0;
    constexpr uint32_t cb_weight_slices = 1;
#if USE_KSPLIT
    constexpr uint32_t cb_a_slices_all = 2;
#endif
#if HAS_BIAS
    constexpr uint32_t cb_bias_raw = 3;
#endif
#if HAS_RESID
    constexpr uint32_t cb_residual = 10;
#endif

    const uint32_t fp32_tile_bytes = get_local_cb_interface(cb_input_a).fifo_page_size;
    const uint32_t bf16_tile_bytes = get_local_cb_interface(cb_weight_slices).fifo_page_size;

    Noc noc;
    DataflowBuffer input_a_cb(cb_input_a);
    DataflowBuffer weight_slices_cb(cb_weight_slices);
#if USE_KSPLIT
    DataflowBuffer a_slices_all_cb(cb_a_slices_all);
    // Semaphore 0 (`free_sem`): incremented on peer cores when our `cb_a_slices_all` slot is ready to receive.
    // Semaphore 1 (`data_sem`): incremented locally by each peer writer after it writes its K-slice segment.
    const uint32_t free_sem_addr = get_semaphore(0);
    volatile tt_l1_ptr uint32_t* data_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
#endif
#if HAS_BIAS
    DataflowBuffer bias_raw_cb(cb_bias_raw);
#endif
#if HAS_RESID
    DataflowBuffer residual_cb(cb_residual);
#endif

    // Prologue: load all B weight slices for columns [col_start, col_start + num_col_tiles) into L1 once.
    const uint32_t weight_tile_count = num_slices_b * k_tiles_total * num_col_tiles;
    weight_slices_cb.reserve_back(weight_tile_count);
    for (uint32_t slice_idx = 0; slice_idx < num_slices_b; ++slice_idx) {
        for (uint32_t k_tile = 0; k_tile < k_tiles_total; ++k_tile) {
            const uint32_t src_row_base =
                weight_batch_tile_base + (slice_idx * k_tiles_total + k_tile) * n_tiles_total + col_start;
            const uint32_t dst_tile_base = (slice_idx * k_tiles_total + k_tile) * num_col_tiles;
            for (uint32_t col_offset = 0; col_offset < num_col_tiles; ++col_offset) {
                noc.async_read(
                    weight_accessor,
                    weight_slices_cb,
                    bf16_tile_bytes,
                    {.page_id = src_row_base + col_offset},
                    {.offset_bytes = (dst_tile_base + col_offset) * bf16_tile_bytes});
            }
        }
    }
    noc.async_read_barrier();
    weight_slices_cb.push_back(weight_tile_count);

#if HAS_BIAS
    // Bias is shared across all M rows on this core, so load it into L1 once.
    bias_raw_cb.reserve_back(num_col_tiles);
    for (uint32_t col_offset = 0; col_offset < num_col_tiles; ++col_offset) {
        noc.async_read(
            bias_accessor,
            bias_raw_cb,
            fp32_tile_bytes,
            {.page_id = bias_batch_tile_base + col_start + col_offset},
            {.offset_bytes = col_offset * fp32_tile_bytes});
    }
    noc.async_read_barrier();
    bias_raw_cb.push_back(num_col_tiles);
#endif

    // Starting K-tile for this core's slice of A (0 unless KSPLIT divides K across the row-group).
#if USE_KSPLIT
    const uint32_t k_slice_start = col_group_idx * k_tiles_to_slice;
#else
    constexpr uint32_t k_slice_start = 0;
#endif

    uint32_t block_idx = 0;
    for (uint32_t row_idx = 0; row_idx < num_row_tiles; row_idx += m_block_tiles, ++block_idx) {
        const uint32_t cur_m =
            (num_row_tiles - row_idx < m_block_tiles) ? (num_row_tiles - row_idx) : m_block_tiles;

        // Read this core's K-segment of FP32 input A in `a_read_rows` sub-chunks so Phase-1 slicing
        // starts immediately and `cb_input_a` stays compact even when `m_block_tiles` is large.
        for (uint32_t m_sub = 0; m_sub < cur_m; m_sub += a_read_rows) {
            const uint32_t sub_m =
                (cur_m - m_sub < a_read_rows) ? (cur_m - m_sub) : a_read_rows;
            input_a_cb.reserve_back(a_read_rows * k_tiles_to_slice);
            for (uint32_t r = 0; r < sub_m; ++r) {
                const uint32_t global_input_row = input_row_start + row_idx + m_sub + r;
                for (uint32_t k_offset = 0; k_offset < k_tiles_to_slice; ++k_offset) {
                    noc.async_read(
                        input_accessor,
                        input_a_cb,
                        fp32_tile_bytes,
                        {.page_id = global_input_row * k_tiles_total + k_slice_start + k_offset},
                        {.offset_bytes = (r * k_tiles_to_slice + k_offset) * fp32_tile_bytes});
                }
            }
            noc.async_read_barrier();
            if constexpr (k_tail != 0u) {
                if (k_slice_start + k_tiles_to_slice == k_tiles_total) {
                    const uint32_t base_write_addr = input_a_cb.get_write_ptr();
                    const uint32_t last_k_offset = k_tiles_to_slice - 1u;
                    for (uint32_t r = 0; r < sub_m; ++r) {
                        zero_fp32_tile_k_padding<true>(
                            base_write_addr + (r * k_tiles_to_slice + last_k_offset) * fp32_tile_bytes, k_tail);
                    }
                }
            }
            input_a_cb.push_back(a_read_rows * k_tiles_to_slice);
        }

#if USE_KSPLIT
        // Reserve a slot in `cb_a_slices_all` and signal all peers in our row-group that we can receive
        // their sliced K-segments BEFORE reading residual so residual DRAM latency overlaps with
        // Phase-1 slicing and peer-to-peer all-gather.
        a_slices_all_cb.reserve_back(num_slices_a * m_block_tiles * k_tiles_total);
        for (uint32_t peer_idx = 0; peer_idx < num_col_groups; ++peer_idx) {
            const uint32_t peer_x = get_arg_val<uint32_t>(13 + 2 * peer_idx);
            const uint32_t peer_y = get_arg_val<uint32_t>(14 + 2 * peer_idx);
            noc_semaphore_inc(get_noc_addr(peer_x, peer_y, free_sem_addr), 1);
        }
        noc_async_atomic_barrier();
#endif

#if HAS_RESID
        residual_cb.reserve_back(m_block_tiles * max_col_tiles);
        for (uint32_t m_off = 0; m_off < cur_m; ++m_off) {
            const uint32_t global_output_row = output_row_start + row_idx + m_off;
            for (uint32_t col_offset = 0; col_offset < num_col_tiles; ++col_offset) {
                noc.async_read(
                    residual_accessor,
                    residual_cb,
                    fp32_tile_bytes,
                    {.page_id = global_output_row * n_tiles_total + col_start + col_offset},
                    {.offset_bytes = (m_off * max_col_tiles + col_offset) * fp32_tile_bytes});
            }
        }
        noc.async_read_barrier();
        residual_cb.push_back(m_block_tiles * max_col_tiles);
#else
        (void)max_col_tiles;
#endif

#if USE_KSPLIT
        noc_semaphore_wait_min(data_sem, num_col_groups * (block_idx + 1));
        a_slices_all_cb.push_back(num_slices_a * m_block_tiles * k_tiles_total);
#else
        (void)block_idx;
#endif
    }
}

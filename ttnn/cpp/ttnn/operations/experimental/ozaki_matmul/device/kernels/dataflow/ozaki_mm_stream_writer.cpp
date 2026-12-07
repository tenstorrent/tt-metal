// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Streaming writer kernel (BRISC / NOC1): streams FP32 input A (and optional bias/residual)
// in parallel with the reader kernel (NCRISC / NOC0) streaming B, then writes FP32 output O
// back to DRAM.
//
// Matches the three compile-time modes of `ozaki_mm_stream_compute.cpp`:
//   - NEED_ACC && DIRECT_L1_ACC: streams all K-blocks of A, then writes the full accumulated
//     `(block_m_tiles x block_n_tiles)` output block from a single `kAccumBlockTiles` slot.
//   - NEED_ACC && !DIRECT_L1_ACC: streams all K-blocks of A, then streams optional residual
//     and writes output O row by row during the epilogue pass.
//   - !NEED_ACC (single K-block): pipelines row `m` prefetch of A (+ residual) with row `m - 1`
//     writeback of O to keep compute and DRAM writes overlapped.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

namespace {

static inline uint32_t min_u32(uint32_t lhs, uint32_t rhs) {
    if (lhs < rhs) {
        return lhs;
    }
    return rhs;
}

// Balanced 1D partition of `total` items into `parts` contiguous chunks (first `total % parts` chunks get +1).
static inline void split_range(uint32_t total, uint32_t parts, uint32_t idx, uint32_t& start, uint32_t& len) {
    const uint32_t base = total / parts;
    const uint32_t extra = total % parts;
    if (idx < extra) {
        len = base + 1u;
        start = idx * base + idx;
    } else {
        len = base;
        start = idx * base + extra;
    }
}

}  // namespace

void kernel_main() {
    const uint32_t input_addr = get_arg_val<uint32_t>(0);
    const uint32_t output_addr = get_arg_val<uint32_t>(1);
    const uint32_t bias_addr = get_arg_val<uint32_t>(2);
    const uint32_t residual_addr = get_arg_val<uint32_t>(3);
    const uint32_t block_start = get_arg_val<uint32_t>(4);
    const uint32_t num_blocks = get_arg_val<uint32_t>(5);

    // Compile-time layout matching OzakiMatmulStreamingProgramFactory (arg 8 is outer-batch dim unused here).
    constexpr uint32_t m_tiles_total = get_compile_time_arg_val(0);
    constexpr uint32_t k_tiles_total = get_compile_time_arg_val(1);
    constexpr uint32_t n_tiles_total = get_compile_time_arg_val(2);
    constexpr uint32_t m_block_max_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t k_block_max_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t n_block_max_tiles = get_compile_time_arg_val(5);
    constexpr uint32_t m_blocks = get_compile_time_arg_val(6);
    constexpr uint32_t n_blocks = get_compile_time_arg_val(7);

    // Right-aligned 4D broadcast batch dimensions (innermost 3 needed for index decomposition) and A/bias strides.
    constexpr uint32_t out_batch_dim_1 = get_compile_time_arg_val(9);
    constexpr uint32_t out_batch_dim_2 = get_compile_time_arg_val(10);
    constexpr uint32_t out_batch_dim_3 = get_compile_time_arg_val(11);
    constexpr uint32_t a_batch_stride_0 = get_compile_time_arg_val(12);
    constexpr uint32_t a_batch_stride_1 = get_compile_time_arg_val(13);
    constexpr uint32_t a_batch_stride_2 = get_compile_time_arg_val(14);
    constexpr uint32_t a_batch_stride_3 = get_compile_time_arg_val(15);
    constexpr uint32_t bias_batch_stride_0 = get_compile_time_arg_val(16);
    constexpr uint32_t bias_batch_stride_1 = get_compile_time_arg_val(17);
    constexpr uint32_t bias_batch_stride_2 = get_compile_time_arg_val(18);
    constexpr uint32_t bias_batch_stride_3 = get_compile_time_arg_val(19);

    constexpr auto input_accessor_args = TensorAccessorArgs<20>();
    constexpr auto output_accessor_args = TensorAccessorArgs<input_accessor_args.next_compile_time_args_offset()>();
    const auto input_accessor = TensorAccessor(input_accessor_args, input_addr);
    const auto output_accessor = TensorAccessor(output_accessor_args, output_addr);

#if HAS_BIAS
    constexpr auto bias_accessor_args = TensorAccessorArgs<output_accessor_args.next_compile_time_args_offset()>();
    const auto bias_accessor = TensorAccessor(bias_accessor_args, bias_addr);
    constexpr uint32_t next_arg_offset = bias_accessor_args.next_compile_time_args_offset();
#else
    (void)bias_addr;
    (void)bias_batch_stride_0;
    (void)bias_batch_stride_1;
    (void)bias_batch_stride_2;
    (void)bias_batch_stride_3;
    constexpr uint32_t next_arg_offset = output_accessor_args.next_compile_time_args_offset();
#endif

#if HAS_RESID
    constexpr auto residual_accessor_args = TensorAccessorArgs<next_arg_offset>();
    const auto residual_accessor = TensorAccessor(residual_accessor_args, residual_addr);
#else
    (void)residual_addr;
#endif

    // Circular buffer IDs matching OzakiMatmulStreamingProgramFactory.
    constexpr uint32_t cb_input_a = 0;
#if HAS_BIAS
    constexpr uint32_t cb_bias_raw = 3;
#endif
#if HAS_RESID
    constexpr uint32_t cb_residual = 10;
#endif
    constexpr uint32_t cb_output = 16;

#if NEED_ACC && DIRECT_L1_ACC
    constexpr uint32_t kAccumBlockTiles = m_block_max_tiles * n_block_max_tiles;
#else
    (void)m_block_max_tiles;
#endif

    const uint32_t input_tile_bytes = get_local_cb_interface(cb_input_a).fifo_page_size;
    const uint32_t output_tile_bytes = get_local_cb_interface(cb_output).fifo_page_size;

    Noc noc;
    DataflowBuffer input_a_cb(cb_input_a);
    DataflowBuffer output_cb(cb_output);
#if HAS_BIAS
    DataflowBuffer bias_raw_cb(cb_bias_raw);
#endif
#if HAS_RESID
    DataflowBuffer residual_cb(cb_residual);
#endif

    const uint32_t blocks_per_batch = m_blocks * n_blocks;
    for (uint32_t block_idx = block_start; block_idx < block_start + num_blocks; ++block_idx) {
        const uint32_t batch_idx = block_idx / blocks_per_batch;
        const uint32_t block_in_batch = block_idx - batch_idx * blocks_per_batch;
        const uint32_t m_block_idx = block_in_batch / n_blocks;
        const uint32_t n_block_idx = block_in_batch - m_block_idx * n_blocks;

        uint32_t m_tile_start = 0;
        uint32_t block_m_tiles = 0;
        uint32_t n_tile_start = 0;
        uint32_t block_n_tiles = 0;
        split_range(m_tiles_total, m_blocks, m_block_idx, m_tile_start, block_m_tiles);
        split_range(n_tiles_total, n_blocks, n_block_idx, n_tile_start, block_n_tiles);

        // Decompose flattened output `batch_idx` into 4D coordinates to apply broadcast strides for A (and bias).
        uint32_t rem_batch = batch_idx;
        const uint32_t batch_coord_3 = rem_batch % out_batch_dim_3;
        rem_batch /= out_batch_dim_3;
        const uint32_t batch_coord_2 = rem_batch % out_batch_dim_2;
        rem_batch /= out_batch_dim_2;
        const uint32_t batch_coord_1 = rem_batch % out_batch_dim_1;
        const uint32_t batch_coord_0 = rem_batch / out_batch_dim_1;

        const uint32_t input_batch_idx =
            batch_coord_0 * a_batch_stride_0 + batch_coord_1 * a_batch_stride_1 +
            batch_coord_2 * a_batch_stride_2 + batch_coord_3 * a_batch_stride_3;
        const uint32_t input_batch_base = input_batch_idx * m_tiles_total * k_tiles_total;

#if HAS_BIAS
        const uint32_t bias_batch_idx =
            batch_coord_0 * bias_batch_stride_0 + batch_coord_1 * bias_batch_stride_1 +
            batch_coord_2 * bias_batch_stride_2 + batch_coord_3 * bias_batch_stride_3;
        bias_raw_cb.reserve_back(n_block_max_tiles);
        for (uint32_t col_offset = 0; col_offset < block_n_tiles; ++col_offset) {
            noc.async_read(
                bias_accessor,
                bias_raw_cb,
                input_tile_bytes,
                {.page_id = bias_batch_idx * n_tiles_total + n_tile_start + col_offset},
                {.offset_bytes = col_offset * input_tile_bytes});
        }
        noc.async_read_barrier();
        bias_raw_cb.push_back(n_block_max_tiles);
#endif

#if NEED_ACC
        // Stream A across all K-blocks in parallel with the reader streaming B on the opposite NoC.
        for (uint32_t k_tile_start = 0; k_tile_start < k_tiles_total; k_tile_start += k_block_max_tiles) {
            const uint32_t k_block_tiles = min_u32(k_tiles_total - k_tile_start, k_block_max_tiles);
            for (uint32_t row_offset = 0; row_offset < block_m_tiles; ++row_offset) {
                const uint32_t input_row_base =
                    input_batch_base + (m_tile_start + row_offset) * k_tiles_total + k_tile_start;
                input_a_cb.reserve_back(k_block_max_tiles);
                for (uint32_t k_offset = 0; k_offset < k_block_tiles; ++k_offset) {
                    noc.async_read(
                        input_accessor,
                        input_a_cb,
                        input_tile_bytes,
                        {.page_id = input_row_base + k_offset},
                        {.offset_bytes = k_offset * input_tile_bytes});
                }
                noc.async_read_barrier();
                input_a_cb.push_back(k_block_max_tiles);
            }
        }

#if DIRECT_L1_ACC
        // Compute accumulated the entire `(block_m_tiles x block_n_tiles)` output directly into `cb_output`.
        output_cb.wait_front(kAccumBlockTiles);
        for (uint32_t row_offset = 0; row_offset < block_m_tiles; ++row_offset) {
            const uint32_t out_row_base = (batch_idx * m_tiles_total + m_tile_start + row_offset) * n_tiles_total + n_tile_start;
            for (uint32_t col_offset = 0; col_offset < block_n_tiles; ++col_offset) {
                noc.async_write(
                    output_cb,
                    output_accessor,
                    output_tile_bytes,
                    {.offset_bytes = (row_offset * block_n_tiles + col_offset) * output_tile_bytes},
                    {.page_id = out_row_base + col_offset});
            }
        }
        noc.async_writes_flushed();
        output_cb.pop_front(kAccumBlockTiles);
#else
        // Epilogue pass: stream optional residual per row and write completed rows of `cb_output` to DRAM.
        for (uint32_t row_offset = 0; row_offset < block_m_tiles; ++row_offset) {
            const uint32_t out_row_base = (batch_idx * m_tiles_total + m_tile_start + row_offset) * n_tiles_total + n_tile_start;
#if HAS_RESID
            residual_cb.reserve_back(n_block_max_tiles);
            for (uint32_t col_offset = 0; col_offset < block_n_tiles; ++col_offset) {
                noc.async_read(
                    residual_accessor,
                    residual_cb,
                    input_tile_bytes,
                    {.page_id = out_row_base + col_offset},
                    {.offset_bytes = col_offset * input_tile_bytes});
            }
            noc.async_read_barrier();
            residual_cb.push_back(n_block_max_tiles);
#endif
            output_cb.wait_front(n_block_max_tiles);
            for (uint32_t col_offset = 0; col_offset < block_n_tiles; ++col_offset) {
                noc.async_write(
                    output_cb,
                    output_accessor,
                    output_tile_bytes,
                    {.offset_bytes = col_offset * output_tile_bytes},
                    {.page_id = out_row_base + col_offset});
            }
            noc.async_writes_flushed();
            output_cb.pop_front(n_block_max_tiles);
        }
#endif

#else
        // Single K-block (`k_tiles_total <= k_block_max_tiles`):
        // Pipeline A (+ optional residual) prefetch for `row_offset` with O writeback of `row_offset - 1`.
        for (uint32_t row_offset = 0; row_offset < block_m_tiles; ++row_offset) {
            const uint32_t input_row_base = input_batch_base + (m_tile_start + row_offset) * k_tiles_total;
            input_a_cb.reserve_back(k_block_max_tiles);
            for (uint32_t k_offset = 0; k_offset < k_tiles_total; ++k_offset) {
                noc.async_read(
                    input_accessor,
                    input_a_cb,
                    input_tile_bytes,
                    {.page_id = input_row_base + k_offset},
                    {.offset_bytes = k_offset * input_tile_bytes});
            }
            noc.async_read_barrier();
            input_a_cb.push_back(k_block_max_tiles);

#if HAS_RESID
            const uint32_t resid_row_base = (batch_idx * m_tiles_total + m_tile_start + row_offset) * n_tiles_total + n_tile_start;
            residual_cb.reserve_back(n_block_max_tiles);
            for (uint32_t col_offset = 0; col_offset < block_n_tiles; ++col_offset) {
                noc.async_read(
                    residual_accessor,
                    residual_cb,
                    input_tile_bytes,
                    {.page_id = resid_row_base + col_offset},
                    {.offset_bytes = col_offset * input_tile_bytes});
            }
            noc.async_read_barrier();
            residual_cb.push_back(n_block_max_tiles);
#endif

            if (row_offset > 0) {
                const uint32_t prev_row_base =
                    (batch_idx * m_tiles_total + m_tile_start + row_offset - 1) * n_tiles_total + n_tile_start;
                output_cb.wait_front(n_block_max_tiles);
                for (uint32_t col_offset = 0; col_offset < block_n_tiles; ++col_offset) {
                    noc.async_write(
                        output_cb,
                        output_accessor,
                        output_tile_bytes,
                        {.offset_bytes = col_offset * output_tile_bytes},
                        {.page_id = prev_row_base + col_offset});
                }
                noc.async_writes_flushed();
                output_cb.pop_front(n_block_max_tiles);
            }
        }

        // Flush the final row of this block.
        {
            const uint32_t last_row_base =
                (batch_idx * m_tiles_total + m_tile_start + block_m_tiles - 1) * n_tiles_total + n_tile_start;
            output_cb.wait_front(n_block_max_tiles);
            for (uint32_t col_offset = 0; col_offset < block_n_tiles; ++col_offset) {
                noc.async_write(
                    output_cb,
                    output_accessor,
                    output_tile_bytes,
                    {.offset_bytes = col_offset * output_tile_bytes},
                    {.page_id = last_row_base + col_offset});
            }
            noc.async_writes_flushed();
            output_cb.pop_front(n_block_max_tiles);
        }
#endif
    }
    noc.async_write_barrier();
}

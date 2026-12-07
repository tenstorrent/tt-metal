// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Streaming reader kernel (NCRISC / NOC0): streams pre-sliced bf16 weight tiles of B
// continuously into double-buffered `cb_weight_slices`, running in parallel with the
// writer kernel (BRISC / NOC1) which streams A and writes output O.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

namespace {

static inline uint32_t min_u32(uint32_t lhs, uint32_t rhs) {
    return (lhs < rhs) ? lhs : rhs;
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
    const uint32_t weight_addr = get_arg_val<uint32_t>(0);
    const uint32_t block_start = get_arg_val<uint32_t>(1);
    const uint32_t num_blocks = get_arg_val<uint32_t>(2);
    const uint32_t split_idx = get_arg_val<uint32_t>(3);

    // Compile-time layout matching OzakiMatmulStreamingProgramFactory (args 0, 3, 9 are M / outer-batch unused here).
    constexpr uint32_t k_tiles_total = get_compile_time_arg_val(1);
    constexpr uint32_t n_tiles_total = get_compile_time_arg_val(2);
    constexpr uint32_t k_block_max_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t n_block_max_tiles = get_compile_time_arg_val(5);
    constexpr uint32_t num_slices_b = get_compile_time_arg_val(6);
    constexpr uint32_t m_blocks = get_compile_time_arg_val(7);
    constexpr uint32_t n_blocks = get_compile_time_arg_val(8);

    // Right-aligned 4D broadcast batch dimensions (innermost 3 needed for index decomposition) and B batch strides.
    constexpr uint32_t out_batch_dim_1 = get_compile_time_arg_val(10);
    constexpr uint32_t out_batch_dim_2 = get_compile_time_arg_val(11);
    constexpr uint32_t out_batch_dim_3 = get_compile_time_arg_val(12);
    constexpr uint32_t b_batch_stride_0 = get_compile_time_arg_val(13);
    constexpr uint32_t b_batch_stride_1 = get_compile_time_arg_val(14);
    constexpr uint32_t b_batch_stride_2 = get_compile_time_arg_val(15);
    constexpr uint32_t b_batch_stride_3 = get_compile_time_arg_val(16);
    constexpr uint32_t k_splits = get_compile_time_arg_val(17);

    constexpr auto weight_accessor_args = TensorAccessorArgs<18>();
    const auto weight_accessor = TensorAccessor(weight_accessor_args, weight_addr);

    constexpr uint32_t cb_weight_slices = 1;
    constexpr uint32_t kWeightSlotTiles = num_slices_b * k_block_max_tiles * n_block_max_tiles;
    const uint32_t bf16_tile_bytes = get_local_cb_interface(cb_weight_slices).fifo_page_size;

    uint32_t k_split_start = 0;
    uint32_t k_split_len = k_tiles_total;
#if SPLIT_K
    split_range(k_tiles_total, k_splits, split_idx, k_split_start, k_split_len);
#else
    (void)k_splits;
    (void)split_idx;
#endif
    const uint32_t k_split_end = k_split_start + k_split_len;

    Noc noc;
    DataflowBuffer weight_slices_cb(cb_weight_slices);

    const uint32_t blocks_per_batch = m_blocks * n_blocks;
    for (uint32_t block_idx = block_start; block_idx < block_start + num_blocks; ++block_idx) {
        const uint32_t batch_idx = block_idx / blocks_per_batch;
        const uint32_t block_in_batch = block_idx - batch_idx * blocks_per_batch;
        const uint32_t m_block_idx = block_in_batch / n_blocks;
        const uint32_t n_block_idx = block_in_batch - m_block_idx * n_blocks;

        uint32_t n_tile_start = 0;
        uint32_t block_n_tiles = 0;
        split_range(n_tiles_total, n_blocks, n_block_idx, n_tile_start, block_n_tiles);

        // Decompose flattened output `batch_idx` into 4D coordinates to apply broadcast strides for B.
        uint32_t rem_batch = batch_idx;
        const uint32_t batch_coord_3 = rem_batch % out_batch_dim_3;
        rem_batch /= out_batch_dim_3;
        const uint32_t batch_coord_2 = rem_batch % out_batch_dim_2;
        rem_batch /= out_batch_dim_2;
        const uint32_t batch_coord_1 = rem_batch % out_batch_dim_1;
        const uint32_t batch_coord_0 = rem_batch / out_batch_dim_1;

        const uint32_t weight_batch_idx =
            batch_coord_0 * b_batch_stride_0 + batch_coord_1 * b_batch_stride_1 +
            batch_coord_2 * b_batch_stride_2 + batch_coord_3 * b_batch_stride_3;
        const uint32_t weight_batch_base = weight_batch_idx * num_slices_b * k_tiles_total * n_tiles_total;

        // Stream one K-block of all `num_slices_b` weight slices at a time using fixed slot stride `kWeightSlotTiles`.
        for (uint32_t k_tile_start = k_split_start; k_tile_start < k_split_end; k_tile_start += k_block_max_tiles) {
            const uint32_t k_block_tiles = min_u32(k_split_end - k_tile_start, k_block_max_tiles);
            weight_slices_cb.reserve_back(kWeightSlotTiles);

            for (uint32_t slice_idx = 0; slice_idx < num_slices_b; ++slice_idx) {
                for (uint32_t k_offset = 0; k_offset < k_block_tiles; ++k_offset) {
                    const uint32_t src_row_base =
                        weight_batch_base + (slice_idx * k_tiles_total + k_tile_start + k_offset) * n_tiles_total +
                        n_tile_start;
                    const uint32_t dst_tile_base = (slice_idx * k_block_tiles + k_offset) * block_n_tiles;
                    for (uint32_t col_offset = 0; col_offset < block_n_tiles; ++col_offset) {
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
            weight_slices_cb.push_back(kWeightSlotTiles);
        }
    }
}

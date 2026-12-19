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

#if DUAL_NOC_A
FORCE_INLINE uint32_t input_a_page_id(
    uint32_t input_batch_base, uint32_t row_m, uint32_t col_k, uint32_t m_tiles_total, uint32_t k_tiles_total) {
#if TRANSPOSE_A
    (void)k_tiles_total;
    return input_batch_base + col_k * m_tiles_total + row_m;
#else
    (void)m_tiles_total;
    return input_batch_base + row_m * k_tiles_total + col_k;
#endif
}
#endif

#if INLINE_SLICE_B
// Zero invalid K-padding lanes [k_tail, 32) in a 32x32 FP32 tile (4 row-major 16x16 faces)
// so non-zero padding in raw weights cannot inflate Ozaki column scales or matmul sums.
FORCE_INLINE void zero_fp32_tile_k_padding(uint32_t tile_l1_addr, uint32_t k_tail) {
    auto* tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_l1_addr);
#if TRANSPOSE_B
    if (k_tail < 16u) {
        for (uint32_t row = 0; row < 16u; ++row) {
            const uint32_t row_off = row * 16u;
            for (uint32_t col = k_tail; col < 16u; ++col) {
                tile[row_off + col] = 0u;
                tile[512u + row_off + col] = 0u;
            }
        }
        for (uint32_t idx = 256u; idx < 512u; ++idx) {
            tile[idx] = 0u;
            tile[512u + idx] = 0u;
        }
    } else {
        const uint32_t col_start = k_tail - 16u;
        for (uint32_t row = 0; row < 16u; ++row) {
            const uint32_t row_off = row * 16u;
            for (uint32_t col = col_start; col < 16u; ++col) {
                tile[256u + row_off + col] = 0u;
                tile[768u + row_off + col] = 0u;
            }
        }
    }
#else
    if (k_tail < 16u) {
        const uint32_t face_start = k_tail * 16u;
        for (uint32_t idx = face_start; idx < 256u; ++idx) {
            tile[idx] = 0u;
            tile[256u + idx] = 0u;
        }
        for (uint32_t idx = 512u; idx < 1024u; ++idx) {
            tile[idx] = 0u;
        }
    } else {
        const uint32_t face_start = (k_tail - 16u) * 16u;
        for (uint32_t idx = face_start; idx < 256u; ++idx) {
            tile[512u + idx] = 0u;
            tile[768u + idx] = 0u;
        }
    }
#endif
}
#endif

}  // namespace

void kernel_main() {
    const uint32_t weight_addr = get_arg_val<uint32_t>(0);
    const uint32_t block_start = get_arg_val<uint32_t>(1);
    const uint32_t num_blocks = get_arg_val<uint32_t>(2);
    const uint32_t split_idx = get_arg_val<uint32_t>(3);
#if DUAL_NOC_A
    const uint32_t input_addr = get_arg_val<uint32_t>(4);
#endif

    // Compile-time layout matching OzakiMatmulStreamingProgramFactory.
    constexpr uint32_t m_tiles_total = get_compile_time_arg_val(0);
    constexpr uint32_t k_tiles_total = get_compile_time_arg_val(1);
    constexpr uint32_t n_tiles_total = get_compile_time_arg_val(2);
    constexpr uint32_t k_block_max_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t n_block_max_tiles = get_compile_time_arg_val(5);
    constexpr uint32_t num_slices_b = get_compile_time_arg_val(6);
    constexpr uint32_t m_blocks = get_compile_time_arg_val(7);
    constexpr uint32_t n_blocks = get_compile_time_arg_val(8);

    // Right-aligned 4D broadcast batch dimensions (innermost 3 needed for index decomposition) and B/A batch strides.
    constexpr uint32_t out_batch_dim_1 = get_compile_time_arg_val(10);
    constexpr uint32_t out_batch_dim_2 = get_compile_time_arg_val(11);
    constexpr uint32_t out_batch_dim_3 = get_compile_time_arg_val(12);
    constexpr uint32_t b_batch_stride_0 = get_compile_time_arg_val(13);
    constexpr uint32_t b_batch_stride_1 = get_compile_time_arg_val(14);
    constexpr uint32_t b_batch_stride_2 = get_compile_time_arg_val(15);
    constexpr uint32_t b_batch_stride_3 = get_compile_time_arg_val(16);
    constexpr uint32_t k_splits = get_compile_time_arg_val(17);
#if DUAL_NOC_A
    constexpr uint32_t a_batch_stride_0 = get_compile_time_arg_val(18);
    constexpr uint32_t a_batch_stride_1 = get_compile_time_arg_val(19);
    constexpr uint32_t a_batch_stride_2 = get_compile_time_arg_val(20);
    constexpr uint32_t a_batch_stride_3 = get_compile_time_arg_val(21);
#else
    (void)m_tiles_total;
#endif
    constexpr uint32_t k_tail = get_compile_time_arg_val(22);
#if !INLINE_SLICE_B
    (void)k_tail;
#endif

    constexpr auto weight_accessor_args = TensorAccessorArgs<23>();
    const auto weight_accessor = TensorAccessor(weight_accessor_args, weight_addr);
#if DUAL_NOC_A
    constexpr auto input_accessor_args = TensorAccessorArgs<weight_accessor_args.next_compile_time_args_offset()>();
    const auto input_accessor = TensorAccessor(input_accessor_args, input_addr);
#endif

#if INLINE_SLICE_B
    constexpr uint32_t cb_weight_raw = 5;
    constexpr uint32_t kRawWeightSlotTiles = k_block_max_tiles * n_block_max_tiles;
    const uint32_t weight_tile_bytes = get_local_cb_interface(cb_weight_raw).fifo_page_size;
    (void)num_slices_b;
#else
    constexpr uint32_t cb_weight_slices = 1;
    constexpr uint32_t kWeightSlotTiles = num_slices_b * k_block_max_tiles * n_block_max_tiles;
    const uint32_t bf16_tile_bytes = get_local_cb_interface(cb_weight_slices).fifo_page_size;
#endif
#if DUAL_NOC_A
    constexpr uint32_t cb_input_a_alt = 13;
    const uint32_t input_tile_bytes = get_local_cb_interface(cb_input_a_alt).fifo_page_size;
#endif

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
#if INLINE_SLICE_B
    DataflowBuffer weight_raw_cb(cb_weight_raw);
#else
    DataflowBuffer weight_slices_cb(cb_weight_slices);
#endif
#if DUAL_NOC_A
    DataflowBuffer input_a_alt_cb(cb_input_a_alt);
#endif

    const uint32_t blocks_per_batch = m_blocks * n_blocks;
    for (uint32_t block_idx = block_start; block_idx < block_start + num_blocks; ++block_idx) {
        const uint32_t batch_idx = block_idx / blocks_per_batch;
        const uint32_t block_in_batch = block_idx - batch_idx * blocks_per_batch;
        const uint32_t m_block_idx = block_in_batch / n_blocks;
        const uint32_t n_block_idx = block_in_batch - m_block_idx * n_blocks;

        uint32_t n_tile_start = 0;
        uint32_t block_n_tiles = 0;
        split_range(n_tiles_total, n_blocks, n_block_idx, n_tile_start, block_n_tiles);
#if DUAL_NOC_A
        uint32_t m_tile_start = 0;
        uint32_t block_m_tiles = 0;
        split_range(m_tiles_total, m_blocks, m_block_idx, m_tile_start, block_m_tiles);
#if TRANSPOSE_A
#if SPLIT_K
        const uint32_t row_rot = (block_idx * k_splits + split_idx) % block_m_tiles;
#else
        const uint32_t row_rot = block_idx % block_m_tiles;
#endif
#else
        constexpr uint32_t row_rot = 0u;
#endif
#endif

        // Decompose flattened output `batch_idx` into 4D coordinates to apply broadcast strides for B (and A).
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
#if INLINE_SLICE_B
        const uint32_t weight_batch_base = weight_batch_idx * k_tiles_total * n_tiles_total;
#else
        const uint32_t weight_batch_base = weight_batch_idx * num_slices_b * k_tiles_total * n_tiles_total;
#endif
#if DUAL_NOC_A
        const uint32_t input_batch_idx =
            batch_coord_0 * a_batch_stride_0 + batch_coord_1 * a_batch_stride_1 +
            batch_coord_2 * a_batch_stride_2 + batch_coord_3 * a_batch_stride_3;
        const uint32_t input_batch_base = input_batch_idx * m_tiles_total * k_tiles_total;
#endif

        // Stream one K-block of B (raw FP32 when INLINE_SLICE_B == 1, or pre-sliced bf16 otherwise).
        for (uint32_t k_tile_start = k_split_start; k_tile_start < k_split_end; k_tile_start += k_block_max_tiles) {
            const uint32_t k_block_tiles = min_u32(k_split_end - k_tile_start, k_block_max_tiles);
#if INLINE_SLICE_B
            weight_raw_cb.reserve_back(kRawWeightSlotTiles);
            for (uint32_t k_offset = 0; k_offset < k_block_tiles; ++k_offset) {
                const uint32_t k_tile = k_tile_start + k_offset;
                for (uint32_t col_offset = 0; col_offset < block_n_tiles; ++col_offset) {
#if TRANSPOSE_B
                    const uint32_t page_id =
                        weight_batch_base + (n_tile_start + col_offset) * k_tiles_total + k_tile;
#else
                    const uint32_t page_id =
                        weight_batch_base + k_tile * n_tiles_total + n_tile_start + col_offset;
#endif
                    noc.async_read(
                        weight_accessor,
                        weight_raw_cb,
                        weight_tile_bytes,
                        {.page_id = page_id},
                        {.offset_bytes = (k_offset * block_n_tiles + col_offset) * weight_tile_bytes});
                }
            }
            noc.async_read_barrier();
            if constexpr (k_tail != 0u) {
                if (k_tile_start + k_block_tiles == k_tiles_total) {
                    const uint32_t last_k_offset = k_block_tiles - 1u;
                    const uint32_t base_write_addr = weight_raw_cb.get_write_ptr();
                    for (uint32_t col_offset = 0; col_offset < block_n_tiles; ++col_offset) {
                        zero_fp32_tile_k_padding(
                            base_write_addr + (last_k_offset * block_n_tiles + col_offset) * weight_tile_bytes,
                            k_tail);
                    }
                }
            }
            weight_raw_cb.push_back(kRawWeightSlotTiles);
#else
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
#endif

#if DUAL_NOC_A
            // Stream odd rows of A on NOC0 in parallel with writer streaming even rows of A on NOC1.
            for (uint32_t row_iter = 1; row_iter < block_m_tiles; row_iter += 2) {
                const uint32_t row_sum = row_iter + row_rot;
                const uint32_t row_offset = (row_sum >= block_m_tiles) ? (row_sum - block_m_tiles) : row_sum;
                const uint32_t row_m = m_tile_start + row_offset;
                input_a_alt_cb.reserve_back(k_block_max_tiles);
                for (uint32_t k_offset = 0; k_offset < k_block_tiles; ++k_offset) {
                    noc.async_read(
                        input_accessor,
                        input_a_alt_cb,
                        input_tile_bytes,
                        {.page_id = input_a_page_id(
                             input_batch_base, row_m, k_tile_start + k_offset, m_tiles_total, k_tiles_total)},
                        {.offset_bytes = k_offset * input_tile_bytes});
                }
                noc.async_read_barrier();
                input_a_alt_cb.push_back(k_block_max_tiles);
            }
#endif
        }
    }
}

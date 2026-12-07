// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

namespace {

// Maps logical (batch, col, k_tile) to the physical DRAM tile page id:
//   - TRANSPOSE_B == 0: input is [B, K, N] -> page = (batch * Kt + k_tile) * Nt + col
//   - TRANSPOSE_B == 1: input is [B, N, K] -> page = (batch * Nt + col) * Kt + k_tile
FORCE_INLINE uint32_t weight_page_id(
    uint32_t batch, uint32_t col, uint32_t k_tile, uint32_t k_tiles, uint32_t n_tiles) {
#if TRANSPOSE_B
    return (batch * n_tiles + col) * k_tiles + k_tile;
#else
    return batch * k_tiles * n_tiles + k_tile * n_tiles + col;
#endif
}

template <typename AccessorT>
FORCE_INLINE void read_k_strip(
    Noc& noc,
    const AccessorT& weight_accessor,
    DataflowBuffer& weight_in_cb,
    uint32_t tile_bytes,
    uint32_t batch,
    uint32_t col,
    uint32_t k_start,
    uint32_t local_k_tiles,
    uint32_t k_tiles,
    uint32_t n_tiles,
    bool cache_col_in_l1,
    uint32_t& wr_slot) {
    if (cache_col_in_l1) {
        weight_in_cb.reserve_back(local_k_tiles);
        for (uint32_t k_off = 0; k_off < local_k_tiles; ++k_off) {
            noc.async_read(
                weight_accessor,
                weight_in_cb,
                tile_bytes,
                {.page_id = weight_page_id(batch, col, k_start + k_off, k_tiles, n_tiles)},
                {.offset_bytes = k_off * tile_bytes});
        }
        noc.async_read_barrier();
        weight_in_cb.push_back(local_k_tiles);
    } else {
        // Two streaming passes: Pass 1 (per-column max) + Pass 2 (slicing), read in bursts of up to 4 tiles.
        // Cap each burst so `fifo_wr_ptr + chunk` never wraps past the end of the 8-page ring buffer.
        constexpr uint32_t kCbPages = 8;
        constexpr uint32_t kStreamChunk = 4;
        for (uint32_t pass = 0; pass < 2; ++pass) {
            uint32_t k_off = 0;
            while (k_off < local_k_tiles) {
                const uint32_t remaining = local_k_tiles - k_off;
                const uint32_t contiguous_to_end = kCbPages - wr_slot;
                uint32_t chunk = (remaining < kStreamChunk) ? remaining : kStreamChunk;
                if (contiguous_to_end < chunk) {
                    chunk = contiguous_to_end;
                }
                weight_in_cb.reserve_back(chunk);
                for (uint32_t i = 0; i < chunk; ++i) {
                    noc.async_read(
                        weight_accessor,
                        weight_in_cb,
                        tile_bytes,
                        {.page_id = weight_page_id(batch, col, k_start + k_off + i, k_tiles, n_tiles)},
                        {.offset_bytes = i * tile_bytes});
                }
                noc.async_read_barrier();
                weight_in_cb.push_back(chunk);
                wr_slot = (wr_slot + chunk) & (kCbPages - 1u);
                k_off += chunk;
            }
        }
    }
}

}  // namespace

void kernel_main() {
    const uint32_t weight_addr = get_arg_val<uint32_t>(0);

    constexpr uint32_t k_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t n_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t cache_col_in_l1 = get_compile_time_arg_val(2);

    constexpr auto weight_accessor_args = TensorAccessorArgs<3>();
    const auto weight_accessor = TensorAccessor(weight_accessor_args, weight_addr);

    constexpr uint32_t cb_weight_in = 0;
    const uint32_t tile_bytes = get_local_cb_interface(cb_weight_in).fifo_page_size;
    Noc noc;
    DataflowBuffer weight_in_cb(cb_weight_in);
    uint32_t wr_slot = 0;

#if SPLIT_K
    const uint32_t flat_col = get_arg_val<uint32_t>(1);
    const uint32_t k_start = get_arg_val<uint32_t>(2);
    const uint32_t local_k_tiles = get_arg_val<uint32_t>(3);
    const uint32_t batch = flat_col / n_tiles;
    const uint32_t col = flat_col % n_tiles;

    read_k_strip(
        noc,
        weight_accessor,
        weight_in_cb,
        tile_bytes,
        batch,
        col,
        k_start,
        local_k_tiles,
        k_tiles,
        n_tiles,
        cache_col_in_l1 != 0,
        wr_slot);
#else
    const uint32_t col_start = get_arg_val<uint32_t>(1);
    const uint32_t num_col_tiles = get_arg_val<uint32_t>(2);

    for (uint32_t col_idx = 0; col_idx < num_col_tiles; ++col_idx) {
        const uint32_t flat_col = col_start + col_idx;
        const uint32_t batch = flat_col / n_tiles;
        const uint32_t col = flat_col % n_tiles;

        read_k_strip(
            noc,
            weight_accessor,
            weight_in_cb,
            tile_bytes,
            batch,
            col,
            0,
            k_tiles,
            k_tiles,
            n_tiles,
            cache_col_in_l1 != 0,
            wr_slot);
    }
#endif
}

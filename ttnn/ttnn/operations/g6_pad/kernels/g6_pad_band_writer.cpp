// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_pad in-place band writer (extension regime: the output fits the input's tile grid, so the output is a
// metadata-only view of the input's storage and only the newly logical band is written, in place).
//
// write mode (rmw = 0; only dim -2 grows, not bfloat8_b): write-only.
//   E1 make_fill_page   -- one tile of c (once per kernel)
//   E2 write_band_block -- per band tile (last tile row of a slice), one NoC write per coalesced band segment,
//                          sourced from the same offset of the fill page, no barrier inside
//   E3 drain_writes     -- one barrier per kernel
// rmw mode (dim -1 grows inside the last tile column, or bfloat8_b): read-modify-write of each edge tile.
//   units per slice: the tiles of the last tile row (h_band), then the other tiles of the last tile column
//   (w_band). Per block: read the block's tiles into the lane's slots, one barrier, patch_tile each in L1,
//   write each back to its own page. No other tile is touched.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "g6_pad_common.hpp"

void kernel_main() {
    constexpr uint32_t cb_fill_tile = get_compile_time_arg_val(0);
    constexpr uint32_t elem_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t in_tiles_h = get_compile_time_arg_val(3);
    constexpr uint32_t in_tiles_w = get_compile_time_arg_val(4);
    constexpr uint32_t band_block_tiles = get_compile_time_arg_val(5);
    constexpr uint32_t num_segments = get_compile_time_arg_val(6);
    constexpr uint32_t seg_off[4] = {
        get_compile_time_arg_val(7),
        get_compile_time_arg_val(9),
        get_compile_time_arg_val(11),
        get_compile_time_arg_val(13)};
    constexpr uint32_t seg_len[4] = {
        get_compile_time_arg_val(8),
        get_compile_time_arg_val(10),
        get_compile_time_arg_val(12),
        get_compile_time_arg_val(14)};
    constexpr bool rmw = get_compile_time_arg_val(15) != 0;
    constexpr bool bfp8 = get_compile_time_arg_val(16) != 0;
    constexpr uint32_t edge_row = get_compile_time_arg_val(17);  // rmw: 0 = no row band
    constexpr uint32_t edge_col = get_compile_time_arg_val(18);  // rmw: 0 = no column band
    constexpr uint32_t cb_slots = get_compile_time_arg_val(19);  // rmw: band_block_tiles tile slots
    constexpr uint32_t fill_seed_bytes = get_compile_time_arg_val(20);
    constexpr auto dst_args = TensorAccessorArgs<21>();
    static_assert(num_segments <= 4, "band segments: 0..4");

    const uint32_t dst_addr = get_arg_val<uint32_t>(0);
    const uint32_t start_band = get_arg_val<uint32_t>(1);
    const uint32_t num_band = get_arg_val<uint32_t>(2);
    const uint32_t fill_bits = get_arg_val<uint32_t>(3);

    if (num_band == 0) {
        return;
    }

    const auto dst = TensorAccessor(dst_args, dst_addr, tile_bytes);

    const uint32_t fill_base = get_write_ptr(cb_fill_tile);
    {
        DeviceZoneScopedN("make_fill_page");
        g6_pad::make_fill_page<elem_bytes, bfp8, tile_bytes, fill_seed_bytes>(fill_base, fill_bits);
    }

    constexpr uint32_t slice_tiles = in_tiles_h * in_tiles_w;
    if constexpr (!rmw) {
        // Walk (slice, wt) incrementally from the flat start index.
        uint32_t wt = start_band % in_tiles_w;
        uint32_t slice = start_band / in_tiles_w;
        constexpr uint32_t last_row_offset = (in_tiles_h - 1) * in_tiles_w;
        const uint32_t num_blocks = (num_band + band_block_tiles - 1) / band_block_tiles;
        uint32_t remaining = num_band;
        for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
            DeviceZoneScopedN("write_band_block");
            const uint32_t extent = remaining < band_block_tiles ? remaining : band_block_tiles;
            for (uint32_t k = 0; k < extent; ++k) {
                const uint32_t page = slice * slice_tiles + last_row_offset + wt;
                const uint64_t page_noc = dst.get_noc_addr(page);
                for (uint32_t s = 0; s < num_segments; ++s) {
                    noc_async_write(fill_base + seg_off[s], page_noc + seg_off[s], seg_len[s]);
                }
                if (++wt == in_tiles_w) {
                    wt = 0;
                    ++slice;
                }
            }
            remaining -= extent;
        }
    } else {
        constexpr uint32_t n_row_units = edge_row != 0 ? in_tiles_w : 0;
        constexpr uint32_t n_col_units = edge_col != 0 ? in_tiles_h - (edge_row != 0 ? 1 : 0) : 0;
        constexpr uint32_t units_per_slice = n_row_units + n_col_units;
        static_assert(units_per_slice > 0, "rmw band: no band");
        // unit k of a slice -> (tile row, tile col)
        auto unit_tile = [](uint32_t k, uint32_t& tr, uint32_t& tc) {
            if (k < n_row_units) {
                tr = in_tiles_h - 1;
                tc = k;
            } else {
                tr = k - n_row_units;
                tc = in_tiles_w - 1;
            }
        };
        const uint32_t slot_base = get_write_ptr(cb_slots);  // lane-owned scratch, never pushed
        uint32_t k0 = start_band % units_per_slice;
        uint32_t slice0 = start_band / units_per_slice;
        uint32_t remaining = num_band;
        while (remaining != 0) {
            DeviceZoneScopedN("rmw_band_block");
            const uint32_t extent = remaining < band_block_tiles ? remaining : band_block_tiles;
            uint32_t k = k0, slice = slice0;
            for (uint32_t i = 0; i < extent; ++i) {
                uint32_t tr, tc;
                unit_tile(k, tr, tc);
                noc_async_read(
                    dst.get_noc_addr(slice * slice_tiles + tr * in_tiles_w + tc),
                    slot_base + i * tile_bytes,
                    tile_bytes);
                if (++k == units_per_slice) {
                    k = 0;
                    ++slice;
                }
            }
            noc_async_read_barrier();
            bool noc_patched = false;
            k = k0;
            slice = slice0;
            for (uint32_t i = 0; i < extent; ++i) {
                uint32_t tr, tc;
                unit_tile(k, tr, tc);
                noc_patched |= g6_pad::patch_tile<elem_bytes, bfp8, edge_row, edge_col>(
                    slot_base + i * tile_bytes, fill_base, fill_bits, tr == in_tiles_h - 1, tc == in_tiles_w - 1);
                if (++k == units_per_slice) {
                    k = 0;
                    ++slice;
                }
            }
            if (noc_patched) {
                noc_async_write_barrier();
            }
            k = k0;
            slice = slice0;
            for (uint32_t i = 0; i < extent; ++i) {
                uint32_t tr, tc;
                unit_tile(k, tr, tc);
                noc_async_write(
                    slot_base + i * tile_bytes,
                    dst.get_noc_addr(slice * slice_tiles + tr * in_tiles_w + tc),
                    tile_bytes);
                if (++k == units_per_slice) {
                    k = 0;
                    ++slice;
                }
            }
            noc_async_write_barrier();  // slots are reused by the next block
            k0 = k;
            slice0 = slice;
            remaining -= extent;
        }
    }

    {
        DeviceZoneScopedN("drain_writes");
        noc_async_write_barrier();
    }
}

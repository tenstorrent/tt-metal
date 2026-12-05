// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_tilize_with_zero_padding reader (NCRISC / NoC0) — block ops `load_rows_block` + `zero_pad_rows_block`.
//
// Unit u = (row_block, col_block): row_block = u / num_col_blocks, col_block = u % num_col_blocks.
// A unit covers up to block_tile_rows tile rows x block_width_tiles tile columns. Per unit:
//   reserve rows_in_unit * block_width_tiles pages of cb_rows_in;
//   for each tile row t: read its live rows (row chunk = block_width_tiles*64 B at byte offset
//   col_block*chunk_bytes of input page n*H + h), row r lands at slot + t*tile_row_bytes + r*chunk_bytes
//   — exactly the tilize helper's input layout; rows live..31 (only in an image's last tile row)
//   are zeroed in L1 by async_write_zeros (NoC loopback, never reads past input row H-1);
//   one read barrier + one zero barrier, then push.
//
// Helper deviation (design "Helpers considered and rejected"): dataflow_kernel_lib::read_sticks_for_tilize
// pushes each slot with stale padding rows and has no hook between reserve and push for the zero fill.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t cb_rows_in = get_compile_time_arg_val(0);
    constexpr uint32_t block_width_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t block_tile_rows = get_compile_time_arg_val(2);
    constexpr uint32_t num_col_blocks = get_compile_time_arg_val(3);
    constexpr uint32_t tensor_tile_rows = get_compile_time_arg_val(4);
    constexpr uint32_t tile_rows_per_image = get_compile_time_arg_val(5);
    constexpr uint32_t height = get_compile_time_arg_val(6);
    constexpr uint32_t chunk_bytes = get_compile_time_arg_val(7);
    constexpr auto input_args = TensorAccessorArgs<8>();

    constexpr uint32_t tile_height = 32;
    constexpr uint32_t tile_row_bytes = tile_height * chunk_bytes;  // block_width_tiles tiles

    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t unit_start = get_arg_val<uint32_t>(1);
    const uint32_t num_units = get_arg_val<uint32_t>(2);

    const auto input = TensorAccessor(input_args, src_addr);
    Noc noc;
    CircularBuffer cb(cb_rows_in);

    for (uint32_t u = unit_start; u < unit_start + num_units; ++u) {
        const uint32_t row_block = u / num_col_blocks;
        const uint32_t col_block = u - row_block * num_col_blocks;
        const uint32_t first_tile_row = row_block * block_tile_rows;
        const uint32_t rows_left = tensor_tile_rows - first_tile_row;
        const uint32_t tile_rows = rows_left < block_tile_rows ? rows_left : block_tile_rows;
        const uint32_t col_offset = col_block * chunk_bytes;
        const uint32_t pages = tile_rows * block_width_tiles;

        cb.reserve_back(pages);
        const uint32_t slot = cb.get_write_ptr();
        bool zeroed = false;
        for (uint32_t t = 0; t < tile_rows; ++t) {
            const uint32_t tile_row = first_tile_row + t;
            const uint32_t image = tile_row / tile_rows_per_image;
            const uint32_t h0 = (tile_row - image * tile_rows_per_image) * tile_height;
            const uint32_t live = (height - h0) < tile_height ? (height - h0) : tile_height;
            const uint32_t page0 = image * height + h0;
            const uint32_t dst0 = slot + t * tile_row_bytes;
            for (uint32_t r = 0; r < live; ++r) {
                noc_async_read(input.get_noc_addr(page0 + r, col_offset), dst0 + r * chunk_bytes, chunk_bytes);
            }
            if (live < tile_height) {
                noc.async_write_zeros(
                    cb, (tile_height - live) * chunk_bytes, {.offset_bytes = t * tile_row_bytes + live * chunk_bytes});
                zeroed = true;
            }
        }
        noc_async_read_barrier();
        if (zeroed) {
            noc.write_zeros_l1_barrier();
        }
        cb.push_back(pages);
    }
}

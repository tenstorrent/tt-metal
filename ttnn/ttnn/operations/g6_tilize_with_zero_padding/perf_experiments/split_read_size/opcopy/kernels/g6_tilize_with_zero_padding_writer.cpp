// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_tilize_with_zero_padding writer (BRISC / NoC1) — block op `store_tiles_block`.
// Per unit (row_block, col_block), per piece (t, p) in the reader's piece-major order (Refinement 1):
// wait for the piece's piece_tiles tiles, write each as a whole 2048 B page (output page
// tile_row*Wt + col_block*block_width_tiles + p*piece_tiles + j), one writes-flushed before the pop —
// so piece i is on the wire while compute tilizes piece i+1. One write barrier at kernel end.
// stagger != 0 (bank stagger, writer twin of the reader's): a piece's tiles are issued starting at
// tile u % piece_tiles and wrapping, so cores do not all open on the same DRAM bank.
// No kernel_lib tile-writer helper exists.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "g6_tilize_with_zero_padding_zones.hpp"

void kernel_main() {
    constexpr uint32_t cb_tiles_out = get_compile_time_arg_val(0);
    constexpr uint32_t block_width_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t block_tile_rows = get_compile_time_arg_val(2);
    constexpr uint32_t num_col_blocks = get_compile_time_arg_val(3);
    constexpr uint32_t tensor_tile_rows = get_compile_time_arg_val(4);
    constexpr uint32_t width_tiles = get_compile_time_arg_val(5);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(6);
    constexpr uint32_t sub_blocks = get_compile_time_arg_val(7);
    constexpr uint32_t stagger = get_compile_time_arg_val(8);
    constexpr auto output_args = TensorAccessorArgs<9>();
    constexpr uint32_t piece_tiles = block_width_tiles / sub_blocks;

    const uint32_t dst_addr = get_arg_val<uint32_t>(0);
    const uint32_t unit_start = get_arg_val<uint32_t>(1);
    const uint32_t num_units = get_arg_val<uint32_t>(2);

    const auto output = TensorAccessor(output_args, dst_addr);

    for (uint32_t u = unit_start; u < unit_start + num_units; ++u) {
        const uint32_t row_block = u / num_col_blocks;
        const uint32_t col_block = u - row_block * num_col_blocks;
        const uint32_t first_tile_row = row_block * block_tile_rows;
        const uint32_t rows_left = tensor_tile_rows - first_tile_row;
        const uint32_t tile_rows = rows_left < block_tile_rows ? rows_left : block_tile_rows;
        const uint32_t col_page = col_block * block_width_tiles;

        for (uint32_t t = 0; t < tile_rows; ++t) {
            const uint32_t row_page = (first_tile_row + t) * width_tiles + col_page;
            for (uint32_t p = 0; p < sub_blocks; ++p) {
                {
                    MaybeDeviceZoneScope("writer_wait_tiles");
                    cb_wait_front(cb_tiles_out, piece_tiles);
                }
                MaybeDeviceZoneScope("writer_write_issue");
                const uint32_t src = get_read_ptr(cb_tiles_out);
                const uint32_t page = row_page + p * piece_tiles;
                const uint32_t j0 = stagger ? u % piece_tiles : 0;  // piece_tiles is constexpr
                for (uint32_t j = j0; j < piece_tiles; ++j) {
                    noc_async_write(src + j * tile_bytes, output.get_noc_addr(page + j), tile_bytes);
                }
                for (uint32_t j = 0; j < j0; ++j) {
                    noc_async_write(src + j * tile_bytes, output.get_noc_addr(page + j), tile_bytes);
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_tiles_out, piece_tiles);
            }
        }
    }
    MaybeDeviceZoneScope("writer_barrier");
    noc_async_write_barrier();
}

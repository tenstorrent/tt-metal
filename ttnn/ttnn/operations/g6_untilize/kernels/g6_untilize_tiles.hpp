// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Unit geometry of the compute path (regime `tile_untilize`), shared by its reader and writer.
// A unit is one block: block_tile_cols tiles of one valid tile row. Units run col-block fastest over
// (image, valid tile row, col block); each core owns a contiguous unit range (runtime args 0, 1).

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace g6_untilize {

// CT args [0, 8) of the tile reader and the tile writer.
struct TileArgs {
    static constexpr uint32_t cb_tiles = get_compile_time_arg_val(0);
    static constexpr uint32_t cb_rows = get_compile_time_arg_val(1);
    static constexpr uint32_t rows_per_image = get_compile_time_arg_val(2);       // logical H
    static constexpr uint32_t row_elems = get_compile_time_arg_val(3);            // logical W
    static constexpr uint32_t tile_rows_per_image = get_compile_time_arg_val(4);  // padded H / tile_h (page stride)
    static constexpr uint32_t tensor_tile_cols = get_compile_time_arg_val(5);     // padded W / tile_w (page stride)
    static constexpr uint32_t block_tile_cols = get_compile_time_arg_val(6);
    static constexpr uint32_t num_col_blocks = get_compile_time_arg_val(7);
    static constexpr uint32_t next_ct_arg = 8;

    static constexpr uint32_t tile_h = 32;
    static constexpr uint32_t tile_w = 32;
    // Tile rows holding at least one logical row; the rest is pure padding and is never read.
    static constexpr uint32_t valid_tile_rows = (rows_per_image + tile_h - 1) / tile_h;
    static_assert(valid_tile_rows <= tile_rows_per_image, "padded height must cover the logical height");
    static_assert(num_col_blocks * block_tile_cols * tile_w >= row_elems, "col blocks must cover the row");
};

struct Unit {
    uint32_t image;
    uint32_t tile_row;  // within the image
    uint32_t col_block;
};

FORCE_INLINE Unit unit_of(uint32_t u) {
    using T = TileArgs;
    const uint32_t col_block = u % T::num_col_blocks;
    const uint32_t row_unit = u / T::num_col_blocks;
    const uint32_t image = row_unit / T::valid_tile_rows;
    return {image, row_unit - image * T::valid_tile_rows, col_block};
}

}  // namespace g6_untilize

// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Tilize compute of the ROW_MAJOR -> TILE regimes: tilize_block.
//
// cb_row_stage (rows as tile pages, reader -> compute) -> unpack-tilize -> pack -> cb_tile_block
// (tile pages, compute -> writer). One kernel_lib tilize call of the core's tile-rows (the helper
// picks BH fast tilize for a block wider than one tile).
// row_major_to_tile: both CBs are UInt16 views of bf16 bytes, so unpack, MOVA2D and pack move 16-bit
// integers and every bf16 pattern comes out bit-identical (compute_kernel_hw_startup also keeps the
// Src zero flag disabled for a UInt16 operand).
// packer_tilize: the stage is bf16 (Float16_b) and the output bfp8; the packer sets each face row's
// shared exponent. The rounding is the host's choice of bfp8_pack_precise (see
// g6_to_layout_program_descriptor.py, bfp8_pack_precise_for): with it the packer rounds each datum's
// 8-bit significand once to the shared exponent (round half up, saturating); without it, it first
// rounds the significand to 7 bits and then aligns it, rounding again. Stock ttnn.to_layout gives
// the first for a row wider than one tile and the second for a one-tile row; the host matches it, so
// no datum is conditioned here.
// Zone (G6_STAGE_ZONES builds only): the core's tilize, its CB waits included.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "g6_to_layout_block_walk.hpp"
#include "g6_to_layout_zones.hpp"

using namespace g6_to_layout;

void kernel_main() {
    constexpr uint32_t cb_row_stage = get_compile_time_arg_val(Geometry::next_ct_arg + 0);
    constexpr uint32_t cb_tile_block = get_compile_time_arg_val(Geometry::next_ct_arg + 1);
    constexpr uint32_t block_cols = Geometry::block_cols_tiles;

    // Every block moves block_rows_tiles nominal tile-rows (filler included) through both CBs.
    uint32_t tile_rows = 0;
    CoreBlocks<false> blocks;
    Block block;
    while (blocks.next(block)) {
        tile_rows += Geometry::block_rows_tiles;
    }
    if (tile_rows == 0) {
        return;
    }
    G6_ZONE("tilize_core");
    compute_kernel_hw_startup(cb_row_stage, cb_tile_block);
    compute_kernel_lib::tilize<block_cols, cb_row_stage, cb_tile_block>(tile_rows);
}

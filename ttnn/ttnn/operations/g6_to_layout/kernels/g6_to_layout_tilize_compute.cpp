// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Tilize compute of the ROW_MAJOR -> TILE regimes: tilize_block, with a per-tile handoff to the writer.
//
// cb_row_stage (rows as tile pages, reader -> compute) -> unpack-tilize -> pack -> cb_tile_block
// (tile pages, compute -> writer). row_major_to_tile: both CBs are UInt16 views of bf16 bytes, so
// unpack, MOVA2D and pack move 16-bit integers and every bf16 pattern comes out bit-identical.
// packer_tilize (Float16_b stage, bfp8 out) runs compute_kernel_lib::tilize unchanged (its fast tilize).
//
// Helper bypass (row_major_to_tile only): compute_kernel_lib::tilize (and tilize_block under it) packs a tile-row's
// block_cols_tiles tiles into one reserved span and pushes them together, so the writer's first write
// of a tile-row waits for the whole tile-row's tilize (fill), and the core's last writes wait for the
// last tile-row's whole tilize (drain). Here each tile is unpacked (llk_unpack_tilize of tile t of the
// tile-row, the same call tilize_block makes per tile), copied, packed into its own 1-tile reservation
// and pushed alone, so the writer moves tile t while tiles t+1.. are tilized. Same unpack / MOVA2D / pack
// datapath and the same UInt16 formats as the helper: the bytes are unchanged. Measured
// (perf_experiments/r5_dram_reads, pertile alone): c21 4.13 -> 3.91 us, c1989 6.22 -> 5.86, c1991 2.84 ->
// 2.73, c30 8.75 -> 8.53; with bank runs c277 24.5 -> 24.5..24.9 (the drain of the last tile-row).

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tilize.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "g6_to_layout_block_walk.hpp"
#include "g6_to_layout_zones.hpp"

using namespace g6_to_layout;

void kernel_main() {
    constexpr uint32_t cb_row_stage = get_compile_time_arg_val(Geometry::next_ct_arg + 0);
    constexpr uint32_t cb_tile_block = get_compile_time_arg_val(Geometry::next_ct_arg + 1);
    constexpr uint32_t cols = Geometry::block_cols_tiles;

    uint32_t tile_rows = 0;
    CoreBlocks<false> blocks;
    Block block;
    while (blocks.next(block)) {
        tile_rows += Geometry::block_rows_tiles;
    }
    if (tile_rows == 0) {
        return;
    }

    compute_kernel_hw_startup(cb_row_stage, cb_tile_block);
    MaybeDeviceZoneScope("tilize_core");
    if constexpr (compute_kernel_lib::can_use_fast_tilize<cols, cb_row_stage, cb_tile_block>()) {
        // packer_tilize (Float16_b stage): the helper's fast tilize, unchanged; the writer's per-tile
        // waits are then satisfied a tile-row at a time.
        compute_kernel_lib::tilize<cols, cb_row_stage, cb_tile_block>(tile_rows);
        return;
    }
    tilize_init(cb_row_stage, cols, cb_tile_block);
    for (uint32_t r = 0; r < tile_rows; ++r) {
        cb_wait_front(cb_row_stage, cols);
        for (uint32_t t = 0; t < cols; ++t) {
            cb_reserve_back(cb_tile_block, 1);
            UNPACK((llk_unpack_tilize(cb_row_stage, t)));
            MATH((llk_math_wait_for_dest_available()));
            PACK((llk_packer_wait_for_math_done()));
            MATH((llk_math_eltwise_unary_datacopy<
                  DataCopyType::A2D,
                  DST_ACCUM_MODE,
                  BroadcastType::NONE,
                  UnpackToDestEn>(0, cb_row_stage)));
            PACK((llk_pack<DST_ACCUM_MODE, true, PackMode::Default>(0, cb_tile_block, 0)));
            MATH((llk_math_dest_section_done<DST_ACCUM_MODE>()));
            PACK((llk_pack_dest_section_done<DST_ACCUM_MODE>()));
            cb_push_back(cb_tile_block, 1);
        }
        cb_pop_front(cb_row_stage, cols);
    }
    tilize_uninit(cb_row_stage, cb_tile_block);
}

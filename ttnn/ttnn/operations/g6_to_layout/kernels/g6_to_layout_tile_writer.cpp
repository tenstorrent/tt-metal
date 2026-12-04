// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Tile writer (BRISC / NoC1) of the ROW_MAJOR -> TILE regimes: store_tiles_block.
//
// Per block: one cb_wait_front of the nominal block's tile pages (slot i * block_cols_tiles + j,
// produced by the tilize packer), the writes of each live tile of the block, one
// noc_async_writes_flushed, one cb_pop_front. The tile size is the output dtype's (cb_tile_block's
// format), so bf16 and bfp8 tiles share this writer.
// A bf16 tile of a tile-row with L < 32 live rows (H < 32 images, or the last tile-row of an image)
// is written only where it holds live rows (the output's tile padding is free): L < 16 -> faces 0
// and 1 rows [0, L) (two L*32-byte writes), L == 16 -> faces 0+1 (one 1024-byte write), 16 < L < 32
// -> faces 0+1 and faces 2/3 rows [0, L-16). Source and destination offsets are equal within the
// tile. to_tile_live_face_rows, device kernel ns, same process: Q2022 2,981 -> 1,339; Q1989 4,934
// -> 1,901; Q1991 2,116 -> 1,478; Q2024 1,528 -> 1,125; [8,8,1536] 3,340 -> 2,319; [8,16,1536]
// 4,893 -> 3,870; [2,40,1536] 3,537 -> 3,051; [8,1,1536] to L1 1,993 -> 1,342; [1,64,1536] flat.
// A bfp8 tile (packer_tilize) is always written whole, and so is every tile when the reader zeroed the
// stage's tile padding (whole_tiles: the output carries stock's zero padding; the live-face writes are
// the parked TO_TILE_PADDING_UNWRITTEN form).
// Zones (G6_STAGE_ZONES builds only): per block, the wait and the block's writes each have a zone; the
// flush inside the writes is a sum zone (TT_METAL_PROFILER_SUM).

#include "api/dataflow/dataflow_api.h"
#include "g6_to_layout_zones.hpp"
#include "g6_to_layout_block_walk.hpp"

using namespace g6_to_layout;

namespace {

template <typename Accessor>
FORCE_INLINE void write_live_faces(uint32_t src, const Accessor& output, uint32_t page, uint32_t live) {
    if (live < FACE_HW) {
        const uint32_t bytes = live * FACE_ROW_BYTES;
        noc_async_write(src, output.get_noc_addr(page), bytes);
        noc_async_write(src + FACE_BYTES, output.get_noc_addr(page, FACE_BYTES), bytes);
        return;
    }
    noc_async_write(src, output.get_noc_addr(page), 2 * FACE_BYTES);
    if (live > FACE_HW) {
        const uint32_t bytes = (live - FACE_HW) * FACE_ROW_BYTES;
        noc_async_write(src + 2 * FACE_BYTES, output.get_noc_addr(page, 2 * FACE_BYTES), bytes);
        noc_async_write(src + 3 * FACE_BYTES, output.get_noc_addr(page, 3 * FACE_BYTES), bytes);
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_tile_block = get_compile_time_arg_val(Geometry::next_ct_arg + 0);
    constexpr bool whole_tiles = get_compile_time_arg_val(Geometry::next_ct_arg + 1) != 0;
    constexpr auto output_args = TensorAccessorArgs<Geometry::next_ct_arg + 2>();
    constexpr uint32_t block_tiles = Geometry::block_rows_tiles * Geometry::block_cols_tiles;

    const uint32_t output_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t tile_bytes = get_tile_size(cb_tile_block);
    const auto output = TensorAccessor(output_args, output_addr);

    G6_ZONE("g6_tile_writer");
    CoreBlocks<false> blocks;
    Block block;
    while (blocks.next(block)) {
        {
            G6_ZONE("wait_tile_block");
            cb_wait_front(cb_tile_block, block_tiles);
        }
        {
            G6_ZONE("store_tiles_block");
            uint32_t tile_row_src = get_read_ptr(cb_tile_block);
            for (uint32_t i = 0; i < block.rows; ++i) {
                uint32_t page = (block.tile_row + i) * Geometry::tensor_cols_tiles + block.col;
                const uint32_t live = live_rows_of(block.tile_row + i);
                const bool live_faces = !whole_tiles && live < TILE_HW && tile_bytes == TILE_BYTES;
                uint32_t src = tile_row_src;
                for (uint32_t j = 0; j < block.cols; ++j) {
                    if (live_faces) {
                        write_live_faces(src, output, page, live);
                    } else {
                        noc_async_write(src, output.get_noc_addr(page), tile_bytes);
                    }
                    ++page;
                    src += tile_bytes;
                }
                tile_row_src += Geometry::block_cols_tiles * tile_bytes;
            }
            {
                G6_ZONE_SUM1("tile_block_writes_flushed");
                noc_async_writes_flushed();
            }
        }
        cb_pop_front(cb_tile_block, block_tiles);
    }
    {
        G6_ZONE("final_write_barrier");
        noc_async_write_barrier();
    }
}

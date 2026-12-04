// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Tile writer (BRISC / NoC1) of the ROW_MAJOR -> TILE regimes: store_tiles_block.
//
// Per block: one cb_wait_front of the nominal block's tile pages (slot i * block_cols_tiles + j,
// produced by the tilize packer), one whole-tile write per live tile of the block, one
// noc_async_writes_flushed, one cb_pop_front. The tile size is the output dtype's (cb_tile_block's
// format), so bf16 and bfp8 tiles share this writer.
// help_condition (packer_tilize with BFP8DM_SPLIT): while no tile block is ready, the writer conditions
// live rows [mid, live) of each block the reader hands over (g6_to_layout_bfp8_condition.hpp): it polls
// the reader's go count and the tile CB in turn, so a later block's conditioning never waits behind an
// earlier block's writes.
// Zones (G6_STAGE_ZONES builds only): per block, the wait and the block's writes each have a zone; the
// flush inside the writes is a sum zone (TT_METAL_PROFILER_SUM).

#include "api/dataflow/dataflow_api.h"
#include "g6_to_layout_zones.hpp"
#include "g6_to_layout_block_walk.hpp"
#include "g6_to_layout_bfp8_condition.hpp"

using namespace g6_to_layout;

void kernel_main() {
    constexpr uint32_t cb_tile_block = get_compile_time_arg_val(Geometry::next_ct_arg + 0);
    constexpr bool help_condition = get_compile_time_arg_val(Geometry::next_ct_arg + 1) != 0;
    constexpr auto output_args = TensorAccessorArgs<Geometry::next_ct_arg + 2>();
    constexpr uint32_t block_tiles = Geometry::block_rows_tiles * Geometry::block_cols_tiles;
    constexpr bool zero_group_tails = help_condition && Geometry::width % FACE_HW != 0;

    const uint32_t output_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t tile_bytes = get_tile_size(cb_tile_block);
    const auto output = TensorAccessor(output_args, output_addr);

    G6_ZONE("g6_tile_writer");
#if defined(BFP8DM_SPLIT)
    CoreBlocks<false> help_blocks;
    Block help;
    bool have_help = help_condition && help_blocks.next(help);
    uint32_t helped = 0;
#endif
    CoreBlocks<false> blocks;
    Block block;
    while (blocks.next(block)) {
        {
            G6_ZONE("wait_tile_block");
#if defined(BFP8DM_SPLIT)
            if constexpr (help_condition) {
                while (true) {
                    if (have_help && !bfp8::split_block(bfp8::block_live_rows(help))) {
                        // The reader conditions this block alone; its go count still counts it.
                        ++helped;
                        have_help = help_blocks.next(help);
                        continue;
                    }
                    if (have_help && *bfp8::sem_ptr(bfp8::SEM_GO) == helped + 1) {
                        bfp8::fence();
                        const uint32_t stage = *bfp8::sem_ptr(bfp8::SEM_STAGE);
                        const uint32_t live = bfp8::block_live_rows(help);
                        {
                            G6_ZONE("writer_condition");
                            bfp8::condition_rows<zero_group_tails>(help, stage, bfp8::split_mid(live), live);
                        }
                        // The stores land before the reader sees the count and pushes the stage.
                        bfp8::fence();
                        *bfp8::sem_ptr(bfp8::SEM_DONE) = ++helped;
                        have_help = help_blocks.next(help);
                        continue;
                    }
                    if (cb_pages_available_at_front(cb_tile_block, block_tiles)) {
                        break;
                    }
                }
            }
#endif
            cb_wait_front(cb_tile_block, block_tiles);
        }
        {
            G6_ZONE("store_tiles_block");
            uint32_t tile_row_src = get_read_ptr(cb_tile_block);
            for (uint32_t i = 0; i < block.rows; ++i) {
                uint32_t page = (block.tile_row + i) * Geometry::tensor_cols_tiles + block.col;
                uint32_t src = tile_row_src;
                for (uint32_t j = 0; j < block.cols; ++j) {
                    noc_async_write(src, output.get_noc_addr(page), tile_bytes);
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

// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Row-block writer (BRISC / NoC1) of the untilize regimes (R1 staged_reorder, R3 packer_untilize,
// R4 sharded_in_place): store_block.
//
// The row stage is consumed tile-row by tile-row: the writer waits tile-row i's untilized pages
// (block_cols_tiles of them, 32 rows of block_cols_tiles * 64 B; a cumulative cb_wait_front on the
// block) and issues one write per live row carrying the block's live bytes of that row. The block is
// flushed and popped once. The segment ends at the row's last live byte, so stale stage bytes (padding
// columns, unread faces, untilized stale tiles) never leave L1.
// A bfloat8_b input (patch_bfp8_nans), perf_experiments/nan_fixup_writes (v5, reader-issued fix-ups): the
// writer never reads the NaN marks and never holds a stage. Tile-row k's rows (k: the core's live tile-rows
// in walk order) go out unpatched (the packer's +-inf in place of each NaN datum), tagged with transaction
// id trid_of(k); once they have left the core (writes flushed) the writer publishes k + 1 in the fill CB.
// The reader, which finds the NaN datums, writes 0xFFFF over them once those rows have landed
// (g6_to_layout_nan_fixups.hpp ReaderFixer). The stage is popped as soon as its rows are flushed.
// Rows are issued per tile-row by row_issue::write_rows (g6_to_layout_row_issue.hpp): consecutive
// pages, the RM page stride being the aligned page size, not 2 * W.
// Bank runs (run_slots K > 1, R1 with a DRAM output): a full-row block's tile-rows arrive packed in
// bank-run order and go out as one write per run of K consecutive slots of one bank
// (g6_to_layout_bank_runs.hpp); column-span blocks arrive in row order and keep the per-row writes.
// Zones (G6_STAGE_ZONES builds only): per block, the wait and the block's work each have a zone; the
// flush inside the work is a sum zone (TT_METAL_PROFILER_SUM).

#include "api/dataflow/dataflow_api.h"
#include "g6_to_layout_zones.hpp"
#include "g6_to_layout_block_walk.hpp"
#include "g6_to_layout_bfp8_nan_marks.hpp"
#include "g6_to_layout_row_issue.hpp"
#include "g6_to_layout_bank_runs.hpp"
#include "g6_to_layout_nan_fixups.hpp"

using namespace g6_to_layout;

void kernel_main() {
    constexpr uint32_t cb_row_block = get_compile_time_arg_val(Geometry::next_ct_arg + 0);
    constexpr bool sharded = get_compile_time_arg_val(Geometry::next_ct_arg + 1) != 0;
    constexpr bool patch_bfp8_nans = get_compile_time_arg_val(Geometry::next_ct_arg + 2) != 0;
    constexpr uint32_t cb_nan_marks = get_compile_time_arg_val(Geometry::next_ct_arg + 3);
    constexpr uint32_t run_slots = get_compile_time_arg_val(Geometry::next_ct_arg + 4);
    constexpr uint32_t cb_nan_fill = get_compile_time_arg_val(Geometry::next_ct_arg + 5);
    constexpr auto output_args = TensorAccessorArgs<Geometry::next_ct_arg + 6>();
    static_assert(run_slots <= 1 || !patch_bfp8_nans, "bank runs are R1 (bf16) only");

    const uint32_t output_addr = get_common_arg_val<uint32_t>(0);
    const auto output = TensorAccessor(output_args, output_addr);

    G6_ZONE("g6_staged_writer");
    // bfloat8_b: the core's live tile-rows written so far (k), published to the reader once their row writes
    // have left the core; the reader issues the NaN fix-ups (g6_to_layout_nan_fixups.hpp ReaderFixer).
    uint32_t rows_written = 0;
    volatile tt_l1_ptr uint32_t* rows_out = nullptr;
    if constexpr (patch_bfp8_nans) {
        rows_out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_nan_fill)) + NAN_FILL_ROWS_OUT;
    }
    CoreBlocks<sharded> blocks;
    Block block;
    while (blocks.next(block)) {
        const uint32_t block_pages = moved_tile_rows<sharded>(block) * Geometry::block_cols_tiles;
        const uint32_t segment_offset = block.col * TILE_ROW_BYTES;
        const uint32_t segment_bytes = row_segment_bytes(block);
        const uint32_t stage = get_read_ptr(cb_row_block);
        {
            G6_ZONE("wait_row_block");
            cb_wait_front(cb_row_block, Geometry::block_cols_tiles);
        }
        {
            G6_ZONE("store_block");
            for (uint32_t i = 0; i < block.rows; ++i) {
                if (i > 0) {
                    cb_wait_front(cb_row_block, (i + 1) * Geometry::block_cols_tiles);
                }
                const uint32_t g = block.tile_row + i;
                if constexpr (run_slots > 1) {
                    if (block.cols == Geometry::tensor_cols_tiles) {
                        const uint32_t src = stage + i * Geometry::stage_tile_row_bytes;
                        if constexpr (run_slots == 8) {
                            if (bank_runs::pair_tile_rows(block, i)) {
                                // The pair's second tile-row (one push with the first).
                                cb_wait_front(cb_row_block, (i + 2) * Geometry::block_cols_tiles);
                                bank_runs::write_group<8, 2>(
                                    output,
                                    first_row_page_of(g),
                                    TILE_HW + live_rows_of(g + 1),
                                    src,
                                    Geometry::stage_row_bytes);
                                ++i;
                            } else {
                                bank_runs::write_group<4, 1>(
                                    output, first_row_page_of(g), live_rows_of(g), src, Geometry::stage_row_bytes);
                            }
                        } else {
                            bank_runs::write_group<run_slots, 1>(
                                output, first_row_page_of(g), live_rows_of(g), src, Geometry::stage_row_bytes);
                        }
                        continue;
                    }
                }
                if constexpr (patch_bfp8_nans) {
                    // This tile-row's rows carry its own transaction id: the reader fixes them once they land.
                    tag_writes(trid_of(rows_written));
                }
                row_issue::write_rows(
                    output,
                    first_row_page_of(g),
                    live_rows_of(g),
                    segment_offset,
                    segment_bytes,
                    stage + i * Geometry::stage_tile_row_bytes,
                    Geometry::stage_row_bytes);
                if constexpr (patch_bfp8_nans) {
                    tag_writes(0);
                    // Left the core: counted in the id's outstanding requests until acked.
                    noc_async_writes_flushed();
                    *rows_out = ++rows_written;
                }
            }
            {
                G6_ZONE_SUM1("row_block_writes_flushed");
                noc_async_writes_flushed();
            }
        }
        // An interleaved block moves its nominal tile-rows: the stale ones must have landed before the
        // whole block is popped.
        cb_wait_front(cb_row_block, block_pages);
        cb_pop_front(cb_row_block, block_pages);
    }
    {
        G6_ZONE("final_write_barrier");
        noc_async_write_barrier();
    }
}

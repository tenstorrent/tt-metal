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
// A bfloat8_b input (patch_bfp8_nans), perf_experiments/nan_fixup_writes: the NaN marks never gate a
// write and never hold a stage. Tile-row i's rows go out unpatched (the packer's +-inf in place of each
// NaN datum), tagged with their own transaction id (1..15, round robin), and the tile-row joins `pend`;
// the stage is popped as soon as its rows are flushed, so the untilize pipeline is never shortened. The
// reader publishes a tile-row's marks page BEFORE it scans it and completes it in place (a progress word
// after every tile, a done word at the end, g6_to_layout_bfp8_nan_marks.hpp). service() (after every
// tile-row, while idle before a block, after a block and in a loop at the core's end; it never waits)
// turns the published entries of the front pending tile-row into fix-ups once that tile-row's rows have
// landed: one 2-B NoC write of 0xFFFF per NaN datum at its output address (g6_to_layout_nan_fixups.hpp).
// Ordering: "landed" is NIU_MST_REQS_OUTSTANDING_ID(trid) == 0 on this RISC's NoC, the condition
// noc_async_write_barrier_with_trid waits for: every row write of that tile-row has been acked, so its
// bytes are in place before any fix-up over them is issued. The last tile-row's fix-ups follow the scan
// of its last TILE (streamed), and the final write barrier covers them.
// Measured (Perf 4, c29s, A/B form): level with nan_scan_fast's deferred write-first and with stock; a
// 2-B fix-up costs ~34-48 BRISC cycles (2-, 16- and 64-B writes all ~34 cycles), so it is no cheaper per
// datum than a whole-row rewrite (~30) at c29s's ~1.1 NaN per NaN-holding row.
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

// Tile-rows written unpatched whose fix-ups the bfloat8_b writer may wait for at once (one transaction id
// each).
constexpr uint32_t MAX_PENDING_TILE_ROWS = NFW_TRIDS;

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
    // bfloat8_b: tile-rows written unpatched whose fix-ups are not all issued yet (FIFO, the order of their
    // marks pages), and how many published entries of the front page are already fixed.
    FixTileRow pend[patch_bfp8_nans ? MAX_PENDING_TILE_ROWS : 1];
    uint32_t pend_n = 0;
    uint32_t front_taken = 0;
    uint32_t next_trid = 1;
    NanFixups fixups;
    if constexpr (patch_bfp8_nans) {
        fixups.init(get_write_ptr(cb_nan_fill));
    }
    // Every fix-up that may go out now: front tile-rows whose rows have landed (their transaction id has no
    // write outstanding), entries their marks page has published. Never waits.
    auto service = [&]() __attribute__((noinline)) {
        bool begun = false;
        while (pend_n != 0 && cb_pages_available_at_front(cb_nan_marks, 1)) {
            const FixTileRow& t = pend[0];
            const uint32_t page = get_read_ptr(cb_nan_marks);
            auto header = header_of(page);
            const bool done = header[NAN_HDR_DONE] != 0;
            const uint32_t progress = header[NAN_HDR_PROGRESS];
            // Entries and header words the reader's RISC stored before the progress / done word.
            invalidate_l1_cache();
            const bool clean = done && header[NAN_HDR_COUNT] == 0;
            if (!clean) {
                if (!rows_landed(t.trid) || (!done && progress == front_taken)) {
                    break;
                }
            }
            if (!clean) {
                if (!begun) {
                    fixups.begin();
                    begun = true;
                }
                const RowAddr<std::remove_cv_t<decltype(output)>> ra(output, t.first_page, t.seg_off);
                if (!done) {
                    fixups.take_list(ra, t, page, front_taken, progress);
                    front_taken = progress;
                    break;
                }
                fixups.take_rest(ra, t, page, front_taken);
            }
            front_taken = 0;
            cb_pop_front(cb_nan_marks, 1);
            for (uint32_t e = 1; e < pend_n; ++e) {
                pend[e - 1] = pend[e];
            }
            --pend_n;
        }
        if (begun) {
            fixups.end();
        }
    };
    CoreBlocks<sharded> blocks;
    Block block;
    while (blocks.next(block)) {
        const uint32_t block_pages = moved_tile_rows<sharded>(block) * Geometry::block_cols_tiles;
        const uint32_t segment_offset = block.col * TILE_ROW_BYTES;
        const uint32_t segment_bytes = row_segment_bytes(block);
        const uint32_t stage = get_read_ptr(cb_row_block);
        {
            G6_ZONE("wait_row_block");
            if constexpr (patch_bfp8_nans) {
                // Idle until the block's first tile-row is untilized: fix-ups that may go out.
                while (!cb_pages_available_at_front(cb_row_block, Geometry::block_cols_tiles)) {
                    service();
                }
            }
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
                    while (pend_n == MAX_PENDING_TILE_ROWS) {
                        service();
                    }
                    // Every tile-row's rows carry its own transaction id (the tag stays on the command buffer
                    // until the next tile-row's; fix-ups issued meanwhile carry it too, which only makes the
                    // landed check of that id wait for them as well).
                    tag_writes(next_trid);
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
                    // Its marks page already done and clean, no older tile-row pending (the common case): pop it,
                    // the rows need no fix-up (checked while the last row writes drain).
                    bool clean = false;
                    if (pend_n == 0 && cb_pages_available_at_front(cb_nan_marks, 1)) {
                        auto header = header_of(get_read_ptr(cb_nan_marks));
                        if (header[NAN_HDR_DONE] != 0) {
                            invalidate_l1_cache();
                            if (header[NAN_HDR_COUNT] == 0) {
                                cb_pop_front(cb_nan_marks, 1);
                                clean = true;
                            }
                        }
                    }
                    if (!clean) {
                        pend[pend_n++] = FixTileRow{
                            first_row_page_of(g),
                            segment_offset,
                            segment_bytes,
                            live_rows_of(g) | (block.cols << 16),
                            next_trid};
                        service();
                    }
                    next_trid = next_trid == NFW_TRIDS ? 1 : next_trid + 1;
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
        if constexpr (patch_bfp8_nans) {
            service();
        }
    }
    if constexpr (patch_bfp8_nans) {
        G6_ZONE("nan_fixups");
        // Every row is issued: the remaining fix-ups as their rows land and their entries are published.
        while (pend_n != 0) {
            service();
        }
    }
    if constexpr (patch_bfp8_nans) {
        tag_writes(0);
    }
    {
        G6_ZONE("final_write_barrier");
        noc_async_write_barrier();
    }
}

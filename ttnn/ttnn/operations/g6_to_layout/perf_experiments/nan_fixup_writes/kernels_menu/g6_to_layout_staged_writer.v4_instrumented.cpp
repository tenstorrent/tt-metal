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
// write and never hold a stage. Rows go out unpatched (the packer's +-inf in place of each NaN datum) and
// the tile-row joins `pend`; the stage is popped as soon as its rows are flushed. The reader publishes a
// tile-row's marks page before it scans it and completes it in place (progress word after every tile,
// done word at the end, g6_to_layout_bfp8_nan_marks.hpp). A done page of a pending tile-row becomes
// fix-ups (the output address of every NaN datum, g6_to_layout_nan_fixups.hpp) whenever the writer would
// otherwise idle or at a block's end; they go out behind ONE write barrier when the list is full or at the
// core's end. At the core's end (every row issued) the writer barriers once, issues the held fix-ups, then
// streams the remaining pages: each published entry becomes a 2-B write of 0xFFFF at once, so the last
// fix-ups follow the scan of the last TILE, not of the last tile-row. Ordering: a fix-up is issued only
// after a write barrier that follows the row writes of its tile-row (every non-posted write acked: the row
// bytes are in place), so it always lands after the bytes it overwrites.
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
            if (!rows_landed(t.trid)) {
                break;
            }
            const uint32_t page = get_read_ptr(cb_nan_marks);
            auto header = header_of(page);
            const bool done = header[NAN_HDR_DONE] != 0;
            const uint32_t progress = header[NAN_HDR_PROGRESS];
            // Entries and header words the reader's RISC stored before the progress / done word.
            invalidate_l1_cache();
            if (!done && progress == front_taken) {
                break;
            }
            if (!begun) {
                fixups.begin();
                begun = true;
            }
#if defined(NFW_TIME)
            const uint32_t tm0 = get_timestamp_32b();
            const uint32_t n0 = fixups.issued;
#endif
            const RowAddr<std::remove_cv_t<decltype(output)>> ra(output, t.first_page, t.seg_off);
            if (!done) {
                fixups.take_list(ra, t, page, front_taken, progress);
                front_taken = progress;
#if defined(NFW_TIME)
                DeviceTimestampedData("fx_part_n", fixups.issued - n0);
                DeviceTimestampedData("fx_part_cyc", get_timestamp_32b() - tm0);
#endif
                break;
            }
            if (header[NAN_HDR_COUNT] != 0) {
                fixups.take_rest(ra, t, page, front_taken);
            }
#if defined(NFW_MICRO)
            // Same fix-ups again (idempotent), timed: the steady issue cost per fix-up.
            if (header[NAN_HDR_COUNT] != 0 && header[NAN_HDR_COUNT] != NAN_LIST_OVERFLOW) {
                const uint32_t m0 = fixups.issued;
                const uint32_t tm1 = get_timestamp_32b();
#if defined(NFW_MICRO_LEN)
                // Writes of NFW_MICRO_LEN bytes at offset NFW_MICRO_OFF of the destination core's own fill
                // buffer (0xFF over 0xFF: harmless), to the same cores as the fix-ups.
                {
                    const uint32_t cnt = header[NAN_HDR_COUNT];
                    const auto lst = reinterpret_cast<const tt_l1_ptr uint16_t*>(page_list(page));
                    noc_async_write_one_packet_set_state(get_noc_addr(fixups.fill), NFW_MICRO_LEN, noc_index);
                    uint32_t q = 0;
                    for (uint32_t rep = 0; rep < 4; ++rep) {
                        for (uint32_t k = 0; k < cnt; ++k) {
                            uint32_t xy, a;
                            ra.at(lst[k] >> NAN_ENTRY_ROW_SHIFT, 0, xy, a);
                            while (!noc_cmd_buf_ready(noc_index, write_cmd_buf));
                            NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_RET_ADDR_COORDINATE, xy);
                            ncrisc_noc_write_with_state<noc_mode, false, false, true, true>(
                                noc_index, write_cmd_buf, fixups.fill + NFW_MICRO_OFF, fixups.fill + NFW_MICRO_OFF);
                            ++q;
                        }
                    }
                    fixups.issued += q;
                }
#else
                fixups.take_list(ra, t, page, 0, header[NAN_HDR_COUNT]);
                fixups.take_list(ra, t, page, 0, header[NAN_HDR_COUNT]);
                fixups.take_list(ra, t, page, 0, header[NAN_HDR_COUNT]);
                fixups.take_list(ra, t, page, 0, header[NAN_HDR_COUNT]);
#endif
                const uint32_t tm2 = get_timestamp_32b();
                DeviceTimestampedData("fx_micro_n", fixups.issued - m0);
                DeviceTimestampedData("fx_micro_cyc", tm2 - tm1);
            }
#endif
#if defined(NFW_TIME)
            DeviceTimestampedData("fx_rest_n", fixups.issued - n0);
            DeviceTimestampedData("fx_rest_cyc", get_timestamp_32b() - tm0);
#endif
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
                const uint32_t tile_row_stage = stage + i * Geometry::stage_tile_row_bytes;
                bool marked = true;
                if constexpr (patch_bfp8_nans) {
                    marked = false;
#if defined(NFW_EARLY)
                    // Marks already done and no older tile-row pending (the pages come in tile-row order):
                    // patch the stage, then write.
                    if (pend_n == 0 && cb_pages_available_at_front(cb_nan_marks, 1)) {
                        const uint32_t page = get_read_ptr(cb_nan_marks);
                        if (header_of(page)[NAN_HDR_DONE] != 0) {
                            invalidate_l1_cache();
                            if (header_of(page)[NAN_HDR_COUNT] != 0) {
                                patch_tile_row(page, block.cols, tile_row_stage);
                                // Drain the patch stores before the NoC reads the stage.
                                invalidate_l1_cache();
                            }
                            cb_pop_front(cb_nan_marks, 1);
                            marked = true;
                        }
                    }
#endif
                }
                if constexpr (patch_bfp8_nans) {
                    if (!marked) {
                        while (pend_n == MAX_PENDING_TILE_ROWS) {
                            service();
                        }
                        // This tile-row's rows carry its own transaction id: its fix-ups go out once they land.
                        tag_writes(next_trid);
                    }
                }
                row_issue::write_rows(
                    output,
                    first_row_page_of(g),
                    live_rows_of(g),
                    segment_offset,
                    segment_bytes,
                    tile_row_stage,
                    Geometry::stage_row_bytes);
                if constexpr (patch_bfp8_nans) {
                    if (!marked) {
                        tag_writes(0);
                        pend[pend_n++] = FixTileRow{
                            first_row_page_of(g),
                            segment_offset,
                            segment_bytes,
                            live_rows_of(g) | (block.cols << 16),
                            next_trid};
                        next_trid = next_trid == NFW_TRIDS ? 1 : next_trid + 1;
                    }
                    service();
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
    {
        G6_ZONE("final_write_barrier");
        noc_async_write_barrier();
    }
}

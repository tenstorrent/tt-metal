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
// A bfloat8_b input (patch_bfp8_nans): the NaN marks never gate a write. Tile-row i's rows go out as soon
// as they are untilized; then, if no tile-row is pending and its cb_nan_marks page is already there and
// clean (the common case), the page is popped (one poll, one fence, one load, one pop). Otherwise the
// tile-row joins `pend`, its page is taken when it arrives (the host's NaN rendering stored over the
// listed datums in the stage, its NaN rows noted), and after ONE write barrier for all pending tile-rows
// (their unpatched rows land first) only the live rows that hold a NaN are written again
// (g6_to_layout_bfp8_nan_marks.hpp, row_issue::write_row_set). At a block end with marks still out or
// rows to write again while the next block is already untilized, the block is held (not popped) and
// settled together with the next one: the next block's rows go out while the reader still scans and one
// barrier serves both. At most two blocks are held (ROW_DEPTH); a clean block never is, so the untilize
// pipeline is not shortened. A stage is popped only after its rewrites are flushed, one pop per block
// (a pop may end on the ring's limit but never cross it).
// Perf 4 (nan_scan_fast, A/B form, same process, device kernel ns): c29s 10,130 -> ~3,560 (stock ~3,540)
// with the reader's list scan. The take / settle steps are out of line: this kernel's time moves by ~3%
// with its text layout (1 KB of dead code at the top: c29 +81 ns).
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
#include "g6_to_layout_nan_split.hpp"

using namespace g6_to_layout;

// Tile-rows written unpatched that the bfloat8_b writer holds at most before settling them.
constexpr uint32_t MAX_PENDING_TILE_ROWS = 16;

void kernel_main() {
    constexpr uint32_t cb_row_block = get_compile_time_arg_val(Geometry::next_ct_arg + 0);
    constexpr bool sharded = get_compile_time_arg_val(Geometry::next_ct_arg + 1) != 0;
    constexpr bool patch_bfp8_nans = get_compile_time_arg_val(Geometry::next_ct_arg + 2) != 0;
    constexpr uint32_t cb_nan_marks = get_compile_time_arg_val(Geometry::next_ct_arg + 3);
    constexpr uint32_t run_slots = get_compile_time_arg_val(Geometry::next_ct_arg + 4);
    // nan_scan_trisc: TRISC_0's marks pages (its share of each tile-row's columns, g6_to_layout_nan_split.hpp).
    constexpr uint32_t cb_nan_marks_t = get_compile_time_arg_val(Geometry::next_ct_arg + 5);
    constexpr auto output_args = TensorAccessorArgs<Geometry::next_ct_arg + 6>();
    static_assert(run_slots <= 1 || !patch_bfp8_nans, "bank runs are R1 (bf16) only");

    const uint32_t output_addr = get_common_arg_val<uint32_t>(0);
    const auto output = TensorAccessor(output_args, output_addr);

    G6_ZONE("g6_staged_writer");
    // bfloat8_b: tile-rows written unpatched whose NaN rows are not yet written again.
    // reader_cols: the reader's columns [0, reader_cols) of the tile-row; TRISC_0 has a page iff it is < cols.
    struct Pending {
        uint32_t stage, first_page, seg_off, seg_bytes, live, cols, rows, reader_cols;
    };
    NanSplit split;
    if constexpr (patch_bfp8_nans) {
        split.init<sharded>();
    }
    Pending pend[MAX_PENDING_TILE_ROWS];
    uint32_t pend_n = 0;        // pending tile-rows
    uint32_t pend_patched = 0;  // [0, pend_patched): marks taken (stage patched, NaN rows noted)
    uint32_t held_pages = 0;    // pages of the held (unpopped) previous block, 0 if none
    // Marks of the tile-row `p` (at the fronts of cb_nan_marks / cb_nan_marks_t): patch its stage, note its rows.
    auto take_into = [&](Pending& p) __attribute__((noinline)) {
        // The marks were stored by the reader's RISC.
        invalidate_l1_cache();
        const uint32_t page = get_read_ptr(cb_nan_marks);
        uint32_t rows = 0;
        if (*header_of(page) != 0) {
            G6_ZONE("nan_patch");
            rows = patch_tile_row(page, 0, p.reader_cols, p.stage);
            // Drain the patch stores before the NoC reads the stage.
            invalidate_l1_cache();
        }
        cb_pop_front(cb_nan_marks, 1);
        if (p.reader_cols < p.cols) {
            cb_wait_front(cb_nan_marks_t, 1);
            invalidate_l1_cache();
            const uint32_t tpage = get_read_ptr(cb_nan_marks_t);
            if (*header_of(tpage) != 0) {
                G6_ZONE("nan_patch_t");
                rows |= patch_tile_row(tpage, p.reader_cols, p.cols, p.stage);
                invalidate_l1_cache();
            }
            cb_pop_front(cb_nan_marks_t, 1);
        }
        // A padding row's page belongs to another row (or to no row).
        p.rows = rows & (p.live >= TILE_HW ? 0xFFFFFFFFu : (1u << p.live) - 1);
    };
    // Marks of the oldest pending tile-row.
    auto take_marks = [&]() __attribute__((always_inline)) {
        take_into(pend[pend_patched]);
        ++pend_patched;
    };
    auto marks_ready = [&](const Pending& p) __attribute__((always_inline)) {
        return cb_pages_available_at_front(cb_nan_marks, 1) &&
               (p.reader_cols >= p.cols || cb_pages_available_at_front(cb_nan_marks_t, 1));
    };
    // Pending tile-rows [0, upto): marks taken (waiting for them), one barrier, NaN rows written again from
    // the patched stage, entries dropped.
    auto settle = [&](uint32_t upto) __attribute__((noinline)) {
        while (pend_patched < upto) {
            cb_wait_front(cb_nan_marks, 1);
            take_marks();
        }
        uint32_t any = 0;
        for (uint32_t e = 0; e < upto; ++e) {
            any |= pend[e].rows;
        }
        if (any != 0) {
            G6_ZONE("nan_rewrite");
            noc_async_write_barrier();
            for (uint32_t e = 0; e < upto; ++e) {
                row_issue::write_row_set(
                    output,
                    pend[e].first_page,
                    pend[e].rows,
                    pend[e].seg_off,
                    pend[e].seg_bytes,
                    pend[e].stage,
                    Geometry::stage_row_bytes);
            }
        }
        for (uint32_t e = upto; e < pend_n; ++e) {
            pend[e - upto] = pend[e];
        }
        pend_n -= upto;
        pend_patched -= upto;
    };
    CoreBlocks<sharded> blocks;
    Block block;
    while (blocks.next(block)) {
        const uint32_t block_pages = moved_tile_rows<sharded>(block) * Geometry::block_cols_tiles;
        const uint32_t segment_offset = block.col * TILE_ROW_BYTES;
        const uint32_t segment_bytes = row_segment_bytes(block);
        // A held previous block still sits at the read pointer: this block's stage follows it in the ring.
        const uint32_t held_base = held_pages;
        uint32_t stage = get_read_ptr(cb_row_block);
        if (held_base != 0) {
            stage += held_base * get_local_cb_interface(cb_row_block).fifo_page_size;
            if (stage >= get_local_cb_interface(cb_row_block).fifo_limit) {
                stage -= get_local_cb_interface(cb_row_block).fifo_size;
            }
        }

        {
            G6_ZONE("wait_row_block");
            cb_wait_front(cb_row_block, held_base + Geometry::block_cols_tiles);
        }
        {
            G6_ZONE("store_block");
            for (uint32_t i = 0; i < block.rows; ++i) {
                if (i > 0) {
                    cb_wait_front(cb_row_block, held_base + (i + 1) * Geometry::block_cols_tiles);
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
                uint32_t rc = 0;
                bool has_t = false;
                if constexpr (patch_bfp8_nans) {
                    rc = split.next(block.cols);
                    has_t = rc < block.cols;
#if defined(G6_NST_PBW) || defined(G6_NST_WAIT)
                    // nan_scan_trisc: marks already there (WAIT: waited for) and nothing pending: patch the stage
                    // first and write the rows once.
#ifdef G6_NST_WAIT
                    if (pend_n == 0) {
                        cb_wait_front(cb_nan_marks, 1);
                        if (has_t) {
                            cb_wait_front(cb_nan_marks_t, 1);
                        }
                    }
#endif
                    if (pend_n == 0 && cb_pages_available_at_front(cb_nan_marks, 1) &&
                        (!has_t || cb_pages_available_at_front(cb_nan_marks_t, 1))) {
                        Pending now{
                            stage + i * Geometry::stage_tile_row_bytes, 0, 0, 0, live_rows_of(g), block.cols, 0, rc};
                        take_into(now);
                        row_issue::write_rows(
                            output,
                            first_row_page_of(g),
                            live_rows_of(g),
                            segment_offset,
                            segment_bytes,
                            stage + i * Geometry::stage_tile_row_bytes,
                            Geometry::stage_row_bytes);
                        continue;
                    }
#endif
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
                    // Clean tile-row whose marks are already there (the common case): pop them, as before.
                    if (pend_n == 0 && cb_pages_available_at_front(cb_nan_marks, 1) &&
                        (!has_t || cb_pages_available_at_front(cb_nan_marks_t, 1))) {
                        invalidate_l1_cache();
                        if (*header_of(get_read_ptr(cb_nan_marks)) == 0 &&
                            (!has_t || *header_of(get_read_ptr(cb_nan_marks_t)) == 0)) {
                            cb_pop_front(cb_nan_marks, 1);
                            if (has_t) {
                                cb_pop_front(cb_nan_marks_t, 1);
                            }
                            continue;
                        }
                    }
                    if (pend_n == MAX_PENDING_TILE_ROWS) {
                        settle(pend_n);
                    }
                    pend[pend_n++] = Pending{
                        stage + i * Geometry::stage_tile_row_bytes,
                        first_row_page_of(g),
                        segment_offset,
                        segment_bytes,
                        live_rows_of(g),
                        block.cols,
                        0,
                        rc};
                }
            }
            {
                G6_ZONE_SUM1("row_block_writes_flushed");
                noc_async_writes_flushed();
            }
        }
        if constexpr (patch_bfp8_nans) {
            if (held_pages != 0) {
                // The held previous block and this one: settled together (one barrier), popped together.
                settle(pend_n);
                noc_async_writes_flushed();
                cb_wait_front(cb_row_block, held_pages + block_pages);
                // One pop per block: a pop may end on the ring's limit but never cross it.
                cb_pop_front(cb_row_block, held_pages);
                cb_pop_front(cb_row_block, block_pages);
                held_pages = 0;
                continue;
            }
            if (pend_n != 0) {
                while (pend_patched < pend_n && marks_ready(pend[pend_patched])) {
                    take_marks();
                }
                uint32_t dirty = 0;
                for (uint32_t e = 0; e < pend_patched; ++e) {
                    dirty |= pend[e].rows;
                }
                // Marks still out or rows to write again, and the next block already untilized: hold this one
                // while the next one's rows go out (settled behind the same barrier as the next one's).
                // nan_scan_trisc EAGER: never held (settled now, so the next block can patch before its writes).
#ifdef G6_NST_EAGER
                if (false) {
#else
                if (pend_patched < pend_n || dirty != 0) {
#endif
                    CoreBlocks<sharded> peek = blocks;
                    Block next_block;
                    if (peek.next(next_block) &&
                        cb_pages_available_at_front(cb_row_block, block_pages + Geometry::block_cols_tiles)) {
                        held_pages = block_pages;
                        continue;
                    }
                }
                settle(pend_n);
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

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
// A bfloat8_b input (patch_bfp8_nans): the NaN marks never gate a write. Tile-row i's cb_nan_marks
// page is checked right after its rows are issued; a clean tile-row (summary word 0, the common case)
// costs one wait, one fence, one load and one pop. A tile-row holding a NaN datum: write barrier (its
// unpatched rows land first), the host's NaN rendering stored over the marked datums in the stage,
// fence, and only its live rows that hold one written again (g6_to_layout_bfp8_nan_marks.hpp). The
// stage is popped after the block's writes are flushed, so it is intact for any rewrite.
// Rows are issued per tile-row by row_issue::write_rows (g6_to_layout_row_issue.hpp): consecutive
// pages, the RM page stride being the aligned page size, not 2 * W.
// Bank runs (run_slots K > 1, R1 with a DRAM output): a full-row block's tile-rows arrive packed in
// bank-run order and go out as one write per run of K consecutive slots of one bank
// (g6_to_layout_bank_runs.hpp); column-span blocks arrive in row order and keep the per-row writes.
// Zones (G6_STAGE_ZONES builds only): per block, the wait and the block's work each have a zone; the
// flush inside the work is a sum zone (TT_METAL_PROFILER_SUM).

#if defined(NSF_ALIGN16)
#pragma GCC optimize("align-loops=16", "align-jumps=16")
#elif defined(NSF_ALIGN32)
#pragma GCC optimize("align-loops=32", "align-jumps=32")
#endif
#include "api/dataflow/dataflow_api.h"
#include "g6_to_layout_zones.hpp"
#include "g6_to_layout_block_walk.hpp"
#include "g6_to_layout_bfp8_nan_marks.hpp"
#include "g6_to_layout_row_issue.hpp"
#include "g6_to_layout_bank_runs.hpp"

#if defined(NSF_AP_CHUNK32)
#define NSF_AP_CHUNK 32
#elif defined(NSF_AP_CHUNK16)
#define NSF_AP_CHUNK 16
#elif !defined(NSF_AP_CHUNK)
#define NSF_AP_CHUNK 8
#endif
// Capacity of the writer's own NaN list (split scan).
#define NSF_WLIST_CAP 64
// Deferred tile-rows the DF writer holds at most.
#define NSF_MAX_PENDING 16

using namespace g6_to_layout;

void kernel_main() {
    constexpr uint32_t cb_row_block = get_compile_time_arg_val(Geometry::next_ct_arg + 0);
    constexpr bool sharded = get_compile_time_arg_val(Geometry::next_ct_arg + 1) != 0;
    constexpr bool patch_bfp8_nans = get_compile_time_arg_val(Geometry::next_ct_arg + 2) != 0;
    constexpr uint32_t cb_nan_marks = get_compile_time_arg_val(Geometry::next_ct_arg + 3);
    constexpr uint32_t run_slots = get_compile_time_arg_val(Geometry::next_ct_arg + 4);
    constexpr uint32_t cb_tile_window = get_compile_time_arg_val(Geometry::next_ct_arg + 5);
    constexpr auto output_args = TensorAccessorArgs<Geometry::next_ct_arg + 6>();
    static_assert(run_slots <= 1 || !patch_bfp8_nans, "bank runs are R1 (bf16) only");

    const uint32_t output_addr = get_common_arg_val<uint32_t>(0);
    const auto output = TensorAccessor(output_args, output_addr);

    G6_ZONE("g6_staged_writer");
#if defined(NSF_PAD_TEST)
    // Layout probe: never-executed code that only shifts the kernel's text.
    if (get_arg_val<uint32_t>(0) == 0xDEADBEEFu) {
        asm volatile(".rept 256\n nop\n .endr");
    }
#endif
#if defined(NSF_SPLIT)
    // Split scan: while the first block's untilize runs, the writer scans tiles of the core's first tile-row
    // from its end (claim handshake in page 0 of cb_nan_marks, g6_to_layout_bfp8_nan_marks.hpp), into a
    // list of its own (records of page 0 on overflow).
    uint16_t own_list[NSF_WLIST_CAP];
    MarksOut own;
    uint32_t own_first = 0xFFFFu;  // the writer scanned tiles [own_first, cols) of tile-row 0
    if constexpr (patch_bfp8_nans) {
        G6_ZONE("nan_help");
        const uint32_t page0 = get_read_ptr(cb_nan_marks);
        auto header = header_of(page0);
        own.init(page0, reinterpret_cast<uint32_t>(own_list), NSF_WLIST_CAP);
        CoreBlocks<sharded> walk0;
        Block b0;
        if (walk0.next(b0) && b0.cols > 1) {
            const uint16_t acked0 = static_cast<uint16_t>(*get_cb_tiles_acked_ptr(cb_tile_window));
            const uintptr_t received = (uintptr_t)get_cb_tiles_received_ptr(cb_tile_window);
            bool landed = false;
            while (true) {
                if (static_cast<uint16_t>(static_cast<uint16_t>(reg_read(received)) - acked0) != 0) {
                    landed = true;
                    break;
                }
                // Block 0 already untilized (this RISC started late): leave every tile to the reader.
                if (cb_pages_available_at_front(cb_row_block, Geometry::block_cols_tiles)) {
                    break;
                }
            }
            if (landed) {
                invalidate_l1_cache();
                asm volatile("" ::: "memory");
                const uint32_t tiles0 = get_write_ptr(cb_tile_window);
                NanMarksPtr records = row_records(page0);
                for (uint32_t w = b0.cols; w-- > 0;) {
                    if (cb_pages_available_at_front(cb_row_block, Geometry::block_cols_tiles)) {
                        break;  // the rows are ready: stop helping
                    }
                    header[HDR_WC] = w;
                    invalidate_l1_cache();  // fence: the claim lands before rc is read
                    if (header[HDR_RC] > w) {
                        break;
                    }
                    scan_tile<false>(tiles0 + w * get_tile_size(cb_tile_window), w, records + w, own);
                    own_first = w;
                }
                if (own_first < b0.cols && own.overflow && own.rows != 0) {
                    for (uint32_t w = own_first; w < b0.cols; ++w) {
                        scan_tile<true>(tiles0 + w * get_tile_size(cb_tile_window), w, records + w, own);
                    }
                }
            }
        }
        header[HDR_DONE] = 1;
    }
    bool first_tile_row = true;
#endif
#if defined(NSF_STEAL)
    // Shared scan: while the marks of the tile-row it is on are not there, the writer scans that tile-row's
    // tiles from its end (claim handshake in the page header, g6_to_layout_bfp8_nan_marks.hpp) into a list of
    // its own (the page's records on overflow).
    uint16_t own_list[NSF_WLIST_CAP];
    MarksOut own;
    uint32_t own_first = 0;  // the writer scanned tiles [own_first, cols) of the current tile-row
    uint32_t seq_n = 0;
    uint16_t marks_acked = 0;
    volatile tt_l1_ptr uint32_t* busy = nullptr;
    if constexpr (patch_bfp8_nans) {
        marks_acked = static_cast<uint16_t>(*get_cb_tiles_acked_ptr(cb_nan_marks));
        busy = header_of(get_read_ptr(cb_nan_marks)) + HDR_BUSY;
    }
#endif
#if defined(NSF_WRITER_DF)
    // Deferred write-first: every tile-row goes out unpatched and joins `pend`; its marks are taken (stage
    // patched, NaN rows noted) as soon as they are there. At a block end the noted rows go out again (one
    // barrier for all pending tile-rows), unless marks are still out and the next block's rows are already
    // untilized: then the block is held and settled together with the next one (at most two blocks are
    // held: ROW_DEPTH).
    struct Pending {
        uint32_t stage, first_page, seg_off, seg_bytes, live, cols, rows;
    };
    Pending pend[NSF_MAX_PENDING];
    uint32_t pend_n = 0;        // tile-rows written unpatched, not yet rewritten
    uint32_t pend_patched = 0;  // [0, pend_patched): marks taken
    uint32_t held_pages = 0;    // pages of the held (unpopped) previous block, 0 if none
    uint16_t df_acked = 0;
    if constexpr (patch_bfp8_nans) {
        df_acked = static_cast<uint16_t>(*get_cb_tiles_acked_ptr(cb_nan_marks));
    }
    auto df_marks_ready = [&]() __attribute__((always_inline)) -> bool {
        return static_cast<uint16_t>(
                   static_cast<uint16_t>(reg_read((uintptr_t)get_cb_tiles_received_ptr(cb_nan_marks))) - df_acked) != 0;
    };
    // Marks of the oldest pending tile-row (at the front): patch its stage, note its NaN rows.
    auto df_take = [&]() __attribute__((noinline)) {
        invalidate_l1_cache();
        const uint32_t page = get_read_ptr(cb_nan_marks);
        uint32_t rows = 0;
        const uint32_t tr_stage = pend[pend_patched].stage;
        if (*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page) != 0) {
            G6_ZONE("nan_patch");
#if defined(NSF_SPLIT)
            rows =
                patch_tile_row(page, 0, first_tile_row ? header_of(page)[HDR_RC] : pend[pend_patched].cols, tr_stage);
#else
            rows = patch_tile_row(page, 0, pend[pend_patched].cols, tr_stage);
#endif
        }
#if defined(NSF_SPLIT)
        if (first_tile_row && own.rows != 0) {
            if (own.overflow) {
                patch_from_records(page, own_first, pend[pend_patched].cols, tr_stage);
            } else {
                patch_from_list(
                    reinterpret_cast<uint32_t>(own_list), own.count(reinterpret_cast<uint32_t>(own_list)), tr_stage);
            }
            rows |= own.rows;
        }
        first_tile_row = false;
#endif
        if (rows != 0) {
            invalidate_l1_cache();
        }
        cb_pop_front(cb_nan_marks, 1);
        ++df_acked;
        const uint32_t live = pend[pend_patched].live;
        pend[pend_patched].rows = rows & (live >= 32 ? 0xFFFFFFFFu : (1u << live) - 1);
        ++pend_patched;
    };
    auto df_consume_ready = [&]() __attribute__((always_inline)) {
        while (pend_patched < pend_n && df_marks_ready()) {
            df_take();
        }
    };
    // Entries [0, upto): marks taken (waiting), one barrier, NaN rows written again, entries dropped.
    auto df_resolve = [&](uint32_t upto) __attribute__((noinline)) {
        while (pend_patched < upto) {
            cb_wait_front(cb_nan_marks, 1);
            df_take();
        }
        uint32_t any = 0;
        for (uint32_t e = 0; e < upto; ++e) {
            any |= pend[e].rows;
        }
        if (any != 0) {
            G6_ZONE("nan_rewrite");
            noc_async_write_barrier();
            for (uint32_t e = 0; e < upto; ++e) {
#if defined(NSF_FASTREWRITE)
                row_issue::write_row_set(
                    output,
                    pend[e].first_page,
                    pend[e].rows,
                    pend[e].seg_off,
                    pend[e].seg_bytes,
                    pend[e].stage,
                    Geometry::stage_row_bytes);
#else
                uint32_t rows = pend[e].rows;
                while (rows != 0) {
                    const uint32_t r = __builtin_ctz(rows);
                    rows &= rows - 1;
                    noc_async_write(
                        pend[e].stage + r * Geometry::stage_row_bytes,
                        output.get_noc_addr(pend[e].first_page + r, pend[e].seg_off),
                        pend[e].seg_bytes);
                }
#endif
            }
        }
        for (uint32_t e = upto; e < pend_n; ++e) {
            pend[e - upto] = pend[e];
        }
        pend_n -= upto;
        pend_patched -= upto;
    };
#endif
    bool prev_dirty = false;  // the last tile-row taken held a NaN (NSF_AD_PREV)
    CoreBlocks<sharded> blocks;
    Block block;
    while (blocks.next(block)) {
        const uint32_t block_pages = moved_tile_rows<sharded>(block) * Geometry::block_cols_tiles;
        const uint32_t segment_offset = block.col * TILE_ROW_BYTES;
        const uint32_t segment_bytes = row_segment_bytes(block);
#if defined(NSF_WRITER_DF)
        // A held previous block still sits at the read pointer: this block's stage follows it in the ring.
        const uint32_t held_base = held_pages;
        uint32_t stage = get_read_ptr(cb_row_block);
        if (held_base != 0) {
            stage += held_base * get_local_cb_interface(cb_row_block).fifo_page_size;
            if (stage >= get_local_cb_interface(cb_row_block).fifo_limit) {
                stage -= get_local_cb_interface(cb_row_block).fifo_size;
            }
        }
#else
        constexpr uint32_t held_base = 0;
        const uint32_t stage = get_read_ptr(cb_row_block);
#endif

        // bfloat8_b: tile-row i's NaN marks. take_marks: the page is at the front; patch the stage from it
        // (fenced before any NoC read of the stage) and pop it; returns the rows holding a NaN.
        auto take_marks = [&](uint32_t tile_row_stage) __attribute__((always_inline)) -> uint32_t {
            // The marks were stored by the reader's RISC.
            invalidate_l1_cache();
            const uint32_t page = get_read_ptr(cb_nan_marks);
            uint32_t rows = 0;
            if (*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page) != 0) {
                G6_ZONE("nan_patch");
#if defined(NSF_STEAL)
                // Overflow: the reader's records cover its tiles [0, rc).
                rows = patch_tile_row(page, 0, header_of(page)[HDR_RC] & CLAIM_MASK, tile_row_stage);
#elif defined(NSF_SPLIT)
                // Overflow: the reader's records cover its tiles [0, rc).
                rows = patch_tile_row(page, 0, first_tile_row ? header_of(page)[HDR_RC] : block.cols, tile_row_stage);
#else
                rows = patch_tile_row(page, 0, block.cols, tile_row_stage);
#endif
            }
#if defined(NSF_SPLIT)
            if (first_tile_row && own.rows != 0) {
                if (own.overflow) {
                    patch_from_records(page, own_first, block.cols, tile_row_stage);
                } else {
                    patch_from_list(
                        reinterpret_cast<uint32_t>(own_list),
                        own.count(reinterpret_cast<uint32_t>(own_list)),
                        tile_row_stage);
                }
                rows |= own.rows;
            }
#endif
#if defined(NSF_STEAL)
            if (own.rows != 0) {
                if (own.overflow) {
                    patch_from_records(page, own_first, block.cols, tile_row_stage);
                } else {
                    patch_from_list(
                        reinterpret_cast<uint32_t>(own_list),
                        own.count(reinterpret_cast<uint32_t>(own_list)),
                        tile_row_stage);
                }
                rows |= own.rows;
            }
            ++marks_acked;
#endif
            if (rows != 0) {
                // Drain the patch stores before the NoC reads the stage.
                invalidate_l1_cache();
            }
            prev_dirty = rows != 0;
            cb_pop_front(cb_nan_marks, 1);
#if defined(NSF_SPLIT)
            first_tile_row = false;
#endif
            return rows;
        };
        // Peek (marks at the front): does this tile-row need a patch?
        auto marks_dirty = [&]() __attribute__((always_inline)) -> bool {
            invalidate_l1_cache();
            bool dirty = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_nan_marks)) != 0;
#if defined(NSF_SPLIT)
            dirty = dirty || (first_tile_row && own.rows != 0);
#endif
            return dirty;
        };
        // Rows of `rows` (already written unpatched) go out again from the patched stage, after the first
        // writes have landed.
        auto rewrite_rows = [&](uint32_t rows, uint32_t g, uint32_t tile_row_stage) __attribute__((always_inline)) {
            if (rows == 0) {
                return;
            }
            G6_ZONE("nan_rewrite");
            noc_async_write_barrier();
            const uint32_t first_page = first_row_page_of(g);
#if defined(NSF_FASTREWRITE)
            row_issue::write_row_set(
                output, first_page, rows, segment_offset, segment_bytes, tile_row_stage, Geometry::stage_row_bytes);
#else
            while (rows != 0) {
                const uint32_t r = __builtin_ctz(rows);
                rows &= rows - 1;
                noc_async_write(
                    tile_row_stage + r * Geometry::stage_row_bytes,
                    output.get_noc_addr(first_page + r, segment_offset),
                    segment_bytes);
            }
#endif
        };
        auto live_mask = [](uint32_t n) __attribute__((always_inline)) -> uint32_t {
            return n >= 32 ? 0xFFFFFFFFu : (1u << n) - 1;
        };
        auto store_tile_row_bfp8 = [&](uint32_t i) __attribute__((always_inline)) {
            const uint32_t g = block.tile_row + i;
            const uint32_t live = live_rows_of(g);
            const uint32_t tile_row_stage = stage + i * Geometry::stage_tile_row_bytes;
            const uint32_t first_page = first_row_page_of(g);
#if defined(NSF_WRITER_DF)
            // Write first; the marks are taken (stage patched, NaN rows noted) whenever they are there, and the
            // noted rows go out again at the block end, or after the next block's rows (one barrier for all).
            row_issue::write_rows(
                output, first_page, live, segment_offset, segment_bytes, tile_row_stage, Geometry::stage_row_bytes);
            if (pend_n == NSF_MAX_PENDING) {
                df_resolve(pend_n);
            }
            pend[pend_n++] = Pending{tile_row_stage, first_page, segment_offset, segment_bytes, live, block.cols, 0};
#if !defined(NSF_DF_LAZY)
            df_consume_ready();
#endif
#elif defined(NSF_STEAL)
#if defined(NSF_STEAL_WF)
            // Write first; the wait for the marks after the rows is spent scanning unclaimed tiles from the end.
            row_issue::write_rows(
                output, first_page, live, segment_offset, segment_bytes, tile_row_stage, Geometry::stage_row_bytes);
#else
            // Marks first; the wait for them is spent scanning this tile-row's unclaimed tiles from its end.
#endif
            {
                G6_ZONE("nan_steal");
                const uint32_t page = get_read_ptr(cb_nan_marks);
                auto header = header_of(page);
                own.init(page, reinterpret_cast<uint32_t>(own_list), NSF_WLIST_CAP);
                own_first = block.cols;
                const uint32_t tag = tile_row_seq(seq_n++) << SEQ_SHIFT;
                const uintptr_t received = (uintptr_t)get_cb_tiles_received_ptr(cb_nan_marks);
                NanMarksPtr records = row_records(page);
                while (static_cast<uint16_t>(static_cast<uint16_t>(reg_read(received)) - marks_acked) == 0) {
                    const uint32_t rc = header[HDR_RC];
                    if ((rc & ~CLAIM_MASK) != tag || own_first == 0 || own_first - 1 < (rc & CLAIM_MASK)) {
                        continue;  // not open yet, or nothing left to claim
                    }
                    const uint32_t next = own_first - 1;
                    *busy = 1;
                    invalidate_l1_cache();  // fence: busy lands before the claim
                    header[HDR_WC] = tag | next;
                    invalidate_l1_cache();  // fence: the claim lands before rc is read
                    if ((header[HDR_RC] & CLAIM_MASK) <= next) {
                        scan_tile<false>(
                            header[HDR_TILES] + next * get_tile_size(cb_tile_window), next, records + next, own);
                        own_first = next;
                    }
                    *busy = 0;
                }
                if (own.overflow && own.rows != 0) {
                    *busy = 1;
                    invalidate_l1_cache();
                    const uint32_t tiles = header[HDR_TILES];
                    for (uint32_t w = own_first; w < block.cols; ++w) {
                        scan_tile<true>(tiles + w * get_tile_size(cb_tile_window), w, records + w, own);
                    }
                    *busy = 0;
                }
            }
#if defined(NSF_STEAL_WF)
            const uint32_t rows = take_marks(tile_row_stage);
            rewrite_rows(rows & live_mask(live), g, tile_row_stage);
#else
            take_marks(tile_row_stage);
            row_issue::write_rows(
                output, first_page, live, segment_offset, segment_bytes, tile_row_stage, Geometry::stage_row_bytes);
#endif
#elif defined(NSF_WRITER_MF)
            // Marks first: wait, patch, every row once.
            {
                G6_ZONE("nan_wait_marks");
                cb_wait_front(cb_nan_marks, 1);
            }
            take_marks(tile_row_stage);
            row_issue::write_rows(
                output, first_page, live, segment_offset, segment_bytes, tile_row_stage, Geometry::stage_row_bytes);
#elif defined(NSF_WRITER_AP)
            // Adaptive: one poll before the first row. Marks there and dirty -> patch, every row once; there
            // and clean -> rows, then pop. Not there -> rows go out NSF_AP_CHUNK at a time while the marks are
            // polled; once they arrive the stage is patched, the remaining rows go out patched and only the
            // NaN rows among those already written are written again.
            const uint16_t acked = static_cast<uint16_t>(*get_cb_tiles_acked_ptr(cb_nan_marks));
            auto marks_ready = [&]() __attribute__((always_inline)) -> bool {
                return static_cast<uint16_t>(
                           static_cast<uint16_t>(reg_read((uintptr_t)get_cb_tiles_received_ptr(cb_nan_marks))) -
                           acked) != 0;
            };
            if (marks_ready()) {
                if (marks_dirty()) {
                    take_marks(tile_row_stage);
                    row_issue::write_rows(
                        output,
                        first_page,
                        live,
                        segment_offset,
                        segment_bytes,
                        tile_row_stage,
                        Geometry::stage_row_bytes);
                } else {
                    row_issue::write_rows(
                        output,
                        first_page,
                        live,
                        segment_offset,
                        segment_bytes,
                        tile_row_stage,
                        Geometry::stage_row_bytes);
                    take_marks(tile_row_stage);  // clean: only pops
                }
                return;
            }
            row_issue::RowStream<std::decay_t<decltype(output)>> rs;
            rs.init(output, first_page, segment_offset, segment_bytes, tile_row_stage, Geometry::stage_row_bytes);
            uint32_t written = 0;
            uint32_t rows = 0;
            bool have = false;
            while (written < live) {
                const uint32_t n = min_u32(NSF_AP_CHUNK, live - written);
                rs.issue(n);
                written += n;
                if (written < live && marks_ready()) {
                    rows = take_marks(tile_row_stage);
                    have = true;
                    break;
                }
            }
            const uint32_t before = written;
            if (have) {
                rs.issue(live - written);
            } else {
                G6_ZONE("nan_wait_marks");
                cb_wait_front(cb_nan_marks, 1);
                rows = take_marks(tile_row_stage);
            }
            rewrite_rows(rows & live_mask(before), g, tile_row_stage);
#else
#if defined(NSF_WRITER_AD)
            // Adaptive (simple): marks there and dirty -> patch, every row once; else write first.
            // NSF_AD_PREV: look only after a tile-row that held a NaN (clean data never pays for the look).
#if defined(NSF_AD_PREV)
            if (prev_dirty && cb_pages_available_at_front(cb_nan_marks, 1)) {
#else
            if (cb_pages_available_at_front(cb_nan_marks, 1)) {
#endif
                if (marks_dirty()) {
                    take_marks(tile_row_stage);
                    row_issue::write_rows(
                        output,
                        first_page,
                        live,
                        segment_offset,
                        segment_bytes,
                        tile_row_stage,
                        Geometry::stage_row_bytes);
                    return;
                }
                row_issue::write_rows(
                    output, first_page, live, segment_offset, segment_bytes, tile_row_stage, Geometry::stage_row_bytes);
                cb_pop_front(cb_nan_marks, 1);
                prev_dirty = false;
#if defined(NSF_SPLIT)
                first_tile_row = false;
#endif
                return;
            }
#endif
            // Write first (the op's current protocol): rows go out unpatched, then the marks are checked and the
            // NaN rows written again.
            row_issue::write_rows(
                output, first_page, live, segment_offset, segment_bytes, tile_row_stage, Geometry::stage_row_bytes);
            {
                G6_ZONE("nan_wait_marks");
                cb_wait_front(cb_nan_marks, 1);
            }
            const uint32_t rows = take_marks(tile_row_stage);
            rewrite_rows(rows & live_mask(live), g, tile_row_stage);
#endif
        };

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
                if constexpr (patch_bfp8_nans) {
                    store_tile_row_bfp8(i);
                } else {
                    row_issue::write_rows(
                        output,
                        first_row_page_of(g),
                        live_rows_of(g),
                        segment_offset,
                        segment_bytes,
                        stage + i * Geometry::stage_tile_row_bytes,
                        Geometry::stage_row_bytes);
                }
            }
            {
                G6_ZONE_SUM1("row_block_writes_flushed");
                noc_async_writes_flushed();
            }
        }
#if defined(NSF_WRITER_DF)
        if constexpr (patch_bfp8_nans) {
            if (held_pages != 0) {
                // The held previous block and this one: settle both (one barrier), pop both.
                df_resolve(pend_n);
                noc_async_writes_flushed();
                cb_wait_front(cb_row_block, held_pages + block_pages);
                // One pop per block: a pop may end on the ring's limit but never cross it.
                cb_pop_front(cb_row_block, held_pages);
                cb_pop_front(cb_row_block, block_pages);
                held_pages = 0;
                continue;
            }
            if (pend_patched < pend_n) {
                // Marks still out: hold this block while the next one's rows go out, if they are ready now.
                CoreBlocks<sharded> peek = blocks;
                Block next_block;
                if (peek.next(next_block) &&
                    cb_pages_available_at_front(cb_row_block, block_pages + Geometry::block_cols_tiles)) {
                    held_pages = block_pages;
                    continue;
                }
            }
            df_resolve(pend_n);
            noc_async_writes_flushed();
        }
#endif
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

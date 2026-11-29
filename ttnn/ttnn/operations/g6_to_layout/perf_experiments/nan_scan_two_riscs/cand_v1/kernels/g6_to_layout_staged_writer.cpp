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
// nan_scan_two_riscs experiment: a bfloat8_b input's NaN scan is split between NCRISC and BRISC
// (g6_to_layout_bfp8_nan_marks.hpp); by default (patch-before-write) the writer stores the host's NaN over
// tile-row i's NaN datums in the stage before its rows are issued; NAN_WPR keeps the protocol below.
// Former protocol (NAN_WPR): the NaN marks never gate a write. Tile-row i's cb_nan_marks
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

#include "api/dataflow/dataflow_api.h"
#include "g6_to_layout_zones.hpp"
#include "g6_to_layout_block_walk.hpp"
#include "g6_to_layout_bfp8_nan_marks.hpp"
#include "g6_to_layout_row_issue.hpp"
#include "g6_to_layout_bank_runs.hpp"

using namespace g6_to_layout;

// BRISC's own share of a tile-row's NaN datums (local memory).
uint32_t brisc_nan_list[BRISC_NAN_LIST_CAP];

void kernel_main() {
    constexpr uint32_t cb_row_block = get_compile_time_arg_val(Geometry::next_ct_arg + 0);
    constexpr bool sharded = get_compile_time_arg_val(Geometry::next_ct_arg + 1) != 0;
    constexpr bool patch_bfp8_nans = get_compile_time_arg_val(Geometry::next_ct_arg + 2) != 0;
    constexpr uint32_t cb_nan_marks = get_compile_time_arg_val(Geometry::next_ct_arg + 3);
    constexpr uint32_t run_slots = get_compile_time_arg_val(Geometry::next_ct_arg + 4);
    constexpr auto output_args = TensorAccessorArgs<Geometry::next_ct_arg + 5>();
    static_assert(run_slots <= 1 || !patch_bfp8_nans, "bank runs are R1 (bf16) only");
    // cb_tile_window's index (CB_TILE_WINDOW in the program descriptor): BRISC reads the resident shard of
    // R4 for its share of the NaN scan (on R3 the token page carries the block's tile address).
    constexpr uint32_t cb_tile_window = 0;

    const uint32_t output_addr = get_common_arg_val<uint32_t>(0);
    const auto output = TensorAccessor(output_args, output_addr);

    G6_ZONE("g6_staged_writer");
    CoreBlocks<sharded> blocks;
    Block block;
    uint32_t bi = 0;
    uint32_t shard_tiles = 0;
    if constexpr (patch_bfp8_nans && sharded) {
        shard_tiles = get_read_ptr(cb_tile_window);
        // The shard was written by the host, not through this RISC's cache.
        l1_fence();
    }
    while (blocks.next(block)) {
        const uint32_t block_pages = moved_tile_rows<sharded>(block) * Geometry::block_cols_tiles;
        const uint32_t segment_offset = block.col * TILE_ROW_BYTES;
        const uint32_t segment_bytes = row_segment_bytes(block);
        const uint32_t stage = get_read_ptr(cb_row_block);

        // bfp8: the block's token page (interleaved, a block BRISC shares) precedes its record pages.
        uint32_t marks_base = 0;
        uint32_t tiles = 0;
        uint32_t token_page = 0;
        bool dynamic = false;
        // BRISC reads this block's tiles only if they are resident (sharded) or announced by a token page.
        bool tiles_known = sharded;
        if constexpr (patch_bfp8_nans) {
            const uint32_t marks_page_bytes = get_local_cb_interface(cb_nan_marks).fifo_page_size;
            if constexpr (sharded) {
                tiles = shard_tiles;
                shard_tiles += block.rows * Geometry::block_cols_tiles * BFP8_TILE_BYTES;
            } else if (token_block(bi, marks_page_bytes, block.cols)) {
                G6_ZONE("wait_token");
                cb_wait_front(cb_nan_marks, 1);
                l1_fence();
                token_page = get_read_ptr(cb_nan_marks);
                tiles = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(token_page)[1];
                marks_base = 1;
                tiles_known = true;
                dynamic = dynamic_split(marks_page_bytes);
            }
        }
        // BRISC's share of tile-row i: tiles [br_lo, cols), listed in brisc_nan_list (br_count entries) unless
        // the list overflowed (br_fits false: rescanned from the tiles at patch time).
        // Record pages of this block already popped (tile-rows 0 .. marks_popped - 1): a record is popped as soon
        // as its tile-row is patched, unless the token is still held in front of it.
        uint32_t marks_popped = 0;
        auto pop_records = [&](uint32_t i) __attribute__((always_inline)) {
            if (marks_base == 0) {
                cb_pop_front(cb_nan_marks, i + 1 - marks_popped);
                marks_popped = i + 1;
            }
        };
        uint32_t br_lo = 0;
        uint32_t br_count = 0;
        bool br_fits = true;
        bool br_overflow_any = false;
        // The token is popped as soon as BRISC is done reading the block's tiles (after the last tile-row's
        // claims, unless a list overflowed: the patch then rescans tiles): the reader's slot-reuse guard waits
        // only for that pop.
        auto release_token = [&](uint32_t i) __attribute__((always_inline)) {
            br_overflow_any |= !br_fits;
            if (marks_base == 1 && i + 1 == block.rows && !br_overflow_any) {
                cb_pop_front(cb_nan_marks, 1);
                marks_base = 0;
            }
        };
        LocalNanList br_list{brisc_nan_list};
        // Static split: BRISC's share, scanned before its untilize lands.
        auto brisc_scan = [&](uint32_t i) __attribute__((always_inline)) {
            br_lo = block.cols;
            br_count = 0;
            br_fits = true;
            br_list.count = 0;
            if (dynamic) {
                return;
            }
            if (tiles_known && brisc_shares(bi, i)) {
                br_lo = nc_share_tiles(block.cols);
                if (br_lo < block.cols) {
                    G6_ZONE("brisc_scan");
                    br_fits = scan_tiles_local(
                        tiles + i * Geometry::block_cols_tiles * BFP8_TILE_BYTES, br_lo, block.cols, br_list);
                    br_count = br_list.count;
                }
            }
        };
        // Dynamic split: claims and scans tile-row i's next tile from the back; false once BRISC met NCRISC.
        auto brisc_claim = [&](uint32_t i) __attribute__((always_inline)) -> bool {
            if (!dynamic || br_lo == 0) {
                return false;
            }
            auto claims = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(token_page) + TOKEN_CLAIMS_WORD + 2 * i;
            const uint32_t j = br_lo - 1;
            if (claims[0] > j) {
                return false;
            }
            claims[1] = j;
            l1_fence();
            if (claims[0] > j) {
                return false;  // NCRISC claimed it too: it scans it
            }
            br_lo = j;
            // After an overflow the claims go on unscanned ([br_lo, cols) is rescanned at patch time).
            if (br_fits) {
                br_fits = scan_tiles_local(tiles + i * Geometry::block_cols_tiles * BFP8_TILE_BYTES, j, j + 1, br_list);
                br_count = br_list.count;
            }
            return true;
        };
        // Patches tile-row i's NaN datums (NCRISC's record page + BRISC's list) into the stage; returns the rows
        // touched, 0 when the tile-row holds none.
        auto patch_marks = [&](uint32_t i) __attribute__((always_inline)) -> uint32_t {
            {
                G6_ZONE("wait_marks");
                cb_wait_front(cb_nan_marks, marks_base + i - marks_popped + 1);
            }
            // The marks were stored by the reader's RISC; this one may hold stale lines of the page.
            l1_fence();
            const uint32_t page = cb_front_page(cb_nan_marks, marks_base + i - marks_popped);
            const uint32_t nc_count = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page)[0];
            if ((nc_count | br_count) == 0 && br_fits) {
                return 0;
            }
            return patch_tile_row_marks(
                page, brisc_nan_list, br_count, br_fits, br_lo, block.cols, stage + i * Geometry::stage_tile_row_bytes);
        };
        // NAN_WPR: tile-row i's rows are already on the wire, unpatched; rewrite those holding a NaN.
        auto rewrite_rows = [&](uint32_t i, uint32_t rows) __attribute__((noinline)) {
            const uint32_t g = block.tile_row + i;
            const uint32_t live_rows = live_rows_of(g);
            if (live_rows < TILE_HW) {
                // A padding row's page belongs to another row (or to no row).
                rows &= (1u << live_rows) - 1;
            }
            const uint32_t tile_row_stage = stage + i * Geometry::stage_tile_row_bytes;
            const uint32_t first_page = first_row_page_of(g);
            while (rows != 0) {
                const uint32_t r = __builtin_ctz(rows);
                rows &= rows - 1;
                noc_async_write(
                    tile_row_stage + r * Geometry::stage_row_bytes,
                    output.get_noc_addr(first_page + r, segment_offset),
                    segment_bytes);
            }
        };

        // Dynamic split, before tile-row i's rows go out: claims while its untilize is still running (NAN_WPR:
        // the rows then leave unpatched) or until BRISC meets NCRISC (patch before write).
        auto brisc_claims_before_write = [&](uint32_t i) __attribute__((always_inline)) {
            if (!dynamic) {
                return;
            }
            G6_ZONE("brisc_claims");
#if defined(NAN_WPR)
            while (!cb_pages_available_at_front(cb_row_block, (i + 1) * Geometry::block_cols_tiles) && brisc_claim(i)) {
            }
#else
            while (brisc_claim(i)) {
            }
#endif
        };
        // BRISC's scanning of tile-row i is over: phase B (NAN_WPR) is after its rows are issued.
        auto scan_done = [&](uint32_t i) __attribute__((always_inline)) {
#if defined(NAN_WPR)
            while (brisc_claim(i)) {
            }
#endif
            release_token(i);
        };
        if constexpr (patch_bfp8_nans) {
            brisc_scan(0);
            brisc_claims_before_write(0);
#if !defined(NAN_WPR)
            scan_done(0);
#endif
        }
        {
            G6_ZONE("wait_row_block");
            cb_wait_front(cb_row_block, Geometry::block_cols_tiles);
        }
        {
            G6_ZONE("store_block");
            for (uint32_t i = 0; i < block.rows; ++i) {
                if (i > 0) {
                    if constexpr (patch_bfp8_nans) {
                        brisc_scan(i);
                        brisc_claims_before_write(i);
#if !defined(NAN_WPR)
                        scan_done(i);
#endif
                    }
                    cb_wait_front(cb_row_block, (i + 1) * Geometry::block_cols_tiles);
                }
#if !defined(NAN_WPR)
                if constexpr (patch_bfp8_nans) {
                    patch_marks(i);
                    pop_records(i);
                }
#endif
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
                row_issue::write_rows(
                    output,
                    first_row_page_of(g),
                    live_rows_of(g),
                    segment_offset,
                    segment_bytes,
                    stage + i * Geometry::stage_tile_row_bytes,
                    Geometry::stage_row_bytes);
#if defined(NAN_WPR)
                if constexpr (patch_bfp8_nans) {
                    // Dynamic split: the rest of the tile-row's claims while the rows drain.
                    scan_done(i);
                    // Peek first: the stage is patched only after the rows' first writes have landed.
                    cb_wait_front(cb_nan_marks, marks_base + i - marks_popped + 1);
                    l1_fence();
                    const uint32_t page = cb_front_page(cb_nan_marks, marks_base + i - marks_popped);
                    if ((reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page)[0] | br_count) != 0 || !br_fits) {
                        noc_async_write_barrier();
                        rewrite_rows(i, patch_marks(i));
                    }
                    pop_records(i);
                }
#endif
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
            // Done with the block's tiles: the reader may now refill their slots.
            if (marks_base + block.rows > marks_popped) {
                cb_pop_front(cb_nan_marks, marks_base + block.rows - marks_popped);
            }
        }
        ++bi;
    }
    {
        G6_ZONE("final_write_barrier");
        noc_async_write_barrier();
    }
}

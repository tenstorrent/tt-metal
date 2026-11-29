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
// nan_scan_two_riscs experiment (g6_to_layout_bfp8_nan_marks.hpp): BRISC also scans. Before tile-row i's
// untilize lands it watches cb_nan_marks for a token (the reader's help request for a tile-row with a 0xFF
// group) and claims that tile-row's tiles from the back; it claims again after the rows are issued. On a
// sharded input it scans the back half of the core's first tile-row from the resident shard.
// A bfloat8_b input (patch_bfp8_nans): the NaN marks never gate a write (NAN_PBW: they do). Tile-row i's cb_nan_marks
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

// BRISC's own NaN list for one tile-row (local data); only where BRISC scans (bfp8, sharded or help).
constexpr bool brisc_scans = get_compile_time_arg_val(Geometry::next_ct_arg + 2) != 0 && NAN_HELP &&
                             (get_compile_time_arg_val(Geometry::next_ct_arg + 1) == 0 || R4_SHARE);
uint32_t brisc_nan_list[brisc_scans ? BRISC_NAN_LIST_CAP : 1];

void kernel_main() {
    constexpr uint32_t cb_row_block = get_compile_time_arg_val(Geometry::next_ct_arg + 0);
    constexpr bool sharded = get_compile_time_arg_val(Geometry::next_ct_arg + 1) != 0;
    constexpr bool patch_bfp8_nans = get_compile_time_arg_val(Geometry::next_ct_arg + 2) != 0;
    constexpr uint32_t cb_nan_marks = get_compile_time_arg_val(Geometry::next_ct_arg + 3);
    constexpr uint32_t run_slots = get_compile_time_arg_val(Geometry::next_ct_arg + 4);
    constexpr auto output_args = TensorAccessorArgs<Geometry::next_ct_arg + 5>();
    static_assert(run_slots <= 1 || !patch_bfp8_nans, "bank runs are R1 (bf16) only");
    // cb_tile_window's index (CB_TILE_WINDOW in the program descriptor): on R4 BRISC reads the resident shard.
    constexpr uint32_t cb_tile_window = 0;

    const uint32_t output_addr = get_common_arg_val<uint32_t>(0);
    const auto output = TensorAccessor(output_args, output_addr);

    G6_ZONE("g6_staged_writer");
    CoreBlocks<sharded> blocks;
    Block block;
    // R4: the resident shard's tile-rows, BRISC's share of the core's first one.
    uint32_t shard_tiles = 0;
    bool first_tile_row = true;
    BriscShare share{};
    share.list.entries = brisc_nan_list;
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

        // bfp8: tile-row i's share of the scan (BRISC side) and its record page.
        auto start_tile_row = [&](uint32_t i) __attribute__((always_inline)) {
            if constexpr (brisc_scans) {
                share.reset();
            }
            if constexpr (sharded) {
                if (first_tile_row && NAN_HELP && R4_SHARE) {
                    G6_ZONE("brisc_scan");
                    share.row_tiles = shard_tiles + i * Geometry::block_cols_tiles * BFP8_TILE_BYTES;
                    share.br_lo = block.cols / 2;
                    share.br_hi = block.cols;
                    share.br_fits = scan_tiles(share.row_tiles, share.br_lo, share.br_hi, share.list);
                    share.br_count = share.list.count;
                }
                first_tile_row = false;
            }
        };
        // While tile-row i's untilize is running: watch cb_nan_marks for a token (the reader's help request).
        auto help_before = [&](uint32_t i) __attribute__((always_inline)) {
            if constexpr (!sharded && NAN_HELP) {
                const uint32_t pages = (i + 1) * Geometry::block_cols_tiles;
#if defined(NAN_PBW)
                cb_wait_front(cb_nan_marks, 1);
                l1_fence();
                const uint32_t front = get_read_ptr(cb_nan_marks);
                if (reinterpret_cast<volatile tt_l1_ptr uint32_t*>(front)[token::TAG] == NAN_TOKEN_TAG) {
                    share.take(front, block.cols);
                    share.claim_all();
                }
#else
                while (!cb_pages_available_at_front(cb_row_block, pages)) {
                    if (cb_pages_available_at_front(cb_nan_marks, 1)) {
                        l1_fence();
                        const uint32_t front = get_read_ptr(cb_nan_marks);
                        if (reinterpret_cast<volatile tt_l1_ptr uint32_t*>(front)[token::TAG] == NAN_TOKEN_TAG) {
                            share.take(front, block.cols);
                            share.claim_until(cb_row_block, pages);
                        }
                        break;
                    }
                }
#endif
            }
        };
        // Returns tile-row i's record page once BRISC is done with the tile-row's tiles (a token at the front:
        // the rest of its claims, then the token goes unless BRISC's list overflowed).
        auto tile_row_record = [&]() __attribute__((always_inline)) -> uint32_t {
            cb_wait_front(cb_nan_marks, 1);
            // The marks were stored by the reader's RISC; this one may hold stale lines of the page. (The former
            // writer's fence, without a compiler memory clobber: one reads only volatile words after it.)
            invalidate_l1_cache();
            uint32_t front = get_read_ptr(cb_nan_marks);
            if constexpr (!sharded && NAN_HELP) {
                if (reinterpret_cast<volatile tt_l1_ptr uint32_t*>(front)[token::TAG] == NAN_TOKEN_TAG) {
                    if (share.tok == 0) {
                        share.take(front, block.cols);
                    }
                    share.claim_all();
                    uint32_t idx = 1;
                    if (share.br_fits) {
                        cb_pop_front(cb_nan_marks, 1);
                        share.tok = 0;
                        idx = 0;
                    }
                    cb_wait_front(cb_nan_marks, idx + 1);
                    l1_fence();
                    const auto& cbi = get_local_cb_interface(cb_nan_marks);
                    front = cbi.fifo_rd_ptr + idx * cbi.fifo_page_size;
                    if (front >= cbi.fifo_limit) {
                        front -= cbi.fifo_size;
                    }
                }
            }
            return front;
        };
        auto needs_patch = [&](uint32_t page) __attribute__((always_inline)) -> bool {
            const uint32_t nc_count = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page)[record::COUNT];
            if constexpr (brisc_scans) {
                return (nc_count | share.br_count) != 0 || !share.br_fits;
            } else {
                return nc_count != 0;
            }
        };
        auto patch = [&](uint32_t i, uint32_t page) __attribute__((always_inline)) -> uint32_t {
            return patch_tile_row_marks(
                page,
                brisc_nan_list,
                share.br_count,
                share.br_fits,
                share.row_tiles,
                share.br_lo,
                share.br_hi,
                stage + i * Geometry::stage_tile_row_bytes);
        };
        auto pop_tile_row_pages = [&]() __attribute__((always_inline)) {
            if constexpr (!sharded && NAN_HELP) {
                cb_pop_front(cb_nan_marks, share.tok != 0 ? 2 : 1);
            } else {
                cb_pop_front(cb_nan_marks, 1);
            }
        };
        // Tile-row i's rows are already on the wire, unpatched: barrier, patch, rewrite the live rows holding a NaN.
        auto patch_and_rewrite = [&](uint32_t i, uint32_t page) __attribute__((noinline, cold)) {
            noc_async_write_barrier();
            uint32_t rows = patch(i, page);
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
        auto bfp8_before_rows = [&](uint32_t i) __attribute__((always_inline)) {
            start_tile_row(i);
            help_before(i);
        };
        auto bfp8_after_wait = [&](uint32_t i) __attribute__((always_inline)) {
#if defined(NAN_PBW)
            const uint32_t page = tile_row_record();
            if (needs_patch(page)) {
                patch(i, page);
            }
            pop_tile_row_pages();
#endif
        };
        auto bfp8_after_rows = [&](uint32_t i) __attribute__((always_inline)) {
#if !defined(NAN_PBW)
            const uint32_t page = tile_row_record();
            if (needs_patch(page)) {
                patch_and_rewrite(i, page);
            }
            pop_tile_row_pages();
#endif
        };

        if constexpr (patch_bfp8_nans) {
            bfp8_before_rows(0);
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
                        bfp8_before_rows(i);
                    }
                    cb_wait_front(cb_row_block, (i + 1) * Geometry::block_cols_tiles);
                }
                if constexpr (patch_bfp8_nans) {
                    bfp8_after_wait(i);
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
                row_issue::write_rows(
                    output,
                    first_row_page_of(g),
                    live_rows_of(g),
                    segment_offset,
                    segment_bytes,
                    stage + i * Geometry::stage_tile_row_bytes,
                    Geometry::stage_row_bytes);
                if constexpr (patch_bfp8_nans) {
                    bfp8_after_rows(i);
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
        if constexpr (patch_bfp8_nans && sharded) {
            shard_tiles += block.rows * Geometry::block_cols_tiles * BFP8_TILE_BYTES;
        }
    }
    {
        G6_ZONE("final_write_barrier");
        noc_async_write_barrier();
    }
}

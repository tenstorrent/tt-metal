// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Tile reader (NCRISC / NoC0) of the untilize regimes: load_block.
//
// R1 (bf16) and R3 (bfp8), interleaved: per block, one reserve of the nominal block's tile pages in
// cb_tile_window, the block's live tiles read to their block slot (tile-row i, column j -> page
// i * block_cols_tiles + j, the order the untilize consumes), one read barrier, one push.
//   bf16: only each tile's live face-row prefixes are read (adjacent whole faces merged, so an
//   interior tile is one 2048-B read). The slot's other bytes are stale and untilize into stage bytes
//   the writer never writes (rows >= live_rows, bytes past 2 * W).
//   bfp8: the unpacker consumes whole tiles (shared exponents + datums), so a tile is read whole.
// R4 (sharded): cb_tile_window is backed on the resident shard, so the block is already in place;
// the reader publishes the shard's live tile-rows at once. No NoC traffic.
// bfp8 only: once a block's tiles are in place, the reader marks its NaN datums on cb_nan_marks, one
// page per live tile-row pushed as soon as that tile-row is scanned (g6_to_layout_bfp8_nan_marks.hpp).
// The scan reads the tiles after they are pushed: the consumer only reads them, and their slots are not
// refilled before the next reserve. Interleaved bfp8: block k + 1's reads are issued (when the window has
// room) before block k is scanned, and block k + 1 is pushed from between the scan's tiles as soon as its
// reads have landed, so the untilize of k + 1 never waits for the scan of k (Perf 4, nan_scan_fast: on
// c29s the 2-block cores' second untilize ended ~1,500 cycles earlier).
// Zones (G6_STAGE_ZONES builds only): per interleaved block, the reserve wait and the block's reads each
// have a zone; the read barrier inside is a sum zone (TT_METAL_PROFILER_SUM). Every block's NaN scan
// has a zone.

#include "api/dataflow/dataflow_api.h"
#include "g6_to_layout_zones.hpp"
#include "g6_to_layout_block_walk.hpp"
#include "g6_to_layout_bfp8_nan_marks.hpp"
#include "g6_to_layout_nan_split.hpp"
#include "g6_to_layout_row_issue.hpp"

using namespace g6_to_layout;

namespace {

// Live face-row prefixes of one bf16 tile into a 2048-B slot at the same face offsets; adjacent whole
// faces are merged into one read.
FORCE_INLINE void read_live_tile(uint64_t src, uint32_t dst, uint32_t live_rows, uint32_t live_cols) {
    const uint32_t top_rows = min_u32(live_rows, FACE_HW);
    const uint32_t bottom_rows = live_rows - top_rows;
    if (live_cols > FACE_HW) {
        if (bottom_rows == FACE_HW) {
            noc_async_read(src, dst, TILE_BYTES);
        } else if (bottom_rows > 0) {
            noc_async_read(src, dst, 2 * FACE_BYTES + bottom_rows * FACE_ROW_BYTES);
            noc_async_read(src + 3 * FACE_BYTES, dst + 3 * FACE_BYTES, bottom_rows * FACE_ROW_BYTES);
        } else if (top_rows == FACE_HW) {
            noc_async_read(src, dst, 2 * FACE_BYTES);
        } else {
            noc_async_read(src, dst, top_rows * FACE_ROW_BYTES);
            noc_async_read(src + FACE_BYTES, dst + FACE_BYTES, top_rows * FACE_ROW_BYTES);
        }
    } else {
        noc_async_read(src, dst, top_rows * FACE_ROW_BYTES);
        if (bottom_rows > 0) {
            noc_async_read(src + 2 * FACE_BYTES, dst + 2 * FACE_BYTES, bottom_rows * FACE_ROW_BYTES);
        }
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_tile_window = get_compile_time_arg_val(Geometry::next_ct_arg + 0);
    constexpr bool sharded = get_compile_time_arg_val(Geometry::next_ct_arg + 1) != 0;
    constexpr bool bfp8 = get_compile_time_arg_val(Geometry::next_ct_arg + 2) != 0;
    constexpr uint32_t cb_nan_marks = get_compile_time_arg_val(Geometry::next_ct_arg + 3);
    constexpr auto input_args = TensorAccessorArgs<Geometry::next_ct_arg + 4>();
    // TRISC_0's marks pages, folded into this RISC's (g6_to_layout_nan_split.hpp).
    constexpr uint32_t cb_nan_marks_t = get_compile_time_arg_val(input_args.next_compile_time_args_offset());
    // r1_reader_shares_writes: 32nds of each live tile-row of the core's last block written by this RISC.
    constexpr uint32_t share_32nds = get_compile_time_arg_val(input_args.next_compile_time_args_offset() + 1);
    constexpr uint32_t cb_row_block = get_compile_time_arg_val(input_args.next_compile_time_args_offset() + 2);
    constexpr uint32_t run_slots = get_compile_time_arg_val(input_args.next_compile_time_args_offset() + 3);
    constexpr auto output_args = TensorAccessorArgs<input_args.next_compile_time_args_offset() + 4>();
    // The row CB's received count before compute's first push (compute needs this RISC's first push).
    const uint16_t rows_received0 = (uint16_t)reg_read((uintptr_t)get_cb_tiles_received_ptr(cb_row_block));

    G6_ZONE("g6_tile_reader");
    const uint32_t tile_bytes = get_tile_size(cb_tile_window);
    CoreBlocks<sharded> blocks;
    Block block;

    NanSplit split;
    if constexpr (bfp8) {
        split.init<sharded>();
    }
    auto mark_nans_of = [&](const Block& blk, uint32_t tiles, auto poll) __attribute__((always_inline)) {
        G6_ZONE("mark_block_nans");
        // The tiles landed through the NoC (or the host): no stale line before the scan's plain loads.
        invalidate_l1_cache();
        uint32_t row_tiles = tiles;
        for (uint32_t i = 0; i < blk.rows; ++i) {
            cb_reserve_back(cb_nan_marks, 1);
            MarksOut out;
            out.init(get_write_ptr(cb_nan_marks));
            const uint32_t s = split.next(blk.cols);
            mark_tile_row_nans(row_tiles, s, tile_bytes, out, poll);
            if (s < blk.cols) {
                // Only in the core's last block, after its last push: TRISC_0 is past its untilize.
                cb_wait_front(cb_nan_marks_t, 1);
                invalidate_l1_cache();
                merge_trisc_marks(
                    out.page,
                    out.list,
                    out.rows,
                    out.overflow,
                    get_read_ptr(cb_nan_marks_t),
                    row_tiles,
                    blk.cols,
                    tile_bytes);
                cb_pop_front(cb_nan_marks_t, 1);
            }
            cb_push_back(cb_nan_marks, 1);
            row_tiles += Geometry::block_cols_tiles * tile_bytes;
        }
    };
    auto mark_nans = [&](uint32_t tiles) __attribute__((always_inline)) { mark_nans_of(block, tiles, NoPoll{}); };

    if constexpr (sharded) {
        uint32_t live_tiles = 0;
        while (blocks.next(block)) {
            live_tiles += moved_tile_rows<sharded>(block) * Geometry::block_cols_tiles;
        }
        if (live_tiles == 0) {
            return;
        }
        uint32_t tiles = get_write_ptr(cb_tile_window);
        cb_push_back(cb_tile_window, live_tiles);
        // The shard was written by the host, not through this RISC's cache.
        invalidate_l1_cache();
        CoreBlocks<sharded> mark_blocks;
        while (mark_blocks.next(block)) {
            mark_nans(tiles);
            tiles += moved_tile_rows<sharded>(block) * Geometry::block_cols_tiles * tile_bytes;
        }
        return;
    }

    const uint32_t input_addr = get_common_arg_val<uint32_t>(0);
    const auto input = TensorAccessor(input_args, input_addr, tile_bytes);
    if constexpr (bfp8) {
        // Block k + 1's reads go out before block k is scanned (read ahead only when the window has room
        // now, so the scan never stalls behind compute); block k + 1 is pushed from between the scan's
        // tiles once its reads have landed (the poll reads only this RISC's counters and the NIU's).
        auto issue_reads = [&](const Block& blk, uint32_t tiles) __attribute__((always_inline)) {
            G6_ZONE("load_block");
            uint32_t row_slot = tiles;
            for (uint32_t i = 0; i < blk.rows; ++i) {
                uint32_t page = (blk.tile_row + i) * Geometry::tensor_cols_tiles + blk.col;
                uint32_t slot = row_slot;
                for (uint32_t j = 0; j < blk.cols; ++j) {
                    noc_async_read(input.get_noc_addr(page), slot, tile_bytes);
                    ++page;
                    slot += tile_bytes;
                }
                row_slot += Geometry::block_cols_tiles * tile_bytes;
            }
        };
        constexpr uint32_t block_pages = Geometry::block_rows_tiles * Geometry::block_cols_tiles;
        if (!blocks.next(block)) {
            return;
        }
        {
            G6_ZONE("reserve_tile_window");
            cb_reserve_back(cb_tile_window, block_pages);
        }
        uint32_t tiles = get_write_ptr(cb_tile_window);
        issue_reads(block, tiles);
        bool already_pushed = false;
        while (true) {
            if (!already_pushed) {
                {
                    G6_ZONE_SUM1("tile_window_read_barrier");
                    noc_async_read_barrier();
                }
                cb_push_back(cb_tile_window, block_pages);
            }
            const Block cur = block;
            const uint32_t cur_tiles = tiles;
            const bool more = blocks.next(block);
            bool issued = false;
            if (more && cb_pages_reservable_at_back(cb_tile_window, block_pages)) {
                cb_reserve_back(cb_tile_window, block_pages);
                tiles = get_write_ptr(cb_tile_window);
                issue_reads(block, tiles);
                issued = true;
            }
            bool pushed = false;
            auto poll = [&]() __attribute__((always_inline)) {
                if (issued && !pushed && ncrisc_noc_reads_flushed(noc_index)) {
                    cb_push_back(cb_tile_window, block_pages);
                    pushed = true;
                }
            };
            mark_nans_of(cur, cur_tiles, poll);
            if (!more) {
                break;
            }
            if (!issued) {
                {
                    G6_ZONE("reserve_tile_window");
                    cb_reserve_back(cb_tile_window, block_pages);
                }
                tiles = get_write_ptr(cb_tile_window);
                issue_reads(block, tiles);
            }
            already_pushed = pushed;
        }
        return;
    }
    while (blocks.next(block)) {
        const uint32_t block_pages = moved_tile_rows<sharded>(block) * Geometry::block_cols_tiles;
        {
            G6_ZONE("reserve_tile_window");
            cb_reserve_back(cb_tile_window, block_pages);
        }
        const uint32_t tiles = get_write_ptr(cb_tile_window);
        {
            G6_ZONE("load_block");
            uint32_t row_slot = tiles;
            for (uint32_t i = 0; i < block.rows; ++i) {
                uint32_t page = (block.tile_row + i) * Geometry::tensor_cols_tiles + block.col;
                uint32_t slot = row_slot;
                const uint32_t live_rows = live_rows_of(block.tile_row + i);
                for (uint32_t j = 0; j < block.cols; ++j) {
                    if constexpr (bfp8) {
                        noc_async_read(input.get_noc_addr(page), slot, tile_bytes);
                    } else {
                        read_live_tile(input.get_noc_addr(page), slot, live_rows, live_cols_of(block.col + j));
                    }
                    ++page;
                    slot += tile_bytes;
                }
                row_slot += Geometry::block_cols_tiles * tile_bytes;
            }
            {
                G6_ZONE_SUM1("tile_window_read_barrier");
                noc_async_read_barrier();
            }
        }
        cb_push_back(cb_tile_window, block_pages);
        if constexpr (bfp8) {
            mark_nans(tiles);
        }
    }
    if constexpr (share_32nds > 0 && !bfp8) {
        // r1_reader_shares_writes: once this RISC's reads are done it writes the tail rows of each tile-row
        // of the core's last block on its own NoC, while the writer (other NoC) writes the head rows.
        // The last block's stage is never refilled, so no pop handshake: the writer pops its block as before.
        CoreBlocks<sharded> walk;
        Block b, last;
        uint32_t pages_before = 0, prev_pages = 0, n = 0;
        while (walk.next(b)) {
            pages_before += prev_pages;
            prev_pages = moved_tile_rows<sharded>(b) * Geometry::block_cols_tiles;
            last = b;
            ++n;
        }
        if (n == 0) {
            return;
        }
        if constexpr (run_slots > 1) {
            if (last.cols == Geometry::tensor_cols_tiles) {
                return;  // bank-run block: the writer keeps it whole
            }
        }
        const auto& cbi = get_local_cb_interface(cb_row_block);
        uint32_t stage = get_read_ptr(cb_row_block) + pages_before * cbi.fifo_page_size;
        while (stage >= cbi.fifo_limit) {
            stage -= cbi.fifo_size;
        }
        const auto output = TensorAccessor(output_args, get_common_arg_val<uint32_t>(1));
        const uint32_t segment_offset = last.col * TILE_ROW_BYTES;
        const uint32_t segment_bytes = row_segment_bytes(last);
        const uintptr_t received_ptr = (uintptr_t)get_cb_tiles_received_ptr(cb_row_block);
        for (uint32_t i = 0; i < last.rows; ++i) {
            const uint32_t g = last.tile_row + i;
            const uint32_t live = live_rows_of(g);
            const uint32_t mine = live * share_32nds / 32;
            if (mine == 0) {
                continue;
            }
            const uint16_t target = (uint16_t)(rows_received0 + pages_before + (i + 1) * Geometry::block_cols_tiles);
            while ((int16_t)((uint16_t)reg_read(received_ptr) - target) < 0) {
            }
            row_issue::write_rows(
                output,
                first_row_page_of(g) + live - mine,
                mine,
                segment_offset,
                segment_bytes,
                stage + i * Geometry::stage_tile_row_bytes + (live - mine) * Geometry::stage_row_bytes,
                Geometry::stage_row_bytes);
        }
        noc_async_write_barrier();
    }
}

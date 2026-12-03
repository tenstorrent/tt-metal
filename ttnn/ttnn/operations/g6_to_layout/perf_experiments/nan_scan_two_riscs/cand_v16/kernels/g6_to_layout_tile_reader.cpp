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
// bfp8 only (perf experiment nan_scan_two_riscs, g6_to_layout_bfp8_nan_marks.hpp): once a block's tiles are
// in place, each live tile-row gets one OR-reduce over its exponent words; a clean one costs one record page
// (count 0). A tile-row with a 0xFF group (interleaved) first gets a token page: BRISC then claims its tiles
// from the back while this RISC claims from the front. Read-ahead: block b + 1's reads are issued before block
// b's scan. Slot reuse: before reading block b into block b - 2's slots, the reader waits (cb_reserve_back on
// cb_nan_marks) until BRISC has popped block b - 2's last token (all its pages if this RISC's list overflowed,
// as BRISC then rescans its tiles at patch time); a block without a token needs no wait.
// Zones (G6_STAGE_ZONES builds only): per interleaved block, the reserve wait and the block's reads each
// have a zone; the read barrier inside is a sum zone (TT_METAL_PROFILER_SUM). Every block's NaN scan
// has a zone.

#include "api/dataflow/dataflow_api.h"
#include "g6_to_layout_zones.hpp"
#include "g6_to_layout_block_walk.hpp"
#include "g6_to_layout_bfp8_nan_marks.hpp"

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

    G6_ZONE("g6_tile_reader");
    const uint32_t tile_bytes = get_tile_size(cb_tile_window);
    CoreBlocks<sharded> blocks;
    Block block;

    // NCRISC's part of the NaN scan of one live tile-row (cols tiles from `row_tiles`). `share`: on a sharded
    // input BRISC scans tiles [cols / 2, cols) of it. Returns bit 0: a token was pushed, bit 1: the list overflowed.
    auto mark_tile_row = [&](uint32_t row_tiles, uint32_t cols, bool share) -> uint32_t {
        G6_ZONE("mark_tile_row_nans");
        const bool shareable = !sharded && NAN_HELP && cols >= 2;
        const uint32_t h = share ? cols / 2 : cols;
        // A shareable tile-row's token goes out at once (BRISC starts claiming as the tile-row lands); each
        // claimer tests its tile's exponents first. Otherwise one OR-reduce decides whether NCRISC scans at all.
        const bool want_help = shareable;
        const uint32_t ff = shareable ? 1u : (tiles_any_ff(row_tiles, h) != 0 ? 1u : 0u);
        uint32_t result = 0;
        uint32_t token_page = 0;
        if (want_help) {
            cb_reserve_back(cb_nan_marks, 1);
            token_page = get_write_ptr(cb_nan_marks);
            auto t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(token_page);
            t[token::TAG] = NAN_TOKEN_TAG;
            t[token::TILES] = row_tiles;
            t[token::NC_CLAIM] = 0;
            t[token::BR_CLAIM] = cols;
            t[token::FF_MASK] = 0xFFFFFFFFu;
            cb_push_back(cb_nan_marks, 1);
            result |= 1;
        }
        cb_reserve_back(cb_nan_marks, 1);
        const uint32_t page = get_write_ptr(cb_nan_marks);
        auto header = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page);
        if (ff == 0) {
            // A clean tile-row: one store (BRISC reads only the count).
            header[record::COUNT] = 0;
            cb_push_back(cb_nan_marks, 1);
            return result;
        }
        const uint32_t cap = (get_local_cb_interface(cb_nan_marks).fifo_page_size - NAN_MARKS_ROW_HEADER_BYTES) / 4;
        NanList list{reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page + NAN_MARKS_ROW_HEADER_BYTES), cap};
        bool fits = true;
        uint32_t end = h;
        if (token_page != 0) {
            // Claims from the front until BRISC's claim; after an overflow the claims go on unscanned (BRISC
            // rescans [0, end) at patch time).
            auto t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(token_page);
            end = 0;
            while (end < cols && t[token::BR_CLAIM] > end) {
                t[token::NC_CLAIM] = end + 1;
                l1_fence();
                if (fits && tiles_any_ff(row_tiles + end * BFP8_TILE_BYTES, 1) != 0) {
                    fits = scan_tiles(row_tiles, end, end + 1, list);
                }
                ++end;
            }
        } else {
            fits = scan_tiles(row_tiles, 0, h, list);
        }
        header[record::COUNT] = fits ? list.count : NAN_LIST_OVERFLOW;
        header[record::TILES] = row_tiles;
        header[record::NC_END] = end;
        cb_push_back(cb_nan_marks, 1);
        return result | (fits ? 0 : 2);
    };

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
        l1_fence();
        CoreBlocks<sharded> mark_blocks;
        bool first = true;
        while (mark_blocks.next(block)) {
            uint32_t row_tiles = tiles;
            for (uint32_t i = 0; i < block.rows; ++i) {
                mark_tile_row(row_tiles, block.cols, first && NAN_HELP);
                first = false;
                row_tiles += Geometry::block_cols_tiles * tile_bytes;
            }
            tiles += moved_tile_rows<sharded>(block) * Geometry::block_cols_tiles * tile_bytes;
        }
        return;
    }

    const uint32_t input_addr = get_common_arg_val<uint32_t>(0);
    const auto input = TensorAccessor(input_args, input_addr, tile_bytes);
    // bfp8: marks pages pushed so far; per block b % 2, the pushed count BRISC must have popped before block
    // b + 2 reuses the block's slots (0: BRISC never reads them).
    uint32_t marks_pushed = 0;
    uint32_t guard_through[2] = {0, 0};
    auto guard_slots = [&](uint32_t b) {
        if (guard_through[b & 1] != 0) {
            const uint32_t marks_pages = get_local_cb_interface(cb_nan_marks).fifo_num_pages;
            cb_reserve_back(cb_nan_marks, marks_pages - (marks_pushed - guard_through[b & 1]));
        }
    };
    // NCRISC's part of the NaN scan of block b (tile-row 0 at `t`), with the slot-reuse bookkeeping.
    auto mark_block = [&](const Block& mb, uint32_t t, uint32_t b) {
        uint32_t token_through = 0;
        bool overflow = false;
        uint32_t row_tiles = t;
        for (uint32_t i = 0; i < mb.rows; ++i) {
            const uint32_t r = mark_tile_row(row_tiles, mb.cols, false);
            marks_pushed += (r & 1) + 1;
            if (r & 1) {
                token_through = marks_pushed - 1;
            }
            overflow |= (r & 2) != 0;
            row_tiles += Geometry::block_cols_tiles * tile_bytes;
        }
        guard_through[b & 1] = overflow ? marks_pushed : token_through;
    };
#if !defined(NAN_NO_READAHEAD)
    if constexpr (bfp8) {
        constexpr uint32_t block_pages = Geometry::block_rows_tiles * Geometry::block_cols_tiles;
        // Guard, reserve and issue the reads of block `nb` (index b); returns its tile address.
        auto issue_block = [&](const Block& nb, uint32_t b) -> uint32_t {
            guard_slots(b);
            {
                G6_ZONE("reserve_tile_window");
                cb_reserve_back(cb_tile_window, block_pages);
            }
            const uint32_t t = get_write_ptr(cb_tile_window);
            G6_ZONE("load_block");
            uint32_t row_slot = t;
            for (uint32_t i = 0; i < nb.rows; ++i) {
                uint32_t page = (nb.tile_row + i) * Geometry::tensor_cols_tiles + nb.col;
                uint32_t slot = row_slot;
                for (uint32_t j = 0; j < nb.cols; ++j) {
                    noc_async_read(input.get_noc_addr(page), slot, tile_bytes);
                    ++page;
                    slot += tile_bytes;
                }
                row_slot += Geometry::block_cols_tiles * tile_bytes;
            }
            return t;
        };
        auto land_block = [&]() {
            {
                G6_ZONE_SUM1("tile_window_read_barrier");
                noc_async_read_barrier();
            }
            cb_push_back(cb_tile_window, block_pages);
        };
        if (!blocks.next(block)) {
            return;
        }
        uint32_t tiles = issue_block(block, 0);
        land_block();
        Block next;
        for (uint32_t b = 0;; ++b) {
            const bool more = blocks.next(next);
            uint32_t next_tiles = 0;
            if (more) {
                next_tiles = issue_block(next, b + 1);
            }
            mark_block(block, tiles, b);
            if (!more) {
                break;
            }
            land_block();
            block = next;
            tiles = next_tiles;
        }
        return;
    }
#endif
    uint32_t bi = 0;
    while (blocks.next(block)) {
        const uint32_t block_pages = moved_tile_rows<sharded>(block) * Geometry::block_cols_tiles;
        if constexpr (bfp8) {
            guard_slots(bi);
        }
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
            mark_block(block, tiles, bi);
        }
        ++bi;
    }
}

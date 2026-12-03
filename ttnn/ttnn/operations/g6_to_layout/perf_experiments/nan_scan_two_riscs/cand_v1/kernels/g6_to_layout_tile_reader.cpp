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
// bfp8 only (perf experiment nan_scan_two_riscs, g6_to_layout_bfp8_nan_marks.hpp): the NaN scan is shared with
// BRISC. Interleaved: after a block's read barrier the reader pushes the block's tiles and a token page (tile
// address + per-tile-row claim words); with read-ahead it then issues block b + 1's reads and scans block b,
// claiming tiles from the front while BRISC claims from the back; its NaN list goes out on one record page per
// tile-row. Slot reuse: before reading block b into block b - 2's slots, the reader reserves cb_nan_marks so
// that every page through block b - 2 has been popped (BRISC pops a block's pages only when it is done with
// its tiles). Sharded: the shard is resident, the reader scans its static share of each tile-row.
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

    // Token page of an interleaved block (reserved by the caller): the block's tile address and, for the
    // dynamic split, each tile-row's claims initialized to "nothing claimed". Returns the page address.
    auto push_token = [&](uint32_t t, uint32_t cols) -> uint32_t {
        const uint32_t page = get_write_ptr(cb_nan_marks);
        auto w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page);
        w[1] = t;
        if (dynamic_split(get_local_cb_interface(cb_nan_marks).fifo_page_size)) {
            for (uint32_t i = 0; i < Geometry::block_rows_tiles; ++i) {
                w[TOKEN_CLAIMS_WORD + 2 * i] = 0;
                w[TOKEN_CLAIMS_WORD + 2 * i + 1] = cols;
            }
        }
        cb_push_back(cb_nan_marks, 1);
        return page;
    };

    // NCRISC's share of the NaN scan of block `bi` (tile-row 0 at `tiles`): one cb_nan_marks record page per
    // live tile-row. Returns true when BRISC will read the block's tiles after this (an overflowed list).
    auto mark_nans = [&](const Block& block, uint32_t tiles, uint32_t bi, uint32_t token_page) -> bool {
        G6_ZONE("mark_block_nans");
        const uint32_t page_bytes = get_local_cb_interface(cb_nan_marks).fifo_page_size;
        const uint32_t cap = (page_bytes - NAN_MARKS_ROW_HEADER_BYTES) / 4;
        const bool dynamic = !sharded && dynamic_split(page_bytes);
        bool overflow = false;
        uint32_t row_tiles = tiles;
        for (uint32_t i = 0; i < block.rows; ++i) {
            cb_reserve_back(cb_nan_marks, 1);
            const uint32_t page = get_write_ptr(cb_nan_marks);
            auto header = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page);
            NanList list{reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page + NAN_MARKS_ROW_HEADER_BYTES), cap};
            bool fits = true;
            uint32_t h;
            if (token_page != 0 && dynamic && tiles_have_ff(row_tiles, 0, block.cols) == 0) {
                // A clean tile-row: every tile scanned at once.
                auto claims = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(token_page) + TOKEN_CLAIMS_WORD + 2 * i;
                claims[0] = block.cols;
                h = block.cols;
            } else if (token_page != 0 && dynamic) {
                auto claims = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(token_page) + TOKEN_CLAIMS_WORD + 2 * i;
                h = 0;
                // After an overflow the claims go on unscanned (BRISC rescans [0, h) from the tiles).
                while (h < block.cols && claims[1] > h) {
                    claims[0] = h + 1;
                    l1_fence();
                    if (fits) {
                        fits = scan_tiles_listed(row_tiles, h, h + 1, list);
                    }
                    ++h;
                }
            } else {
                h = (sharded || token_page != 0) && brisc_shares(bi, i) ? nc_share_tiles(block.cols) : block.cols;
                if (tiles_have_ff(row_tiles, 0, h) != 0) {
                    fits = scan_tiles_listed(row_tiles, 0, h, list);
                }
            }
            header[0] = fits ? list.count : NAN_LIST_OVERFLOW;
            header[1] = row_tiles;
            header[2] = h;  // NCRISC's tiles: [0, h)
            overflow |= !fits;
            cb_push_back(cb_nan_marks, 1);
            row_tiles += Geometry::block_cols_tiles * tile_bytes;
        }
        return overflow;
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
        uint32_t bi = 0;
        while (mark_blocks.next(block)) {
            mark_nans(block, tiles, bi++, 0);
            tiles += moved_tile_rows<sharded>(block) * Geometry::block_cols_tiles * tile_bytes;
        }
        return;
    }

    const uint32_t input_addr = get_common_arg_val<uint32_t>(0);
    const auto input = TensorAccessor(input_args, input_addr, tile_bytes);
#if defined(NAN_READAHEAD)
    if constexpr (bfp8) {
        // Read-ahead: block b + 1's reads are issued before block b's NaN scan, so they land under it.
        uint32_t marks_pushed = 0;
        // Per block b % 2: marks pages pushed through the page BRISC pops once it is done with the block's
        // tiles (its token; all its pages when NCRISC's list overflowed), 0 when BRISC never reads them.
        uint32_t guard_through[2] = {0, 0};
        // Guard, reserve and issue the reads of block `nb` (index `nbi`); returns its tile address.
        auto issue_block = [&](const Block& nb, uint32_t nbi) -> uint32_t {
            if (guard_through[nbi & 1] != 0) {
                // This block's slots are block b - 2's: BRISC reads them until it pops that page.
                const uint32_t marks_pages = get_local_cb_interface(cb_nan_marks).fifo_num_pages;
                cb_reserve_back(cb_nan_marks, marks_pages - (marks_pushed - guard_through[nbi & 1]));
            }
            const uint32_t block_pages = Geometry::block_rows_tiles * Geometry::block_cols_tiles;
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
        // Barrier, push the block's tiles and its token page.
        auto land_block = [&](uint32_t t, uint32_t nbi, uint32_t nb_cols) -> uint32_t {
            {
                G6_ZONE_SUM1("tile_window_read_barrier");
                noc_async_read_barrier();
            }
            cb_push_back(cb_tile_window, Geometry::block_rows_tiles * Geometry::block_cols_tiles);
            if (token_block(nbi, get_local_cb_interface(cb_nan_marks).fifo_page_size, nb_cols)) {
                cb_reserve_back(cb_nan_marks, 1);
                ++marks_pushed;
                return push_token(t, nb_cols);
            }
            return 0u;
        };
        Block next;
        if (!blocks.next(block)) {
            return;
        }
        uint32_t tiles = issue_block(block, 0);
        uint32_t token_page = land_block(tiles, 0, block.cols);
        uint32_t token_through = marks_pushed;
        for (uint32_t b = 0;; ++b) {
            const bool more = blocks.next(next);
            uint32_t next_tiles = 0;
            if (more) {
                next_tiles = issue_block(next, b + 1);
            }
            // (A scan turns the data cache on with a fence: no stale line of block b - 2 is read.)
            const bool overflow = mark_nans(block, tiles, b, token_page);
            marks_pushed += block.rows;
            guard_through[b & 1] = overflow ? marks_pushed : (token_page != 0 ? token_through : 0);
            if (!more) {
                break;
            }
            token_page = land_block(next_tiles, b + 1, next.cols);
            token_through = marks_pushed;
            block = next;
            tiles = next_tiles;
        }
        return;
    }
#endif
    // bfp8: marks pages pushed so far, pages pushed through block b - 2 and b - 1 (index b % 2 holds block
    // b - 2's at the top of block b), and whether BRISC reads that block's tiles (its share or a fallback).
    uint32_t marks_pushed = 0;
    uint32_t guard_through[2] = {0, 0};
    uint32_t bi = 0;
    while (blocks.next(block)) {
        const uint32_t block_pages = moved_tile_rows<sharded>(block) * Geometry::block_cols_tiles;
        if constexpr (bfp8) {
            if (guard_through[bi & 1] != 0) {
                // This block's slots are block b - 2's: BRISC reads them until it pops that page.
                const uint32_t marks_pages = get_local_cb_interface(cb_nan_marks).fifo_num_pages;
                cb_reserve_back(cb_nan_marks, marks_pages - (marks_pushed - guard_through[bi & 1]));
            }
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
            // (A scan turns the data cache on with a fence: no stale line of block b - 2 is read.)
            const bool token = token_block(bi, get_local_cb_interface(cb_nan_marks).fifo_page_size, block.cols);
            uint32_t token_page = 0;
            if (token) {
                cb_reserve_back(cb_nan_marks, 1);
                token_page = push_token(tiles, block.cols);
            }
            const uint32_t token_through = marks_pushed + (token ? 1 : 0);
            const bool overflow = mark_nans(block, tiles, bi, token_page);
            marks_pushed += (token ? 1 : 0) + block.rows;
            guard_through[bi & 1] = overflow ? marks_pushed : (token ? token_through : 0);
        }
        ++bi;
    }
}

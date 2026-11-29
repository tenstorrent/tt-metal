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
// page per live tile-row pushed as soon as that tile-row is scanned, so the writer starts on
// tile-row 0 while the rest is scanned (g6_to_layout_bfp8_nan_marks.hpp). The scan reads the tiles
// after they are pushed: the consumer only reads them, and their slots are not refilled before the
// next reserve.
// Zones (G6_STAGE_ZONES builds only): per interleaved block, the reserve wait and the block's reads each
// have a zone; the read barrier inside is a sum zone (TT_METAL_PROFILER_SUM). Every block's NaN scan
// has a zone.

#if defined(NSF_ALIGN16)
#pragma GCC optimize("align-loops=16", "align-jumps=16")
#elif defined(NSF_ALIGN32)
#pragma GCC optimize("align-loops=32", "align-jumps=32")
#endif
#include "api/dataflow/dataflow_api.h"
#include "g6_to_layout_zones.hpp"
#include "g6_to_layout_block_walk.hpp"
#include "g6_to_layout_bfp8_nan_marks.hpp"

using namespace g6_to_layout;

// Mirrors the host's TILE_BLOCK_DEPTH (blocks resident in cb_tile_window).
#define NSF_TILE_BLOCK_DEPTH 2
#if defined(NSF_SPLIT) || defined(NSF_STEAL)
#define NSF_COUNT_RESERVE() (++blocks_reserved)
#define NSF_SLOT_FREE() slot_free_of_writer()
#define NSF_WAIT_SLOT_FREE() wait_slot_free_of_writer()
#else
#define NSF_COUNT_RESERVE() ((void)0)
#define NSF_SLOT_FREE() true
#define NSF_WAIT_SLOT_FREE() ((void)0)
#endif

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

#if defined(NSF_STEAL)
    // Shared scan: the writer scans tiles of the tile-row whose marks it waits for (handshake words in each
    // cb_nan_marks page header; every ring slot's claims cleared before the first tiles are published).
    uint32_t seq_n = 0;
    const uint32_t slot0 = get_write_ptr(cb_nan_marks);
    if constexpr (bfp8) {
        const uint32_t pages = get_local_cb_interface(cb_nan_marks).fifo_num_pages;
        const uint32_t page_bytes = get_local_cb_interface(cb_nan_marks).fifo_page_size;
        for (uint32_t k = 0; k < pages; ++k) {
            auto header = header_of(slot0 + k * page_bytes);
            header[HDR_RC] = 0;
            header[HDR_WC] = 0;
        }
        header_of(slot0)[HDR_BUSY] = 0;
        invalidate_l1_cache();  // the stores above land before the cb_tile_window push
    }
    uint32_t blocks_reserved = 0;
    // A cb_tile_window slot is refilled only while the writer is not scanning a tile.
    auto slot_free_of_writer = [&]() __attribute__((always_inline)) -> bool {
        return !bfp8 || blocks_reserved < NSF_TILE_BLOCK_DEPTH || header_of(slot0)[HDR_BUSY] == 0;
    };
    auto wait_slot_free_of_writer = [&]() __attribute__((always_inline)) {
        while (!slot_free_of_writer()) {
            invalidate_l1_cache();
        }
    };
#endif
#if defined(NSF_SPLIT)
    // Split scan: the writer may take tiles of the core's first tile-row while it waits for the untilize
    // (handshake words in page 0 of cb_nan_marks, initialized before the first tiles are published).
    const uint32_t page0 = get_write_ptr(cb_nan_marks);
    bool first_tile_row = true;
    if constexpr (bfp8) {
        auto header = header_of(page0);
        header[HDR_RC] = 0;
        header[HDR_WC] = 0xFFFFFFFFu;
        header[HDR_DONE] = 0;
        invalidate_l1_cache();  // the stores above land before the cb_tile_window push the writer watches
    }
    uint32_t blocks_reserved = 0;
    // Block 0's slot is refilled (block TILE_BLOCK_DEPTH) only after the writer is done with its tiles.
    auto slot_free_of_writer = [&]() __attribute__((always_inline)) -> bool {
        return !bfp8 || blocks_reserved != NSF_TILE_BLOCK_DEPTH || header_of(page0)[HDR_DONE] != 0;
    };
    auto wait_slot_free_of_writer = [&]() __attribute__((always_inline)) {
        while (!slot_free_of_writer()) {
            invalidate_l1_cache();
        }
    };
#endif
    auto mark_nans_of = [&](const Block& blk, uint32_t tiles, auto poll) __attribute__((always_inline)) {
        G6_ZONE("mark_block_nans");
        // The tiles landed through the NoC (or the host): no stale line before the plain loads.
        invalidate_l1_cache();
        uint32_t row_tiles = tiles;
        for (uint32_t i = 0; i < blk.rows; ++i) {
            cb_reserve_back(cb_nan_marks, 1);
            const uint32_t page = get_write_ptr(cb_nan_marks);
            MarksOut out;
            out.init(page, page_list(page), NAN_LIST_CAP);
#if defined(NSF_STEAL)
            reader_shared_scan(row_tiles, blk.cols, tile_bytes, out, tile_row_seq(seq_n++), poll);
#elif defined(NSF_SPLIT)
            if (first_tile_row) {
                first_tile_row = false;
                reader_claim_scan(row_tiles, blk.cols, tile_bytes, out, page0, poll);
            } else {
                scan_tiles(row_tiles, 0, blk.cols, tile_bytes, out, poll);
            }
#else
            scan_tiles(row_tiles, 0, blk.cols, tile_bytes, out, poll);
#endif
            publish_marks(out);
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
#if defined(NSF_ORDER)
    if constexpr (bfp8) {
        // nan_scan_fast ordering: block k + 1's reads go out before block k is scanned.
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
        cb_reserve_back(cb_tile_window, block_pages);
        NSF_COUNT_RESERVE();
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
            // Read ahead only when the window has room now: never stall the scan behind compute.
            bool issued = false;
            if (more && NSF_SLOT_FREE() && cb_pages_reservable_at_back(cb_tile_window, block_pages)) {
                cb_reserve_back(cb_tile_window, block_pages);
                NSF_COUNT_RESERVE();
                tiles = get_write_ptr(cb_tile_window);
                issue_reads(block, tiles);
                issued = true;
            }
            // Block k + 1 is pushed as soon as its reads land, from between the scan's tiles (the poll reads
            // only this RISC's own counters and the NIU's registers).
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
                NSF_WAIT_SLOT_FREE();
                cb_reserve_back(cb_tile_window, block_pages);
                NSF_COUNT_RESERVE();
                tiles = get_write_ptr(cb_tile_window);
                issue_reads(block, tiles);
            }
            already_pushed = pushed;
        }
        return;
    }
#endif
    while (blocks.next(block)) {
        const uint32_t block_pages = moved_tile_rows<sharded>(block) * Geometry::block_cols_tiles;
        {
            G6_ZONE("reserve_tile_window");
            NSF_WAIT_SLOT_FREE();
            cb_reserve_back(cb_tile_window, block_pages);
            NSF_COUNT_RESERVE();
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
}

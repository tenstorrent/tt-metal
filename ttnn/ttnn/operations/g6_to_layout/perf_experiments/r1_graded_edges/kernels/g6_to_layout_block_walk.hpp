// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Geometry, block knobs and the block walk shared by every reader and writer of g6_to_layout.
// The walk must be identical in the reader and the writer of a regime: both cut the core's
// tile range into the same blocks, and the CB carries exactly one page per block.

namespace g6_to_layout {

constexpr uint32_t TILE_HW = 32;
constexpr uint32_t FACE_HW = 16;
constexpr uint32_t DATUM_BYTES = 2;  // bfloat16
constexpr uint32_t FACE_ROW_BYTES = FACE_HW * DATUM_BYTES;
constexpr uint32_t FACE_BYTES = FACE_HW * FACE_ROW_BYTES;
constexpr uint32_t TILE_BYTES = 4 * FACE_BYTES;
// R2 slot of one tile: faces 0 and 2 only (faces 1 and 3 hold no live column when W <= 16).
constexpr uint32_t LEFT_SLOT_BYTES = 2 * FACE_BYTES;
// Bytes one tile column contributes to an output row.
constexpr uint32_t TILE_ROW_BYTES = TILE_HW * DATUM_BYTES;

// Compile-time args 0..6 of every kernel; kernel-specific args start at `next_ct_arg`.
struct Geometry {
    static constexpr uint32_t tensor_cols_tiles = get_compile_time_arg_val(0);
    static constexpr uint32_t image_rows_tiles = get_compile_time_arg_val(1);
    static constexpr uint32_t height = get_compile_time_arg_val(2);
    static constexpr uint32_t width = get_compile_time_arg_val(3);
    static constexpr uint32_t block_rows_tiles = get_compile_time_arg_val(4);
    static constexpr uint32_t block_cols_tiles = get_compile_time_arg_val(5);
    // Rows a tile-row occupies in the row stage: min(32, H).
    static constexpr uint32_t tile_row_stage_rows = get_compile_time_arg_val(6);
    static constexpr uint32_t next_ct_arg = 7;

    static constexpr bool full_row_blocks = block_cols_tiles == tensor_cols_tiles;
    static constexpr uint32_t stage_row_bytes = block_cols_tiles * TILE_ROW_BYTES;
    static constexpr uint32_t stage_tile_row_bytes = tile_row_stage_rows * stage_row_bytes;
};

FORCE_INLINE uint32_t min_u32(uint32_t a, uint32_t b) { return a < b ? a : b; }

// Rows of tensor tile-row `g` that hold logical values (each image is tile-padded on its own).
FORCE_INLINE uint32_t live_rows_of(uint32_t g) {
    const uint32_t ht = g % Geometry::image_rows_tiles;
    return min_u32(TILE_HW, Geometry::height - ht * TILE_HW);
}

// ROW_MAJOR page of row 0 of tensor tile-row `g` (the output's in TILE -> RM, the input's in
// RM -> TILE): pages are contiguous across images.
FORCE_INLINE uint32_t first_row_page_of(uint32_t g) {
    const uint32_t image = g / Geometry::image_rows_tiles;
    const uint32_t ht = g - image * Geometry::image_rows_tiles;
    return image * Geometry::height + ht * TILE_HW;
}

// Columns of tile column `c` that hold logical values.
FORCE_INLINE uint32_t live_cols_of(uint32_t c) { return min_u32(TILE_HW, Geometry::width - c * TILE_HW); }

// A rectangle of tiles: `rows` tile-rows from `tile_row`, `cols` tile columns from `col`.
// Ragged extents are runtime values; the CB page stays the nominal block.
struct Block {
    uint32_t tile_row;
    uint32_t rows;
    uint32_t col;
    uint32_t cols;
};

// Live bytes of one ROW_MAJOR row inside the block's columns; they start at byte col * 64 of the
// page and end at the row's last live byte, so padding columns never cross the NoC.
FORCE_INLINE uint32_t row_segment_bytes(const Block& block) {
    const uint32_t segment_end = min_u32(Geometry::width, (block.col + block.cols) * TILE_HW) * DATUM_BYTES;
    return segment_end - block.col * TILE_ROW_BYTES;
}

// Graded edges (perf experiment r1_graded_edges; R1 only, the host defines these for staged_reorder):
//   G6_GRADE_HEAD h, G6_GRADE_HEAD_RAMP r: the core's k-th block holds at most h * r^k tiles while that
//     is below the nominal block, so the first untilize and the first row writes start after a short read
//     and the reads of each next block hide under the writes of the one before.
//   G6_GRADE_TAIL t, G6_GRADE_TAIL_MODE: 0 = the block that would end the core's range leaves its last t
//     tiles to a block of their own; 1 = once less than two nominal blocks remain, every block takes at
//     most half the rest (at least t), so the write-only tail after the core's last read is short;
//     2 = as 1, but a rest is halved only while both halves keep at least t tiles (no runt last block).
// A capped block is still a rectangle of the walk: k whole tile-rows, or one row span of `cap` columns.
// Every block keeps moving the nominal block's pages through the CBs (ring-wrap rule), so the reader,
// the compute and the writer only have to agree on the walk, which they share.
#ifndef G6_GRADE_HEAD
#define G6_GRADE_HEAD 0
#endif
#ifndef G6_GRADE_HEAD_RAMP
#define G6_GRADE_HEAD_RAMP 2
#endif
#ifndef G6_GRADE_TAIL
#define G6_GRADE_TAIL 0
#endif
#ifndef G6_GRADE_TAIL_MODE
#define G6_GRADE_TAIL_MODE 0
#endif

// Cuts the core's flattened tile range [begin, end) into blocks. With full-row blocks a block
// is a run of up to block_rows_tiles whole tile-rows and a partial head/tail row is its own
// block; otherwise every row span is cut into blocks of up to block_cols_tiles columns.
struct BlockWalk {
    uint32_t tile;
    uint32_t end;
#if G6_GRADE_HEAD != 0
    uint32_t head_cap = G6_GRADE_HEAD;  // cap of the next block from the head ramp; 0 once it is over
#endif

    FORCE_INLINE bool next(Block& block) {
        using G = Geometry;
        if (tile >= end) {
            return false;
        }
        const uint32_t g = tile / G::tensor_cols_tiles;
        const uint32_t col = tile - g * G::tensor_cols_tiles;
        const uint32_t rem = end - tile;
        const uint32_t span_cols = min_u32(G::tensor_cols_tiles - col, rem);
        [[maybe_unused]] constexpr uint32_t nominal_tiles = G::block_rows_tiles * G::block_cols_tiles;
        uint32_t cap = 0xFFFFFFFFu;
#if G6_GRADE_HEAD != 0
        if (head_cap != 0) {
            if (head_cap < nominal_tiles) {
                cap = head_cap;
                head_cap *= G6_GRADE_HEAD_RAMP;
            } else {
                head_cap = 0;
            }
        }
#endif
        const bool full_span = G::full_row_blocks && col == 0 && span_cols == G::tensor_cols_tiles;
        if constexpr (G6_GRADE_TAIL != 0) {
            if constexpr (G6_GRADE_TAIL_MODE == 0) {
                // The uncapped block would end the core's range.
                const uint32_t uncapped =
                    full_span ? min_u32(G::block_rows_tiles, rem / G::tensor_cols_tiles) * G::tensor_cols_tiles
                              : min_u32(G::block_cols_tiles, span_cols);
                if (uncapped == rem && rem > G6_GRADE_TAIL) {
                    cap = min_u32(cap, rem - G6_GRADE_TAIL);
                }
            } else if constexpr (G6_GRADE_TAIL_MODE == 1) {
                if (rem < 2 * nominal_tiles && rem > G6_GRADE_TAIL) {
                    const uint32_t half = (rem + 1) / 2;
                    cap = min_u32(cap, half > G6_GRADE_TAIL ? half : G6_GRADE_TAIL);
                }
            } else {
                // Mode 2: halve only while both halves keep at least G6_GRADE_TAIL tiles.
                if (rem < 2 * nominal_tiles && rem >= 2 * G6_GRADE_TAIL) {
                    cap = min_u32(cap, (rem + 1) / 2);
                }
            }
        }
        if (full_span) {
            uint32_t rows = min_u32(G::block_rows_tiles, rem / G::tensor_cols_tiles);
            if (rows * G::tensor_cols_tiles > cap) {
                if (cap >= G::tensor_cols_tiles) {
                    rows = cap / G::tensor_cols_tiles;
                } else {
                    block = Block{g, 1, 0, cap};
                    tile += cap;
                    return true;
                }
            }
            block = Block{g, rows, 0, G::tensor_cols_tiles};
            tile += rows * G::tensor_cols_tiles;
        } else {
            const uint32_t cols = min_u32(min_u32(G::block_cols_tiles, span_cols), cap);
            block = Block{g, 1, col, cols};
            tile += cols;
        }
        return true;
    }
};

// Cuts one resident shard's live rectangle into blocks of up to block_rows_tiles tile-rows, each
// spanning the shard's live columns. Only the last block may be short.
struct RectWalk {
    uint32_t tile_row;
    uint32_t rows_left;
    uint32_t col;
    uint32_t cols;

    FORCE_INLINE bool next(Block& block) {
        if (rows_left == 0) {
            return false;
        }
        const uint32_t rows = min_u32(Geometry::block_rows_tiles, rows_left);
        block = Block{tile_row, rows, col, cols};
        tile_row += rows;
        rows_left -= rows;
        return true;
    }
};

// The blocks of this core. Interleaved runtime args: (tile_begin, num_tiles) of the flattened
// tile split. Sharded runtime args: (tile_row, rows, col, cols) of the core's live shard rectangle.
template <bool sharded>
struct CoreBlocks;

template <>
struct CoreBlocks<false> {
    BlockWalk walk{get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(0) + get_arg_val<uint32_t>(1)};
    FORCE_INLINE bool next(Block& block) { return walk.next(block); }
};

template <>
struct CoreBlocks<true> {
    RectWalk walk{
        get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(1), get_arg_val<uint32_t>(2), get_arg_val<uint32_t>(3)};
    FORCE_INLINE bool next(Block& block) { return walk.next(block); }
};

// Tile-rows a block moves through a tile-paged CB. Interleaved blocks always move the nominal
// block_rows_tiles so every block occupies the same ring span; a shard moves only its live rows
// (its last block is the core's last, so the ring never needs to stay aligned after it).
template <bool sharded>
FORCE_INLINE uint32_t moved_tile_rows(const Block& block) {
    return sharded ? block.rows : Geometry::block_rows_tiles;
}

}  // namespace g6_to_layout

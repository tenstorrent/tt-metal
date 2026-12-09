// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_unary — edge_tile_stream geometry shared by the reader and the writer (op_design.md, regime table, R2).
//
// The folded tile axis (image x tile_row x tile_col) is walked in page order. A tile is an EDGE tile iff it sits in
// the last tile-row of its image with last_row_valid < 32 rows, or in the last tile-column with last_col_valid < 32
// columns. Both kernels track the (tile_row, tile_col) of their next tile with counters seeded by the host
// (start_row = (start_tile / Wt) mod Ht, start_col = start_tile mod Wt): no division on device.
//
// Tile format (validate row 5): 32x32 tiles of four 16x16 faces, face f covering rows 16*(f/2).., columns 16*(f%2)..,
// each face row-major. A tile's logical data lives in face 0 always, in face 1 iff cols_valid > 16, in face 2 iff
// rows_valid > 16, in face 3 iff both.
//
// Face runs (R3): a tile's LOGICAL faces (holding data) and its EMPTY faces (padding only) are each walked as
// contiguous byte runs of the page — the reader reads the logical runs, the writer writes the logical runs from the
// computed page and the empty runs straight from a persistent zero page. Face 0 always holds data, so at most
// MAX_EMPTY_FACES faces are empty, in one run of at most that many faces.
//
// Args (aten_unary_args.hpp): the cursor's start position, per core, is edge_position (start_row, start_col) at the
// front of the kernel's per-core args; the image geometry, the same on every core, is edge_geometry
// (tensor_row_tiles, tensor_col_tiles, last_row_valid, last_col_valid) at the front of its common args.

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

#include "aten_unary_args.hpp"

namespace aten_unary {

constexpr uint32_t TILE_DIM = 32;
constexpr uint32_t FACE_DIM = 16;
constexpr uint32_t FACES_PER_TILE = 4;
constexpr uint32_t MAX_EMPTY_FACES = FACES_PER_TILE - 1;  // face 0 always holds logical data

// fn(byte_offset, bytes) for each contiguous run of the tile's logical faces, in face order:
// {0..3} (interior, = the page), {0,1} (rows_valid <= 16), {0} (rows and columns <= 16), {0} + {2} (columns <= 16).
template <typename Fn>
FORCE_INLINE void for_each_logical_face_run(uint32_t face_bytes, uint32_t rows_valid, uint32_t cols_valid, Fn&& fn) {
    const uint32_t row_faces = rows_valid > FACE_DIM ? 2 : 1;  // face rows {0} or {0, 1}
    if (cols_valid > FACE_DIM) {
        fn(0, row_faces * 2 * face_bytes);  // faces 0..2*row_faces-1 are contiguous
    } else {
        fn(0, face_bytes);  // face 0
        if (row_faces == 2) {
            fn(2 * face_bytes, face_bytes);  // face 2
        }
    }
}

// fn(byte_offset, bytes) for each contiguous run of the tile's empty faces (the complement of the logical runs):
// none (interior), {2,3} (rows_valid <= 16), {1,2,3} (rows and columns <= 16), {1} + {3} (columns <= 16).
template <typename Fn>
FORCE_INLINE void for_each_empty_face_run(uint32_t face_bytes, uint32_t rows_valid, uint32_t cols_valid, Fn&& fn) {
    const bool two_row_faces = rows_valid > FACE_DIM;
    if (cols_valid > FACE_DIM) {
        if (!two_row_faces) {
            fn(2 * face_bytes, 2 * face_bytes);  // faces 2, 3
        }
    } else if (two_row_faces) {
        fn(face_bytes, face_bytes);      // face 1
        fn(3 * face_bytes, face_bytes);  // face 3
    } else {
        fn(face_bytes, MAX_EMPTY_FACES * face_bytes);  // faces 1, 2, 3
    }
}

// row_tail_zero_page (perf tournament round 2). A face's valid rows (rows 0..face_rows-1) are one contiguous byte span
// at its front and its row tail (rows face_rows..15) the contiguous span behind it, so every padding byte that is a
// WHOLE face row is a byte range of the tile — written to DRAM from the zero page — and only column tails (columns
// face_cols..15 of the valid rows) remain inside the computed page.

// fn(byte_offset, bytes) for each contiguous run of the tile's ZERO SPANS, in byte order: its empty faces and, with
// row_tails, the row tail of each logical face, merged across faces where contiguous. Closed form over the LAST face
// row (the only one with a row tail; base 0 or 2 faces, `tail` = its valid rows' bytes per face):
//   > 16 columns: [base + tail, base + face) and [base + face + tail, 4 faces) (the latter is face 1's tail + faces 2-3
//                 of a <= 16-row tile);
//   <= 16 columns: face 1 when > 16 rows, then [base + tail, 4 faces); on a <= 16 x <= 16 corner, face 0's tail and
//                 faces 1-3 as two runs, so no run exceeds MAX_EMPTY_FACES faces (the zero page keeps its size).
// row_tails = false: the empty faces only (for_each_empty_face_run's runs).
template <typename Fn>
FORCE_INLINE void for_each_zero_span(
    uint32_t face_bytes, uint32_t rows_valid, uint32_t cols_valid, bool row_tails, Fn&& fn) {
    if (!row_tails) {
        for_each_empty_face_run(face_bytes, rows_valid, cols_valid, fn);
        return;
    }
    const bool two_row_faces = rows_valid > FACE_DIM;
    const uint32_t base = two_row_faces ? 2 * face_bytes : 0;
    const uint32_t tail = (two_row_faces ? rows_valid - FACE_DIM : rows_valid) * (face_bytes / FACE_DIM);
    const uint32_t tile_bytes = FACES_PER_TILE * face_bytes;
    if (cols_valid > FACE_DIM) {
        if (tail != face_bytes) {
            fn(base + tail, face_bytes - tail);
        }
        const uint32_t start = base + face_bytes + tail;
        if (start != tile_bytes) {
            fn(start, tile_bytes - start);
        }
    } else if (two_row_faces) {
        fn(face_bytes, face_bytes);                 // face 1
        fn(base + tail, tile_bytes - base - tail);  // face 2's tail + face 3
    } else {
        if (tail != face_bytes) {
            fn(tail, face_bytes - tail);  // face 0's tail
        }
        fn(face_bytes, MAX_EMPTY_FACES * face_bytes);  // faces 1-3
    }
}

// fn(byte_offset, bytes) for each contiguous run of a unit's LOGICAL ROWS (rows 0..face_rows-1 of each logical face),
// in byte order, merged across faces where contiguous; without a row tail these are for_each_logical_face_run's runs.
// Unit frame (rows / cols of the unit; its faces at the front of its CB page and at sub * unit_bytes in its tile).
template <typename Fn>
FORCE_INLINE void for_each_logical_row_run(uint32_t face_bytes, uint32_t rows_valid, uint32_t cols_valid, Fn&& fn) {
    const bool two_row_faces = rows_valid > FACE_DIM;
    const uint32_t base = two_row_faces ? 2 * face_bytes : 0;
    const uint32_t rows_bytes = (two_row_faces ? rows_valid - FACE_DIM : rows_valid) * (face_bytes / FACE_DIM);
    if (cols_valid > FACE_DIM) {
        if (rows_bytes == face_bytes) {
            fn(0, base + 2 * face_bytes);  // whole faces
        } else {
            fn(0, base + rows_bytes);           // the full face row (if any) + the last face row's first face
            fn(base + face_bytes, rows_bytes);  // the last face row's second face
        }
    } else if (two_row_faces) {
        fn(0, face_bytes);     // face 0
        fn(base, rows_bytes);  // face 2
    } else {
        fn(0, rows_bytes);  // face 0
    }
}

// (tile_row, tile_col) of the next tile of this core's contiguous range, and the image's edge geometry.
struct EdgeTileCursor {
    uint32_t tile_row;
    uint32_t tile_col;
    uint32_t tensor_row_tiles;
    uint32_t tensor_col_tiles;
    uint32_t last_row_valid;  // [1, 32]: valid rows of the last tile-row
    uint32_t last_col_valid;  // [1, 32]: valid columns of the last tile-column

    // The core's start position from its per-core args, the image geometry from the common args (aten_unary_args.hpp).
    static FORCE_INLINE EdgeTileCursor from_args() {
        return EdgeTileCursor{
            get_arg_val<uint32_t>(edge_position::START_ROW),
            get_arg_val<uint32_t>(edge_position::START_COL),
            get_common_arg_val<uint32_t>(edge_geometry::TENSOR_ROW_TILES),
            get_common_arg_val<uint32_t>(edge_geometry::TENSOR_COL_TILES),
            get_common_arg_val<uint32_t>(edge_geometry::LAST_ROW_VALID),
            get_common_arg_val<uint32_t>(edge_geometry::LAST_COL_VALID)};
    }

    FORCE_INLINE uint32_t rows_valid() const { return tile_row + 1 == tensor_row_tiles ? last_row_valid : TILE_DIM; }
    FORCE_INLINE uint32_t cols_valid() const { return tile_col + 1 == tensor_col_tiles ? last_col_valid : TILE_DIM; }

    // Next tile in page order: column wraps -> row++, row wraps -> next image's row 0.
    FORCE_INLINE void advance() {
        if (++tile_col == tensor_col_tiles) {
            tile_col = 0;
            if (++tile_row == tensor_row_tiles) {
                tile_row = 0;
            }
        }
    }
};

// edge_subtile_units (perf tournament round 2): the edge_tile_stream WORK UNIT is a tile (unit_shift 0), a half tile
// (1: faces {0,1} / {2,3}, sub = face row) or a quarter (2: face sub), its data at the front of its CB page, as on the
// tile_aligned path. The cursor walks the folded unit axis tile by tile, sub by sub, and carries the tile's page index
// and edge geometry, so a unit knows its tile, its byte offset in the tile (sub * unit_bytes) and its own valid rows /
// columns (the unit's slice of the tile's). A unit with no logical data (e.g. the bottom half of a tile with <= 16
// valid rows, or the right quarters of a tile with <= 16 valid columns) is EMPTY: the cursor skips it (it is never
// read, computed or written as a unit: its faces are among the tile's zero spans, written from the zero page by the
// core that owns the tile's sub 0, which always holds data). The host's unit axis (UnitAxis) drops the same units.
template <uint32_t unit_shift>
struct EdgeUnitCursor {
    static_assert(unit_shift <= 2, "units: tiles, halves or quarters");
    static constexpr uint32_t UNITS_PER_TILE = 1u << unit_shift;
    static constexpr uint32_t UNIT_ROWS = unit_shift == 0 ? TILE_DIM : FACE_DIM;
    static constexpr uint32_t UNIT_COLS = unit_shift == 2 ? FACE_DIM : TILE_DIM;

    EdgeTileCursor geom;  // the current tile's (tile_row, tile_col) and the image's edge geometry
    uint32_t tile;        // the current tile's page index
    uint32_t sub;         // the unit inside the tile: 0 .. UNITS_PER_TILE-1
    uint32_t rows;        // valid rows of the current unit (0: empty), cached by update()
    uint32_t cols;        // valid columns of the current unit (0: empty)

    static FORCE_INLINE EdgeUnitCursor from_args(uint32_t tile, uint32_t sub) {
        EdgeUnitCursor cursor{EdgeTileCursor::from_args(), tile, sub, 0, 0};
        cursor.update();
        return cursor;
    }

    // The unit's valid rows / columns: the tile's (tiles); face row `sub`'s rows (halves); face `sub`'s (quarters).
    FORCE_INLINE void update() {
        const uint32_t tile_rows = geom.rows_valid();
        const uint32_t tile_cols = geom.cols_valid();
        if constexpr (unit_shift == 0) {
            rows = tile_rows;
            cols = tile_cols;
        } else {
            const uint32_t row0 = unit_shift == 1 ? sub * FACE_DIM : (sub >> 1) * FACE_DIM;
            const uint32_t rows_left = tile_rows > row0 ? tile_rows - row0 : 0;
            rows = rows_left < UNIT_ROWS ? rows_left : UNIT_ROWS;
            if constexpr (unit_shift == 2) {
                const uint32_t col0 = (sub & 1) * FACE_DIM;
                const uint32_t cols_left = tile_cols > col0 ? tile_cols - col0 : 0;
                cols = cols_left < UNIT_COLS ? cols_left : UNIT_COLS;
            } else {
                cols = tile_cols;
            }
        }
    }
    FORCE_INLINE uint32_t rows_valid() const { return rows; }
    FORCE_INLINE uint32_t cols_valid() const { return cols; }
    FORCE_INLINE bool empty() const { return unit_shift != 0 && (rows == 0 || cols == 0); }
    FORCE_INLINE bool edge_tile() const { return geom.rows_valid() != TILE_DIM || geom.cols_valid() != TILE_DIM; }

    // Next unit in page order, skipping empty units (sub 0 of every tile holds data, so this terminates).
    FORCE_INLINE void advance() {
        do {
            if (++sub == UNITS_PER_TILE) {
                sub = 0;
                ++tile;
                geom.advance();
            }
            update();
        } while (empty());
    }
};

// One unit as the block walk hands it out: scalars by value (a cursor passed by reference would pin the whole walk in
// memory instead of registers).
struct EdgeUnit {
    uint32_t tile;  // the tile's page index
    uint32_t sub;   // the unit inside the tile
    uint32_t rows;  // valid rows / columns of the unit (0: empty)
    uint32_t cols;
    uint32_t tile_rows;  // valid rows / columns of the tile
    uint32_t tile_cols;
    FORCE_INLINE bool edge_tile() const { return tile_rows != TILE_DIM || tile_cols != TILE_DIM; }
};

// The units of one block in ISSUE order (bank_stagger, as for_each_block_tile): block units rotation .. extent-1, then
// 0 .. rotation-1. fn(slot, unit): `slot` is the issue index (= the unit's CB page in the block). Leaves `cursor` on
// the unit after the block.
template <typename Cursor, typename Fn>
FORCE_INLINE void for_each_block_unit(Cursor& cursor, uint32_t block_extent, uint32_t rotation, Fn&& fn) {
    if (block_extent == 0) {
        return;
    }
    while (rotation >= block_extent) {
        rotation -= block_extent;  // ragged last block; no division on device
    }
    Cursor walk = cursor;
    for (uint32_t k = 0; k < rotation; ++k) {
        walk.advance();
    }
    uint32_t unit_in_block = rotation;
    for (uint32_t slot = 0; slot < block_extent; ++slot, ++unit_in_block) {
        if (unit_in_block == block_extent) {  // wrap to the block's first unit
            unit_in_block = 0;
            walk = cursor;
        }
        fn(slot, EdgeUnit{walk.tile, walk.sub, walk.rows, walk.cols, walk.geom.rows_valid(), walk.geom.cols_valid()});
        walk.advance();
    }
    if (rotation == 0) {
        cursor = walk;
    } else {
        for (uint32_t k = 0; k < block_extent; ++k) {
            cursor.advance();
        }
    }
}

// The block's empty-face DRAM writes from the zero page, per TILE: issued for every edge tile whose sub 0 is in the
// block (exactly one core owns each tile's sub 0), so each empty face of the tensor is written once, whichever core's
// units hold the tile's logical faces.
// row_tails (row_tail_zero_page): the tile's ZERO SPANS instead (for_each_zero_span: empty faces + the row tails of its
// logical faces, merged), so every whole padding row of the tile is written here once, whichever core's units hold its
// valid rows; except on a staged narrow column-edge tile (stage_column_tails and < 16 valid columns), whose staged
// logical faces carry their own row-tail zeros: the empty faces only there.
template <bool row_tails = false, bool stage_column_tails = false, typename Accessor, typename Cursor>
FORCE_INLINE void write_empty_faces_block_units(
    const Accessor& dst,
    uint32_t zero_faces_addr,
    uint32_t face_bytes,
    uint32_t block_extent,
    uint32_t rotation,
    Cursor cursor) {  // by value: the block's data pass walks the same units again
    for_each_block_unit(cursor, block_extent, rotation, [&](uint32_t /*slot*/, EdgeUnit unit) {
        if (unit.sub != 0 || !unit.edge_tile()) {
            return;
        }
        auto write_zeros = [&]([[maybe_unused]] uint32_t offset, [[maybe_unused]] uint32_t bytes) {
#ifndef ATEN_UNARY_ABLATE_WRITES
            noc_async_write(zero_faces_addr, dst.get_noc_addr(unit.tile, offset), bytes);
#endif
        };
        if constexpr (row_tails) {
            const bool staged = stage_column_tails && unit.tile_cols < FACE_DIM;
            for_each_zero_span(face_bytes, unit.tile_rows, unit.tile_cols, !staged, write_zeros);
        } else {
            for_each_empty_face_run(face_bytes, unit.tile_rows, unit.tile_cols, write_zeros);
        }
    });
}

// The tiles of one block in ISSUE order (bank_stagger lever, R3): block-relative tiles rotation .. block_extent-1, then
// 0 .. rotation-1, so cores whose blocks start on the same DRAM bank send their first transfers to different banks.
// rotation = 0 is the natural page order. fn(slot, tile_in_block, rows_valid, cols_valid): `slot` is the issue index
// (= the tile's CB page inside the block), `tile_in_block` its page offset from the block's first page. track_edges
// carries the edge cursor (per-tile rows / columns valid); without it every tile is interior. Leaves `cursor` on the
// tile after the block. Shared by the reader's load_block and both writer passes, so all three walk one order.
template <bool track_edges, typename Fn>
FORCE_INLINE void for_each_block_tile(EdgeTileCursor& cursor, uint32_t block_extent, uint32_t rotation, Fn&& fn) {
    if (block_extent == 0) {
        return;
    }
    while (rotation >= block_extent) {
        rotation -= block_extent;  // ragged last block; no division on device
    }
    EdgeTileCursor walk = cursor;
    if constexpr (track_edges) {
        for (uint32_t k = 0; k < rotation; ++k) {
            walk.advance();
        }
    }
    uint32_t tile_in_block = rotation;
    for (uint32_t slot = 0; slot < block_extent; ++slot, ++tile_in_block) {
        if (tile_in_block == block_extent) {  // wrap to the block's first tile
            tile_in_block = 0;
            if constexpr (track_edges) {
                walk = cursor;
            }
        }
        if constexpr (track_edges) {
            fn(slot, tile_in_block, walk.rows_valid(), walk.cols_valid());
            walk.advance();
        } else {
            fn(slot, tile_in_block, TILE_DIM, TILE_DIM);
        }
    }
    if constexpr (track_edges) {
        if (rotation == 0) {
            cursor = walk;  // the natural walk ended on the tile after the block
        } else {
            for (uint32_t k = 0; k < block_extent; ++k) {
                cursor.advance();
            }
        }
    }
}

// Issue the DRAM writes of every empty face of the block's edge tiles, straight from the zero page (they depend on
// no input, so they go out before any wait on compute or reads): by the writer at the head of its block (R3), or by the
// reader on its own NoC right after the block's reads (R6, empty_faces_by_reader). Not barriered here: the zero page
// never changes, and the issuing kernel's final write barrier covers them.
template <typename Accessor>
FORCE_INLINE void write_empty_faces_block(
    const Accessor& dst,
    uint32_t zero_faces_addr,
    uint32_t face_bytes,
    uint32_t first_tile,
    uint32_t block_extent,
    uint32_t rotation,
    EdgeTileCursor cursor) {  // by value: the block's data pass walks the same tiles again
    for_each_block_tile<true>(
        cursor,
        block_extent,
        rotation,
        [&](uint32_t /*slot*/, uint32_t tile_in_block, uint32_t rows_valid, uint32_t cols_valid) {
            if (rows_valid == TILE_DIM && cols_valid == TILE_DIM) {
                return;  // interior tile: no empty face
            }
            [[maybe_unused]] const uint32_t page = first_tile + tile_in_block;
            for_each_empty_face_run(
                face_bytes,
                rows_valid,
                cols_valid,
                [&]([[maybe_unused]] uint32_t offset, [[maybe_unused]] uint32_t bytes) {
#ifndef ATEN_UNARY_ABLATE_WRITES
                    noc_async_write(zero_faces_addr, dst.get_noc_addr(page, offset), bytes);
#endif
                });
        });
}

}  // namespace aten_unary

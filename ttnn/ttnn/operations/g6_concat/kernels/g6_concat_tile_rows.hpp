// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace g6_concat {

// Tile storage: four 16x16 faces, face-major, row-major inside a face. Row y of a tile is two
// face_row_bytes pieces at face_offset(y, 0) and face_offset(y, 1).
constexpr uint32_t TILE_ROWS = 32;
constexpr uint32_t FACE_ROWS = 16;
constexpr uint32_t FACE_COLS_PER_TILE = 2;

template <uint32_t face_row_bytes>
FORCE_INLINE uint32_t face_offset(uint32_t row, uint32_t face_col) {
    constexpr uint32_t face_bytes = FACE_ROWS * face_row_bytes;
    return (FACE_COLS_PER_TILE * (row / FACE_ROWS) + face_col) * face_bytes + (row % FACE_ROWS) * face_row_bytes;
}

// Bytes of the single transfer that moves a trimmed page (valid_rows <= FACE_ROWS): the span from
// face 0 row 0 to the end of face 1 row valid_rows - 1, i.e. rows [0, v) of both top faces plus face
// 0's padding rows between them. The extra bytes are padding rows of the source tile landing on
// padding rows of the destination tile, which no logical element reads, so the copy stays exact. A
// trimmed page is one NoC transaction per side: on a latency-bound one-page core a second piece
// costs more than the padding bytes it would skip.
template <uint32_t face_row_bytes>
FORCE_INLINE uint32_t trimmed_span_bytes(uint32_t valid_rows) {
    constexpr uint32_t face_bytes = FACE_ROWS * face_row_bytes;
    return valid_rows >= FACE_ROWS ? FACE_COLS_PER_TILE * face_bytes : face_bytes + valid_rows * face_row_bytes;
}

// Walks output pages in row-major order and reports v(p), the valid rows of the current page.
// Only the last tile row of each image can be partial.
struct OutputRowCursor {
    uint32_t col;
    uint32_t tile_row;
    uint32_t out_wt;
    uint32_t out_ht;
    uint32_t last_row_valid_rows;

    FORCE_INLINE OutputRowCursor(uint32_t page, uint32_t out_wt_, uint32_t out_ht_, uint32_t last_row_valid_rows_) :
        col(page % out_wt_),
        tile_row((page / out_wt_) % out_ht_),
        out_wt(out_wt_),
        out_ht(out_ht_),
        last_row_valid_rows(last_row_valid_rows_) {}

    FORCE_INLINE uint32_t valid_rows() const { return tile_row + 1 == out_ht ? last_row_valid_rows : TILE_ROWS; }

    FORCE_INLINE void advance() {
        if (++col == out_wt) {
            col = 0;
            if (++tile_row == out_ht) {
                tile_row = 0;
            }
        }
    }
};

// trim_rows_max == 0 (bfloat8_b pages, ROW_MAJOR sticks) folds every page to a whole-page move at
// compile time, which also leaves the row cursor dead.
template <uint32_t trim_rows_max>
FORCE_INLINE bool is_trimmed(uint32_t valid_rows) {
    if constexpr (trim_rows_max == 0) {
        return false;
    } else {
        return valid_rows < TILE_ROWS && valid_rows <= trim_rows_max;
    }
}

}  // namespace g6_concat

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_softmax — 32-bit word positions inside one float32 32x32 tile (four 16x16 faces, each row-major:
// face 0 = rows 0-15 x cols 0-15, face 1 = rows 0-15 x cols 16-31, face 2 = rows 16-31 x cols 0-15,
// face 3 = rows 16-31 x cols 16-31). Shared by the reader and writer of the long-row exchange.
//
// A REDUCE_ROW stats tile is col-0 valid (one value per tile row r); a REDUCE_COL tile is row-0 valid (one value per
// column c). The exchange moves a tile row's 32 stats between those layouts and the root's gather tiles, where
// member j's 32 values are ROW (j % 32): two 16-word face rows, each one contiguous 64 B NoC chunk.

#pragma once

#include <cstdint>

namespace aten_softmax {

constexpr uint32_t TILE_DIM = 32;
constexpr uint32_t FACE_DIM = 16;
constexpr uint32_t FACE_WORDS = FACE_DIM * FACE_DIM;  // 256
constexpr uint32_t TILE_WORDS = TILE_DIM * TILE_DIM;  // 1024

// Column 0 of tile row r (col-0-valid stats tile).
constexpr uint32_t col0_word(uint32_t r) { return (r / FACE_DIM) * 2 * FACE_WORDS + (r % FACE_DIM) * FACE_DIM; }
// Row 0 of column c (row-0-valid stats tile).
constexpr uint32_t row0_word(uint32_t c) { return (c / FACE_DIM) * FACE_WORDS + (c % FACE_DIM); }
// First word of row rr's columns 0-15 (its columns 16-31 start FACE_WORDS later); 16 contiguous words each.
constexpr uint32_t row_lo_word(uint32_t rr) { return (rr / FACE_DIM) * 2 * FACE_WORDS + (rr % FACE_DIM) * FACE_DIM; }
constexpr uint32_t row_hi_word(uint32_t rr) { return row_lo_word(rr) + FACE_WORDS; }

static_assert(col0_word(17) == 2 * FACE_WORDS + FACE_DIM, "face 2 holds rows 16-31, cols 0-15");
static_assert(row0_word(17) == FACE_WORDS + 1, "face 1 holds rows 0-15, cols 16-31");
static_assert(row_hi_word(17) == 3 * FACE_WORDS + FACE_DIM, "face 3 holds rows 16-31, cols 16-31");

}  // namespace aten_softmax

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Data layout shared by the sampler's kernels.
//
// A part of the vocabulary (a core's tiles, later a chip's shard) is summed up by four FP32 numbers per row of logits:
//   PEAK   the largest logit                      ID    its lowest token id
//   COUNT  how many logits equal the peak         TAIL  sum of exp(logit - peak) over all the others
// COUNT and TAIL stay apart until the last step: thousands of tiny terms added to a total that already holds the
// peak's 1.0 lose 1e-5 to rounding, enough to swap two close confidences.
//
// One statistic of 32 rows is a "block": 4 x 16 elements, 256 contiguous bytes of a tile, with row i at line i / 8 and
// column 2 * (i % 8). The SFPU loads the even columns of such a block as one vector (its 32 lanes are 4 lines x 8 even
// columns), so statistics of different parts combine lane by lane. The odd columns are unused. A tile has 16 blocks,
// and block b is SFPU vector 2 * b of the tile.
#pragma once

#include <cstdint>

namespace sampler {

enum Stat : uint32_t { PEAK, ID, COUNT, TAIL, NUM_STATS };

constexpr uint32_t TILE_BYTES = 4096;
constexpr uint32_t BLOCK_BYTES = 256;
constexpr uint32_t ROWS = 32;  // of one tile

// Word of row i in a block.
constexpr uint32_t block_word(uint32_t i) { return i / 8 * 16 + i % 8 * 2; }
// Word of element (i, 0) in a tile: faces 0 and 2 hold column 0.
constexpr uint32_t first_column_word(uint32_t i) { return i < 16 ? i * 16 : 512 + (i - 16) * 16; }
// Word of element (0, i) in a tile: faces 0 and 1 hold line 0.
constexpr uint32_t first_line_word(uint32_t i) { return i < 16 ? i : 256 + i - 16; }

// A chip's merged statistics: NUM_STATS blocks per tile row of logits, four tile rows to a tile.
constexpr uint32_t merged_page(uint32_t tile_row) { return tile_row / 4; }
constexpr uint32_t merged_offset(uint32_t tile_row) { return tile_row % 4 * NUM_STATS * BLOCK_BYTES; }

constexpr uint32_t CB_LOGITS = 0; // the core's logits
constexpr uint32_t CB_PART = 1;    // one tile per statistic, in column 0
constexpr uint32_t CB_SLOTS = 2;   // one tile per statistic, block p from part p
constexpr uint32_t CB_MERGED = 3;  // one tile, block s = statistic s
constexpr uint32_t CB_SCRATCH = 4;

}  // namespace sampler

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// What the program factories of the clip_grad_norm ops and their kernels must agree on, in one place so that the two
// sides cannot drift apart: a mismatch would read the wrong runtime args or leave a CB wait hanging.
namespace ttml::metal::ops::clip_grad_norm {

// Tiles a reader stages per NoC barrier and a writer drains per write flush; the gradient CBs hold two such blocks.
inline constexpr uint32_t kBlockTiles = 8U;

// Tiles grad_pow_sum's packer accumulates into one chunk tile before adding the chunk to the core's sum. The packer
// rounds to nearest, so random data's rounding averages out over the lanes; the chunks bound the worst case for
// structured data, whose lanes all round alike.
inline constexpr uint32_t kChunkTiles = 128U;

// A core's gradient segments in its runtime args: their count, then kSegmentWords words per segment, at these offsets
// from the segment's first word.
enum SegmentWord : uint32_t {
    kSegAddress = 0U,   // the gradient's buffer address
    kSegFirstTile,      // the segment's first tile in the gradient
    kSegNumTiles,       // its tile count
    kSegTilesPerRow,    // the gradient's tiles per tile row
    kSegRowsPerSlice,   // its tile rows per 2D slice
    kSegValidRowsCols,  // the valid rows and columns of its last tiles, packed (32 and 32: no padding)
    kSegmentWords,      // the word count
};

inline constexpr uint32_t pack_valid_rows_cols(uint32_t rows, uint32_t cols) {
    return rows << 8U | cols;
}
inline constexpr uint32_t valid_rows_of(uint32_t packed) {
    return packed >> 8U;
}
inline constexpr uint32_t valid_cols_of(uint32_t packed) {
    return packed & 0xFFU;
}

}  // namespace ttml::metal::ops::clip_grad_norm

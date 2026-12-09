// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Temporary prefill bridge to compressed_custom_mm, which takes [8, 32] activation tiles on main:
// 32x32 tiles -> [8, 32] tiles -> compute -> [8, 32] tiles -> 32x32 tiles. Goes away once compressed_custom_mm takes
// [32, 32] activation tiles.
//
// A bf16 32x32 tile is faces f0 f1 (rows 0-15) and f2 f3 (rows 16-31), each 16x16 row-major; an [8, 32] tile is two
// 8x16 faces. Row slice s (rows 8s..8s+7), column half h, is the 8 face rows starting at row 8 * (s % 2) of face
// 2 * (s / 2) + h: 256 contiguous bytes, byte h * 256 of the [8, 32] tile. So the retile is plain L1 copies.
//
// The work goes one row slice at a time: slice (rt, s) is [8, K] of the input and gives [8, out_w] of the output,
// num_row_tiles * 4 slices.
#pragma once

#include <cstdint>

namespace retile_8x32 {

constexpr uint32_t kTile32Bytes = 32 * 32 * 2;
constexpr uint32_t kTile8Bytes = 8 * 32 * 2;
constexpr uint32_t kFaceBytes = 16 * 16 * 2;
constexpr uint32_t kHalfBytes = kFaceBytes / 2;  // 8 face rows: half an [8, 32] tile

// Byte offset in a 32x32 tile of row slice s, column half h.
constexpr uint32_t slice_offset(uint32_t s, uint32_t h) {
    return ((s >> 1) * 2 + h) * kFaceBytes + (s & 1) * kHalfBytes;
}

// Byte offset in a sharded [rows, width tiles] tensor of row slice (rt, s), column tile w, half h. tiles_8x32: the
// tensor itself is in [8, 32] tiles, a plain copy (the test uses it to check the split and the join separately).
template <bool tiles_8x32, uint32_t width>
constexpr uint32_t tensor_offset(uint32_t rt, uint32_t s, uint32_t w, uint32_t h) {
    if constexpr (tiles_8x32) {
        return ((rt * 4 + s) * width + w) * kTile8Bytes + h * kHalfBytes;
    } else {
        return (rt * width + w) * kTile32Bytes + slice_offset(s, h);
    }
}

}  // namespace retile_8x32

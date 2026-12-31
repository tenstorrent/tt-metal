// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Shared by the kernels of residual_norm and mirrored in residual_norm.py.
#pragma once

#include <cstdint>

namespace residual_norm {

// The same memory: the sums replace the residual. The last is the writer's view of the sums.
constexpr uint32_t CB_RESIDUAL = 0, CB_SUM = 1, CB_SUM_OUT = 2;
constexpr uint32_t CB_UPDATE = 3, CB_UPDATE_2 = 12;  // halves, see half_of: the reader's and the writer's
constexpr uint32_t CB_SQUARES = 4;              // sums of squares so far
constexpr uint32_t CB_STICK = 5;                // this core's sums of squares
constexpr uint32_t CB_GATHERED = 6;             // those of all cores of a group on all chips
constexpr uint32_t CB_INVERSE = 7;              // 1 / rms of each row
constexpr uint32_t CB_WEIGHT = 8, CB_WEIGHT_PAGE = 9;
constexpr uint32_t CB_OUT = 10;
constexpr uint32_t CB_HEADERS = 11;

constexpr uint32_t TILES = 8;       // per core
constexpr uint32_t ROW_CORES = 4;   // cores that share a tile row
constexpr uint32_t GROUP_ROWS = 12;  // tile rows of a forwarder
constexpr uint32_t CHIPS = 4;

// Sums of squares of a tile row on a core: 32 floats, S[4c + j] at line j / 2, column 2c + j % 2 of two 16-wide lines.
// A chip's block of the gathered data is two FP32 tiles, of which GROUP_ROWS rows fill six faces: tile row r has lines
// 8 (r % 2) .. + 7 of face r / 2, the first line of each of its cores and then the second.
constexpr uint32_t LINE_BYTES = 64, FACE_BYTES = 1024;
constexpr uint32_t CHIP_TILES = 2, CHIP_BYTES = CHIP_TILES * 4 * FACE_BYTES;
constexpr uint32_t USED_BYTES = GROUP_ROWS / 2 * FACE_BYTES;
constexpr uint32_t PACKETS = 2, PACKET_BYTES = USED_BYTES / PACKETS;

// Each half of the update comes over its own NoC. Tiles 0 1 2 6 and 3 4 5 7, for the compute kernel takes three at a time.
constexpr uint32_t HALF = TILES / 2;
constexpr uint32_t half_of(uint32_t tile) { return tile / 3 == 1 || tile == 7; }
constexpr uint32_t place_in_half(uint32_t tile) { return tile < 6 ? tile % 3 : 3; }
constexpr uint32_t tile_of(uint32_t half, uint32_t place) { return place < 3 ? 3 * half + place : 6 + half; }

constexpr uint32_t stick_offset(uint32_t row, uint32_t core, uint32_t line) {
    return row / 2 * FACE_BYTES + (row % 2 * 8 + line * ROW_CORES + core) * LINE_BYTES;
}

}  // namespace residual_norm

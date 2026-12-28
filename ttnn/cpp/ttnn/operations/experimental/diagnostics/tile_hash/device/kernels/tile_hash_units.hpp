// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdint.h>

// A work unit is up to C consecutive tiles of one tile row: chunk `u % chunks_per_row` of row `u / chunks_per_row`.
// The program factory sizes the units (tile_hash_program_factory.cpp); the reader and writer both decode them here.
struct TileHashUnit {
    uint32_t row;        // tile row, which is also the output page
    uint32_t col0;       // first tile column
    uint32_t num_tiles;  // C, or fewer for a row's last chunk
};

template <uint32_t Wt, uint32_t C, uint32_t chunks_per_row>
inline TileHashUnit tile_hash_unit(uint32_t u) {
    const uint32_t col0 = (u % chunks_per_row) * C;
    return {u / chunks_per_row, col0, (Wt - col0) < C ? (Wt - col0) : C};
}

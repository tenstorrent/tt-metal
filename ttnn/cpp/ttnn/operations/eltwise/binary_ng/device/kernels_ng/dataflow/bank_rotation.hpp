// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Offset into a core's contiguous tile range at which its reader and writer start; they wrap to the head of the range
// at the end. When the range length is a multiple of the DRAM bank count, every core would otherwise start on the same
// bank and all of them would hit that bank in lockstep, so core c starts on bank c % NUM_DRAM_BANKS instead.
inline uint32_t rotated_start_offset(uint32_t start_tile_id, uint32_t num_tiles) {
    if (num_tiles <= 1) {
        return 0;
    }
    const uint32_t core = start_tile_id / num_tiles;
    const uint32_t offset = (core % NUM_DRAM_BANKS + NUM_DRAM_BANKS - start_tile_id % NUM_DRAM_BANKS) % NUM_DRAM_BANKS;
    return offset < num_tiles ? offset : 0;
}

// Both kernels visit the tail first, then wrap to the head of the range. Both must use this function: a different order
// puts output tiles in the wrong pages.
template <typename Visit>
inline void visit_rotated_tile_ranges(uint32_t start_tile_id, uint32_t num_tiles, const Visit& visit) {
    if (num_tiles == 0) {
        return;
    }
    const uint32_t rotation = rotated_start_offset(start_tile_id, num_tiles);
    visit(start_tile_id + rotation, num_tiles - rotation);
    if (rotation != 0) {
        visit(start_tile_id, rotation);
    }
}

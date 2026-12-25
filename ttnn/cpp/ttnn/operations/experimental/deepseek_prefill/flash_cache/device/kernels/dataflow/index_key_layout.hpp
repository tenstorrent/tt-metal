// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "history_layout.hpp"

namespace flash_keys {
constexpr uint32_t tile_bytes = 1088;
constexpr uint32_t workers = 32;
constexpr uint32_t tiles_per_stripe = 4;

// Absolute pair rows [0, stop) end on a whole 32-row stripe. On rewind
// 'first' may bisect a stripe, leaving its first two tile faces in storage.
constexpr uint32_t prefix_tiles(uint32_t row, uint32_t chip) {
    return tiles_per_stripe * (row / flash_pairs::slab + (row % flash_pairs::slab >= (chip + 1) * 32));
}

constexpr uint32_t next_tile(uint32_t begin, uint32_t worker) {
    return begin + (worker + workers - begin % workers) % workers;
}
}  // namespace flash_keys

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdint.h>

// Tile at position i of the order in which ln_split handles the tiles [t0, t1): head, tail, the full rows.
inline uint32_t tile_at(uint32_t i, uint32_t t0, uint32_t t1, uint32_t head, uint32_t tail) {
    return i < head ? t0 + i : i < head + tail ? t1 - tail + (i - head) : t0 + (i - tail);
}

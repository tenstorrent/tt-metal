// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Quasar batch_norm: the work split shared by the reader, compute and writer kernels.
//
// A node owns the tiles [tile_start, tile_start + num_tiles) of the input, numbered plane * HtWt + t with
// plane = n * channels + c, and num_tiles is a multiple of its compute units C. Every unit takes a run of
// steps = num_tiles / C consecutive tiles: in step i unit u takes tile tile_start + u * steps + i. Every
// tile belongs to exactly one unit of one node: nothing is computed, read or written twice, and the units of
// a node work on different planes wherever the node has a plane per unit.
//
// A unit needs the scale / shift of its tile's channel, so it folds them again when its tile enters another
// plane. The units fed by one reader hart (u, u + R, ...) share that hart's params ring, which hands entries
// to them in a fixed rotation, so they fold together: when any of them enters another plane. With R == C
// (the plans the op chooses) a unit folds exactly when its own plane changes.

#pragma once

#include <cstdint>

namespace batch_norm {

constexpr uint32_t tile_of(uint32_t tile_start, uint32_t steps, uint32_t unit, uint32_t step) {
    return tile_start + unit * steps + step;
}

// Whether `unit` folds a new scale / shift before the tile of `step`.
template <uint32_t HtWt, uint32_t C, uint32_t R>
inline bool folds_at(uint32_t tile_start, uint32_t steps, uint32_t unit, uint32_t step) {
    if (step == 0) {
        return true;
    }
    for (uint32_t u = unit % R; u < C; u += R) {
        const uint32_t tile = tile_of(tile_start, steps, u, step);
        if (tile / HtWt != (tile - 1) / HtWt) {
            return true;
        }
    }
    return false;
}

}  // namespace batch_norm

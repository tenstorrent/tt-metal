// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// conv2d, PADGRID's regime STAIR: the path over an M group's tiles and how its passes are dealt to the cluster's NEOs.
// One definition for the cluster's kernels (conv2d_padgrid_compute.cpp, conv2d_padgrid_writer.cpp), which must agree
// on every tile.
//
// The group's `rows` padded tile-rows x n_b channel tiles are ONE path: strips of two channel tiles (a last strip of
// one where n_b is odd), strip s top-down for even s and bottom-up for odd s, each strip's rows walked left to right
// and right to left in turn, so two consecutive tiles share a tile-row or a channel tile. The path is cut into passes
// of `length` tiles (the host's stair_len; the path's last pass is what is left), and the passes are dealt to the
// cluster's NEOs in turn: NEO t's pass u is the path's pass u * neos + t.

#include <cstdint>

namespace conv2d_padgrid {

// q -> (r, c): the tile of position q of the path, on a group of `rows` tile-rows (at least one).
inline __attribute__((always_inline)) void stair_tile(
    uint32_t q, uint32_t rows, uint32_t n_b, uint32_t& r, uint32_t& c) {
    // The strips before it are two tiles wide. Counted, not divided: a thread works this out for every tile of its
    // passes, and a path has few strips.
    uint32_t s = 0, w = q;
    while (w >= 2 * rows) {
        w -= 2 * rows;
        ++s;
    }
    uint32_t i = w, x = 0;
    if (n_b - 2 * s >= 2) {
        i = w >> 1;
        x = (w & 1) ^ (i & 1);
    }
    r = (s & 1) ? rows - 1 - i : i;
    c = 2 * s + x;
}

// A pass's tiles on the path: the position of its first tile, and how many (none for a pass past the path's end).
struct StairPass {
    uint32_t first;
    uint32_t count;
};

// Pass `pass` of NEO `neo`, of `neos` NEOs a cluster, on a path of `tiles` tiles cut into passes of `length`.
inline __attribute__((always_inline)) StairPass
stair_pass(uint32_t pass, uint32_t neos, uint32_t neo, uint32_t length, uint32_t tiles) {
    const uint32_t first = (pass * neos + neo) * length;
    const uint32_t left = tiles > first ? tiles - first : 0;
    return {first, left < length ? left : length};
}

}  // namespace conv2d_padgrid

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// conv2d, PADGRID's regimes STAIR and BLOCKS: how an M group's tiles are dealt to the cluster's NEOs as passes. One
// definition for the cluster's kernels (conv2d_padgrid_compute.cpp, conv2d_padgrid_writer.cpp), which must agree on
// every tile, and for the host's plan of BLOCKS.
//
// STAIR. The group's `rows` padded tile-rows x n_b channel tiles are ONE path: strips of two channel tiles (a last
// strip of one where n_b is odd), strip s top-down for even s and bottom-up for odd s, each strip's rows walked left to
// right and right to left in turn, so two consecutive tiles share a tile-row or a channel tile. The path is cut into
// passes of `length` tiles (the host's stair_len; the path's last pass is what is left), and the passes are dealt to
// the cluster's NEOs in turn: NEO t's pass u is the path's pass u * neos + t.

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

// BLOCKS. The group has an even count of channel tiles: `strips` strips of two, which divide the cluster's NEOs. Its
// tile-rows are dealt in rounds of ROW GROUPS: a round is neos / strips row groups, one below the other from where the
// round before ended, each of the round's height in tile-rows (`rows` in the rounds before `late_round`, `late_rows`
// from it on). A pass is one row group x one strip: a BLOCK of height x 2 tiles, whose tile j (the j-th the pass
// packs) is its tile-row j / 2 and the strip's channel tile j mod 2. NEO t takes row group t / strips and strip
// t mod strips of every round, so a round's passes lie side by side at the head of what the group has left, and
// every NEO has as many tile-rows a round. A row group that reaches past the group's last tile-row ends there.

// A pass's block: the group's tile-rows [row, row + rows) x the two channel tiles of strip `strip`; no tile-row
// (rows == 0) where the group has none left for the NEO in the round.
struct Block {
    uint32_t row;
    uint32_t rows;
    uint32_t strip;
};

// The block of NEO `neo` (of `neos` a cluster) in round `round`, on a group of `group_rows` tile-rows x `strips`
// strips.
inline __attribute__((always_inline)) Block block_of(
    uint32_t round,
    uint32_t neos,
    uint32_t neo,
    uint32_t strips,
    uint32_t rows,
    uint32_t late_rows,
    uint32_t late_round,
    uint32_t group_rows) {
    const uint32_t row_groups = neos / strips;  // of a round
    const uint32_t height = round < late_round ? rows : late_rows;
    // The tile-rows of a row-group's place in the rounds before, then of the round's row groups before the NEO's.
    const uint32_t before = round < late_round ? round * rows : late_round * rows + (round - late_round) * late_rows;
    const uint32_t first = before * row_groups + (neo / strips) * height;
    const uint32_t left = group_rows > first ? group_rows - first : 0;
    return {first, left < height ? left : height, neo % strips};
}

}  // namespace conv2d_padgrid

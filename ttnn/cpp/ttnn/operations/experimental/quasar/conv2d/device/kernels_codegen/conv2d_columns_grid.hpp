// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, regime COLUMNS: the padded grid of a 3x3 window at stride 1 with one zero of padding, and how
// its tile-rows are dealt. The host's rule and the kernels read the same arithmetic here (no kernel API is used).
//
// THE GRID. The output is computed on a grid that has one zero column behind every image row and one zero row behind
// every image: an image of h x w outputs takes (h + 1) x (w + 1) PADDED POSITIONS, position q = (n (h + 1) + i) (w + 1)
// + j of image n, row i, column j, and the call's positions are cut into tile-rows of 32 without regard to the images.
// A position is REAL where i < h and j < w (the output row (n h + i) w + j); the others compute garbage that is never
// stored. A zero column is the right padding of its row and the left padding of the next, a zero row the bottom
// padding of its image and the top padding of the next.
//
// THE BAND is the same grid as input sticks, halo() sticks further on: band stick g holds the input stick of padded
// position g - halo() where that is real, zeros elsewhere. The window stick of position q for tap (a, b) is band stick
// q + tap(a, b): a tap's 32 rows of a tile-row are 32 consecutive sticks of the band.
//
// THE PARTS. The padded tile-rows are dealt to `parts` clusters of a column as evenly as whole tile-rows allow, the
// first parts the larger; a part's tile-rows to the cluster's NEOs the same way.
//
// THE WAY HOME. A tile-row of the output is 32 real positions, which with the zero columns and rows between them lie
// in two or more padded tile-rows, and so in the parts of those: the core that holds the tile-row's shard reads its
// rows from a core of each of them (conv2d_columns_move.cpp). Where the parts are large the tile-rows of two parts
// are enough; where a part is a tile-row or two (small images at a small batch) they can be those of three. The
// movers have room for kMostHomeParts, and the plan takes a call only where no tile-row of the output has more
// (most_home_parts: the host's rule and the kernel's static_assert).

#pragma once

#include <cstdint>

namespace conv2d_columns {

constexpr uint32_t kTile = 32;   // rows of a tile
constexpr uint32_t kFace = 16;   // rows of a face
constexpr uint32_t kWindow = 3;  // the window's rows and columns

struct Grid {
    uint32_t batch, h, w;  // images; an image's rows and columns (the output's are the input's)

    constexpr uint32_t wp() const { return w + 1; }
    constexpr uint32_t hp() const { return h + 1; }
    constexpr uint32_t image() const { return hp() * wp(); }
    constexpr uint32_t positions() const { return batch * image(); }
    constexpr uint32_t tile_rows() const { return (positions() + kTile - 1) / kTile; }
    constexpr uint32_t outputs() const { return batch * h * w; }
    // The sticks of the band ahead of a position's own: its window's first tap reads that far back.
    constexpr uint32_t halo() const { return wp() + 1; }
    // Tap (a, b): its stick of a position, in band sticks from the position's first tap.
    constexpr uint32_t tap(uint32_t a, uint32_t b) const { return a * wp() + b; }
    // The padded position of output row o.
    constexpr uint32_t position(uint32_t o) const {
        const uint32_t n = o / (h * w), r = o % (h * w);
        return n * image() + (r / w) * wp() + r % w;
    }
    // The real positions below padded position q: the output row of the first real position at or after q.
    constexpr uint32_t reals_below(uint32_t q) const {
        const uint32_t n = q / image(), r = q % image();
        if (n >= batch) {
            return outputs();
        }
        const uint32_t i = r / wp(), j = r % wp();
        return i >= h ? (n + 1) * h * w : (n * h + i) * w + (j < w ? j : w);
    }
    // The band of the padded tile-rows [first, first + rows): its first band stick and its sticks.
    constexpr uint32_t band_first(uint32_t first) const { return first * kTile; }
    constexpr uint32_t band_sticks(uint32_t rows) const { return rows * kTile + 2 * halo(); }
};

// `count` things dealt to `shares` as evenly as whole ones allow, the first shares the larger: share s's first and
// its count.
constexpr uint32_t dealt_count(uint32_t count, uint32_t shares, uint32_t s) {
    return count / shares + (s < count % shares ? 1 : 0);
}
constexpr uint32_t dealt_first(uint32_t count, uint32_t shares, uint32_t s) {
    return s * (count / shares) + (s < count % shares ? s : count % shares);
}

// The part of padded tile-row p, the grid's tile-rows dealt to `parts`.
constexpr uint32_t part_of(const Grid& grid, uint32_t parts, uint32_t p) {
    uint32_t part = 0;
    while (part + 1 < parts && p >= dealt_first(grid.tile_rows(), parts, part + 1)) {
        ++part;
    }
    return part;
}

// The padded tile-rows [first, second] in which the real rows of the output's tile-row `shard` lie, and the parts
// those are tile-rows of.
struct TileRows {
    uint32_t first, second;
};
constexpr TileRows home_rows(const Grid& grid, uint32_t shard) {
    const uint32_t o0 = shard * kTile;
    const uint32_t o1 = o0 + kTile < grid.outputs() ? o0 + kTile : grid.outputs();
    return {grid.position(o0) / kTile, grid.position(o1 - 1) / kTile};
}
constexpr uint32_t home_parts(const Grid& grid, uint32_t parts, uint32_t shard) {
    const TileRows rows = home_rows(grid, shard);
    return part_of(grid, parts, rows.second) - part_of(grid, parts, rows.first) + 1;
}
// The most parts a tile-row of the output may come home from, and the most that any tile-row of the grid's output
// does.
constexpr uint32_t kMostHomeParts = 2;
constexpr uint32_t most_home_parts(const Grid& grid, uint32_t parts) {
    uint32_t most = 0;
    for (uint32_t shard = 0; shard * kTile < grid.outputs(); ++shard) {
        const uint32_t in_parts = home_parts(grid, parts, shard);
        most = in_parts > most ? in_parts : most;
    }
    return most;
}

// A walk over the IMAGE ROWS of the grid in their order, image after image: an image row `row` (of batch * h) is w
// real positions from padded position q on, which are the output rows (the input sticks) row * w and up. A step
// costs no division.
struct RowWalk {
    uint32_t row, i, q;  // the image row, its row of its image, its first padded position
    constexpr void step(const Grid& grid) {
        ++row;
        q += grid.wp();
        if (++i == grid.h) {
            i = 0;
            q += grid.wp();  // the image's zero row
        }
    }
};
constexpr RowWalk row_at(const Grid& grid, uint32_t row) {
    const uint32_t n = row / grid.h, i = row % grid.h;
    return {row, i, n * grid.image() + i * grid.wp()};
}

// A PIECE of the way home: `rows` consecutive real rows of a padded tile-row, from its row `src_row` on, that are
// consecutive rows of the output from output row `out_row` on, inside one face on both sides (rows of 16 values are
// contiguous in a face of a tile). for_pieces calls f(piece, i) for every piece of the padded tile-rows
// [first, first + rows), i being the piece's tile-row of them, in the order of the output's rows.
struct Piece {
    uint32_t src_row, out_row, rows;
};
template <typename F>
constexpr void for_pieces(const Grid& grid, uint32_t first, uint32_t rows, F&& f) {
    const uint32_t p0 = first * kTile, p1 = (first + rows) * kTile;
    const uint32_t end = grid.batch * grid.h;
    for (RowWalk at = row_at(grid, (p0 / grid.image()) * grid.h); at.row < end && at.q < p1; at.step(grid)) {
        uint32_t a = at.q > p0 ? at.q : p0;
        const uint32_t b = at.q + grid.w < p1 ? at.q + grid.w : p1;
        if (a >= b) {
            continue;
        }
        uint32_t o = at.row * grid.w + (a - at.q);
        while (a < b) {
            uint32_t n = b - a;
            n = n < kFace - a % kFace ? n : kFace - a % kFace;
            n = n < kFace - o % kFace ? n : kFace - o % kFace;
            f(Piece{a % kTile, o, n}, a / kTile - first);
            a += n;
            o += n;
        }
    }
}

}  // namespace conv2d_columns

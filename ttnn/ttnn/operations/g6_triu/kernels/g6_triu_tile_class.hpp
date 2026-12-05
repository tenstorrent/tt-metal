// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_triu tile classifier, shared by reader and writer so both classify every tile of a
// core's cyclic list identically (push count == wait count by construction; slots are
// list positions, so push/pop are always the nominal block_tiles).
//
//   keep(i, j) = (j - i >= d)
//   delta      = 32*tc - 32*tr - d            (int32)
//   keep  tile : delta >= 31                  (every element kept)
//   zero  tile : delta <= -32                 (every element zeroed)
//   edge  tile : otherwise; in-tile row r zeroes its first z(r) = clamp(r - delta, 0, 32) elements
//
// The cursor walks a core's list t = first + m * stride without divisions: (tr, tc) of t is
// advanced by (stride / Wt, stride % Wt) with one carry, and tr wraps at Ht so a batched
// (folded-leading-dim) flat index gives every matrix the same mask.

#pragma once

#include <stdint.h>

namespace g6_triu {

constexpr uint32_t TILE_DIM = 32;

enum class TileClass : uint8_t { Keep, Edge, Zero };

struct TileCursor {
    uint32_t t;   // flat output tile index (= interleaved page id)
    uint32_t tr;  // tile row within its matrix
    uint32_t tc;  // tile column

    FORCE_INLINE int32_t delta(int32_t d) const {
        return static_cast<int32_t>(TILE_DIM * tc) - static_cast<int32_t>(TILE_DIM * tr) - d;
    }
};

FORCE_INLINE TileClass classify(int32_t delta) {
    if (delta >= static_cast<int32_t>(TILE_DIM) - 1) {
        return TileClass::Keep;
    }
    if (delta <= -static_cast<int32_t>(TILE_DIM)) {
        return TileClass::Zero;
    }
    return TileClass::Edge;
}

template <uint32_t Wt, uint32_t Ht, uint32_t stride>
FORCE_INLINE TileCursor make_cursor(uint32_t first_tile) {
    const uint32_t row = first_tile / Wt;
    return TileCursor{first_tile, row % Ht, first_tile - row * Wt};
}

template <uint32_t Wt, uint32_t Ht, uint32_t stride>
FORCE_INLINE void advance(TileCursor& c) {
    constexpr uint32_t row_step = stride / Wt;
    constexpr uint32_t col_step = stride % Wt;
    c.t += stride;
    c.tc += col_step;
    c.tr += row_step;
    if (c.tc >= Wt) {
        c.tc -= Wt;
        c.tr += 1;
    }
    while (c.tr >= Ht) {
        c.tr -= Ht;
    }
}

}  // namespace g6_triu

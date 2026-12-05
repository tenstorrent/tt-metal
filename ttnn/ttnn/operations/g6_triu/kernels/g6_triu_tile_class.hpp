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

#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"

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

// R3 bank-staggered walk. A core visits its list positions m = rot, rot+1, ..., core_tiles-1, 0, ..., rot-1
// (rot is a per-core runtime arg computed once on the host, 0 = the plain R2 order). With a contiguous
// assignment whose per-core run divides the DRAM bank count (c1: 4 tiles, 8 banks) every core would otherwise
// open its walk on the same couple of banks; rotating each core's start spreads the grid's concurrent
// requests over all banks. Both kernels walk with the same Walk, so their ownership counters still agree.
struct Walk : TileCursor {
    uint32_t to_wrap;  // steps left before the walk jumps back to list position 0
    uint32_t first;    // flat tile index of list position 0
};

template <uint32_t Wt, uint32_t Ht, uint32_t stride>
FORCE_INLINE Walk make_walk(uint32_t first_tile, uint32_t rot, uint32_t core_tiles) {
    return Walk{make_cursor<Wt, Ht, stride>(first_tile + rot * stride), core_tiles - rot, first_tile};
}

template <uint32_t Wt, uint32_t Ht, uint32_t stride>
FORCE_INLINE void advance(Walk& w) {
    if (--w.to_wrap == 0) {
        static_cast<TileCursor&>(w) = make_cursor<Wt, Ht, stride>(w.first);
        w.to_wrap = 0xFFFFFFFFu;  // at most one wrap per walk
    } else {
        advance<Wt, Ht, stride>(static_cast<TileCursor&>(w));
    }
}

// R2 cross-RISC write ownership. Within each class stream (zero tiles, keep/edge tiles) of a core's
// list, the i-th tile of that class is written by the reader iff reader_owns<num, den>(i); both kernels walk
// the same list in the same order and keep the same per-class counters, so they agree on every owner.
// num/den spreads the reader's share evenly (Bresenham): num = 0 -> writer writes all (Phase 0 / R1 path),
// num = den -> reader writes all.
template <uint32_t num, uint32_t den>
FORCE_INLINE bool reader_owns(uint32_t i) {
    static_assert(den > 0 && num <= den, "reader share must be num/den with 0 <= num <= den");
    if constexpr (num == 0) {
        return false;
    } else if constexpr (num == den) {
        return true;
    } else {
        return ((i + 1) * num) / den != (i * num) / den;
    }
}

// Edge-mask placement (host knob EDGE_MASK_RISC): Reader = the reader clears every edge tile after its read
// barrier, before the push; Owner = the RISC that writes an edge tile clears it just before writing it;
// Split = every edge tile is cut in two: the reader clears in-tile rows [0, 16) (faces 0-1, the first half
// page) and writes that half on NoC0, the writer clears rows [16, 32) (faces 2-3) and writes the second half
// on NoC1. The halves are disjoint in L1 and in DRAM, so the two RISCs need no extra hand-off. Edge tiles do
// not take part in the keep/edge write share under Split (they are always halved).
enum class EdgeMask : uint32_t { Reader = 0, Owner = 1, Split = 2 };

// Does tile class `cls` advance the keep/edge write-share counter? (Split edge tiles are halved, not owned.)
template <EdgeMask edge_mask>
FORCE_INLINE bool in_nz_share(TileClass cls) {
    if constexpr (edge_mask == EdgeMask::Split) {
        return cls == TileClass::Keep;
    } else {
        return cls != TileClass::Zero;
    }
}

constexpr uint32_t FACE_DIM = 16;

// Zero the first z(r) = clamp(r - delta, 0, 32) elements of every row r in [r_begin, r_end) of one tile.
// Faces: 0 = rows 0-15 / cols 0-15, 1 = rows 0-15 / cols 16-31, 2 = rows 16-31 / cols 0-15, 3 = rows 16-31 / cols
// 16-31. ElemBytes is derived from the page size (single source: the host's page_bytes CT arg).
template <uint32_t ElemBytes, uint32_t r_begin = 0, uint32_t r_end = TILE_DIM>
FORCE_INLINE void mask_edge_tile(uint32_t tile_addr, int32_t delta) {
    constexpr uint32_t FACE_ROW_BYTES = FACE_DIM * ElemBytes;
    constexpr uint32_t FACE_BYTES = FACE_DIM * FACE_ROW_BYTES;
    for (uint32_t r = r_begin; r < r_end; ++r) {
        int32_t z = static_cast<int32_t>(r) - delta;
        if (z <= 0) {
            continue;
        }
        const uint32_t zu = z >= static_cast<int32_t>(TILE_DIM) ? TILE_DIM : static_cast<uint32_t>(z);
        const uint32_t row_face = r < FACE_DIM ? 0 : 2;
        const uint32_t row_base = tile_addr + row_face * FACE_BYTES + (r % FACE_DIM) * FACE_ROW_BYTES;
        const uint32_t left = zu < FACE_DIM ? zu : FACE_DIM;
        dataflow_kernel_lib::fill_l1_range<ElemBytes>(row_base, left * ElemBytes, 0);
        if (zu > FACE_DIM) {
            dataflow_kernel_lib::fill_l1_range<ElemBytes>(row_base + FACE_BYTES, (zu - FACE_DIM) * ElemBytes, 0);
        }
    }
}

// Split edge store (EdgeMask::Split): one RISC's half of an edge tile = face row `fr` (0: in-tile rows 0-15,
// faces 0-1, the reader's; 1: rows 16-31, faces 2-3, the writer's). Per face: fully zero -> its bytes come
// from the core-local zero page (no RISC-V stores); fully kept -> written as read; otherwise its zeroed row
// prefixes are cleared with RISC-V stores first. Same-source neighbours coalesce into one half-page write.
//   element (r, c) zeroed  <=>  c - r + delta < 0
FORCE_INLINE bool face_all_zero(uint32_t fr, uint32_t fc, int32_t delta) {
    return static_cast<int32_t>(FACE_DIM * fc + FACE_DIM - 1) - static_cast<int32_t>(FACE_DIM * fr) + delta < 0;
}

template <uint32_t ElemBytes>
FORCE_INLINE void mask_face(uint32_t tile_addr, uint32_t fr, uint32_t fc, int32_t delta) {
    constexpr uint32_t FACE_ROW_BYTES = FACE_DIM * ElemBytes;
    constexpr uint32_t FACE_BYTES = FACE_DIM * FACE_ROW_BYTES;
    const uint32_t face_base = tile_addr + (2 * fr + fc) * FACE_BYTES;
    for (uint32_t rr = 0; rr < FACE_DIM; ++rr) {
        // zeroed cols of this face row: clamp(r - delta - 16*fc, 0, 16)
        const int32_t z = static_cast<int32_t>(FACE_DIM * fr + rr) - delta - static_cast<int32_t>(FACE_DIM * fc);
        if (z <= 0) {
            continue;
        }
        const uint32_t zu = z >= static_cast<int32_t>(FACE_DIM) ? FACE_DIM : static_cast<uint32_t>(z);
        dataflow_kernel_lib::fill_l1_range<ElemBytes>(face_base + rr * FACE_ROW_BYTES, zu * ElemBytes, 0);
    }
}

template <uint32_t page_bytes, uint32_t fr, typename Accessor>
FORCE_INLINE void store_edge_half(
    uint32_t slot, int32_t delta, uint32_t zero_page_addr, const Accessor& out, uint32_t page_id) {
    constexpr uint32_t ElemBytes = page_bytes / (TILE_DIM * TILE_DIM);
    constexpr uint32_t face_bytes = page_bytes / 4;
    constexpr uint32_t half_off = fr * 2 * face_bytes;
    const bool z0 = face_all_zero(fr, 0, delta);
    const bool z1 = face_all_zero(fr, 1, delta);
    if (!z0) {
        mask_face<ElemBytes>(slot, fr, 0, delta);
    }
    if (!z1) {
        mask_face<ElemBytes>(slot, fr, 1, delta);
    }
    if (z0 == z1) {
        const uint32_t src = z0 ? zero_page_addr : slot + half_off;
        noc_async_write(src, out.get_noc_addr(page_id, half_off), 2 * face_bytes);
    } else {
        noc_async_write(z0 ? zero_page_addr : slot + half_off, out.get_noc_addr(page_id, half_off), face_bytes);
        noc_async_write(
            z1 ? zero_page_addr : slot + half_off + face_bytes,
            out.get_noc_addr(page_id, half_off + face_bytes),
            face_bytes);
    }
}

template <uint32_t page_bytes>
constexpr uint32_t elem_bytes_of() {
    constexpr uint32_t e = page_bytes / (TILE_DIM * TILE_DIM);
    static_assert(e * TILE_DIM * TILE_DIM == page_bytes, "page must be a whole 32x32 tile");
    return e;
}

}  // namespace g6_triu

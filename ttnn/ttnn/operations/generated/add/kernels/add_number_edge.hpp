// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// add, regime number_operand beside an MX result (ADD_NUMBER_EDGE): what reader_b and the compute
// kernel share.
//
// Why: an MX block is 32 values in face order (two 16-wide face rows of one face), with one shared scale. In an edge
// tile of a shape that is not tile-aligned, a block can hold a few real values and the tile's padding. The host's
// encoding of the reference has 0 in the padding; a Scalar-broadcast add puts `0 + number` there, which sets the
// block's scale above its real values and coarsens them. So an edge tile adds the number only where the tile is
// real:
//
//   W edge   (the last tile column when W % 32 != 0):  srcB Row broadcast of ROW_TILE, row 0 = n in the W % 32
//            valid columns and 0 beyond;
//   H edge   (the last tile-row of an image when H % 32 is odd: an even remainder pairs whole padding rows into
//            blocks of their own, which are never read back):  srcB Col broadcast of COL_TILE, column 0 = n in the
//            H % 32 valid rows and 0 beyond;
//   corner   (both):  b = row-broadcast(ROW_TILE) * (column-broadcast(COL_TILE) != 0), built in DEST on the vector
//            unit (a number 0 makes every b 0, which is still n there);
//   interior:  the Scalar broadcast of SCALAR_TILE (n at element [0][0]), as without the edge.
//
// The padding then holds a's padding + 0, which is 0 for an operand the host or this op encoded.
//
// reader_b posts the tiles for every NEO (edge_b_tiles entries per NEO, the host's NUMBER_EDGE_ENTRIES_PER_NEO, in
// this order) and writes only the lanes the broadcasts read (32 values of row 0 or column 0, nothing else) of the
// tiles the call's edges use; the compute kernel holds them for its whole share and walks its tiles in runs of one
// kind (Walk::for_each_run), one chain per run. The lane stores are reader_b's cost (serial
// before the NEOs start), so the tiles are as few as the edges need.

#pragma once

#include <cstdint>

namespace add_edge {

constexpr uint32_t TILE = 32;
constexpr uint32_t FACE = 16;

// the NEO's b tiles, in the order reader_b writes them
constexpr uint32_t SCALAR_TILE = 0, ROW_TILE = 1, COL_TILE = 2;

// edge kinds of a tile: a bit for each edge
constexpr uint32_t INTERIOR = 0, W_EDGE = 1, H_EDGE = 2, CORNER = 3;

// Element (r, c) of a 32x32 tile in face order (faces 16x16, row-major in the face, faces 0 1 / 2 3).
constexpr uint32_t element(uint32_t r, uint32_t c) {
    return ((r / FACE) * 2 + c / FACE) * FACE * FACE + (r % FACE) * FACE + c % FACE;
}

// The walk of a NEO's tiles over the result's 2D tile view (every dim but the last flattened, each image tile-padded
// on its own): cluster-local tile i is page base + (i / span) * span_step + (i % span) * col_step (the stream split:
// span = all, col_step = 1 or the bank stride; in place: span = the shard's columns, span_step = Wt); page p is tile
// column p % Wt of tile-row p / Wt, which is the image's tile-row (p / Wt) % Ht.
struct Walk {
    uint32_t base, span, span_step, col_step, Wt, Ht;
    bool w_edge, h_edge;

    uint32_t kind_of(uint32_t i) const {
        const uint32_t page = base + (i / span) * span_step + (i % span) * col_step;
        const uint32_t row = page / Wt;
        uint32_t kind = INTERIOR;
        if (w_edge && page - row * Wt == Wt - 1) {
            kind |= W_EDGE;
        }
        if (h_edge && row % Ht == Ht - 1) {
            kind |= H_EDGE;
        }
        return kind;
    }

    // f(kind, n) for each run of n consecutive tiles of one kind of NEO t of C, whose tiles are t, t+C, ...
    template <class F>
    void for_each_run(uint32_t t, uint32_t C, uint32_t my_tiles, F&& f) const {
        uint32_t j = 0;
        uint32_t kind = my_tiles ? kind_of(t) : INTERIOR;
        while (j < my_tiles) {
            uint32_t n = 1;
            uint32_t next = kind;
            while (j + n < my_tiles && (next = kind_of(t + (j + n) * C)) == kind) {
                ++n;
            }
            f(kind, n);
            j += n;
            kind = next;
        }
    }
};

#if !defined(COMPILE_FOR_TRISC)
// Whether a call reads b tile `kind`: the row tile on a W edge, the column tile on an H edge (both at a corner).
// reader_b posts every entry and writes only these.
constexpr bool tile_used(uint32_t kind, bool w_edge, bool h_edge) {
    return kind == ROW_TILE ? w_edge : kind == COL_TILE ? h_edge : true;
}

// reader_b: the lanes of one b tile of `kind` at L1 address `addr`, in a format of `elem_bytes` (2: bfloat16, the
// low half of `bits`; 4: float32). `wr` / `hr`: the valid columns / rows of an edge tile (TILE where that edge is
// not treated). SCALAR_TILE is written by the caller, as without an edge (one word at element 0). Returns the bytes
// from `addr` to flush out of the DM cache: past the last lane written, 0 for a tile this call does not read.
inline uint32_t write_lanes(uint32_t addr, uint32_t kind, uint32_t bits, uint32_t elem_bytes, uint32_t wr, uint32_t hr) {
    if (!tile_used(kind, wr < TILE, hr < TILE)) {
        return 0;
    }
    auto lane = [&](uint32_t k, uint32_t valid) { return k < valid ? bits : 0u; };
    volatile uint32_t* words = reinterpret_cast<volatile uint32_t*>(addr);
    if (elem_bytes == 4) {
        for (uint32_t k = 0; k < TILE; ++k) {
            words[kind == ROW_TILE ? element(0, k) : element(k, 0)] = kind == ROW_TILE ? lane(k, wr) : lane(k, hr);
        }
    } else if (kind == ROW_TILE) {
        // bfloat16 row 0: two lanes per word (element(0, k) is even for an even k)
        for (uint32_t k = 0; k < TILE; k += 2) {
            words[element(0, k) / 2] = (lane(k, wr) & 0xFFFFu) | (lane(k + 1, wr) << 16);
        }
    } else {
        volatile uint16_t* halves = reinterpret_cast<volatile uint16_t*>(addr);
        for (uint32_t k = 0; k < TILE; ++k) {
            halves[element(k, 0)] = static_cast<uint16_t>(lane(k, hr));
        }
    }
    const uint32_t last = kind == ROW_TILE ? element(0, TILE - 1) : element(TILE - 1, 0);
    return (last + 1) * elem_bytes;
}
#endif

}  // namespace add_edge

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_scatter, variant index_copy with a reduce (regime dest_rmw_reduce, R4): the argument layout, the unit geometry
// and the L1 layout of index_reduce.cpp. Single source of truth for the kernels and the host: the program factory fills
// the common args in this order, and the planner sizes the scratch CBs with l1_layout() below.
//
// x[a, clamp(index[k]), s] (+)= src[a, k, s] along d. The work unit is R consecutive rows (a *row group*, R = 2^rlog
// divides 16) of one face of one x tile: u = ((4 * g + f) << (4 - rlog)) + rg (x page g, face f, row group rg). A unit
// is owned by exactly one (core, RISC), which reads its rows, accumulates every term aimed at them (duplicates
// included) in float32 and writes them back: no update is lost and no two RISCs share a byte. The host picks R to
// fill the grid (REDUCE_UNITS_PER_RISC). Each unit's terms come from one *band* of positions:
//   rows  (d = rank - 2): band = x row >> rlog: a term is one src face row (16 elements) -> one x row of the unit;
//   cols  (d = rank - 1): band = x column >> 4: a term is one src face column (the unit's rows) -> one x column;
//   outer (d < rank - 2): band = the x tile's coordinate along d: a term is the unit's rows of one src face.
// A unit's *lanes* are its R rows (rows), its 16 columns (cols) or the whole unit (outer, lane 0); a lane counts its
// terms (the mean's divisor; a lane with none is left alone).

#pragma once

#include <cstdint>

namespace index_reduce {

enum DimKind : uint32_t { ROWS = 0, COLS = 1, OUTER = 2 };

namespace common_arg {
constexpr uint32_t index_addr = 0;       // index buffer (int32, TILE, 1-D: entry k at tile k / 32, row 0)
constexpr uint32_t src_addr = 1;         // src buffer (x.dtype, TILE); 0 for a number src
constexpr uint32_t x_addr = 2;           // x buffer, written in place
constexpr uint32_t value_bits = 3;       // value_src: the number's bits in x's dtype
constexpr uint32_t n = 4;                // index entries
constexpr uint32_t D = 5;                // x.size(d): entries clamp to [0, D - 1]
constexpr uint32_t H = 6;                // x rows per matrix (x.shape[-2]; 1 for a 1-D x)
constexpr uint32_t Ht = 7;               // ceil(H / 32)
constexpr uint32_t Wt = 8;               // x tile columns
constexpr uint32_t inner = 9;            // outer: x matrices per step along d (the dims between d and the last two)
constexpr uint32_t src_Ht = 10;          // src tile rows per matrix (rows: ceil(n / 32); else Ht)
constexpr uint32_t src_Wt = 11;          // src tile columns (cols: ceil(n / 32); else Wt)
constexpr uint32_t key_shift = 12;       // bucket key = (band - first band of the RISC) >> key_shift
constexpr uint32_t num_keys = 13;        // bucket capacity: ceil(bands / 2^key_shift) (a RISC uses its band range only)
constexpr uint32_t entry_block = 14;     // E: entries per entry block (a multiple of 32)
constexpr uint32_t unit_block = 15;      // U: units resident per unit block (rows + accumulator)
constexpr uint32_t stage_pieces = 16;    // src pieces per staging buffer (two buffers: one landing, one consumed)
constexpr uint32_t unit_rows_log2 = 17;  // rlog: R = 2^rlog rows per unit (R divides 16)
constexpr uint32_t Wv = 18;              // valid columns of x's last tile column (1..32; < 32: partial_tiles, R5)
}  // namespace common_arg

namespace core_arg {
constexpr uint32_t u_begin = 0;  // first unit of this core
constexpr uint32_t u_count = 1;  // units of this core: the reader RISC takes the first ceil(u_count / 2)
}  // namespace core_arg

constexpr uint32_t LANES = 16;
constexpr uint32_t ACC_ROW_BYTES = 4 * LANES;  // one float32 / int32 accumulator word per element of a unit row
constexpr uint32_t LANE_BYTES = 4 * LANES;     // per-lane term counts
constexpr uint32_t FLAG_BYTES = 16;            // per-unit flags (word 0: the rows are read and the lanes zeroed)
constexpr uint32_t ROW_PIECE_SLOT = 64;        // rows: a src face row lands at its DRAM offset mod 64
// The descriptor rings to the TRISC helpers (index_reduce_combine.hpp; cb_sync holds one ring per data-movement RISC)
constexpr uint32_t SLOTS = 8;        // descriptor slots per stream
constexpr uint32_t SLOT_BYTES = 64;  // one Item per slot

inline uint32_t round_up64(uint32_t b) { return (b + 63u) & ~63u; }
// An L1 slot for R face rows landing at their DRAM offset mod 64 (an odd first row starts 32 B in).
inline uint32_t rows_slot_bytes(uint32_t R, uint32_t face_row_bytes) { return round_up64(R * face_row_bytes + 32); }
// One resident unit: its x rows, its accumulator rows, its lane term counts and its flags.
inline uint32_t resident_unit_bytes(uint32_t R, uint32_t face_row_bytes) {
    return rows_slot_bytes(R, face_row_bytes) + (R * ACC_ROW_BYTES) + LANE_BYTES + FLAG_BYTES;
}

// One RISC's region of each scratch CB (each CB holds two: role 0, then role 1). Everything 64-B aligned.
struct L1Layout {
    uint32_t entries_bytes;  // E int32 entries (one 128-B slot per index tile: face 0 row 0, face 1 row 0)
    uint32_t buckets_bytes;  // (num_keys + 1) bucket bounds, then 2 E words: the bucketed ids (fixed-capacity buckets
                             // over all 2 E; a counting sort: E ids, then E words of its scratch)
    uint32_t xslot_bytes;    // one unit's rows of x
    uint32_t units_bytes;    // U x {x rows, accumulator, lane counts, flags}
    uint32_t piece_slot;     // one staged src piece
    uint32_t stage_bytes;    // stage_bufs x stage_pieces x piece slot (trisc_combine: stage_bufs, was 2)
};
inline L1Layout l1_layout(
    uint32_t dim_kind,
    uint32_t E,
    uint32_t num_keys,
    uint32_t U,
    uint32_t stage_pieces,
    uint32_t R,
    uint32_t face_row_bytes,
    uint32_t stage_bufs) {
    L1Layout l;
    l.entries_bytes = round_up64(4 * E);
    l.buckets_bytes = round_up64(4 * (num_keys + 1) + 8 * E);
    l.xslot_bytes = rows_slot_bytes(R, face_row_bytes);
    l.units_bytes = round_up64(U * resident_unit_bytes(R, face_row_bytes));
    l.piece_slot = dim_kind == ROWS ? ROW_PIECE_SLOT : l.xslot_bytes;
    l.stage_bytes = round_up64(stage_bufs * stage_pieces * l.piece_slot);
    return l;
}

// A unit: rows [r0, r0 + vr) of face f (row half rh, column half ch) of x page g = (lead * Ht + t) * Wt + c, and its
// band. vr = 0: the rows are x's padding (no terms). vc: the face's valid columns (16, or fewer in the last tile column
// of a row width ending mid-tile; 0: the face is x's padding, no terms); only columns < vc are ever finished, so x's
// padding columns go back with the bits they were read with.
struct Unit {
    uint32_t g;
    uint32_t f;
    uint32_t rh;
    uint32_t ch;
    uint32_t t;
    uint32_t c;
    uint32_t lead;
    uint32_t r0;
    uint32_t vr;
    uint32_t vc;
    uint32_t band;
};

// The units of a RISC walked in order without a division per step (unit u + 1 from u).
template <uint32_t dim_kind>
struct UnitWalk {
    uint32_t H, Ht, Wt, Wv, inner, D, rlog, groups;
    uint32_t rg, f, c, t, lead, a_in, dc;
    uint32_t g;
    void seek(uint32_t u) {
        rg = u & (groups - 1);
        const uint32_t q = u >> (4 - rlog);
        f = q & 3u;
        g = q >> 2;
        c = g % Wt;
        const uint32_t row = g / Wt;
        t = row % Ht;
        lead = row / Ht;
        a_in = lead % inner;
        dc = (lead / inner) % D;
    }
    void next() {
        if (++rg < groups) {
            return;
        }
        rg = 0;
        if (++f < 4) {
            return;
        }
        f = 0;
        ++g;
        if (++c < Wt) {
            return;
        }
        c = 0;
        if (++t < Ht) {
            return;
        }
        t = 0;
        ++lead;
        if (++a_in < inner) {
            return;
        }
        a_in = 0;
        if (++dc == D) {
            dc = 0;
        }
    }
    Unit unit() const {
        Unit un;
        un.g = g;
        un.f = f;
        un.rh = f >> 1;
        un.ch = f & 1u;
        un.t = t;
        un.c = c;
        un.lead = lead;
        un.r0 = rg << rlog;
        const uint32_t tile_rows = H - 32 * t < 32 ? H - 32 * t : 32;
        const uint32_t first = 16 * un.rh + un.r0;  // the unit's first row in its tile
        const uint32_t R = 1u << rlog;
        un.vr = tile_rows > first ? (tile_rows - first < R ? tile_rows - first : R) : 0;
        const uint32_t tile_cols = c + 1 == Wt ? Wv : 32;
        const uint32_t first_col = 16 * un.ch;
        un.vc = tile_cols > first_col ? (tile_cols - first_col < 16 ? tile_cols - first_col : 16) : 0;
        if constexpr (dim_kind == ROWS) {
            un.band = (32 * t + first) >> rlog;
        } else if constexpr (dim_kind == COLS) {
            un.band = 2 * c + un.ch;
        } else {
            un.band = dc;
        }
        return un;
    }
};

// The band of a clamped position p (rows: R positions per band; cols: 16; outer: one).
template <uint32_t dim_kind>
inline __attribute__((always_inline)) uint32_t band_of(uint32_t p, uint32_t rlog) {
    return dim_kind == OUTER ? p : (dim_kind == ROWS ? p >> rlog : p >> 4);
}

}  // namespace index_reduce

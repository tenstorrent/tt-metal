// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The TRISC-safe part of the gather regimes (geometry, walk, stage view, picks; no dataflow-API include), so the three
// TRISCs (gather_trisc.cpp, Perf 1) run the same walk and picks as the data-movement RISCs. gather_common.hpp adds the
// dataflow pieces (row_gather_common.hpp) for the reader / writer.
//
// aten_gather / gather (R2) — the unit walk, the staged-block layout and pick_block, shared by the reader and the
// writer of the three gather regimes (one compile-time variant each, chosen by select_variant on the host):
//
//   REGIME_COLS  (gather_cols_staged_row)  out[.., r, c] = x[.., r, clamp(idx[.., r, c])]
//       block = this core's output tiles of one output tile row (o, R); stage_row_block stages x's tile row
//       (xm(o), R) — only the face rows of the output's valid rows — once per block.
//   REGIME_ROWS  (gather_rows)             out[.., r, c] = x[.., clamp(idx[.., r, c]), c]
//       block = this core's output tiles of one output tile column (o, C) (units ordered with R innermost);
//       the stage is x's tile column (xm(o), C): every x tile row of it, whole tiles.
//   REGIME_OUTER (gather_outer)            out[i] = x[i_0, .., clamp(idx[i]), .., r, c] (dim d before the last two)
//       block = this core's output tiles of one tile position (p', q', t') (units ordered with the index position k
//       along d innermost); the stage is the A = x.size(d) x tiles at that tile position.
//
// The index has the output's shape, so the index tile of an output tile is the index page with the output's page
// number; x is addressed with x's own geometry (the index may be smaller than x along every dim but d): an output
// matrix o maps to x's matrix through a mixed-radix map of the leading dims (MixedRadixMap, strides in x pages).
//
// pick_block (both RISCs): every output element (r, c) of the valid rows r < vr loads its index entry, clamps it
// (signed) to [0, last], and copies one element of the stage with a RISC load / store (bits never pass a float
// path). The stage address of an element is
//     base(face, j) + c' * step + ((v >> 4) << sa) + ((v & 15) << sb)
// with (base, step, sa, sb) per regime (StageView): it is a face-row base of the stage plus the entry's place along
// the gathered axis. pick_rows splits a tile's 2 * vr face rows (q = face column * vr + row) between the pickers at
// host-chosen points (1/256 of 2 * vr): the reader, the writer and (Perf 1, when the tiles hold >= 2 valid rows) the
// three TRISCs — 5 pickers per core instead of 2.

#include <stdint.h>
#include <type_traits>

#include "internal/risc_attribs.h"
#include "aten_gather_args.hpp"

#ifndef FORCE_INLINE
#define FORCE_INLINE inline __attribute__((always_inline))
#endif

namespace gather {

constexpr uint32_t TILE_HEIGHT = 32;
constexpr uint32_t TILE_WIDTH = 32;
constexpr uint32_t FACE_HEIGHT = 16;
constexpr uint32_t FACE_WIDTH = 16;

// zero_face_row_tail / tile_cols: the one definition (row_gather_common.hpp re-exports them into row_gather).
template <uint32_t elem_bytes, uint32_t face_row_bytes>
inline void zero_face_row_tail(uint32_t row, uint32_t c0) {
    uint32_t a = row + c0 * elem_bytes;
    if constexpr (elem_bytes == 2) {
        if (a & 2) {
            *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(a) = 0;
            a += 2;
        }
    }
    for (const uint32_t row_end = row + face_row_bytes; a < row_end; a += sizeof(uint32_t)) {
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a) = 0;
    }
}

template <uint32_t last_cols>
inline uint32_t tile_cols(uint32_t c, uint32_t col_tiles) {
    if constexpr (last_cols >= TILE_WIDTH) {
        return TILE_WIDTH;
    } else {
        return c + 1 == col_tiles ? last_cols : TILE_WIDTH;
    }
}

constexpr uint32_t REGIME_COLS = 0;
constexpr uint32_t REGIME_ROWS = 1;
constexpr uint32_t REGIME_OUTER = 2;
constexpr uint32_t MAX_MAP_DIMS = ::aten_gather::MAX_MAP_DIMS;  // rank <= 8: at most 6 leading dims

constexpr uint32_t ilog2(uint32_t v) {
    uint32_t s = 0;
    while ((1u << s) < v) {
        ++s;
    }
    return s;
}

// Output matrix index (over the index's leading dims) -> x page offset (over x's leading dims, x's strides). Host
// merges contiguous dims and pads the front with (size 1, stride 0).
struct MixedRadixMap {
    uint32_t size[MAX_MAP_DIMS];
    uint32_t stride[MAX_MAP_DIMS];

    uint32_t operator()(uint32_t o) const {
        uint32_t x = 0;
        for (int32_t k = MAX_MAP_DIMS - 1; k >= 0; --k) {
            const uint32_t q = o / size[k];
            x += (o - q * size[k]) * stride[k];
            o = q;
        }
        return x;
    }
};

// RT args shared by both kernels (same layout from `base`; WORDS of them).
struct Geometry {
    static constexpr uint32_t WORDS = ::aten_gather::GEOMETRY_WORDS;
    uint32_t core_first;     // first unit of this core
    uint32_t core_num;       // units of this core
    uint32_t inner;          // units per block key (cols: out tile cols; rows: out tile rows; outer: index.size(d))
    uint32_t last;           // clamp bound: x.size(d) - 1
    uint32_t out_rows;       // rows of every output matrix (index.size(-2); 1 for a 1-D index)
    uint32_t out_row_tiles;  // output tile rows per matrix
    uint32_t out_col_tiles;  // output tile columns per matrix
    uint32_t x_col_tiles;    // x tile columns per matrix (cols: tiles of the staged row)
    uint32_t stage_count;    // x tiles of one stage (cols: x_col_tiles; rows: x tile rows; outer: A)
    uint32_t stage_stride;   // x pages between consecutive stage tiles
    uint32_t qt_tiles;       // outer: output tiles of one index position k (QT')
    uint32_t t_tiles;        // outer: output tiles per output matrix (T')
    MixedRadixMap map_a;     // cols / rows: output matrix -> x pages; outer: dims before d
    MixedRadixMap map_b;     // outer: dims between d and the last two (identity-free otherwise)

    // The TRISC split: core_first / core_num per core from core_base, the shared words (inner .. map_b) from the
    // common args at common_base.
    static Geometry load_split(uint32_t core_base, uint32_t common_base) {
        Geometry g;
        g.core_first = get_arg_val<uint32_t>(core_base);
        g.core_num = get_arg_val<uint32_t>(core_base + 1);
        uint32_t a = common_base;
        g.inner = get_common_arg_val<uint32_t>(a++);
        g.last = get_common_arg_val<uint32_t>(a++);
        g.out_rows = get_common_arg_val<uint32_t>(a++);
        g.out_row_tiles = get_common_arg_val<uint32_t>(a++);
        g.out_col_tiles = get_common_arg_val<uint32_t>(a++);
        g.x_col_tiles = get_common_arg_val<uint32_t>(a++);
        g.stage_count = get_common_arg_val<uint32_t>(a++);
        g.stage_stride = get_common_arg_val<uint32_t>(a++);
        g.qt_tiles = get_common_arg_val<uint32_t>(a++);
        g.t_tiles = get_common_arg_val<uint32_t>(a++);
        for (uint32_t k = 0; k < MAX_MAP_DIMS; ++k) {
            g.map_a.size[k] = get_common_arg_val<uint32_t>(a++);
            g.map_a.stride[k] = get_common_arg_val<uint32_t>(a++);
        }
        for (uint32_t k = 0; k < MAX_MAP_DIMS; ++k) {
            g.map_b.size[k] = get_common_arg_val<uint32_t>(a++);
            g.map_b.stride[k] = get_common_arg_val<uint32_t>(a++);
        }
        ASSERT(a == common_base + WORDS - 2);
        return g;
    }

    static Geometry load(uint32_t base) {
        Geometry g;
        uint32_t a = base;
        g.core_first = get_arg_val<uint32_t>(a++);
        g.core_num = get_arg_val<uint32_t>(a++);
        g.inner = get_arg_val<uint32_t>(a++);
        g.last = get_arg_val<uint32_t>(a++);
        g.out_rows = get_arg_val<uint32_t>(a++);
        g.out_row_tiles = get_arg_val<uint32_t>(a++);
        g.out_col_tiles = get_arg_val<uint32_t>(a++);
        g.x_col_tiles = get_arg_val<uint32_t>(a++);
        g.stage_count = get_arg_val<uint32_t>(a++);
        g.stage_stride = get_arg_val<uint32_t>(a++);
        g.qt_tiles = get_arg_val<uint32_t>(a++);
        g.t_tiles = get_arg_val<uint32_t>(a++);
        for (uint32_t k = 0; k < MAX_MAP_DIMS; ++k) {
            g.map_a.size[k] = get_arg_val<uint32_t>(a++);
            g.map_a.stride[k] = get_arg_val<uint32_t>(a++);
        }
        for (uint32_t k = 0; k < MAX_MAP_DIMS; ++k) {
            g.map_b.size[k] = get_arg_val<uint32_t>(a++);
            g.map_b.stride[k] = get_arg_val<uint32_t>(a++);
        }
        ASSERT(a == base + WORDS);
        return g;
    }
};

// A block: this core's run of units sharing one key (one stage).
struct Block {
    uint32_t key;
    uint32_t i0;   // inner position of the block's first unit
    uint32_t len;  // units
};

inline Block block_at(const Geometry& g, uint32_t u, uint32_t end) {
    Block b;
    b.key = u / g.inner;
    b.i0 = u - b.key * g.inner;
    const uint32_t to_key_end = g.inner - b.i0;
    const uint32_t to_range_end = end - u;
    b.len = to_key_end < to_range_end ? to_key_end : to_range_end;
    return b;
}

// Output tile row R of unit (key, i).
template <uint32_t regime>
inline uint32_t tile_row(const Geometry& g, uint32_t key, uint32_t i) {
    if constexpr (regime == REGIME_COLS) {
        return key % g.out_row_tiles;  // key = o * out_row_tiles + R
    } else if constexpr (regime == REGIME_ROWS) {
        return i;  // key = o * out_col_tiles + C
    } else {
        return (key % g.t_tiles) / g.out_col_tiles;  // key = p' * QT' + q' * T' + R * out_col_tiles + C
    }
}

// Output (= index) page of unit (key, i).
template <uint32_t regime>
inline uint32_t out_page(const Geometry& g, uint32_t key, uint32_t i) {
    if constexpr (regime == REGIME_COLS) {
        return key * g.inner + i;
    } else if constexpr (regime == REGIME_ROWS) {
        const uint32_t o = key / g.out_col_tiles;
        const uint32_t c = key - o * g.out_col_tiles;
        return (o * g.out_row_tiles + i) * g.out_col_tiles + c;
    } else {
        const uint32_t p = key / g.qt_tiles;
        const uint32_t qt = key - p * g.qt_tiles;
        return (p * g.inner + i) * g.qt_tiles + qt;
    }
}

// Output tile column C of unit (key, i).
template <uint32_t regime>
inline uint32_t tile_col(const Geometry& g, uint32_t key, uint32_t i) {
    if constexpr (regime == REGIME_COLS) {
        return i;  // key = o * out_row_tiles + R, i = C
    } else if constexpr (regime == REGIME_ROWS) {
        return key % g.out_col_tiles;  // key = o * out_col_tiles + C
    } else {
        return (key % g.t_tiles) % g.out_col_tiles;
    }
}

inline uint32_t valid_rows(const Geometry& g, uint32_t r_tile) {
    const uint32_t left = g.out_rows - r_tile * TILE_HEIGHT;
    return left < TILE_HEIGHT ? left : TILE_HEIGHT;
}

// x page of the first stage tile of block key (reader only).
template <uint32_t regime>
inline uint32_t stage_first_page(const Geometry& g, uint32_t key) {
    if constexpr (regime == REGIME_COLS) {
        const uint32_t o = key / g.out_row_tiles;
        const uint32_t r = key - o * g.out_row_tiles;
        return g.map_a(o) + r * g.x_col_tiles;
    } else if constexpr (regime == REGIME_ROWS) {
        const uint32_t o = key / g.out_col_tiles;
        const uint32_t c = key - o * g.out_col_tiles;
        return g.map_a(o) + c;
    } else {
        const uint32_t p = key / g.qt_tiles;
        const uint32_t qt = key - p * g.qt_tiles;
        const uint32_t q = qt / g.t_tiles;
        const uint32_t t = qt - q * g.t_tiles;
        const uint32_t r = t / g.out_col_tiles;
        const uint32_t c = t - r * g.out_col_tiles;
        return g.map_a(p) + g.map_b(q) + r * g.x_col_tiles + c;
    }
}

// Where the elements of a block's stage live.
//   cols:  two half buffers (rows 0..15 = faces 0 / 1, rows 16..31 = faces 2 / 3 of every tile of the row); in half h
//          the face f of tile s occupies face_stride bytes at (2 s + f) * face_stride, its face row j at
//          j * face_row_bytes: element (row 16 h + j, column v) is at half[h] + j * face_row_bytes +
//          ((v >> 4) << log2(face_stride)) + ((v & 15) << log2(elem_bytes)). face_stride = face_bytes, or (compact
//          stage, only when vr < 16) the valid face rows rounded up to a power of two >= landing_align.
//   rows:  whole tiles s at s * tile_bytes: element (row v, column c) is at base + col_off(c) +
//          ((v >> 4) << log2(2 face_bytes)) + ((v & 15) << log2(face_row_bytes)).
//   outer: whole tiles (or their valid prefix) s at s * tile_bytes: element (r, c) of tile v is at
//          base + elem_off(r, c) + v * tile_bytes = ... + ((v >> 4) << (log2(tile_bytes) + 4)) + ((v & 15) <<
//          log2(tile_bytes)).
struct StageView {
    uint32_t half[2];  // cols: half buffer bases; rows / outer: half[0] = stage base
    uint32_t face_stride;
    uint32_t sa;
    uint32_t sb;
    uint32_t halves;  // cols: half buffers in use
};

template <
    uint32_t regime,
    uint32_t elem_bytes,
    uint32_t face_row_bytes,
    uint32_t face_bytes,
    uint32_t tile_bytes,
    uint32_t landing_align,
    bool compact>
inline StageView stage_view(uint32_t stage, uint32_t vr, uint32_t x_col_tiles) {
    StageView v;
    if constexpr (regime == REGIME_COLS) {
        const uint32_t nr0 = vr < FACE_HEIGHT ? vr : FACE_HEIGHT;
        uint32_t fs = face_bytes;
        uint32_t sa = ilog2(face_bytes);
        if constexpr (compact) {
            fs = landing_align;
            sa = ilog2(landing_align);
            while (fs < nr0 * face_row_bytes) {
                fs <<= 1;
                ++sa;
            }
        }
        v.face_stride = fs;
        v.sa = sa;
        v.sb = ilog2(elem_bytes);
        v.halves = vr > FACE_HEIGHT ? 2 : 1;
        v.half[0] = stage;
        v.half[1] = stage + x_col_tiles * 2 * fs;
    } else if constexpr (regime == REGIME_ROWS) {
        v.face_stride = face_bytes;
        v.sa = ilog2(2 * face_bytes);
        v.sb = ilog2(face_row_bytes);
        v.halves = 0;
        v.half[0] = stage;
        v.half[1] = stage;
    } else {
        v.face_stride = face_bytes;
        v.sa = ilog2(tile_bytes) + 4;
        v.sb = ilog2(tile_bytes);
        v.halves = 0;
        v.half[0] = stage;
        v.half[1] = stage;
    }
    return v;
}

// One output face row: 16 elements, each from its own index entry, in batches of BATCH (host knob GA_PICK_BATCH): the
// batch's index loads are issued back to back, then the (branchless) clamps and stage addresses, then the element
// loads, then the stores — no load is followed by its use inside a batch, so L1 load latencies overlap (a per-element
// clamp branch, or interleaved load / store pairs, would pay the full L1 load-use latency per element). The clamp is
// signed, before any address is formed: max(e, 0) then minu(., last) (Zbb max / minu). SA / SB: compile-time shifts
// when ct_shifts, else sa / sb.
template <typename elem_t, uint32_t step, bool ct_shifts, uint32_t SA, uint32_t SB, uint32_t BATCH>
FORCE_INLINE void pick_face_row(
    const tt_l1_ptr int32_t* ids, tt_l1_ptr elem_t* out, uint32_t base, uint32_t sa, uint32_t sb, uint32_t last) {
    static_assert(BATCH >= 1 && FACE_WIDTH % BATCH == 0, "a batch divides a face row");
#pragma GCC unroll 16
    for (uint32_t b = 0; b < FACE_WIDTH; b += BATCH) {
        int32_t e[BATCH];
#pragma GCC unroll 16
        for (uint32_t c = 0; c < BATCH; ++c) {
            e[c] = ids[b + c];
        }
        uint32_t addr[BATCH];
#pragma GCC unroll 16
        for (uint32_t c = 0; c < BATCH; ++c) {
            const uint32_t pos = static_cast<uint32_t>(e[c] > 0 ? e[c] : 0);
            const uint32_t v = pos < last ? pos : last;
            if constexpr (ct_shifts && SA == SB + 4) {  // outer: (v >> 4) << (SB + 4) + (v & 15) << SB = v << SB
                addr[c] = base + (v << SB);
            } else if constexpr (ct_shifts) {
                addr[c] = base + ((v >> 4) << SA) + ((v & (FACE_WIDTH - 1)) << SB);
            } else {
                addr[c] = base + ((v >> 4) << sa) + ((v & (FACE_WIDTH - 1)) << sb);
            }
        }
        elem_t val[BATCH];
#pragma GCC unroll 16
        for (uint32_t c = 0; c < BATCH; ++c) {
            val[c] = *reinterpret_cast<const tt_l1_ptr elem_t*>(addr[c] + (b + c) * step);
        }
#pragma GCC unroll 16
        for (uint32_t c = 0; c < BATCH; ++c) {
            out[b + c] = val[c];
        }
    }
}

// pick_rows: the picks of face rows [q0, q1) of one output tile, q = fc * vr + r (face column fc of output row r < vr)
// — the per-face-row work (pick_face_row; same base / zero / partial-column handling) over any contiguous range, so the
// 2 * vr face rows of a tile can be split between any number of pickers (data-movement RISCs and TRISCs).
template <
    uint32_t regime,
    uint32_t elem_bytes,
    uint32_t face_row_bytes,
    uint32_t face_bytes,
    uint32_t tile_bytes,
    bool compact,
    uint32_t ids_face_row_bytes,
    uint32_t ids_face_bytes,
    uint32_t pick_batch,
    uint32_t last_cols>
inline void pick_rows(
    uint32_t idx_page,
    uint32_t out_page,
    const StageView& sv,
    uint32_t vr,
    uint32_t q0,
    uint32_t q1,
    uint32_t last,
    [[maybe_unused]] uint32_t vc,
    uint32_t row0 = 0) {
    using elem_t = std::conditional_t<elem_bytes == 2, uint16_t, uint32_t>;
    constexpr uint32_t step = regime == REGIME_COLS ? 0 : elem_bytes;
    constexpr bool ct_shifts = regime != REGIME_COLS || !compact;
    constexpr uint32_t SA = regime == REGIME_COLS   ? ilog2(face_bytes)
                            : regime == REGIME_ROWS ? ilog2(2 * face_bytes)
                                                    : ilog2(tile_bytes) + 4;
    constexpr uint32_t SB = regime == REGIME_COLS   ? ilog2(elem_bytes)
                            : regime == REGIME_ROWS ? ilog2(face_row_bytes)
                                                    : ilog2(tile_bytes);
    // the range as (face column fc, output rows [lo, hi)) segments, each walked per tile half h and face row j
    // (the per-face-row work: pick_face_row)
    for (uint32_t fc = q0 >= vr ? 1 : 0; fc < 2; ++fc) {
        const uint32_t f0 = fc * vr;
        const uint32_t lo = (q0 > f0 ? q0 : f0) - f0;
        const uint32_t hi = (q1 < f0 + vr ? q1 : f0 + vr);
        if (hi <= f0 + lo) {
            break;
        }
        // I9 (few_tile_split): the unit's rows are [row0, row0 + vr) of the tile (a band); row0 = 0: the whole tile
        const uint32_t r_lo = row0 + lo;
        const uint32_t r_hi = row0 + hi - f0;
        [[maybe_unused]] uint32_t n = FACE_WIDTH;  // valid columns of face column fc
        if constexpr (last_cols < TILE_WIDTH) {
            n = vc > fc * FACE_WIDTH ? vc - fc * FACE_WIDTH : 0;
            n = n < FACE_WIDTH ? n : FACE_WIDTH;
        }
        for (uint32_t h = r_lo >> 4; h < 2 && h * FACE_HEIGHT < r_hi; ++h) {
            const uint32_t r0 = h * FACE_HEIGHT;
            const uint32_t j0 = r_lo > r0 ? r_lo - r0 : 0;
            const uint32_t j1 = r_hi - r0 < FACE_HEIGHT ? r_hi - r0 : FACE_HEIGHT;
            const uint32_t face = 2 * h + fc;
            for (uint32_t j = j0; j < j1; ++j) {
                const tt_l1_ptr int32_t* ids = reinterpret_cast<const tt_l1_ptr int32_t*>(
                    idx_page + face * ids_face_bytes + j * ids_face_row_bytes);
                tt_l1_ptr elem_t* out =
                    reinterpret_cast<tt_l1_ptr elem_t*>(out_page + face * face_bytes + j * face_row_bytes);
                uint32_t base;
                if constexpr (regime == REGIME_COLS) {
                    base = sv.half[h] + j * face_row_bytes;
                } else if constexpr (regime == REGIME_ROWS) {
                    base = sv.half[0] + fc * face_bytes;
                } else {
                    base = sv.half[0] + face * face_bytes + j * face_row_bytes;
                }
                if constexpr (last_cols < TILE_WIDTH) {
                    if (n == 0) {  // every column of the face row is padding
                        zero_face_row_tail<elem_bytes, face_row_bytes>(reinterpret_cast<uint32_t>(out), 0);
                        continue;
                    }
                }
                pick_face_row<elem_t, step, ct_shifts, SA, SB, pick_batch>(ids, out, base, sv.sa, sv.sb, last);
                if constexpr (last_cols < TILE_WIDTH) {
                    if (n < FACE_WIDTH) {
                        asm volatile("" ::: "memory");  // the picks' stores before the tail's zeros
                        zero_face_row_tail<elem_bytes, face_row_bytes>(reinterpret_cast<uint32_t>(out), n);
                    }
                }
            }
        }
    }
    asm volatile("" ::: "memory");  // the stores are issued before the caller's handshake / NoC write
}

// A CB stream counter (16-bit, modular, as the CB API reads it) has reached n: wrap-safe while fewer than 32768 counts
// are in flight (the counters are tiles of one core).
FORCE_INLINE bool counter_reached(volatile uint32_t* counter, uint32_t n) {
    return static_cast<int16_t>(static_cast<uint16_t>(*counter) - static_cast<uint16_t>(n)) >= 0;
}

// The face-row range [q0, q1) of picker p of a tile with vr valid rows: the 2 * vr face rows split at the cumulative
// fractions cum[p] / 256 (cum[0] = 0, cum[P] = 256; host CT args).
FORCE_INLINE uint32_t picker_bound(uint32_t cum, uint32_t vr) { return (cum * 2 * vr) >> 8; }

// I9 (few_tile_split): band b of an output tile with vr valid rows, when every tile is split into `bands` row bands
// of br rows each (br divides 16, so a band never straddles a tile half; bands = 1: the whole tile, the op's unit).
// The band's valid rows are [r0, r0 + nb) (nb = 0: an empty band of a ragged tile row: no stage / index / picks /
// writes); its unit writes rows [r0, w1) of the output tile — the band, and the tile's padding rows [vr, 32) too when
// it holds the tile's last valid row (so every padding row is written by exactly one unit).
struct Band {
    uint32_t r0;
    uint32_t nb;
    uint32_t w1;
};

template <uint32_t bands, uint32_t br>
FORCE_INLINE Band band_rows(uint32_t vr, uint32_t b) {
    Band x;
    if constexpr (bands == 1) {
        x.r0 = 0;
        x.nb = vr;
        x.w1 = TILE_HEIGHT;
    } else {
        static_assert(br >= 1 && FACE_HEIGHT % br == 0, "a band never straddles a tile half");
        x.r0 = b * br;
        const uint32_t e = x.r0 + br;
        x.nb = vr > x.r0 ? (vr < e ? vr : e) - x.r0 : 0;
        x.w1 = x.nb == 0 ? x.r0 : (vr <= e ? TILE_HEIGHT : e);
    }
    return x;
}

}  // namespace gather

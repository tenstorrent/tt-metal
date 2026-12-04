// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_pad: shared pieces of the reader / writer kernels.
//   NdWalker     -- the output-unit walk (tiles: unit = output tile; rows: unit = (output row, row chunk)) over
//                   up to G6_MAX_DIMS dims with per-dim low padding; classifies each unit as source-bearing
//                   (op_design.md, "Tile classification") and gives its source page / row. The host never
//                   enumerates units.
//   *Cursor      -- a core's unit range(s), walked rotated (bank_stagger) and / or as two segments (split_mode 2).
//   patch_tile   -- in-L1 edge patch of one tile (rows >= edge_row of the last input tile row, cols >= edge_col of
//                   the last input tile col), every element format incl. bfloat8_b (shared exponent per face row).
//   copy_l1      -- RISC copy between two L1 ranges whose NoC alignment differs (realigned row reads).

#pragma once

#include <stdint.h>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"

namespace g6_pad {

constexpr uint32_t G6_MAX_DIMS = 8;
// Compile-time-arg block of one walk geometry, starting at index G:
//   [G] ndims, [G+1 .. +8] out extent, [G+9 .. +16] input extent, [G+17 .. +24] low padding,
//   [G+25 .. +32] input stride (source pages / rows per step of the dim). Dim ndims-1 is the innermost.
constexpr uint32_t G6_GEOM_ARGS = 1 + 4 * G6_MAX_DIMS;

template <uint32_t G>
struct NdWalker {
    static constexpr uint32_t D = kernel_compile_time_args[G];
    static_assert(D >= 1 && D <= G6_MAX_DIMS, "walk geometry: 1..8 dims");
    static constexpr uint32_t ext(uint32_t k) { return kernel_compile_time_args[G + 1 + k]; }
    static constexpr uint32_t iext(uint32_t k) { return kernel_compile_time_args[G + 1 + G6_MAX_DIMS + k]; }
    static constexpr uint32_t low(uint32_t k) { return kernel_compile_time_args[G + 1 + 2 * G6_MAX_DIMS + k]; }
    static constexpr uint32_t stride(uint32_t k) { return kernel_compile_time_args[G + 1 + 3 * G6_MAX_DIMS + k]; }
    static constexpr uint32_t inner_ext = ext(D - 1);

    uint32_t idx[G6_MAX_DIMS];
    uint32_t outer = 0;  // linear index over dims [0, D-1) (rows: the output row)
    uint32_t src = 0;    // source page (tiles) / source row (rows); valid when bearing
    bool bearing = false;

    explicit NdWalker(uint32_t t) {
        outer = t / inner_ext;
        for (int32_t k = D - 1; k >= 0; --k) {
            idx[k] = t % ext(k);
            t /= ext(k);
        }
        refresh();
    }

    void refresh() {
        bool b = true;
        uint32_t s = 0;
        for (uint32_t k = 0; k < D; ++k) {
            const uint32_t r = idx[k] - low(k);  // unsigned: below the low padding wraps to a huge value
            b = b && (r < iext(k));
            s += r * stride(k);
        }
        bearing = b;
        src = s;
    }

    void advance() {
        for (int32_t k = D - 1; k >= 0; --k) {
            if (++idx[k] < ext(k)) {
                break;
            }
            idx[k] = 0;
            if (k == static_cast<int32_t>(D) - 1) {
                ++outer;
            }
        }
        refresh();
    }

    bool source_bearing() const { return bearing; }
    uint32_t source_page() const { return src; }
    uint32_t inner() const { return idx[D - 1]; }
    // tiles: dims D-2 / D-1 are the tile row / tile col.
    bool last_input_tile_row() const { return idx[D - 2] == iext(D - 2) - 1; }
    bool last_input_tile_col() const { return idx[D - 1] == iext(D - 1) - 1; }
};

// A core's unit range [start, start + count) walked from start + rot and wrapped to start (bank_stagger:
// the host picks rot per core so concurrent cores begin on different DRAM banks). rot = 0 is the plain
// in-order walk. Reader and writer construct it with the same (start, count, rot), so slot k of every
// block holds the same unit on both sides. `t` is the flat unit index of the current unit.
template <typename Walker>
struct RotatedCursor {
    Walker w;
    uint32_t t, start, end;

    RotatedCursor(uint32_t start_, uint32_t count, uint32_t rot) :
        w(start_ + rot), t(start_ + rot), start(start_), end(start_ + count) {}

    void advance() {
        if (++t == end) {
            t = start;
            w = Walker(start);
        } else {
            w.advance();
        }
    }
};

// A core's work as two unit segments A and B (load balance, split_mode 2), interleaved in proportion
// (Bresenham: take A while taken_a * count_b <= taken_b * count_a). count_b = 0 is exactly the
// single-segment RotatedCursor walk. `w` / `t` mirror the current segment's cursor.
template <typename Walker>
struct MixCursor {
    RotatedCursor<Walker> a, b;
    uint32_t count_a, count_b, taken_a = 0, taken_b = 0;
    bool on_a = true;
    Walker w;
    uint32_t t;

    MixCursor(
        uint32_t start_a, uint32_t count_a_, uint32_t rot_a, uint32_t start_b, uint32_t count_b_, uint32_t rot_b) :
        a(start_a, count_a_, rot_a),
        b(start_b, count_b_, rot_b),
        count_a(count_a_),
        count_b(count_b_),
        w(start_a + rot_a),
        t(start_a + rot_a) {
        select();
    }

    void select() {
        on_a = taken_a < count_a && (taken_b >= count_b || taken_a * count_b <= taken_b * count_a);
        const RotatedCursor<Walker>& c = on_a ? a : b;
        w = c.w;
        t = c.t;
    }

    void advance() {
        if (on_a) {
            ++taken_a;
            a.advance();
        } else {
            ++taken_b;
            b.advance();
        }
        select();
    }
};

// The cursor the kernels walk: MixCursor when the host split gives a core two segments (split_mode 2,
// CT flag), else the single-segment RotatedCursor (segment B arguments ignored; always count 0 there).
template <typename Walker, bool two_segments>
struct SegmentCursor : RotatedCursor<Walker> {
    SegmentCursor(uint32_t start_a, uint32_t count_a, uint32_t rot_a, uint32_t, uint32_t, uint32_t) :
        RotatedCursor<Walker>(start_a, count_a, rot_a) {}
};
template <typename Walker>
struct SegmentCursor<Walker, true> : MixCursor<Walker> {
    using MixCursor<Walker>::MixCursor;
};

// ---------------------------------------------------------------------------------------------------------
// Tile edge patch (in L1, in place). Writes c into rows [edge_row, 32) when last_row and into columns
// [edge_col, 32) when last_col (edge 0 = no patch on that axis). Face-row-aligned runs are local NoC copies
// from the same offset of the fill page (src == dst mod 16); sub-face-row fragments are RISC stores. Returns
// true when NoC copies were issued: the caller barriers before the tile is sourced.
// bfloat8_b (bfp8): 64 exponent bytes (16 per face, one per face row) then 4 x 256 mantissa bytes; fill_bits =
// (e_c << 8) | m_c. A face row wholly padded takes (e_c, m_c); a partly padded one is re-quantised to the
// shared exponent max(e_row, e_c) (mantissas shifted right, rounded to nearest), as a bf16 round trip would.
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t FACE = 16;
constexpr uint32_t BFP8_EXP_BYTES = 64;

// 7-bit magnitude shifted right by sh with round-half-up, saturating at 0x7F.
inline uint32_t bfp8_shift_round(uint32_t mag, uint32_t sh) {
    if (sh == 0) {
        return mag;
    }
    if (sh >= 8) {
        return 0;
    }
    const uint32_t r = (mag + (1u << (sh - 1))) >> sh;
    return r > 0x7F ? 0x7F : r;
}

inline void bfp8_requant_row(uint32_t base, uint32_t f, uint32_t fr, uint32_t c0, uint32_t fill_bits) {
    volatile tt_l1_ptr uint8_t* e = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(base + f * FACE + fr);
    volatile tt_l1_ptr uint8_t* m =
        reinterpret_cast<volatile tt_l1_ptr uint8_t*>(base + BFP8_EXP_BYTES + f * FACE * FACE + fr * FACE);
    const uint32_t e_old = *e;
    const uint32_t e_c = (fill_bits >> 8) & 0xFF;
    const uint32_t m_c = fill_bits & 0xFF;
    const uint32_t e_new = e_old > e_c ? e_old : e_c;
    if (e_new != e_old) {
        const uint32_t sh = e_new - e_old;
        for (uint32_t i = 0; i < c0; ++i) {
            const uint32_t v = m[i];
            const uint32_t mag = bfp8_shift_round(v & 0x7F, sh);
            m[i] = mag ? ((v & 0x80) | mag) : 0;
        }
    }
    const uint32_t shc = e_new - e_c;
    const uint32_t magc = bfp8_shift_round(m_c & 0x7F, shc);
    const uint32_t mc = magc ? ((m_c & 0x80) | magc) : 0;
    for (uint32_t i = c0; i < FACE; ++i) {
        m[i] = mc;
    }
    *e = e_new;
}

inline void bfp8_fill_face_rows(uint32_t base, uint32_t f, uint32_t fr0, uint32_t fr1, uint32_t fill_bits) {
    if (fr1 <= fr0) {
        return;
    }
    dataflow_kernel_lib::fill_l1_range<1>(base + f * FACE + fr0, fr1 - fr0, (fill_bits >> 8) & 0xFF);
    dataflow_kernel_lib::fill_l1_range<4>(
        base + BFP8_EXP_BYTES + f * FACE * FACE + fr0 * FACE, (fr1 - fr0) * FACE, (fill_bits & 0xFF) * 0x01010101u);
}

template <uint32_t elem_bytes, bool bfp8, uint32_t edge_row, uint32_t edge_col>
FORCE_INLINE bool patch_tile(uint32_t base, uint32_t fill_base, uint32_t fill_bits, bool last_row, bool last_col) {
    bool noc_patched = false;
    if constexpr (bfp8) {
        if constexpr (edge_row != 0) {
            if (last_row) {
                // rows [edge_row, 32): faces 0/1 hold rows 0..15, faces 2/3 rows 16..31
                const uint32_t top0 = edge_row < FACE ? edge_row : FACE;
                bfp8_fill_face_rows(base, 0, top0, FACE, fill_bits);
                bfp8_fill_face_rows(base, 1, top0, FACE, fill_bits);
                const uint32_t bot0 = edge_row < FACE ? 0 : edge_row - FACE;
                bfp8_fill_face_rows(base, 2, bot0, FACE, fill_bits);
                bfp8_fill_face_rows(base, 3, bot0, FACE, fill_bits);
            }
        }
        if constexpr (edge_col != 0) {
            if (last_col) {
                const uint32_t rlim = (edge_row != 0 && last_row) ? edge_row : 2 * FACE;
                for (uint32_t r = 0; r < rlim; ++r) {
                    const uint32_t fl = r < FACE ? 0 : 2;  // left face of this tile row
                    const uint32_t fr = r % FACE;
                    if constexpr (edge_col < FACE) {
                        bfp8_requant_row(base, fl, fr, edge_col, fill_bits);
                        bfp8_fill_face_rows(base, fl + 1, fr, fr + 1, fill_bits);
                    } else {
                        bfp8_requant_row(base, fl + 1, fr, edge_col - FACE, fill_bits);
                    }
                }
            }
        }
    } else {
        constexpr uint32_t row_bytes = FACE * elem_bytes;
        constexpr uint32_t face_bytes = FACE * row_bytes;
        auto noc_fill = [&](uint32_t off, uint32_t bytes) {
            noc_async_write(fill_base + off, get_noc_addr(base + off), bytes);
            noc_patched = true;
        };
        if constexpr (edge_row != 0) {
            if (last_row) {
                if constexpr (edge_row < FACE) {
                    // face 0 rows [edge_row,16), then face 1 rows [edge_row,16) + faces 2,3
                    noc_fill(edge_row * row_bytes, (FACE - edge_row) * row_bytes);
                    noc_fill(face_bytes + edge_row * row_bytes, (FACE - edge_row) * row_bytes + 2 * face_bytes);
                } else {
                    constexpr uint32_t r0 = edge_row - FACE;
                    noc_fill(2 * face_bytes + r0 * row_bytes, (FACE - r0) * row_bytes);
                    noc_fill(3 * face_bytes + r0 * row_bytes, (FACE - r0) * row_bytes);
                }
            }
        }
        if constexpr (edge_col != 0) {
            if (last_col) {
                constexpr uint32_t c0 = edge_col % FACE;
                // faces holding columns [edge_col % 16, 16) partially: 0/2 if edge_col < 16, else 1/3
                constexpr uint32_t part_a = edge_col < FACE ? 0 : face_bytes;
                constexpr uint32_t part_b = part_a + 2 * face_bytes;
                if constexpr (edge_col < FACE) {
                    noc_fill(face_bytes, face_bytes);      // face 1 whole
                    noc_fill(3 * face_bytes, face_bytes);  // face 3 whole
                }
                for (uint32_t r = 0; r < FACE; ++r) {
                    dataflow_kernel_lib::fill_l1_range<elem_bytes>(
                        base + part_a + r * row_bytes + c0 * elem_bytes, (FACE - c0) * elem_bytes, fill_bits);
                    dataflow_kernel_lib::fill_l1_range<elem_bytes>(
                        base + part_b + r * row_bytes + c0 * elem_bytes, (FACE - c0) * elem_bytes, fill_bits);
                }
            }
        }
    }
    return noc_patched;
}

// Fill page of one tile: bfp8 = 64 exponent bytes of e_c then mantissas of m_c; else fill_bits repeated. RISC
// stores seed only seed_bytes (multiple of 64); the rest is grown by local NoC doubling copies.
template <uint32_t elem_bytes, bool bfp8, uint32_t page_bytes, uint32_t fill_seed_bytes>
FORCE_INLINE void make_fill_page(uint32_t fill_base, uint32_t fill_bits) {
    if constexpr (bfp8) {
        dataflow_kernel_lib::fill_l1_range<4>(fill_base, BFP8_EXP_BYTES, ((fill_bits >> 8) & 0xFF) * 0x01010101u);
        dataflow_kernel_lib::fill_l1_range<4>(
            fill_base + BFP8_EXP_BYTES, page_bytes - BFP8_EXP_BYTES, (fill_bits & 0xFF) * 0x01010101u);
    } else {
        constexpr uint32_t seed_bytes = page_bytes < fill_seed_bytes ? page_bytes : fill_seed_bytes;
        static_assert(seed_bytes % 64 == 0 || seed_bytes == page_bytes, "seed keeps copies 64 B-aligned");
        dataflow_kernel_lib::fill_l1_range<elem_bytes>(fill_base, seed_bytes, fill_bits);
        if constexpr (page_bytes > seed_bytes) {
            for (uint32_t have = seed_bytes; have < page_bytes; have *= 2) {
                const uint32_t n = (page_bytes - have) < have ? (page_bytes - have) : have;
                noc_async_write(fill_base, get_noc_addr(fill_base + have), n);
                noc_async_write_barrier();
            }
        }
    }
}

// RISC copy of n bytes between L1 ranges (realigned row reads: a NoC read cannot change the address offset
// modulo the NoC alignment). Elements are >= 2 bytes, so both ends are at least 2 B-aligned.
inline void copy_l1(uint32_t dst, uint32_t src, uint32_t n) {
    if (((dst | src | n) & 3) == 0) {
        auto* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
        auto* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
        for (uint32_t i = 0; i < n / 4; ++i) {
            d[i] = s[i];
        }
    } else if (((dst | src | n) & 1) == 0) {
        auto* d = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst);
        auto* s = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src);
        for (uint32_t i = 0; i < n / 2; ++i) {
            d[i] = s[i];
        }
    } else {
        auto* d = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(dst);
        auto* s = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(src);
        for (uint32_t i = 0; i < n; ++i) {
            d[i] = s[i];
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Row units (ROW_MAJOR). A unit is (output row, u) with u in [0, units_per_row): output page p = u / cpp,
// chunk c = u % cpp; its bytes [x0, x1) of the output row. The source part [s_lo, s_hi) (output-row bytes)
// comes from bytes [s_lo - lw, s_hi - lw) of the source row; empty when the row is not source-bearing.
// ---------------------------------------------------------------------------------------------------------
template <
    uint32_t cpp,
    uint32_t chunk_bytes,
    uint32_t out_page_bytes,
    uint32_t out_row_bytes,
    uint32_t in_row_bytes,
    uint32_t lw>
struct RowUnit {
    uint32_t p, c, x0, x1, s_lo, s_hi;
    RowUnit(uint32_t u, bool row_bearing) {
        p = u / cpp;
        c = u % cpp;
        x0 = p * out_page_bytes + c * chunk_bytes;
        const uint32_t pend_a = (p + 1) * out_page_bytes;
        const uint32_t pend = pend_a < out_row_bytes ? pend_a : out_row_bytes;
        const uint32_t xe = x0 + chunk_bytes;
        x1 = xe < pend ? xe : pend;
        if (x1 < x0) {
            x1 = x0;  // a unit past the end of a short last page: empty
        }
        s_lo = x0 > lw ? x0 : lw;
        const uint32_t se = lw + in_row_bytes;
        s_hi = x1 < se ? x1 : se;
        if (!row_bearing || s_hi <= s_lo) {
            s_lo = s_hi = x0;  // no source part
        }
    }
    bool empty() const { return x1 == x0; }
    bool has_source() const { return s_hi > s_lo; }
};

}  // namespace g6_pad

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_reduce: the SFPU block operations of the int32_bool regime's elementwise fold (Refinement 7: prod of every
// dtype, all, any, and the bool sum). Compute kernel only (TRISC_MATH). Each body runs ONCE per call under
// _llk_math_eltwise_unary_sfpu_params_(..., dst 0, VectorMode::RC_custom) and addresses two fixed DEST tiles:
//
//   ACC (tile 0): the running fold of every lane (the op's accumulator, in the fold's value space below).
//   NEW (tile 1): the incoming tile (x's tile, or a member's partial on a group root); scratch during the collapses.
//
// Value space: a lane is first TRANSFORMED (XF_*), then masked, then COMBINED (C_*) into ACC:
//   XF_NONE     x's own bits (prod).
//   XF_NONZERO  int 1 if x != 0 else 0 (any; the bool sum's count). A float x is nonzero iff its bits other than
//               the sign are (NaN and +-inf are true, -0.0 is false); an int32 x iff any bit is set.
//   XF_ZERO     int 1 if x == 0 else 0 (all = no zero; the bool prod).
//   C_IADD      int32 add, wrapping mod 2^32 (SFPIADD).                        identity 0
//   C_OR        bitwise or of 0 / 1 indicators.                                 identity 0
//   C_FMUL      float32 multiply on the SFPU (one rounding per multiply).        identity 1.0f
//   C_IMUL      int32 multiply mod 2^32 from four 23-bit SFPMUL24 partial products (the arithmetic of the LLK's
//               mul_int32: lo + ((hi + a1 * b + a * b1) << 23), a1 / b1 the operands' bits 23..31).  identity 1
// x's tile padding along a reduced dim is replaced by the combine's identity (by selection, after the transform: the
// padding may hold NaN or any integer). A group member's partial travels as (value XOR identity), so the writer's
// zero-filled staging tile reads as the identity on the root (keys_in_transit's idea, aten_reduce_select.hpp).
// The within-tile collapses are the select regime's (aten_reduce_select.hpp) with an unconditional combine in place of
// the index-carrying pick: ROW (face / parity combines + a subvector-rotate butterfly: column 0 holds each row's
// result), COL (band / face combines + one SFPTRANSP: row 0 holds each column's), SCALAR (ROW then column 0), NONE.
// Post (P_*): P_NONE keeps the fold; P_ISZERO / P_NONZERO turn it into `one` / 0 (all / any / bool prod: one is
// 1.0f's bits for a bool (bfloat16) result, 1 for an int32 one).

#pragma once

#include <cstdint>

#ifdef TRISC_MATH
#include "sfpi.h"

namespace aten_reduce_fold {

using sfpi::DataLayout;
using sfpi::dst_reg;
using sfpi::vConstTileId;
using sfpi::vFloat;
using sfpi::vInt;
using sfpi::vUInt;

constexpr uint32_t XF_NONE = 0;  // aten_reduce_program_descriptor.FOLD_XF_*
constexpr uint32_t XF_NONZERO = 1;
constexpr uint32_t XF_ZERO = 2;
constexpr uint32_t C_IADD = 0;  // aten_reduce_program_descriptor.FOLD_C_*
constexpr uint32_t C_OR = 1;
constexpr uint32_t C_FMUL = 2;
constexpr uint32_t C_IMUL = 3;
constexpr uint32_t P_NONE = 0;  // aten_reduce_program_descriptor.FOLD_P_*
constexpr uint32_t P_ISZERO = 1;
constexpr uint32_t P_NONZERO = 2;

constexpr int TILE_V = 32;  // sfpi vectors per DEST tile
constexpr int ACC = 0 * TILE_V;
constexpr int NEW = 1 * TILE_V;

template <uint32_t C>
constexpr int identity() {
    return C == C_FMUL ? 0x3F800000 : (C == C_IMUL ? 1 : 0);
}

#define ARF_LD(addr) vInt(dst_reg[(addr)].mode<DataLayout::I32>())
#define ARF_LDU(addr) vUInt(dst_reg[(addr)].mode<DataLayout::U32>())
#define ARF_ST(addr, v) (dst_reg[(addr)].mode<DataLayout::I32>() = (v))

// Advance the SFPU dest base by N vectors (one TTINCRWC encodes at most 3).
template <int N>
sfpi_inline void advance_rows() {
    if constexpr (N > 3) {
        dst_reg += 3;
        advance_rows<N - 3>();
    } else if constexpr (N > 0) {
        dst_reg += N;
    }
}

template <int N>
sfpi_inline vInt rotate_right(vInt v) {
#pragma GCC unroll 4
    for (int s = 0; s < N; ++s) {
        v = vInt(sfpi::subvec_shflror1(v));
    }
    return v;
}

// Row A <- row A (op) row B.
template <uint32_t C, int A, int B>
sfpi_inline void combine_into() {
    if constexpr (C == C_IADD) {
        ARF_ST(A, ARF_LD(A) + ARF_LD(B));
    } else if constexpr (C == C_OR) {
        ARF_ST(A, ARF_LD(A) | ARF_LD(B));
    } else if constexpr (C == C_FMUL) {
        dst_reg[A] = vFloat(dst_reg[A]) * vFloat(dst_reg[B]);
    } else {
        static_assert(C == C_IMUL, "unknown fold combine");
        const vUInt a = ARF_LDU(A);
        const vUInt b = ARF_LDU(B);
        const vUInt a1 = a >> 23;
        const vUInt b1 = b >> 23;
        const vInt lo = sfpi::fractional_mul(a, b);
        const vInt hi = sfpi::fractional_mul(a, b, sfpi::FractionalHalf::High);
        const vInt c0 = sfpi::fractional_mul(a1, b);
        const vInt c1 = sfpi::fractional_mul(a, b1);
        ARF_ST(A, lo + ((hi + c0 + c1) << 23));
    }
}

// Row A transformed in place (XF_*).
template <uint32_t XF, bool FLOAT_SRC, int A>
sfpi_inline void transform() {
    if constexpr (XF != XF_NONE) {
        vInt v = ARF_LD(A);
        if constexpr (FLOAT_SRC) {
            v = v & 0x7FFFFFFF;  // -0.0 is zero; NaN / inf are not
        }
        ARF_ST(A, vInt(XF == XF_NONZERO ? 0 : 1));
        v_if(v != 0) { ARF_ST(A, vInt(XF == XF_NONZERO ? 1 : 0)); }
        v_endif;
    }
}

// fold_tile: ACC <- ACC (op) transform(NEW), lane by lane; FIRST seeds ACC. MASK_COLS: tile columns >= col_cut are
// x's padding (the last W tile of a reduced, non-aligned W); MASK_ROWS: tile rows >= row_cut (the last H tile of a
// reduced H). Their lanes become the combine's identity, by selection.
template <uint32_t XF, bool FLOAT_SRC, uint32_t C, bool FIRST, bool MASK_COLS, bool MASK_ROWS>
inline void fold_tile(const int col_cut, const int row_cut) {
#pragma GCC unroll 0
    for (int i = 0; i < TILE_V; ++i) {
        transform<XF, FLOAT_SRC, NEW>();
        if constexpr (MASK_COLS) {
            const int thr = col_cut - 16 * ((i >> 3) & 1) - (i & 1);
            v_if((vConstTileId & 14) >= thr) { ARF_ST(NEW, vInt(identity<C>())); }
            v_endif;
        }
        if constexpr (MASK_ROWS) {
            const int thr = row_cut - 16 * (i >> 4) - 4 * ((i >> 1) & 3);
            v_if((vConstTileId >> 4) >= thr) { ARF_ST(NEW, vInt(identity<C>())); }
            v_endif;
        }
        if constexpr (FIRST) {
            ARF_ST(ACC, ARF_LD(NEW));
        } else {
            combine_into<C, ACC, NEW>();
        }
        dst_reg++;
    }
}

// to_transit (group member) / its inverse on the root: ACC <- ACC XOR identity (a no-op for identity 0).
template <uint32_t C>
inline void to_transit() {
    if constexpr (identity<C>() != 0) {
#pragma GCC unroll 0
        for (int i = 0; i < TILE_V; ++i) {
            ARF_ST(ACC, ARF_LD(ACC) ^ identity<C>());
            dst_reg++;
        }
    }
}

// merge_tile (group root): ACC <- ACC (op) decode(NEW), NEW a member's partial in transit form; FIRST seeds ACC.
template <uint32_t C, bool FIRST>
inline void merge_tile() {
#pragma GCC unroll 0
    for (int i = 0; i < TILE_V; ++i) {
        if constexpr (identity<C>() != 0) {
            ARF_ST(NEW, ARF_LD(NEW) ^ identity<C>());
        }
        if constexpr (FIRST) {
            ARF_ST(ACC, ARF_LD(NEW));
        } else {
            combine_into<C, ACC, NEW>();
        }
        dst_reg++;
    }
}

// collapse_rows (ROW: W reduced): every row's 32 lanes -> one value, in every column of the row's even-parity vector
// in the left face of its face pair (so column 0 holds it).
template <uint32_t C>
inline void collapse_rows() {
#pragma GCC unroll 0
    for (int fp = 0; fp < 2; ++fp) {
#pragma GCC unroll 0
        for (int b = 0; b < 4; ++b) {
            combine_into<C, ACC, ACC + 1>();
            combine_into<C, ACC, ACC + 8>();
            combine_into<C, ACC, ACC + 9>();
            ARF_ST(NEW, rotate_right<4>(ARF_LD(ACC)));
            combine_into<C, ACC, NEW>();
            ARF_ST(NEW, rotate_right<2>(ARF_LD(ACC)));
            combine_into<C, ACC, NEW>();
            ARF_ST(NEW, rotate_right<1>(ARF_LD(ACC)));
            combine_into<C, ACC, NEW>();
            advance_rows<2>();
        }
        advance_rows<8>();
    }
}

// collapse_col_group: the 32 rows of one column group (the base points at face fc, band 0, parity p) -> one value per
// column in rows 0..3 of that vector (so row 0 holds it): elementwise combines over the bands / face halves, then the
// 4 rows inside the vector exchanged by one SFPTRANSP of 4 copies, staged through rows 0..3 of NEW.
template <uint32_t C>
sfpi_inline void collapse_col_group() {
    combine_into<C, ACC, ACC + 2>();
    combine_into<C, ACC, ACC + 4>();
    combine_into<C, ACC, ACC + 6>();
    combine_into<C, ACC, ACC + 16>();
    combine_into<C, ACC, ACC + 18>();
    combine_into<C, ACC, ACC + 20>();
    combine_into<C, ACC, ACC + 22>();
    {
        vInt a = ARF_LD(ACC);
        vInt b = a, c = a, d = a, e = a, f = a, g = a, h = a;
        sfpi::subvec_transp(a, b, c, d, e, f, g, h);
        ARF_ST(NEW + 0, a);
        ARF_ST(NEW + 1, b);
        ARF_ST(NEW + 2, c);
        ARF_ST(NEW + 3, d);
    }
    combine_into<C, NEW + 0, NEW + 1>();
    combine_into<C, NEW + 2, NEW + 3>();
    combine_into<C, NEW + 0, NEW + 2>();
    ARF_ST(ACC, ARF_LD(NEW));
}

// collapse_cols (COL: H reduced): every column's 32 rows -> row 0.
template <uint32_t C>
inline void collapse_cols() {
#pragma GCC unroll 0
    for (int fc = 0; fc < 2; ++fc) {
        collapse_col_group<C>();  // parity 0
        dst_reg++;
        collapse_col_group<C>();  // parity 1
        advance_rows<7>();
    }
}

// collapse_first_col (SCALAR, after collapse_rows in a separate call): column 0's rows -> element (0, 0).
template <uint32_t C>
inline void collapse_first_col() {
    collapse_col_group<C>();
}

// post: P_ISZERO / P_NONZERO turn every lane of ACC into `one` (fold == 0 / != 0) or 0.
template <uint32_t P, uint32_t ONE>
inline void post() {
    constexpr int one = static_cast<int>(ONE);
    if constexpr (P != P_NONE) {
#pragma GCC unroll 0
        for (int i = 0; i < TILE_V; ++i) {
            const vInt v = ARF_LD(ACC);
            ARF_ST(ACC, vInt(P == P_ISZERO ? one : 0));
            v_if(v != 0) { ARF_ST(ACC, vInt(P == P_ISZERO ? 0 : one)); }
            v_endif;
            dst_reg++;
        }
    }
}

#undef ARF_LD
#undef ARF_LDU
#undef ARF_ST

}  // namespace aten_reduce_fold
#endif  // TRISC_MATH

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_batch_norm — BatchNorm1d (train_rowcol / eval_rowcol) per-tile SFPU bodies (Perf 1, perf_experiments/
// rowcol_tile_passes: stats dest_pre, normalize resident_lreg). Same fp32 math as the chain elements they replaced
// (SubBinary + SelectValid + MulBinary; AffineSelectTiles); only the instruction schedule and operand residency differ.
//
// DEST addressing: one SFPU call (VectorMode::None) sees the whole tile and its neighbours as dst_reg[k], one tile =
// 32 units, face f vector d = unit 8 f + d. Vector d of a face holds face rows 4 (d / 2) + r (r = 0..3) and columns
// 2 j + d % 2 (j = 0..7); face f is rows 16 (f / 2).., columns 16 (f % 2)...
//
// The per-channel operand (shift a, scale, shift) of a 32-channel block is constant along a tile row
// (second_last: a channel is a tile row) or a tile column (last: a channel is a tile column), so groups of vectors
// share the operand vector lane for lane:
//   second_last: (face 2h, d = 2g), (2h, 2g + 1), (2h + 1, 2g), (2h + 1, 2g + 1)   — the 4 vectors of rows 16h + 4g..
//   last:        (face c, d = 2g + p), (face c + 2, d = 2g + p) for g = 0..3       — the 8 vectors of columns 16c+2j+p
// so the operand is loaded once per group (an LREG) instead of once per vector.
//
// Statistics pre-reduction: S1 / S2 are later summed across the columns (second_last, REDUCE_ROW) / down the rows
// (last, REDUCE_COL) of the partial tile, so the members of a group (same channels, lane for lane) can be added into
// ONE accumulator vector (the group's first) and every other vector of S1 / S2 left at 0: the reduced per-channel
// sums are the same fp32 sums in a different association.

#pragma once

#include <cstdint>
#include <utility>

#include "bn_sfpu_affine.hpp"

namespace bnx {

using bn::face_valid_extent;
using bn::LAYOUT_LAST;
using bn::LAYOUT_SECOND_LAST;

constexpr int TILE_UNITS = 32;  // dst_reg units per DEST tile

constexpr int vec_rows_left(int rows, int d) { return rows - 4 * (d / 2); }
constexpr int vec_col_lim(int cols, int d) { return cols - (d % 2); }
constexpr bool vec_empty(int rows, int cols, int d) { return vec_rows_left(rows, d) <= 0 || vec_col_lim(cols, d) <= 0; }
// Some lane of the vector is padding (rows: r >= rows_left, r <= 3; columns: 2 j >= col_lim, 2 j <= 14).
constexpr bool vec_row_partial(int rows, int d) { return vec_rows_left(rows, d) < 4; }
constexpr bool vec_col_partial(int cols, int d) { return vec_col_lim(cols, d) <= 14; }

template <uint32_t VR, uint32_t VC, int f>
constexpr int face_rows() {
    return static_cast<int>(face_valid_extent(VR, f / 2));
}
template <uint32_t VR, uint32_t VC, int f>
constexpr int face_cols() {
    return static_cast<int>(face_valid_extent(VC, f % 2));
}
template <uint32_t VR, uint32_t VC, int f, int d>
constexpr bool unit_empty() {
    return vec_empty(face_rows<VR, VC, f>(), face_cols<VR, VC, f>(), d);
}

#ifdef TRISC_MATH

// v <- 0 on the padding lanes of vector d of face f (tile valid below (VR, VC)); assigns, never multiplies.
template <uint32_t VR, uint32_t VC, int f, int d>
sfpi_inline sfpi::vFloat select_valid(sfpi::vFloat v) {
    constexpr int rows = face_rows<VR, VC, f>();
    constexpr int cols = face_cols<VR, VC, f>();
    constexpr bool rp = vec_row_partial(rows, d);
    constexpr bool cp = vec_col_partial(cols, d);
    constexpr int rl = vec_rows_left(rows, d);
    constexpr int cl = vec_col_lim(cols, d);
    if constexpr (rp && cp) {
        const sfpi::vInt tid = sfpi::vConstTileId;
        v_if(tid >= 16 * rl || (tid & 15) >= cl) { v = 0.0f; }
        v_endif;
    } else if constexpr (rp) {
        const sfpi::vInt tid = sfpi::vConstTileId;
        v_if(tid >= 16 * rl) { v = 0.0f; }
        v_endif;
    } else if constexpr (cp) {
        const sfpi::vInt col2 = sfpi::vConstTileId & 15;
        v_if(col2 >= cl) { v = 0.0f; }
        v_endif;
    }
    return v;
}

// ============================ statistics ============================


// Statistics: S1 (slot 0), S2 (slot 1) accumulated in DEST across the block; a in slot 2, x in slot 3.
constexpr int ACC_S1 = 0;
constexpr int ACC_S2 = TILE_UNITS;
constexpr int ACC_A = 2 * TILE_UNITS;
constexpr int ACC_X = 3 * TILE_UNITS;

// dest_pre: a group's members (same channels, lane for lane) pre-added in LREGs into one accumulator vector.
template <uint32_t VR, uint32_t VC, int f, int d>
sfpi_inline void pre_term(sfpi::vFloat a, sfpi::vFloat& s1, sfpi::vFloat& s2) {
    if constexpr (!unit_empty<VR, VC, f, d>()) {
        const sfpi::vFloat xv = sfpi::dst_reg[ACC_X + 8 * f + d];
        sfpi::vFloat v = xv - a;
        v = select_valid<VR, VC, f, d>(v);
        s1 = s1 + v;
        s2 = v * v + s2;
    }
}

// second_last group (h, g): members (2h, 2g), (2h, 2g+1), (2h+1, 2g), (2h+1, 2g+1); accumulator unit 16 h + 2 g.
template <uint32_t VR, uint32_t VC, int h, int g>
sfpi_inline void pre_group_rows() {
    constexpr bool any = !unit_empty<VR, VC, 2 * h, 2 * g>() || !unit_empty<VR, VC, 2 * h, 2 * g + 1>() ||
                         !unit_empty<VR, VC, 2 * h + 1, 2 * g>() || !unit_empty<VR, VC, 2 * h + 1, 2 * g + 1>();
    if constexpr (any) {
        constexpr int i0 = 16 * h + 2 * g;
        const sfpi::vFloat a = sfpi::dst_reg[ACC_A + i0];
        sfpi::vFloat s1 = sfpi::dst_reg[ACC_S1 + i0];
        sfpi::vFloat s2 = sfpi::dst_reg[ACC_S2 + i0];
        pre_term<VR, VC, 2 * h, 2 * g>(a, s1, s2);
        pre_term<VR, VC, 2 * h, 2 * g + 1>(a, s1, s2);
        pre_term<VR, VC, 2 * h + 1, 2 * g>(a, s1, s2);
        pre_term<VR, VC, 2 * h + 1, 2 * g + 1>(a, s1, s2);
        sfpi::dst_reg[ACC_S1 + i0] = s1;
        sfpi::dst_reg[ACC_S2 + i0] = s2;
    }
}

// last group (c, p): members (c, 2g + p), (c + 2, 2g + p), g = 0..3; accumulator unit 8 c + p.
template <uint32_t VR, uint32_t VC, int c, int p>
sfpi_inline void pre_group_cols() {
    constexpr bool any = !unit_empty<VR, VC, c, p>() || !unit_empty<VR, VC, c + 2, p>();  // row group 0 of each
    if constexpr (any) {
        constexpr int i0 = 8 * c + p;
        const sfpi::vFloat a = sfpi::dst_reg[ACC_A + i0];
        sfpi::vFloat s1 = sfpi::dst_reg[ACC_S1 + i0];
        sfpi::vFloat s2 = sfpi::dst_reg[ACC_S2 + i0];
        pre_term<VR, VC, c, p>(a, s1, s2);
        pre_term<VR, VC, c, 2 + p>(a, s1, s2);
        pre_term<VR, VC, c, 4 + p>(a, s1, s2);
        pre_term<VR, VC, c, 6 + p>(a, s1, s2);
        pre_term<VR, VC, c + 2, p>(a, s1, s2);
        pre_term<VR, VC, c + 2, 2 + p>(a, s1, s2);
        pre_term<VR, VC, c + 2, 4 + p>(a, s1, s2);
        pre_term<VR, VC, c + 2, 6 + p>(a, s1, s2);
        sfpi::dst_reg[ACC_S1 + i0] = s1;
        sfpi::dst_reg[ACC_S2 + i0] = s2;
    }
}

template <uint32_t layout, uint32_t VR, uint32_t VC>
inline void acc_pre_body() {
    if constexpr (layout == LAYOUT_SECOND_LAST) {
        pre_group_rows<VR, VC, 0, 0>();
        pre_group_rows<VR, VC, 0, 1>();
        pre_group_rows<VR, VC, 0, 2>();
        pre_group_rows<VR, VC, 0, 3>();
        pre_group_rows<VR, VC, 1, 0>();
        pre_group_rows<VR, VC, 1, 1>();
        pre_group_rows<VR, VC, 1, 2>();
        pre_group_rows<VR, VC, 1, 3>();
    } else {
        pre_group_cols<VR, VC, 0, 0>();
        pre_group_cols<VR, VC, 0, 1>();
        pre_group_cols<VR, VC, 1, 0>();
        pre_group_cols<VR, VC, 1, 1>();
    }
}

// Two DEST tiles (S1, S2) <- 0.
inline void zero_acc_body() {
#pragma GCC unroll 64
    for (int k = 0; k < 2 * TILE_UNITS; ++k) {
        sfpi::dst_reg[k] = 0.0f;
    }
}

// ============================ normalize ============================
// x at slot 0, scale at +1 tile, shift at +2 tiles (the op's AffineSelectTiles slots).
constexpr int AFF_SCALE = TILE_UNITS;
constexpr int AFF_SHIFT = 2 * TILE_UNITS;

template <uint32_t VR, uint32_t VC, int f, int d>
sfpi_inline void aff_term(sfpi::vFloat scale, sfpi::vFloat shift) {
    constexpr int i = 8 * f + d;
    if constexpr (unit_empty<VR, VC, f, d>()) {
        sfpi::dst_reg[i] = 0.0f;
    } else {
        const sfpi::vFloat xv = sfpi::dst_reg[i];
        sfpi::vFloat v = xv * scale + shift;
        v = select_valid<VR, VC, f, d>(v);
        sfpi::dst_reg[i] = v;
    }
}

template <uint32_t VR, uint32_t VC, int h, int g>
sfpi_inline void aff_group_rows() {
    constexpr int i0 = 16 * h + 2 * g;
    const sfpi::vFloat scale = sfpi::dst_reg[AFF_SCALE + i0];
    const sfpi::vFloat shift = sfpi::dst_reg[AFF_SHIFT + i0];
    aff_term<VR, VC, 2 * h, 2 * g>(scale, shift);
    aff_term<VR, VC, 2 * h, 2 * g + 1>(scale, shift);
    aff_term<VR, VC, 2 * h + 1, 2 * g>(scale, shift);
    aff_term<VR, VC, 2 * h + 1, 2 * g + 1>(scale, shift);
}

template <uint32_t VR, uint32_t VC, int c, int p>
sfpi_inline void aff_group_cols() {
    constexpr int i0 = 8 * c + p;
    const sfpi::vFloat scale = sfpi::dst_reg[AFF_SCALE + i0];
    const sfpi::vFloat shift = sfpi::dst_reg[AFF_SHIFT + i0];
    aff_term<VR, VC, c, p>(scale, shift);
    aff_term<VR, VC, c, 2 + p>(scale, shift);
    aff_term<VR, VC, c, 4 + p>(scale, shift);
    aff_term<VR, VC, c, 6 + p>(scale, shift);
    aff_term<VR, VC, c + 2, p>(scale, shift);
    aff_term<VR, VC, c + 2, 2 + p>(scale, shift);
    aff_term<VR, VC, c + 2, 4 + p>(scale, shift);
    aff_term<VR, VC, c + 2, 6 + p>(scale, shift);
}

template <uint32_t layout, uint32_t VR, uint32_t VC>
inline void aff_lreg_body() {
    if constexpr (layout == LAYOUT_SECOND_LAST) {
        aff_group_rows<VR, VC, 0, 0>();
        aff_group_rows<VR, VC, 0, 1>();
        aff_group_rows<VR, VC, 0, 2>();
        aff_group_rows<VR, VC, 0, 3>();
        aff_group_rows<VR, VC, 1, 0>();
        aff_group_rows<VR, VC, 1, 1>();
        aff_group_rows<VR, VC, 1, 2>();
        aff_group_rows<VR, VC, 1, 3>();
    } else {
        aff_group_cols<VR, VC, 0, 0>();
        aff_group_cols<VR, VC, 0, 1>();
        aff_group_cols<VR, VC, 1, 0>();
        aff_group_cols<VR, VC, 1, 1>();
    }
}

#endif  // TRISC_MATH

// ---- class dispatch (tile class -> compile-time valid extents) ----
// Fn<VR, VC>::run(idst) is called with (VR, VC) = the class's valid extents.
template <uint32_t h_valid_last, uint32_t w_valid_last, template <uint32_t, uint32_t> class Fn>
ALWI void dispatch_class(uint32_t idst, uint32_t cls) {
    constexpr bool row_pad = h_valid_last < 32;
    constexpr bool col_pad = w_valid_last < 32;
    if constexpr (!row_pad && !col_pad) {
        Fn<32, 32>::run(idst);
    } else {
        switch (cls) {
            case 0: Fn<32, 32>::run(idst); break;
            case bn::CLASS_COL_BIT: Fn<32, w_valid_last>::run(idst); break;
            case bn::CLASS_ROW_BIT: Fn<h_valid_last, 32>::run(idst); break;
            default: Fn<h_valid_last, w_valid_last>::run(idst); break;
        }
    }
}


// One x tile (slot 3) folded into the slot-0 / slot-1 group accumulators (a in slot 2).
template <uint32_t layout>
struct AccPre {
    template <uint32_t VR, uint32_t VC>
    struct Fn {
        static ALWI void run(uint32_t idst) {
#ifdef TRISC_MATH
            _llk_math_eltwise_unary_sfpu_params_(acc_pre_body<layout, VR, VC>, idst, VectorMode::None);
#endif
        }
    };
};

template <uint32_t layout>
struct AffLreg {
    template <uint32_t VR, uint32_t VC>
    struct Fn {
        static ALWI void run(uint32_t idst) {
#ifdef TRISC_MATH
            ::ckernel::_sfpu_check_<DST_SYNC_MODE>(idst + 2, VectorMode::None);
            _llk_math_eltwise_unary_sfpu_params_(aff_lreg_body<layout, VR, VC>, idst, VectorMode::None);
#endif
        }
    };
};


ALWI void zero_acc(uint32_t idst) {
#ifdef TRISC_MATH
    _llk_math_eltwise_unary_sfpu_params_(zero_acc_body, idst, VectorMode::None);
#endif
}

}  // namespace bnx

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_batch_norm — channels-outer training statistics with the within-tile reduction done in LREGs (Perf 1,
// perf_experiments/train_stats_reduce, option lreg_acc_ilv). Used by kernels/aten_batch_norm_train_compute.cpp stats_range.
//
// A channels-outer tile belongs to ONE channel, so every lane of every SFPU vector of the tile contributes to the same
// two sums S1 = sum select(x - a), S2 = sum select(x - a)^2. The op's pass (ShiftedMoments + two packs with packer L1
// accumulation + reduce_mean SCALAR) keeps 1024 per-position partials per sum in L1 and collapses them afterwards; here
// the 32 vectors of a tile are folded into ONE accumulator vector per sum in LREGs as they are loaded (each lane sums
// its 32 x ... positions), the two accumulator vectors live in DEST (slot 0) across all of the channel's tiles (one DEST
// section per stats_range, no per-tile pack), and the final within-tile reduction is a cross-lane sum of one vector
// per sum (SFPTRANSP over the 4 rows + a 3-stage SFPSHFT2 butterfly over the 8 columns) followed by * 1/n.
//
// Precision: the same fp32 operations as the op — x copied to DEST unrounded, d = x + (-a) one fp32 add, d^2 one fp32
// MAD into the S2 accumulator, S1 one fp32 add, padding selected out BEFORE accumulating (predicated: a disabled lane's
// accumulator is never written, so NaN padding never enters); only the summation order differs (per lane down the
// tile's vectors and tiles, then the 32 lanes, instead of per position down the tiles, then the 1024 positions).
//
// Padding select (positional, compile-time per tile class): lane l = 8 r + j of vector d of a face is face row
// 4 (d / 2) + r, column 2 j + d % 2; vConstTileId = 16 r + 2 j. A face's vectors are grouped by (full row group /
// partial row group) x column parity; each group is ONE v_if region (the column limit is the same for every vector of a
// parity, the row limit the same for both parities of the partial row group), empty vectors are never loaded.

#pragma once

#include <cstdint>

#include "bn_sfpu_affine.hpp"

namespace bnst {

using bn::face_valid_extent;

constexpr int TU = 32;        // dst_reg units per DEST tile
constexpr int ACC_S1 = 0;     // slot 0 unit 0: the S1 accumulator vector
constexpr int ACC_S2 = 1;     // slot 0 unit 1: the S2 accumulator vector
constexpr int X_UNITS = TU;   // the x tile sits in slot 1 (dst_reg[32 + 8 f + d])
constexpr int OUT_S1 = 0;     // finalize: S1 / n broadcast over vector 0 of slot 0 (packed as page 0)
constexpr int OUT_S2 = TU;    // finalize: S2 / n broadcast over vector 0 of slot 1 (packed as page 1)

#ifdef TRISC_MATH

// Lanes of a parity-p vector valid in a face with `cols` valid columns: 2 j + p < cols <=> 2 j < col_lim.
constexpr int col_lim(int cols, int p) { return cols - p; }
constexpr bool col_all(int cols, int p) { return col_lim(cols, p) >= 15; }   // every 2 j <= 14 valid
constexpr bool col_none(int cols, int p) { return col_lim(cols, p) <= 0; }
// Both parities select the same j (cols even): one region for both.
constexpr bool parities_merge(int cols) { return (cols - 0 + 1) / 2 == (cols - 1 + 1) / 2; }

// One x tile (slot 1) folded into the slot-0 accumulators, two vectors in flight with two local accumulator sets (A, B)
// so no SFPU instruction consumes the result of the one just before it (the per-vector chain load -> add -> add / mad
// is otherwise issued back to back). Same fp32 operations; S1 = A1 + B1, S2 = A2 + B2 at the tile's end.
// Two-level summation: the tile's vectors are summed into LOCAL per-lane sums (from 0), added once per tile to the
// slot-0 accumulators, so a lane's sequential chain is <= 32 terms per tile + one term per tile (as the per-position
// chain across tiles of the packer-accumulated version) — a one-level chain over 256-tile channels measured ~25x the
// relative error on save_invstd.
struct Acc2 {
    sfpi::vFloat a1, a2, b1, b2;
};

template <int u0, int u1>
sfpi_inline void term_pair(sfpi::vFloat neg_a, Acc2& s) {
    const sfpi::vFloat x0 = sfpi::dst_reg[X_UNITS + u0];
    const sfpi::vFloat x1 = sfpi::dst_reg[X_UNITS + u1];
    const sfpi::vFloat v0 = x0 + neg_a;
    const sfpi::vFloat v1 = x1 + neg_a;
    s.a1 = s.a1 + v0;
    s.b1 = s.b1 + v1;
    s.a2 = v0 * v0 + s.a2;
    s.b2 = v1 * v1 + s.b2;
}

template <int u0>
sfpi_inline void term_one(sfpi::vFloat neg_a, Acc2& s) {
    const sfpi::vFloat v0 = sfpi::dst_reg[X_UNITS + u0] + neg_a;
    s.a1 = s.a1 + v0;
    s.a2 = v0 * v0 + s.a2;
}

// one parity p, row groups [g0, g1) of face f, in pairs of row groups
template <int f, int p, int g0, int g1>
sfpi_inline void ilv_terms_parity(sfpi::vFloat neg_a, Acc2& s) {
    if constexpr (g1 - g0 >= 2) {
        term_pair<8 * f + 2 * g0 + p, 8 * f + 2 * (g0 + 1) + p>(neg_a, s);
        ilv_terms_parity<f, p, g0 + 2, g1>(neg_a, s);
    } else if constexpr (g1 - g0 == 1) {
        term_one<8 * f + 2 * g0 + p>(neg_a, s);
    }
}

// both parities, row groups [g0, g1) of face f: pairs (d = 2g, 2g + 1)
template <int f, int g0, int g1>
sfpi_inline void ilv_terms_both(sfpi::vFloat neg_a, Acc2& s) {
    if constexpr (g0 < g1) {
        term_pair<8 * f + 2 * g0, 8 * f + 2 * g0 + 1>(neg_a, s);
        ilv_terms_both<f, g0 + 1, g1>(neg_a, s);
    }
}

template <int f, int rows, int cols>
sfpi_inline void ilv_face_full_groups(sfpi::vFloat neg_a, Acc2& s) {
    constexpr int G = rows / 4;
    if constexpr (G > 0) {
        if constexpr (col_all(cols, 0) && col_all(cols, 1)) {
            ilv_terms_both<f, 0, G>(neg_a, s);
        } else if constexpr (parities_merge(cols)) {
            const sfpi::vInt col2 = sfpi::vConstTileId & 15;
            v_if(col2 < col_lim(cols, 0)) { ilv_terms_both<f, 0, G>(neg_a, s); }
            v_endif;
        } else {
            const sfpi::vInt col2 = sfpi::vConstTileId & 15;
            if constexpr (!col_none(cols, 0)) {
                if constexpr (col_all(cols, 0)) {
                    ilv_terms_parity<f, 0, 0, G>(neg_a, s);
                } else {
                    v_if(col2 < col_lim(cols, 0)) { ilv_terms_parity<f, 0, 0, G>(neg_a, s); }
                    v_endif;
                }
            }
            if constexpr (!col_none(cols, 1)) {
                if constexpr (col_all(cols, 1)) {
                    ilv_terms_parity<f, 1, 0, G>(neg_a, s);
                } else {
                    v_if(col2 < col_lim(cols, 1)) { ilv_terms_parity<f, 1, 0, G>(neg_a, s); }
                    v_endif;
                }
            }
        }
    }
}

template <int f, int rows, int cols, int p>
sfpi_inline void face_partial_group_parity_ilv(sfpi::vFloat neg_a, Acc2& s) {
    constexpr int g = rows / 4;
    constexpr int rl = rows % 4;
    if constexpr (!col_none(cols, p)) {
        const sfpi::vInt tid = sfpi::vConstTileId;
        if constexpr (col_all(cols, p)) {
            v_if(tid < 16 * rl) { term_one<8 * f + 2 * g + p>(neg_a, s); }
            v_endif;
        } else {
            v_if(tid < 16 * rl) {
                v_if((tid & 15) < col_lim(cols, p)) { term_one<8 * f + 2 * g + p>(neg_a, s); }
                v_endif;
            }
            v_endif;
        }
    }
}

// partial row group g = rows / 4: both parities in one region when their column limits agree
template <int f, int rows, int cols>
sfpi_inline void ilv_face_partial_group(sfpi::vFloat neg_a, Acc2& s) {
    constexpr int g = rows / 4;
    constexpr int rl = rows % 4;
    const sfpi::vInt tid = sfpi::vConstTileId;
    if constexpr (col_all(cols, 0) && col_all(cols, 1)) {
        v_if(tid < 16 * rl) { term_pair<8 * f + 2 * g, 8 * f + 2 * g + 1>(neg_a, s); }
        v_endif;
    } else if constexpr (parities_merge(cols)) {
        v_if(tid < 16 * rl) {
            v_if((tid & 15) < col_lim(cols, 0)) { term_pair<8 * f + 2 * g, 8 * f + 2 * g + 1>(neg_a, s); }
            v_endif;
        }
        v_endif;
    } else {
        face_partial_group_parity_ilv<f, rows, cols, 0>(neg_a, s);
        face_partial_group_parity_ilv<f, rows, cols, 1>(neg_a, s);
    }
}

template <int f, int rows, int cols>
sfpi_inline void ilv_face_terms(sfpi::vFloat neg_a, Acc2& s) {
    if constexpr (rows > 0 && cols > 0) {
        ilv_face_full_groups<f, rows, cols>(neg_a, s);
        if constexpr (rows % 4 != 0) {
            ilv_face_partial_group<f, rows, cols>(neg_a, s);
        }
    }
}

template <uint32_t VR, uint32_t VC>
inline void acc_tile_ilv_body(std::uint32_t neg_a_bits) {
    const sfpi::vFloat neg_a = ckernel::sfpu::Converter::as_float(neg_a_bits);
    Acc2 s{0.0f, 0.0f, 0.0f, 0.0f};
    ilv_face_terms<0, (int)face_valid_extent(VR, 0), (int)face_valid_extent(VC, 0)>(neg_a, s);
    ilv_face_terms<1, (int)face_valid_extent(VR, 0), (int)face_valid_extent(VC, 1)>(neg_a, s);
    ilv_face_terms<2, (int)face_valid_extent(VR, 1), (int)face_valid_extent(VC, 0)>(neg_a, s);
    ilv_face_terms<3, (int)face_valid_extent(VR, 1), (int)face_valid_extent(VC, 1)>(neg_a, s);
    const sfpi::vFloat t1 = s.a1 + s.b1;
    const sfpi::vFloat t2 = s.a2 + s.b2;
    sfpi::dst_reg[ACC_S1] = sfpi::dst_reg[ACC_S1] + t1;
    sfpi::dst_reg[ACC_S2] = sfpi::dst_reg[ACC_S2] + t2;
}

inline void zero_acc_body() {
    sfpi::dst_reg[ACC_S1] = 0.0f;
    sfpi::dst_reg[ACC_S2] = 0.0f;
}

// Sum of the 32 lanes of v, in every lane: SFPTRANSP of (v, v, v, v) gives register k = row k of v in all four rows,
// so their sum is the column sums in every row; then rotate-by-4 / 2 / 1 butterfly over the 8 columns.
sfpi_inline void lane_sum2(sfpi::vFloat& a, sfpi::vFloat& b) {
    sfpi::vFloat a1 = a, a2 = a, a3 = a;
    sfpi::vFloat b1 = b, b2 = b, b3 = b;
    sfpi::subvec_transp(a, a1, a2, a3, b, b1, b2, b3);
    a = (a + a1) + (a2 + a3);
    b = (b + b1) + (b2 + b3);
    // stage 1: rotate by 4
    sfpi::vFloat ra = sfpi::subvec_shflror1(a);
    sfpi::vFloat rb = sfpi::subvec_shflror1(b);
    ra = sfpi::subvec_shflror1(ra);
    rb = sfpi::subvec_shflror1(rb);
    ra = sfpi::subvec_shflror1(ra);
    rb = sfpi::subvec_shflror1(rb);
    ra = sfpi::subvec_shflror1(ra);
    rb = sfpi::subvec_shflror1(rb);
    a = a + ra;
    b = b + rb;
    // stage 2: rotate by 2
    ra = sfpi::subvec_shflror1(a);
    rb = sfpi::subvec_shflror1(b);
    ra = sfpi::subvec_shflror1(ra);
    rb = sfpi::subvec_shflror1(rb);
    a = a + ra;
    b = b + rb;
    // stage 3: rotate by 1
    ra = sfpi::subvec_shflror1(a);
    rb = sfpi::subvec_shflror1(b);
    a = a + ra;
    b = b + rb;
}

// S1 / n, S2 / n of the slot-0 accumulators, broadcast over vector 0 of slots 0 and 1 (element (0, 0) of each packed
// page is what the writer / derive read; every lane of vector 0 holds it).
inline void finalize_body(std::uint32_t inv_n_bits) {
    sfpi::vFloat s1 = sfpi::dst_reg[ACC_S1];
    sfpi::vFloat s2 = sfpi::dst_reg[ACC_S2];
    lane_sum2(s1, s2);
    const sfpi::vFloat inv_n = ckernel::sfpu::Converter::as_float(inv_n_bits);
    sfpi::dst_reg[OUT_S1] = s1 * inv_n;
    sfpi::dst_reg[OUT_S2] = s2 * inv_n;
}

#endif  // TRISC_MATH

template <uint32_t VR, uint32_t VC>
ALWI void acc_tile_ilv(std::uint32_t neg_a_bits) {
#ifdef TRISC_MATH
    _llk_math_eltwise_unary_sfpu_params_(acc_tile_ilv_body<VR, VC>, 0, VectorMode::None, neg_a_bits);
#endif
}

template <uint32_t h_valid_last, uint32_t w_valid_last>
ALWI void acc_tile_ilv_class(std::uint32_t neg_a_bits, uint32_t cls) {
    constexpr bool row_pad = h_valid_last < 32;
    constexpr bool col_pad = w_valid_last < 32;
    if constexpr (!row_pad && !col_pad) {
        acc_tile_ilv<32, 32>(neg_a_bits);
    } else {
        switch (cls) {
            case 0: acc_tile_ilv<32, 32>(neg_a_bits); break;
            case bn::CLASS_COL_BIT: acc_tile_ilv<32, w_valid_last>(neg_a_bits); break;
            case bn::CLASS_ROW_BIT: acc_tile_ilv<h_valid_last, 32>(neg_a_bits); break;
            default: acc_tile_ilv<h_valid_last, w_valid_last>(neg_a_bits); break;
        }
    }
}

ALWI void zero_acc() {
#ifdef TRISC_MATH
    _llk_math_eltwise_unary_sfpu_params_(zero_acc_body, 0, VectorMode::None);
#endif
}

ALWI void finalize(std::uint32_t inv_n_bits) {
#ifdef TRISC_MATH
    _llk_math_eltwise_unary_sfpu_params_(finalize_body, 0, VectorMode::None, inv_n_bits);
#endif
}

}  // namespace bnst

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_reduce: the VALUE-ONLY selection fast path (Perf 1): amax / amin (no indices) with a ROW collapse (W reduced, H
// kept), at the op's exact semantics (values exact; -0 == +0 and NaN == NaN as the golden contract states), with
// SFPSWAP min / max tournaments instead of canonical order keys + SFPGT predication (aten_reduce_select.hpp fold_tile).
//
// RAW-LLK STEP 9 (measured helper bypass, Perf 1): bypasses compute_kernel_lib::reduce<MAX> and the op's own
// fold_tile: the helper's SFPU MAX path cannot rank NaN above everything (its SFPSWAP row max ranks a -NaN below
// everything; its FPU path is tf32), and fold_tile canonicalizes every element to an order key (3 v_ifs) and folds with
// a predicated SFPGT store per vector (~20 instructions per vector). Measured (BH p150b, perf_experiments/
// select_value_tail): softmax row max amax (1,16,128,128) keepdim 7188 -> 4981 ns with the writer twin (fold + lean
// finalize alone 5447); bf16 amax 5507 -> 3176; amin (64,5120) groups 16098 -> 10253; int32 amax 7136 -> 5227.
// Mechanism:
//   * Blackhole SFPSWAP (VEC_MIN_MAX) orders 32-bit words by SIGN-MAGNITUDE, which for float bits is
//     -NaN < -inf < ... < -0 < +0 < ... < +inf < +NaN (tt-llk ckernel_sfpu_relu.h, measured on BH) and one SFPSWAP
//     yields BOTH the min and the max of two vectors. So the stream keeps two trackers per lane, MX = max and MN = min
//     of the RAW bits: no per-element canonicalization at all. NaN is resolved once per unit: a +NaN shows as MX >
//     +inf, a -NaN as MN < -inf (sign-magnitude); then the per-lane result is NaN, else MX (amax) / MN (amin).
//   * Tournament: the 4 vectors of a tile that hold the same 4 rows (face pair L / R x column parity) are reduced to
//   one
//     (hi, lo) pair first (4 SFPSWAPs: two pairwise min-max, one max of the maxes, one min of the mins), then folded
//     into the band's trackers (2 SFPSWAPs): 1.5 SFPSWAP + 1.5 SFPLOAD per input vector, no predication.
//   * int32 (two's complement) under a sign-magnitude compare: for amax, max_sm(raw) is the true max when its sign bit
//     is clear (some x >= 0), else min_sm(raw) is (all x < 0: -(2^31 + x) is order-reversing); -0 < +0 under SFPSWAP,
//     so x = INT_MIN (-0) and x = 0 (+0) do not tie. amin(x) = ~amax(~x) (one SFPNOT per element).
//   * x's W padding (the last W tile of a non-aligned W) is replaced by the selection's identity in LOAD space, which
//   is
//     neutral for both trackers: float amax -inf, float amin +inf, int INT_MIN (amin: ~INT_MIN = INT_MAX before the ~).
// DEST tiles: MX = tile 0 (also the packed result), MN = tile 1, NW = tile 2 (the incoming x tile).
// Row collapse: the 8 band vectors (even parity, left face of each face pair: where column 0 lives) are butterflied
// over their 8 columns (rotate 4, 2, 1) so column 0 holds the row result (as aten_reduce_select.hpp collapse_rows).
// Output bits: the lean finalize does no NaN payload / zero-sign canonicalization (the golden contract: NaN matches
// NaN, -0.0 equals +0.0); the cross-sign NaN fix keeps NaN winning over +-inf.

#pragma once

#include <cstdint>
#include <utility>

#ifdef TRISC_MATH
#include "sfpi.h"

namespace aten_reduce_value {

using sfpi::DataLayout;
using sfpi::dst_reg;
using sfpi::vConstTileId;
using sfpi::vInt;
using sfpi::vSMag;

constexpr int TV = 32;
constexpr int MX = 0 * TV;
constexpr int MN = 1 * TV;
constexpr int NW = 2 * TV;
constexpr int SIGN = static_cast<int>(0x80000000u);
constexpr int INF_BITS = 0x7F800000;
constexpr int NEG_INF_BITS = static_cast<int>(0xFF800000u);
constexpr int NAN_KEY = 0x7FFFFFFF;
constexpr int NEG_NAN = -1;  // 0xFFFFFFFF
constexpr int INT_MIN_BITS = SIGN;
constexpr int INT_MAX_BITS = 0x7FFFFFFF;

#define ARV_LD(addr) sfpi::vInt(sfpi::dst_reg[(addr)].mode<sfpi::DataLayout::I32>())
#define ARV_ST(addr, v) (sfpi::dst_reg[(addr)].mode<sfpi::DataLayout::I32>() = (v))
#define ARV_GT(a, b) sfpi::vBool::Cmp<sfpi::vBool::GT, sfpi::vBool::SMag>((a), (b))

// The identity of the selection in LOAD space (the word stored into x's padding lanes of NW).
template <bool IS_MIN, bool INT_KEYS>
constexpr int pad_bits() {
    if constexpr (INT_KEYS) {
        return IS_MIN ? INT_MAX_BITS : INT_MIN_BITS;  // amin loads ~x: ~INT_MAX = INT_MIN
    } else {
        return IS_MIN ? INF_BITS : NEG_INF_BITS;
    }
}

template <bool NOT_IN, int A>
sfpi_inline vSMag ld_in() {
    vInt v = ARV_LD(A);
    if constexpr (NOT_IN) {
        v = ~v;
    }
    return sfpi::as<vSMag>(v);
}

// One band B (= 16 fp + 2 b: face 2 fp, band b, even parity): the 4 NW vectors holding rows 16 fp + 4 b .. + 3 -> one
// (hi, lo) pair, folded into the band's MX / MN trackers (FIRST: seeds them).
template <bool FIRST, bool NOT_IN, int B, int SRC = NW>
sfpi_inline void row_band() {
    vSMag v0 = ld_in<NOT_IN, SRC + B>();
    vSMag v1 = ld_in<NOT_IN, SRC + B + 1>();
    vSMag v2 = ld_in<NOT_IN, SRC + B + 8>();
    vSMag v3 = ld_in<NOT_IN, SRC + B + 9>();
    auto p01 = sfpi::min_max(v0, v1);
    auto p23 = sfpi::min_max(v2, v3);
    vSMag hi = sfpi::max(p01.second, p23.second);
    vSMag lo = sfpi::min(p01.first, p23.first);
    if constexpr (!FIRST) {
        hi = sfpi::max(hi, sfpi::as<vSMag>(ARV_LD(MX + B)));
        lo = sfpi::min(lo, sfpi::as<vSMag>(ARV_LD(MN + B)));
    }
    ARV_ST(MX + B, sfpi::as<vInt>(hi));
    ARV_ST(MN + B, sfpi::as<vInt>(lo));
}

// fold_row_tile: MX / MN (band vectors) <- the tournament of the NW tile (FIRST: seeded by it).
template <bool IS_MIN, bool INT_KEYS, bool FIRST, int SRC = NW>
inline void fold_row_tile() {
    constexpr bool NOT_IN = INT_KEYS && IS_MIN;
    row_band<FIRST, NOT_IN, 0, SRC>();
    row_band<FIRST, NOT_IN, 2, SRC>();
    row_band<FIRST, NOT_IN, 4, SRC>();
    row_band<FIRST, NOT_IN, 6, SRC>();
    row_band<FIRST, NOT_IN, 16, SRC>();
    row_band<FIRST, NOT_IN, 18, SRC>();
    row_band<FIRST, NOT_IN, 20, SRC>();
    row_band<FIRST, NOT_IN, 22, SRC>();
}

// mask_cols: NW's lanes at tile columns >= col_cut (x's W padding) <- the identity in load space.
template <bool IS_MIN, bool INT_KEYS, int SRC = NW>
inline void mask_cols(const int col_cut) {
    constexpr int PAD = pad_bits<IS_MIN, INT_KEYS>();
#pragma GCC unroll 0
    for (int i = 0; i < TV; ++i) {
        const int thr = col_cut - 16 * ((i >> 3) & 1) - (i & 1);
        v_if((vConstTileId & 14) >= thr) { ARV_ST(SRC, vInt(PAD)); }
        v_endif;
        dst_reg++;
    }
}

// zero_off_bands: tile 0's 24 vectors that hold no column 0 (odd parity, right faces) -> 0 (the writer twin).
template <int... Is>
sfpi_inline void zero_vectors(std::integer_sequence<int, Is...>) {
    (ARV_ST(MX + Is, vInt(0)), ...);
}
using OffBands = std::
    integer_sequence<int, 1, 3, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 19, 21, 23, 24, 25, 26, 27, 28, 29, 30, 31>;
inline void zero_off_bands() { zero_vectors(OffBands{}); }

template <int... Bs>
sfpi_inline void zero_col0_bands() {
    v_if((vConstTileId & 14) != 0) { (ARV_ST(MX + Bs, vInt(0)), ...); }
    v_endif;
}

// ---- the finalize ---------------------------------------------------------------------------------------------
// Only what the golden contract needs (values exact up to -0 == +0 and NaN == NaN): the cross-sign NaN fix (amax: a
// -NaN anywhere in the lane -> a +NaN; amin: a +NaN -> a -NaN; a same-sign NaN already wins the collapse), no NaN
// payload / zero canonicalization; two bands' butterflies interleaved (no SFPSHFT2 latency NOPs); the writer twin's
// column mask as ONE predicated block over the 8 band vectors.
template <bool MAX, int A, int B>
sfpi_inline void butterfly2() {
    vSMag a = sfpi::as<vSMag>(ARV_LD(A));
    vSMag b = sfpi::as<vSMag>(ARV_LD(B));
    vSMag ra = vSMag(sfpi::subvec_shflror1(a));
    vSMag rb = vSMag(sfpi::subvec_shflror1(b));
    ra = vSMag(sfpi::subvec_shflror1(ra));
    rb = vSMag(sfpi::subvec_shflror1(rb));
    ra = vSMag(sfpi::subvec_shflror1(ra));
    rb = vSMag(sfpi::subvec_shflror1(rb));
    ra = vSMag(sfpi::subvec_shflror1(ra));
    rb = vSMag(sfpi::subvec_shflror1(rb));
    a = MAX ? sfpi::max(a, ra) : sfpi::min(a, ra);
    b = MAX ? sfpi::max(b, rb) : sfpi::min(b, rb);
    ra = vSMag(sfpi::subvec_shflror1(a));
    rb = vSMag(sfpi::subvec_shflror1(b));
    ra = vSMag(sfpi::subvec_shflror1(ra));
    rb = vSMag(sfpi::subvec_shflror1(rb));
    a = MAX ? sfpi::max(a, ra) : sfpi::min(a, ra);
    b = MAX ? sfpi::max(b, rb) : sfpi::min(b, rb);
    ra = vSMag(sfpi::subvec_shflror1(a));
    rb = vSMag(sfpi::subvec_shflror1(b));
    a = MAX ? sfpi::max(a, ra) : sfpi::min(a, ra);
    b = MAX ? sfpi::max(b, rb) : sfpi::min(b, rb);
    ARV_ST(A, sfpi::as<vInt>(a));
    ARV_ST(B, sfpi::as<vInt>(b));
}

template <bool MAX, int TILE>
sfpi_inline void butterfly_bands() {
    butterfly2<MAX, TILE + 0, TILE + 2>();
    butterfly2<MAX, TILE + 4, TILE + 6>();
    butterfly2<MAX, TILE + 16, TILE + 18>();
    butterfly2<MAX, TILE + 20, TILE + 22>();
}

template <bool IS_MIN, int B>
sfpi_inline void nan_fix_band() {
    if constexpr (IS_MIN) {
        const vInt mx = ARV_LD(MX + B);
        ARV_ST(MX + B, ARV_LD(MN + B));
        v_if(ARV_GT(mx, vInt(INF_BITS))) { ARV_ST(MX + B, vInt(NEG_NAN)); }  // a +NaN: the bottom of the min
        v_endif;
    } else {
        const vInt mn = ARV_LD(MN + B);
        v_if(ARV_GT(vInt(NEG_INF_BITS), mn)) { ARV_ST(MX + B, vInt(NAN_KEY)); }  // a -NaN: the top of the max
        v_endif;
    }
}

template <bool IS_MIN, bool INT_KEYS, bool TRANSIT, int B>
sfpi_inline void post_band() {
    if constexpr (INT_KEYS) {
        {
            const vInt mx = ARV_LD(MX + B);
            v_if(mx < 0) { ARV_ST(MX + B, ARV_LD(MN + B)); }
            v_endif;
        }
        if constexpr (TRANSIT) {
            const vInt y = ARV_LD(MX + B);
            v_if(y < 0) { ARV_ST(MX + B, y ^ 0x7FFFFFFF); }
            v_endif;
            ARV_ST(MX + B, ~ARV_LD(MX + B));
        } else if constexpr (IS_MIN) {
            ARV_ST(MX + B, ~ARV_LD(MX + B));
        }
    } else if constexpr (TRANSIT) {
        const vInt r = ARV_LD(MX + B);
        ARV_ST(MX + B, IS_MIN ? ~(r ^ SIGN) : ~r);
    }
}

template <bool IS_MIN, bool INT_KEYS, bool TRANSIT, int... Bs>
sfpi_inline void post_bands() {
    (post_band<IS_MIN, INT_KEYS, TRANSIT, Bs>(), ...);
}

template <bool IS_MIN, bool INT_KEYS, bool TRANSIT, bool ZERO>
inline void row_finalize_lean() {
    if constexpr (INT_KEYS) {
        butterfly_bands<true, MX>();
        butterfly_bands<false, MN>();
    } else {
        nan_fix_band<IS_MIN, 0>();
        nan_fix_band<IS_MIN, 2>();
        nan_fix_band<IS_MIN, 4>();
        nan_fix_band<IS_MIN, 6>();
        nan_fix_band<IS_MIN, 16>();
        nan_fix_band<IS_MIN, 18>();
        nan_fix_band<IS_MIN, 20>();
        nan_fix_band<IS_MIN, 22>();
        butterfly_bands<!IS_MIN, MX>();
    }
    if constexpr (INT_KEYS || TRANSIT) {
        post_bands<IS_MIN, INT_KEYS, TRANSIT, 0, 2, 4, 6, 16, 18, 20, 22>();
    }
    if constexpr (ZERO) {
        zero_col0_bands<0, 2, 4, 6, 16, 18, 20, 22>();
        zero_off_bands();
    }
}

#undef ARV_LD
#undef ARV_ST
#undef ARV_GT

}  // namespace aten_reduce_value
#endif  // TRISC_MATH

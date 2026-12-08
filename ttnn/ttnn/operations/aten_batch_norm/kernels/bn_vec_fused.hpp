// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_batch_norm — the BatchNorm1d per-block vector chains (train_rowcol, eval_rowcol), fused and scoped to the SFPU
// vectors that hold the per-channel data (Perf 1, perf_experiments/rowcol_vector_chains: option C compact + x-first for
// training, option D for eval). Measured (8, 64, 100) train 43.1 -> 33.8 us, (16, 2048) eval 6.6 -> 5.4 us,
// (8, 64, 1000) eval float32 21.5 -> 18.3 us (alone, before the per-tile passes and the eval multicast).
//
// HELPERS BYPASSED (raw sfpi inside custom eltwise_chain elements; the chain still owns CB sync, DEST sync, init and
// reconfig): ckl::reduce_mean (AccumulateViaAdd, two calls: copy seed + sfpu_reduce + 1/N mul, a pack and an unpack
// each), the moments / derive chains (ckl::MulBinary / SubBinary / AddBinary / Relu / AddUnary / Rsqrt / MulUnary /
// CopyDest / Negative: ~20 full-tile SFPU passes over 32 vectors each, three chains, two L1 round trips through
// cb_moments_raw / cb_moments / cb_channel_scalars) and bn::ReplicateVec (zero pass + column clear + LLK broadcast with
// its replay-buffer init). Mechanism exploited: a block's 32 per-channel values are ONE SFPU vector (layout last:
// after SFPTRANSP the four 8-lane column slots of row 0 are the four sub-rows of one register, "R-form") or eight
// band vectors (layout second_last: a 4-row band's row sums replicated over the band's 8 lanes by an SFPSHFT2
// butterfly). The within-tile sums, mean, var, invstd (the LLK rsqrt body, kernel APPROX mode = the library element),
// scale, shift and running updates run on those vectors only, and the outputs are written straight into the DEST
// tiles that are packed: operand tiles replicated by SFPTRANSP (last) / the butterfly (second_last), the record
// vectors in row 0 / column 0. One chain per block for the operands + mean / invstd records, a second one for the
// running-stat records (DEST holds 4 fp32 tiles: 6 output tiles do not fit one acquire).
//
// Lane geometry (Blackhole / Wormhole SFPU): dst_reg[k] of a tile is face k / 8, row band (k % 8) / 2 (rows
// 4 * band .. + 3 of the face), columns of parity k % 2; lane l = 8 r + j holds band row r, column 2 j + parity;
// vConstTileId = 16 r + 2 j. A tile is 32 dst_reg vectors; the next DEST tile starts 32 vectors later.
//
// Every value stays fp32 in DEST / LREGs; nothing crosses lanes except the transposes and the butterfly, which move or
// add values of one channel (or of one tile row of the partials, whose padding the stats pass already selected to 0),
// so NaN / garbage in padding lanes and in the staging pages' other columns never reaches a valid channel. The
// column-0 broadcast selects the other lanes to 0.0 before the butterfly adds (never multiplies by 0).

#pragma once

#include <cstdint>

#include "api/compute/common_globals.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "channel_window.hpp"
#ifdef TRISC_MATH
#include "sfpi.h"
#include "sfpu/ckernel_sfpu_converter.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif

namespace bnv {

namespace ckl = compute_kernel_lib;
using ckl::Dst;

// Runtime fp32 operands of the fused derive.
struct VecArgs {
    std::uint32_t inv_n_bits;     // 1 / n (n logical elements per channel)
    std::uint32_t eps_bits;
    std::uint32_t momentum_bits;
    std::uint32_t unbias_bits;    // n / (n - 1)
};

#ifdef TRISC_MATH

using sfpi::vFloat;
using sfpi::vInt;
using ckernel::sfpu::Converter;

constexpr int TILE_V = 32;  // dst_reg vectors per DEST tile
constexpr int T0 = 0, T1 = TILE_V, T2 = 2 * TILE_V, T3 = 3 * TILE_V;
// layout last: the four 8-lane column slots of a row band: (face 0 | 1) x (even | odd columns).
constexpr int slot_vec(int i) { return 8 * (i / 2) + (i % 2); }
// layout last: scratch vectors in tile 2's lower faces (rows 16..31 of the sample / record tile are never read).
constexpr int SCR = T2 + 16;

// A DEST vector as an fp32 value (sfpi's dst_reg element is not an arithmetic operand by itself).
sfpi_inline vFloat ld(const int k) { return vFloat(sfpi::dst_reg[k]); }

// ---------------------------------------------------------------- helpers (inline: values stay in LREGs)

// 8-lane butterfly: every lane of a sub-row = the sum of the sub-row's 8 lanes.
sfpi_inline vFloat hsum8(vFloat s) {
    vFloat t = sfpi::subvec_shflror1(s);
    t = sfpi::subvec_shflror1(t);
    t = sfpi::subvec_shflror1(t);
    t = sfpi::subvec_shflror1(t);
    s = s + t;
    t = sfpi::subvec_shflror1(s);
    t = sfpi::subvec_shflror1(t);
    s = s + t;
    t = sfpi::subvec_shflror1(s);
    return s + t;
}

// Lane 0 of each sub-row (tile column 0 of a band's even vector) replicated over the sub-row's 8 lanes.
sfpi_inline vFloat bcast_lane0(vFloat v) {
    const vInt col2 = sfpi::vConstTileId & 15;
    v_if(col2 != 0) { v = 0.0f; }
    v_endif;
    return hsum8(v);
}

// The derive core on per-channel vectors: d = S1 / n, q = S2 / n (shifted by a).
struct Moments {
    vFloat mean;
    vFloat var;
};
sfpi_inline Moments moments_of(vFloat s1, vFloat s2, vFloat a, const VecArgs* p) {
    const vFloat inv_n = Converter::as_float(p->inv_n_bits);
    const vFloat d = s1 * inv_n;
    const vFloat q = s2 * inv_n;
    vFloat var = q - d * d;
    v_if(var < 0.0f) { var = 0.0f; }
    v_endif;
    return Moments{d + a, var};
}
sfpi_inline vFloat invstd_of(vFloat var, const VecArgs* p) {
    return ckernel::sfpu::_calculate_sqrt_body_<APPROX, true, false>(var + Converter::as_float(p->eps_bits));
}

// ---------------------------------------------------------------- layout last (R-form)
// R-form: one register whose sub-row i, lane j holds channel 16 (i / 2) + 2 j + (i % 2) of the block.

// Column sums of slot i of the tile at T, partial over the 4 rows of a band: sub-row r = sum of rows = r (mod 4).
template <int T, int i>
sfpi_inline vFloat last_slot_colsum() {
    constexpr int f = i / 2, par = i % 2;
    vFloat s = ld(T + 8 * f + par) + ld(T + 8 * (f + 2) + par);
    s = s + ld(T + 8 * f + 2 + par);
    s = s + ld(T + 8 * (f + 2) + 2 + par);
    s = s + ld(T + 8 * f + 4 + par);
    s = s + ld(T + 8 * (f + 2) + 4 + par);
    s = s + ld(T + 8 * f + 6 + par);
    return s + ld(T + 8 * (f + 2) + 6 + par);
}

// R-form column sums of the tile at T -> scratch vector o (the transpose's second group is a dummy copy: SFPTRANSP
// moves LREG0..3 and LREG4..7 at once, so all eight are live across it).
template <int T, int o>
__attribute__((noinline)) void last_colsums() {
    vFloat a0 = last_slot_colsum<T, 0>();
    vFloat a1 = last_slot_colsum<T, 1>();
    vFloat a2 = last_slot_colsum<T, 2>();
    vFloat a3 = last_slot_colsum<T, 3>();
    vFloat b0 = a0, b1 = a1, b2 = a2, b3 = a3;
    sfpi::subvec_transp(a0, a1, a2, a3, b0, b1, b2, b3);
    sfpi::dst_reg[o] = (a0 + a1) + (a2 + a3);
}
template <int Ta, int Tb, int oa, int ob>
inline void last_colsums_pair() {
    last_colsums<Ta, oa>();
    last_colsums<Tb, ob>();
}

// R-form of row 0 of the tiles at Ta and Tb (a replicated tile or a staged row vector) -> scratch vectors oa, ob.
template <int Ta, int Tb, int oa, int ob>
__attribute__((noinline)) void last_row0_pair() {
    vFloat a0 = ld(Ta + slot_vec(0)), a1 = ld(Ta + slot_vec(1));
    vFloat a2 = ld(Ta + slot_vec(2)), a3 = ld(Ta + slot_vec(3));
    vFloat b0 = ld(Tb + slot_vec(0)), b1 = ld(Tb + slot_vec(1));
    vFloat b2 = ld(Tb + slot_vec(2)), b3 = ld(Tb + slot_vec(3));
    sfpi::subvec_transp(a0, a1, a2, a3, b0, b1, b2, b3);
    sfpi::dst_reg[oa] = a0;
    sfpi::dst_reg[ob] = b0;
}

// R-form vectors at scratch ia / ib replicated down every row of the tiles at Ta / Tb (operand tiles).
template <int ia, int Ta, int ib, int Tb>
__attribute__((noinline)) void last_replicate_pair() {
    vFloat a0 = ld(ia);
    vFloat a1 = a0, a2 = a0, a3 = a0;
    vFloat b0 = ld(ib);
    vFloat b1 = b0, b2 = b0, b3 = b0;
    sfpi::subvec_transp(a0, a1, a2, a3, b0, b1, b2, b3);  // reg i = slot i's 8 channels in all 4 sub-rows
#pragma GCC unroll 8
    for (int k = 0; k < 8; ++k) {
        const int band_off = 2 * (k % 4) + 16 * (k / 4);  // upper (faces 0 / 1) then lower (faces 2 / 3) bands
        sfpi::dst_reg[Ta + slot_vec(0) + band_off] = a0;
        sfpi::dst_reg[Ta + slot_vec(1) + band_off] = a1;
        sfpi::dst_reg[Ta + slot_vec(2) + band_off] = a2;
        sfpi::dst_reg[Ta + slot_vec(3) + band_off] = a3;
        sfpi::dst_reg[Tb + slot_vec(0) + band_off] = b0;
        sfpi::dst_reg[Tb + slot_vec(1) + band_off] = b1;
        sfpi::dst_reg[Tb + slot_vec(2) + band_off] = b2;
        sfpi::dst_reg[Tb + slot_vec(3) + band_off] = b3;
    }
}

// Scratch map (vectors of tile 2's lower faces) for the last-layout chains.
constexpr int S_S1 = SCR + 0, S_S2 = SCR + 1, S_A = SCR + 2, S_P = SCR + 3;  // P: the paired parameter
constexpr int S_MEAN = SCR + 4, S_INVSTD = SCR + 5, S_SCALE = SCR + 6, S_SHIFT = SCR + 7, S_VAR = SCR + 8;
constexpr int S_Q = SCR + 9;


// Step B (bias): D1 = bias row vector -> D1 = shift = bias - mean * scale replicated.
inline void last_derive_b(const VecArgs* /*p*/) {
    last_row0_pair<T1, T1, S_P, S_P>();
    sfpi::dst_reg[S_SHIFT] = ld(S_P) - ld(S_MEAN) * ld(S_SCALE);
    last_replicate_pair<S_SHIFT, T1, S_SHIFT, T1>();
}

// ---- the record page: ONE chain per block. The four record values of the block's channels share one page: layout last rows 0..3 (value k in row k), layout second_last columns 0, 1, 16, 17 (value k in
// column {0, 1, 16, 17}[k]); the writer reads value k at word vec_lane_word(lane) + gather_word_offset(k).
constexpr int S_RMN = SCR + 10, S_RVN = SCR + 11;

// Step A: D0 = S1, D1 = S2, D2 = sample (replicated), D3 = weight row vector (if any) -> D0 = scale replicated,
// D1 = shift replicated (no bias); mean / invstd / scale / var into scratch (records written by last_records).
template <bool has_weight, bool has_bias>
inline void last_derive_a_c(const VecArgs* p) {
    last_colsums_pair<T0, T1, S_S1, S_S2>();
    last_row0_pair<T2, T3, S_A, S_P>();
    {
        const Moments m = moments_of(ld(S_S1), ld(S_S2), ld(S_A), p);
        const vFloat invstd = invstd_of(m.var, p);
        vFloat scale = invstd;
        if constexpr (has_weight) {
            scale = invstd * ld(S_P);
        }
        sfpi::dst_reg[S_MEAN] = m.mean;
        sfpi::dst_reg[S_INVSTD] = invstd;
        sfpi::dst_reg[S_SCALE] = scale;
        sfpi::dst_reg[S_VAR] = m.var;
        if constexpr (!has_bias) {
            sfpi::dst_reg[S_SHIFT] = -(m.mean * scale);
        }
    }
    if constexpr (has_bias) {
        last_replicate_pair<S_SCALE, T0, S_SCALE, T0>();
    } else {
        last_replicate_pair<S_SCALE, T0, S_SHIFT, T1>();
    }
}

// Running mean: D3 = running_mean row vector -> scratch S_RMN.
inline void last_running_c_c(const VecArgs* p) {
    last_row0_pair<T3, T3, S_P, S_P>();
    const vFloat rm = ld(S_P);
    sfpi::dst_reg[S_RMN] = (ld(S_MEAN) - rm) * Converter::as_float(p->momentum_bits) + rm;
}

// Running var: D3 = running_var row vector -> scratch S_RVN.
inline void last_running_d_c(const VecArgs* p) {
    last_row0_pair<T3, T3, S_P, S_P>();
    const vFloat rv = ld(S_P);
    sfpi::dst_reg[S_RVN] =
        (ld(S_VAR) * Converter::as_float(p->unbias_bits) - rv) * Converter::as_float(p->momentum_bits) + rv;
}

// The record page: one SFPTRANSP puts value k's slot-i channels in sub-row k of register i -> rows 0..3 of D2.
template <bool has_stats>
__attribute__((noinline)) void last_records() {
    vFloat r0 = ld(S_MEAN), r1 = ld(S_INVSTD);
    vFloat r2 = has_stats ? ld(S_RMN) : r0;
    vFloat r3 = has_stats ? ld(S_RVN) : r1;
    vFloat d0 = r0, d1 = r1, d2 = r2, d3 = r3;
    sfpi::subvec_transp(r0, r1, r2, r3, d0, d1, d2, d3);
    sfpi::dst_reg[T2 + slot_vec(0)] = r0;
    sfpi::dst_reg[T2 + slot_vec(1)] = r1;
    sfpi::dst_reg[T2 + slot_vec(2)] = r2;
    sfpi::dst_reg[T2 + slot_vec(3)] = r3;
}

// The sample: row 0 of the x tile at D0 replicated down its rows, in place.
inline void last_sample() {
    last_row0_pair<T0, T0, S_A - T2 + T1, S_A - T2 + T1>();  // scratch in D1's lower faces (D1 is free here)
    last_replicate_pair<S_A - T2 + T1, T0, S_A - T2 + T1, T0>();
}

// ---------------------------------------------------------------- layout second_last (band form)
// Band (h, b): rows 16 h + 4 b .. + 3 of the tile = channels; its four vectors are e0 (face 2h even columns), o0
// (face 2h odd), e1 (face 2h+1 even), o1 (face 2h+1 odd) = base + 0, 1, 8, 9. Column 0 = lane 0 of e0. The walk keeps
// the SFPU base on the band's e0 (dst_reg++ twice per band, one face skip between the halves).

template <typename Body>
sfpi_inline void for_each_band(Body body) {
#pragma GCC unroll 1
    for (int b = 0; b < 4; ++b) {  // faces 0 / 1 (rows 0..15)
        body();
        sfpi::dst_reg += 2;
    }
    // band 3's e0 + 2 = face 1 row 0 -> face 2 row 0: +8 vectors (INCRWC takes at most +7 rows = 3 vectors per step)
    sfpi::dst_reg += 2;
    sfpi::dst_reg += 2;
    sfpi::dst_reg += 2;
    sfpi::dst_reg += 2;
#pragma GCC unroll 1
    for (int b = 0; b < 4; ++b) {  // faces 2 / 3 (rows 16..31)
        body();
        sfpi::dst_reg += 2;
    }
}

sfpi_inline vFloat band_sum(const int t) {
    return hsum8((ld(t + 0) + ld(t + 1)) + (ld(t + 8) + ld(t + 9)));
}
sfpi_inline void band_store4(const int t, vFloat v) {
    sfpi::dst_reg[t + 0] = v;
    sfpi::dst_reg[t + 1] = v;
    sfpi::dst_reg[t + 8] = v;
    sfpi::dst_reg[t + 9] = v;
}


// Step B (bias): D1 = bias column vector -> D1 = bias - mean * scale replicated.
inline void sl_derive_b(const VecArgs* /*p*/) {
    for_each_band([]() {
        const vFloat shift = bcast_lane0(ld(T1)) - ld(T2) * ld(T0);
        band_store4(T1, shift);
    });
}

// ---- the record page (second_last): per band e0 = mean (col 0), o0 = invstd (col 1), e1 = running mean
// (col 16), o1 = running var (col 17) of D2; o1 holds var until step D overwrites it.
template <bool has_weight, bool has_bias>
inline void sl_derive_a_c(const VecArgs* p) {
    for_each_band([p]() {
        const Moments m = moments_of(band_sum(T0), band_sum(T1), ld(T2), p);
        const vFloat invstd = invstd_of(m.var, p);
        vFloat scale = invstd;
        if constexpr (has_weight) {
            scale = invstd * bcast_lane0(ld(T3));
        }
        band_store4(T0, scale);
        if constexpr (!has_bias) {
            band_store4(T1, -(m.mean * scale));
        }
        sfpi::dst_reg[T2 + 0] = m.mean;
        sfpi::dst_reg[T2 + 1] = invstd;
        sfpi::dst_reg[T2 + 9] = m.var;
    });
}
inline void sl_running_c_c(const VecArgs* p) {
    for_each_band([p]() {
        const vFloat rm = ld(T3);
        sfpi::dst_reg[T2 + 8] = (ld(T2) - rm) * Converter::as_float(p->momentum_bits) + rm;
    });
}
inline void sl_running_d_c(const VecArgs* p) {
    for_each_band([p]() {
        const vFloat rv = ld(T3);
        sfpi::dst_reg[T2 + 9] =
            (ld(T2 + 9) * Converter::as_float(p->unbias_bits) - rv) * Converter::as_float(p->momentum_bits) + rv;
    });
}

// The sample: column 0 of the x tile at D0 replicated across its columns, in place.
inline void sl_sample() {
    for_each_band([]() { band_store4(T0, bcast_lane0(ld(T0))); });
}

// ---------------------------------------------------------------- eval_rowcol
// D0 = running_var, D1 = weight, D2 = running_mean, D3 = bias staged vectors (row 0 for last / column 0 for
// second_last) -> D0 = scale = [w *] rsqrt(rv + eps) replicated, D1 = shift = [b -] rm * scale replicated: the
// operand tiles straight from the staged parameters (no table pages, no replicate chain).
template <bool has_weight, bool has_bias>
inline void last_eval(const VecArgs* p) {
    last_row0_pair<T0, T2, S_S1, S_S2>();  // rv, rm
    if constexpr (has_weight || has_bias) {
        last_row0_pair<T1, T3, S_A, S_P>();  // w, b
    }
    {
        const vFloat invstd = invstd_of(ld(S_S1), p);
        vFloat scale = invstd;
        if constexpr (has_weight) {
            scale = invstd * ld(S_A);
        }
        vFloat shift = ld(S_S2) * scale;
        if constexpr (has_bias) {
            shift = ld(S_P) - shift;
        } else {
            shift = -shift;
        }
        sfpi::dst_reg[S_SCALE] = scale;
        sfpi::dst_reg[S_SHIFT] = shift;
    }
    last_replicate_pair<S_SCALE, T0, S_SHIFT, T1>();
}
template <bool has_weight, bool has_bias>
inline void sl_eval(const VecArgs* p) {
    for_each_band([p]() {
        // every parameter valid in lane 0 (column 0): scale / shift computed there, then broadcast over the band
        const vFloat invstd = invstd_of(ld(T0), p);
        vFloat scale = invstd;
        if constexpr (has_weight) {
            scale = invstd * ld(T1);
        }
        vFloat shift = ld(T2) * scale;
        if constexpr (has_bias) {
            shift = ld(T3) - shift;
        } else {
            shift = -shift;
        }
        band_store4(T0, bcast_lane0(scale));
        band_store4(T1, bcast_lane0(shift));
    });
}
template <uint32_t layout, bool has_weight, bool has_bias>
inline void eval_derive(const VecArgs* p) {
    if constexpr (layout == bn::LAYOUT_LAST) {
        last_eval<has_weight, has_bias>(p);
    } else {
        sl_eval<has_weight, has_bias>(p);
    }
}

// ---------------------------------------------------------------- dispatch
template <uint32_t layout>
inline void derive_b(const VecArgs* p) {
    if constexpr (layout == bn::LAYOUT_LAST) {
        last_derive_b(p);
    } else {
        sl_derive_b(p);
    }
}
template <uint32_t layout, bool has_weight, bool has_bias>
inline void derive_a_c(const VecArgs* p) {
    if constexpr (layout == bn::LAYOUT_LAST) {
        last_derive_a_c<has_weight, has_bias>(p);
    } else {
        sl_derive_a_c<has_weight, has_bias>(p);
    }
}
template <uint32_t layout>
inline void running_c_c(const VecArgs* p) {
    if constexpr (layout == bn::LAYOUT_LAST) {
        last_running_c_c(p);
    } else {
        sl_running_c_c(p);
    }
}
template <uint32_t layout>
inline void running_d_c(const VecArgs* p) {
    if constexpr (layout == bn::LAYOUT_LAST) {
        last_running_d_c(p);
    } else {
        sl_running_d_c(p);
    }
}
template <uint32_t layout>
inline void sample_rep() {
    if constexpr (layout == bn::LAYOUT_LAST) {
        last_sample();
    } else {
        sl_sample();
    }
}

template <typename F, typename... Args>
ALWI void run4(F fn, uint32_t idst, Args... args) {
    ::ckernel::_sfpu_check_<DST_SYNC_MODE>(idst + 3, VectorMode::None);
    _llk_math_eltwise_unary_sfpu_params_(fn, idst, VectorMode::None, args...);
}

#endif  // TRISC_MATH

// ---------------------------------------------------------------- chain elements (D0 .. D3 of one acquire)
// The layout template is never static_asserted: kernel_main is not a template, so the channels-outer instantiation
// of a discarded branch still compiles (the dispatch above sends LAYOUT_OUTER to the second_last body, unused).

template <uint32_t layout>
struct DeriveB : ckl::TernaryOp<DeriveB<layout>, Dst::D0, Dst::D1, Dst::D2, Dst::D3> {
    const VecArgs* args;
    constexpr explicit DeriveB(const VecArgs* a) noexcept : args(a) {}
    static ALWI void init() { ckernel::binop_with_scalar_tile_init(); }
    ALWI void exec(uint32_t /*i*/, uint32_t slot_offset) const {
#ifdef TRISC_MATH
        run4(derive_b<layout>, slot_offset, args);
#endif
    }
};

// Record-page elements (one chain per block).
template <uint32_t layout, bool has_weight, bool has_bias>
struct DeriveAc : ckl::TernaryOp<DeriveAc<layout, has_weight, has_bias>, Dst::D0, Dst::D1, Dst::D2, Dst::D3> {
    const VecArgs* args;
    constexpr explicit DeriveAc(const VecArgs* a) noexcept : args(a) {}
    static ALWI void init() { ckernel::rsqrt_tile_init(); }
    ALWI void exec(uint32_t /*i*/, uint32_t slot_offset) const {
#ifdef TRISC_MATH
        run4(derive_a_c<layout, has_weight, has_bias>, slot_offset, args);
#endif
    }
};
template <uint32_t layout>
struct RunningCc : ckl::TernaryOp<RunningCc<layout>, Dst::D0, Dst::D1, Dst::D2, Dst::D3> {
    const VecArgs* args;
    constexpr explicit RunningCc(const VecArgs* a) noexcept : args(a) {}
    static ALWI void init() { ckernel::binop_with_scalar_tile_init(); }
    ALWI void exec(uint32_t /*i*/, uint32_t slot_offset) const {
#ifdef TRISC_MATH
        run4(running_c_c<layout>, slot_offset, args);
#endif
    }
};
template <uint32_t layout>
struct RunningDc : ckl::TernaryOp<RunningDc<layout>, Dst::D0, Dst::D1, Dst::D2, Dst::D3> {
    const VecArgs* args;
    constexpr explicit RunningDc(const VecArgs* a) noexcept : args(a) {}
    static ALWI void init() { ckernel::binop_with_scalar_tile_init(); }
    ALWI void exec(uint32_t /*i*/, uint32_t slot_offset) const {
#ifdef TRISC_MATH
        run4(running_d_c<layout>, slot_offset, args);
#endif
    }
};
// layout last only: the record page rows 0..3 of D2 from the scratch vectors.
template <bool has_stats>
struct RecordsLast : ckl::TernaryOp<RecordsLast<has_stats>, Dst::D0, Dst::D1, Dst::D2, Dst::D3> {
    static ALWI void init() { ckernel::binop_with_scalar_tile_init(); }
    static ALWI void exec_impl(uint32_t slot_offset) {
#ifdef TRISC_MATH
        run4(last_records<has_stats>, slot_offset);
#endif
    }
};

// eval_rowcol: one block page per chain step (D0 rv, D1 w, D2 rm, D3 b) -> D0 / D1 operand tiles.
template <uint32_t layout, bool has_weight, bool has_bias>
struct EvalDerive : ckl::TernaryOp<EvalDerive<layout, has_weight, has_bias>, Dst::D0, Dst::D1, Dst::D2, Dst::D3> {
    const VecArgs* args;
    constexpr explicit EvalDerive(const VecArgs* a) noexcept : args(a) {}
    static ALWI void init() { ckernel::rsqrt_tile_init(); }
    ALWI void exec(uint32_t /*i*/, uint32_t slot_offset) const {
#ifdef TRISC_MATH
        run4(eval_derive<layout, has_weight, has_bias>, slot_offset, args);
#endif
    }
};

// The sample tile in place at D0 (D1 is scratch for the last layout).
template <uint32_t layout>
struct SampleRep : ckl::BinaryOp<SampleRep<layout>, Dst::D0, Dst::D1, Dst::D0> {
    static ALWI void init() { ckernel::binop_with_scalar_tile_init(); }
    static ALWI void exec_impl(uint32_t slot_offset) {
#ifdef TRISC_MATH
        ::ckernel::_sfpu_check_<DST_SYNC_MODE>(slot_offset + 1, VectorMode::None);
        _llk_math_eltwise_unary_sfpu_params_(sample_rep<layout>, slot_offset, VectorMode::None);
#endif
    }
};

}  // namespace bnv

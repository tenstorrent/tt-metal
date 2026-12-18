// SPDX-License-Identifier: Apache-2.0
// SFPU helpers of the sparse-prefill indexer (idx_pass.cpp). DEST: fp32, full sync (8 tiles); slot numbers below are
// tiles relative to the tile index given to the call.
//
// Order key of a score (as the decode stage and its test's order16): u = top 16 bits of the monotone uint32 key of
// the fp32 score: S >= 0 -> (bits >> 16) | 0x8000, S < 0 -> 0xFFFF - (bits >> 16).
// Integer parameters per row arrive as fp32 values 2^23 + p (exact through UnpackToDestFp32): p = bits & 0x7FFFFF.
// Histogram counts are fp32 values (exact below 2^24): 4 fields of 6 bits per accumulator tile (field f adds 64^f).
#pragma once

#include "llk_math_eltwise_unary_sfpu_init.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"

namespace sp_sfpu {

constexpr int TS = 32;  // dst_reg rows per tile

sfpi_inline sfpi::vUInt okey(sfpi::vFloat s) {
    sfpi::vUInt h = sfpi::as<sfpi::vUInt>(s) >> 16;
    sfpi::vUInt u = h | 0x8000;
    v_if(s < 0.0f) { u = sfpi::vUInt(0xFFFF) - h; }
    v_endif;
    return u;
}

sfpi_inline sfpi::vUInt param(sfpi::vFloat p) { return sfpi::as<sfpi::vUInt>(p) & 0x7FFFFF; }

// score tile at slot S: count the keys whose prefix u >> (SH + 4) equals the row parameter (slot 7) into bin
// (u >> SH) & 15: accumulator slot 3 + bin / 4, field bin % 4
template <int SH, int S>
sfpi_inline void hist_one(sfpi::vUInt par) {
    sfpi::vUInt u = okey(sfpi::dst_reg[S * TS]);
    v_if((u >> (SH + 4)) == par) {
        sfpi::vUInt b = (u >> SH) & 15;
        sfpi::vUInt lo = b & 3;
        sfpi::vUInt g = b >> 2;
        sfpi::vFloat f = 1.0f;
        v_if(lo == 1) { f = 64.0f; }
        v_elseif(lo == 2) { f = 4096.0f; }
        v_elseif(lo == 3) { f = 262144.0f; }
        v_endif;
        v_if(g == 0) { sfpi::dst_reg[3 * TS] = sfpi::dst_reg[3 * TS] + f; }
        v_elseif(g == 1) { sfpi::dst_reg[4 * TS] = sfpi::dst_reg[4 * TS] + f; }
        v_elseif(g == 2) { sfpi::dst_reg[5 * TS] = sfpi::dst_reg[5 * TS] + f; }
        v_else { sfpi::dst_reg[6 * TS] = sfpi::dst_reg[6 * TS] + f; }
        v_endif;
    }
    v_endif;
}

template <int SH, int NS>
inline void hist_rows() {
#pragma GCC unroll 0
    for (int d = 0; d < 8; d++) {
        sfpi::vUInt par = param(sfpi::dst_reg[7 * TS]);
        hist_one<SH, 0>(par);
        if constexpr (NS > 1) {
            hist_one<SH, 1>(par);
        }
        if constexpr (NS > 2) {
            hist_one<SH, 2>(par);
        }
        sfpi::dst_reg++;
    }
}

// classification of the score tile at slot S against the row threshold A (slot 2): 1.0 / 0.0 masks
// "above" (u > A) at slot 3 + 2 S and "tie" (u == A) at slot 4 + 2 S
template <int S>
sfpi_inline void classify_one(sfpi::vUInt a) {
    sfpi::vUInt u = okey(sfpi::dst_reg[S * TS]);
    sfpi::vFloat ab = 0.0f;
    sfpi::vFloat ti = 0.0f;
    v_if(u > a) { ab = 1.0f; }
    v_elseif(u == a) { ti = 1.0f; }
    v_endif;
    sfpi::dst_reg[(3 + 2 * S) * TS] = ab;
    sfpi::dst_reg[(4 + 2 * S) * TS] = ti;
}

template <int NS>
inline void classify_rows() {
#pragma GCC unroll 0
    for (int d = 0; d < 8; d++) {
        sfpi::vUInt a = param(sfpi::dst_reg[2 * TS]);
        classify_one<0>(a);
        if constexpr (NS > 1) {
            classify_one<1>(a);
        }
        sfpi::dst_reg++;
    }
}

// 4 consecutive slots -> 0.0
inline void zero4_rows() {
#pragma GCC unroll 0
    for (int d = 0; d < 8; d++) {
        sfpi::dst_reg[0] = sfpi::vFloat(0.0f);
        sfpi::dst_reg[TS] = sfpi::vFloat(0.0f);
        sfpi::dst_reg[2 * TS] = sfpi::vFloat(0.0f);
        sfpi::dst_reg[3 * TS] = sfpi::vFloat(0.0f);
        sfpi::dst_reg++;
    }
}

// 3 consecutive slots -> 0.0 (real zeros: see idx_pass.cpp on unpack-to-dest and DEST zero flags)
inline void zero3_rows() {
#pragma GCC unroll 0
    for (int d = 0; d < 8; d++) {
        sfpi::dst_reg[0] = sfpi::vFloat(0.0f);
        sfpi::dst_reg[TS] = sfpi::vFloat(0.0f);
        sfpi::dst_reg[2 * TS] = sfpi::vFloat(0.0f);
        sfpi::dst_reg++;
    }
}

inline void sfpu_init() { ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::unused>([]() {}); }

template <int SH, int NS>
inline void hist(uint32_t dst0) {
    _llk_math_eltwise_unary_sfpu_params_(hist_rows<SH, NS>, dst0, VectorMode::RC);
}
template <int NS>
inline void classify(uint32_t dst0) {
    _llk_math_eltwise_unary_sfpu_params_(classify_rows<NS>, dst0, VectorMode::RC);
}
inline void zero3(uint32_t dst0) { _llk_math_eltwise_unary_sfpu_params_(zero3_rows, dst0, VectorMode::RC); }
inline void zero4(uint32_t dst0) { _llk_math_eltwise_unary_sfpu_params_(zero4_rows, dst0, VectorMode::RC); }

}  // namespace sp_sfpu

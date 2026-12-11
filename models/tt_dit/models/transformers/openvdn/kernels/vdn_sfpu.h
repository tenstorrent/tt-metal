// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SFPU routines shared by readout_fused_compute.cpp and its exhaustive test kernel (sfpu_probe_compute.cpp): fast
// SiLU and sigmoid on 2^t by exponent add (a1's conv_kv2 technique), and the gate multiply. Included under TRISC_MATH.
//
// 2^t = 2^n 2^f: s = t + (1.5 * 2^23 + 127) rounds t to an integer n and leaves n + 127 in the low mantissa bits, so
// s << 23 is the float 2^n; f = t - n in [-0.5, 0.5], 2^f = 1 + f (P1 + f (P2 + f (P3 + f P4))) (relative minimax,
// max rel. error 2.9e-6). d = 2^f 2^n + 1 in one MAD; 1 / d from SFPARECIP with one Newton step: r' = r + r (1 - d r).
// The argument is clamped to [-86, 86] for the exponent only (n + 127 in [2, 252]).
#pragma once

#include "ckernel_ops.h"
#include "sfpi.h"

namespace ckernel::sfpu::vdn {

constexpr int TILE_VECS = 32;
constexpr float NEG_LOG2E = -1.4426950408889634f;
constexpr float ROUND = 12583039.0f;  // 1.5 * 2^23 + 127
constexpr float P1 = 0.693123996257782f, P2 = 0.240241140127182f, P3 = 0.055908203125f, P4 = 0.00958251953125f;

// bf16(y) for a y computed just before: two SFPNOPs first, so the rounding reads the finished value.
sfpi_inline sfpi::vFloat round_bf16(const sfpi::vFloat y) {
    TTI_SFPNOP;
    TTI_SFPNOP;
    return sfpi::convert<sfpi::vFloat16b>(y, sfpi::RoundMode::Nearest);
}

// Prgm0..2 as the routines below read them (other inits overwrite these registers: call before each use).
inline void exp2_init() {
    sfpi::vConstFloatPrgm0 = NEG_LOG2E;
    sfpi::vConstFloatPrgm1 = ROUND;
    sfpi::vConstFloatPrgm2 = P2;
}

// d = 1 + exp(-x) for x clamped to [-86, 86].
sfpi_inline sfpi::vFloat one_plus_exp_neg(sfpi::vFloat a) {
    a = sfpi::clamp(a, -86.0f, 86.0f);
    sfpi::vFloat s = a * sfpi::vConstFloatPrgm0 + sfpi::vConstFloatPrgm1;
    const sfpi::vFloat k = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vUInt>(s) << 23);  // 2^n
    s = s - sfpi::vConstFloatPrgm1;                                                  // n
    a = a * sfpi::vConstFloatPrgm0 - s;                                              // f
    s = a * P4 + P3;
    s = s * a + sfpi::vConstFloatPrgm2;
    s = s * a + P1;
    s = s * a + 1.0f;     // 2^f
    return s * k + 1.0f;  // d
}

// 1 / d (d >= 1, finite): SFPARECIP and one Newton step.
sfpi_inline sfpi::vFloat recip_d(const sfpi::vFloat d) {
    const sfpi::vFloat r = sfpi::approx_recip(d);
    const sfpi::vFloat e = 1.0f - d * r;
    return r * e + r;
}

// silu of DST tiles [0, TILES) in place, fp32 (no rounding: the q features round after the L2 norm).
template <int TILES>
inline void silu_fast_tiles() {
#pragma GCC unroll 1
    for (int v = 0; v < TILES * TILE_VECS; ++v) {
        const sfpi::vFloat x0 = sfpi::dst_reg[0];
        const sfpi::vFloat d = one_plus_exp_neg(x0);
        const sfpi::vFloat r = sfpi::approx_recip(d);
        const sfpi::vFloat e = 1.0f - d * r;
        // x reloaded, as a1's: fewer live LRegs; clamped below so x < -86 gives a value under 4e-36 (exact: below
        // 1e-35 there), not x times 1 / (1 + e^86).
        const sfpi::vFloat x1 = sfpi::clamp(sfpi::vFloat(sfpi::dst_reg[0]), -86.0f, 3.4e38f);
        const sfpi::vFloat u = x1 * r;
        sfpi::dst_reg[0] = u * e + u;
        sfpi::dst_reg++;
    }
}

// sigmoid of DST tiles [0, TILES) in place, rounded to bf16 values (as ttnn.sigmoid's bf16 output) when ROUND.
template <int TILES, bool ROUND = true>
inline void sigmoid_fast_tiles() {
#pragma GCC unroll 1
    for (int v = 0; v < TILES * TILE_VECS; ++v) {
        const sfpi::vFloat x = sfpi::dst_reg[0];
        const sfpi::vFloat y = recip_d(one_plus_exp_neg(x));
        if constexpr (ROUND) {
            sfpi::dst_reg[0] = round_bf16(y);
        } else {
            sfpi::dst_reg[0] = y;
        }
        sfpi::dst_reg++;
    }
}

// DST tile t <- bf16(tile t * tile G0 + t) for t in [0, TILES).
template <int TILES, int G0>
inline void mul_round_tiles() {
#pragma GCC unroll 1
    for (int v = 0; v < TILE_VECS; ++v) {
#pragma GCC unroll 4
        for (int t = 0; t < TILES; ++t) {
            const sfpi::vFloat a = sfpi::dst_reg[t * TILE_VECS];
            const sfpi::vFloat g = sfpi::dst_reg[(G0 + t) * TILE_VECS];
            const sfpi::vFloat x = a * g;
            sfpi::dst_reg[t * TILE_VECS] = round_bf16(x);
        }
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu::vdn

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
// LITE (low-precision configuration only), a bit mask: 1 degree-3 2^f (relative minimax, max rel. error 1.0e-4, about
// 1/40 bf16 ulp), 2 no Newton step after SFPARECIP.
constexpr float L1 = 0.693282961845398f, L2 = 0.24221117794513702f, L3 = 0.05500884726643562f;

// bf16(y) for a y computed just before: two SFPNOPs first, so the rounding reads the finished value.
sfpi_inline sfpi::vFloat round_bf16(const sfpi::vFloat y) {
    TTI_SFPNOP;
    TTI_SFPNOP;
    return sfpi::convert<sfpi::vFloat16b>(y, sfpi::RoundMode::Nearest);
}

// Prgm0..2 as the routines below read them (other inits overwrite these registers: call before each use).
template <int LITE = 0>
inline void exp2_init() {
    sfpi::vConstFloatPrgm0 = NEG_LOG2E;
    sfpi::vConstFloatPrgm1 = ROUND;
    sfpi::vConstFloatPrgm2 = (LITE & 1) ? L2 : P2;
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

// Two rows (DST vectors 0 and 1) at a time, statement by statement, so one row's MAD fills the other's MAD latency
// (an SFPMAD result is ready after 2 cycles), as a1's conv SiLU. d = 1 + 2^t, t = -x log2(e), into da / db.
#define VDN_TWO_ROWS_D(a, b, da, db) VDN_TWO_ROWS_D_LITE(a, b, da, db, 0)
#define VDN_TWO_ROWS_D_LITE(a, b, da, db, LITE)                                            \
    a = sfpi::clamp(a, -86.0f, 86.0f);                                                     \
    b = sfpi::clamp(b, -86.0f, 86.0f);                                                     \
    sfpi::vFloat da = a * sfpi::vConstFloatPrgm0 + sfpi::vConstFloatPrgm1;                 \
    sfpi::vFloat db = b * sfpi::vConstFloatPrgm0 + sfpi::vConstFloatPrgm1;                 \
    sfpi::vFloat ka = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vUInt>(da) << 23); /* 2^n */   \
    sfpi::vFloat kb = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vUInt>(db) << 23);             \
    da = da - sfpi::vConstFloatPrgm1; /* n */                                              \
    db = db - sfpi::vConstFloatPrgm1;                                                      \
    a = a * sfpi::vConstFloatPrgm0 - da; /* f */                                           \
    b = b * sfpi::vConstFloatPrgm0 - db;                                                   \
    if constexpr ((LITE) & 1) {                                                            \
        da = a * L3 + sfpi::vConstFloatPrgm2;                                              \
        db = b * L3 + sfpi::vConstFloatPrgm2;                                              \
        da = da * a + L1;                                                                  \
        db = db * b + L1;                                                                  \
    } else {                                                                               \
        da = a * P4 + P3;                                                                  \
        db = b * P4 + P3;                                                                  \
        da = da * a + sfpi::vConstFloatPrgm2;                                              \
        db = db * b + sfpi::vConstFloatPrgm2;                                              \
        da = da * a + P1;                                                                  \
        db = db * b + P1;                                                                  \
    }                                                                                      \
    da = da * a + 1.0f; /* 2^f */                                                          \
    db = db * b + 1.0f;                                                                    \
    da = da * ka + 1.0f; /* d */                                                           \
    db = db * kb + 1.0f;                                                                   \
    ka = sfpi::approx_recip(da); /* r */                                                   \
    kb = sfpi::approx_recip(db);                                                           \
    if constexpr (!((LITE) & 2)) {                                                         \
        da = 1.0f - da * ka; /* e */                                                       \
        db = 1.0f - db * kb;                                                               \
    }

// silu of DST tiles [0, TILES) in place, fp32 (no rounding: the q features round after the L2 norm). x is reloaded for
// the product, clamped below so x < -86 gives a value under 4e-36 (exact: below 1e-35 there).
template <int TILES, int LITE = 0>
inline void silu_fast_tiles() {
#pragma GCC unroll 2
    for (int v = 0; v < TILES * TILE_VECS / 2; ++v) {
        sfpi::vFloat a = sfpi::dst_reg[0];
        sfpi::vFloat b = sfpi::dst_reg[1];
        VDN_TWO_ROWS_D_LITE(a, b, da, db, LITE)
        a = sfpi::dst_reg[0];
        b = sfpi::dst_reg[1];
        a = sfpi::clamp(a, -86.0f, 3.4e38f);
        b = sfpi::clamp(b, -86.0f, 3.4e38f);
        a = a * ka;  // u = x r
        b = b * kb;
        if constexpr (!(LITE & 2)) {
            a = a * da + a;  // u + u e
            b = b * db + b;
        }
        sfpi::dst_reg[0] = a;
        sfpi::dst_reg[1] = b;
        sfpi::dst_reg += 2;
    }
}

// sigmoid of DST tiles [0, TILES) in place, rounded to bf16 values (as ttnn.sigmoid's bf16 output) when ROUND.
template <int TILES, bool ROUND = true, int LITE = 0>
inline void sigmoid_fast_tiles() {
#pragma GCC unroll 2
    for (int v = 0; v < TILES * TILE_VECS / 2; ++v) {
        sfpi::vFloat a = sfpi::dst_reg[0];
        sfpi::vFloat b = sfpi::dst_reg[1];
        VDN_TWO_ROWS_D_LITE(a, b, da, db, LITE)
        if constexpr (LITE & 2) {
            a = ka;
            b = kb;
        } else {
            a = ka * da + ka;  // r + r e
            b = kb * db + kb;
        }
        if constexpr (ROUND) {
            TTI_SFPNOP;  // the rounding right behind a MAD reads a stale value
            a = sfpi::convert<sfpi::vFloat16b>(a, sfpi::RoundMode::Nearest);
            b = sfpi::convert<sfpi::vFloat16b>(b, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[0] = a;
        sfpi::dst_reg[1] = b;
        sfpi::dst_reg += 2;
    }
}

// Gate from its gate_up product: DST tiles [0, TILES) hold the product (fp32), tiles [B0, B0 + TILES) the bias
// broadcast over the rows. y = bf16(product + bias) (the bf16 gate_up output), then sigmoid(y) rounded to bf16, into
// tiles [0, TILES).
template <int TILES, int B0, int LITE = 0>
inline void bias_sigmoid_tiles() {
#pragma GCC unroll 1
    for (int v = 0; v < TILES * TILE_VECS / 2; ++v) {
        sfpi::vFloat a = sfpi::dst_reg[0];
        sfpi::vFloat b = sfpi::dst_reg[1];
        sfpi::vFloat ba = sfpi::dst_reg[B0 * TILE_VECS];
        sfpi::vFloat bb = sfpi::dst_reg[B0 * TILE_VECS + 1];
        a = a + ba;
        b = b + bb;
        TTI_SFPNOP;  // the rounding right behind a MAD reads a stale value
        a = sfpi::convert<sfpi::vFloat16b>(a, sfpi::RoundMode::Nearest);
        b = sfpi::convert<sfpi::vFloat16b>(b, sfpi::RoundMode::Nearest);
        VDN_TWO_ROWS_D_LITE(a, b, da, db, LITE)
        if constexpr (LITE & 2) {
            a = ka;
            b = kb;
        } else {
            a = ka * da + ka;
            b = kb * db + kb;
        }
        TTI_SFPNOP;
        a = sfpi::convert<sfpi::vFloat16b>(a, sfpi::RoundMode::Nearest);
        b = sfpi::convert<sfpi::vFloat16b>(b, sfpi::RoundMode::Nearest);
        sfpi::dst_reg[0] = a;
        sfpi::dst_reg[1] = b;
        sfpi::dst_reg += 2;
    }
}

// DST tile t <- bf16(tile t * tile G0 + t) for t in [0, TILES).
template <int TILES, int G0, bool ROUND = true>
inline void mul_round_tiles() {
#pragma GCC unroll 1
    for (int v = 0; v < TILE_VECS; ++v) {
#pragma GCC unroll 4
        for (int t = 0; t < TILES; ++t) {
            const sfpi::vFloat a = sfpi::dst_reg[t * TILE_VECS];
            const sfpi::vFloat g = sfpi::dst_reg[(G0 + t) * TILE_VECS];
            const sfpi::vFloat x = a * g;
            if constexpr (ROUND) {
                sfpi::dst_reg[t * TILE_VECS] = round_bf16(x);
            } else {
                sfpi::dst_reg[t * TILE_VECS] = x;
            }
        }
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu::vdn

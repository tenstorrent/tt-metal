// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "ckernel_sfpu_recip.h"
#include "ckernel_sfpu_sqrt.h"
#include "ckernel_sfpu_sqrt_custom.h"
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_log1p.h"
#include "ckernel_sfpu_log.h"
#include "ckernel_sfpu_polyval.h"
#include "sfpi.h"

namespace ckernel::sfpu {

template <bool is_fp32_dest_acc_en>
sfpi_inline sfpi::vFloat _sfpu_reciprocal_gt0_(sfpi::vFloat x) {
    sfpi::vFloat y = sfpi::approx_recip(x);
    sfpi::vFloat e = -x * y + 1.0f;
    y = y * e + y;
    if constexpr (is_fp32_dest_acc_en) {
        e = -x * y + 1.0f;
        y = y * e + y;
    }

    return y;
}

sfpi_inline sfpi::vFloat _sfpu_sqrt_endpoint_(sfpi::vFloat x) {
    // SQRT_23-bits from ckernel_sfpu_sqrt.h, specialized for endpoint reduction.
    // Valid-domain inputs are non-negative; callers handle domain errors afterward.
    // Zero naturally evaluates to zero.
    sfpi::vInt i = sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(x) >> 1);
    sfpi::vFloat y = sfpi::as<sfpi::vFloat>(sfpi::vConstIntPrgm0 - i);

    sfpi::vFloat xy = x * y;
    sfpi::vFloat c = (-y) * xy;
    y = y * (sfpi::vConstFloatPrgm1 + c * (sfpi::vConstFloatPrgm2 + c));

    xy = x * y;
    sfpi::vFloat e = 1.0f + (-y) * xy;
    return e * (0.5f * xy) + xy;
}

// 16-bit Dest endpoint root: hardware sqrt plus one Newton step, y += (x - y*y) / (2y), on the hardware
// reciprocal. The 2^-30 offset keeps x = 0 at 0 and is below the reciprocal's input precision for x >= 2^-9.
sfpi_inline sfpi::vFloat _sfpu_sqrt_endpoint_bf16_(sfpi::vFloat x) {
    sfpi::vFloat y = sfpi::approx_sqrt(x);
    return (x - y * y) * sfpi::approx_recip(y + y + 0x1p-30f) + y;
}

// Both dest modes route through the fp32 bodies. For a 32-bit Dest their endpoint sqrt
// (_sfpu_sqrt_endpoint_) reads its seed/refinement constants from vConstIntPrgm0 / vConstFloatPrgm1 /
// vConstFloatPrgm2; a 16-bit Dest uses _sfpu_sqrt_endpoint_bf16_. The dest-acc template parameter is
// unused, kept for the signature.
template <bool is_fp32_dest_acc_en>
void asin_acos_init() {
    sfpi::vConstIntPrgm0 = 0x5f1110a0;
    sfpi::vConstFloatPrgm1 = 2.2825186f;
    sfpi::vConstFloatPrgm2 = 2.2533049f;
}

static const float PI = 3.1415927410125732f;
static const float PI_2 = 1.5707963705062866f;
static const float PI_4 = 0.7853981852531433f;
static const float FRAC_1_PI = 0.31830987334251404f;
static const float FRAC_2_PI = 0.6366197466850281f;

// Minimax coefficients of tan(a) = a + a * s * P(s), s = a*a, for a in [-pi/4, pi/4], highest order first.
// None is fp16/bf16-representable, so as a literal each costs an SFPLOADI pair per row (sfpi hoists no
// fp32 literal out of a row loop); calculate_tangent holds as many as the row's free LRegs allow and passes
// the rest as float, which materialises at its use exactly like the literal did.
struct TanPoly {
    // fp32 dest, degree 7 in s
    static constexpr float FP32_C6 = 0x1.fa9f82p-9f;
    static constexpr float FP32_C5 = 0x1.2b404p-10f;
    static constexpr float FP32_C4 = 0x1.4787dp-7f;
    static constexpr float FP32_C3 = 0x1.620abcp-6f;
    static constexpr float FP32_C2 = 0x1.ba5716p-5f;
    static constexpr float FP32_C1 = 0x1.111072p-3f;
    static constexpr float FP32_C0 = 0x1.555556p-2f;
    // 16-bit dest, degree 3 in s
    static constexpr float BF16_C2 = 0x1.4f1f4ep-4f;
    static constexpr float BF16_C1 = 0x1.02b98p-3f;
    static constexpr float BF16_C0 = 0x1.55953p-2f;
};

template <typename C6, typename C5, typename C4, typename C3, typename C2, typename C1, typename C0>
sfpi_inline sfpi::vFloat sfpu_tan_fp32(sfpi::vFloat a, sfpi::vInt i, C6 c6, C5 c5, C4 c4, C3 c3, C2 c2, C1 c1, C0 c0) {
    sfpi::vFloat s = a * a;

    // tan(x) for x in [-PI/4, PI/4]
    sfpi::vFloat t = c6;
    t = t * s + c5;
    t = t * s + c4;
    t = t * s + c3;
    t = t * s + c2;
    t = t * s + c1;
    t = t * s + c0;
    t = t * s;

    sfpi::vFloat r = t * a + a;

    v_if(i < 0) {
        // Compensated residual for the reciprocal-correction branch.
        // This preserves precision when tan(x) is near its poles.
        s = -1.0f * r + a;
        s = t * a + s;

        t = sfpi::approx_recip(r);

        // Newton-Raphson refinement.
        // e = 1 - r*t, then t <- t*(1 + e) = t*(2 - r*t)
        sfpi::vFloat e = -r * t + 1.0f;
        // Negate to get t = -1/r.
        t = -t * e - t;

        // Reconstruct tan from corrected reciprocal terms.
        r = r * t + 1.0f;
        r = s * t + r;
        r = r * t + t;
    }
    v_endif;

    return r;
}

// Row loop of calculate_tangent on a 32-bit Dest. rb is the 1.5*2^23 rounding bias and c... the polynomial
// coefficients of sfpu_tan_fp32; each is an sfpi::vFloat the caller bound before the loop (LReg-resident)
// or a literal, which materialises at its use.
template <int ITERATIONS, typename RB, typename... C>
inline void _calculate_tangent_rows_(RB rb, C... c) {
    // Constants for four-stage Cody-Waite reduction with -PI/2 = P0 + P1 + P2 + P3
    const float P0 = -0x1.92p+0f;   // representable as bf16
    const float P1 = -0x1.fbp-12f;  // representable as fp16

    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat v = sfpi::dst_reg[0];
        sfpi::vInt i;

        sfpi::vFloat inv_pio2 = sfpi::vConstFloatPrgm2;

        // j = round(v / (PI/2))
        // j = v * (2/PI) + 1.5*2**23 shifts the mantissa bits to give round-to-nearest.
        // Workaround for SFPI's insistence on generating SFPADDI+SFPMUL instead of SFPLOADI+SFPMAD here.
        // See tenstorrent/tt-metal#67160.
        sfpi::vFloat rounding_bias = rb;
        sfpi::vFloat j =
            __builtin_rvtt_sfpmad(v.get(), inv_pio2.get(), rounding_bias.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);

        // We need the LSB of the integer later, to determine the sign of the result.
        i = sfpi::as<sfpi::vInt>(j);

        // Shift mantissa bits back; j is now round(v / (PI/2)) in fp32.
        j += -rounding_bias;

        i <<= 31;

        // Four-stage Cody-Waite reduction; a = v - j * (PI/2).
        // P0 representable as bf16, P1 as fp16: a single SFPLOADI each.
        sfpi::vFloat a = v + j * P0;
        a = a + j * P1;
        a = a + j * sfpi::vConstFloatPrgm0;
        a = a + j * sfpi::vConstFloatPrgm1;

        a = sfpu_tan_fp32(a, i, c...);
        sfpi::dst_reg[0] = a;
        sfpi::dst_reg++;
    }
}

// tan of Dest row 0, and of row 1 too when TWO, on a 16-bit Dest. Each row runs the same SFPMAD sequence
// as the TWO=false pass. With two rows one SFPLOADI of a constant serves both and their chains
// alternate, so no SFPMAD waits on the one before it. Two rows leave no LReg to hold the coefficients or
// the quadrant parity across the polynomial: the coefficients are reloaded every pass and the parity is
// recomputed from the input still in Dest.
template <bool TWO>
sfpi_inline void _tan_bf16_rows_() {
    // Four-stage Cody-Waite reduction with -PI/2 = P0 + P1 + vConstFloatPrgm0 + vConstFloatPrgm1;
    // P0 is representable as bf16 and P1 as fp16: one SFPLOADI each.
    constexpr float P0 = -0x1.92p+0f;
    constexpr float P1 = -0x1.fbp-12f;
    // vConstFloatPrgm2 is 2/PI: j = v * (2/PI) + 1.5*2^23 leaves round(v / (PI/2)) in the mantissa bits
    // (#67160: spelled as an SFPMAD). The bias is a literal at each use: vConstFloatPrgm3 is LREG11, the -1
    // that compares lower to.
    const sfpi::vFloat inv_pio2 = sfpi::vConstFloatPrgm2;

    sfpi::vFloat v0 = sfpi::dst_reg[0];
    sfpi::vFloat v1 = 0.0f, j1 = 0.0f, a1 = 0.0f, s1 = 0.0f, t1 = 0.0f;
    if constexpr (TWO) {
        v1 = sfpi::dst_reg[1];
    }
    sfpi::vFloat j0;
    {
        const sfpi::vFloat rounding_bias = 12582912.0f;
        j0 = __builtin_rvtt_sfpmad(v0.get(), inv_pio2.get(), rounding_bias.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
        if constexpr (TWO) {
            j1 = __builtin_rvtt_sfpmad(v1.get(), inv_pio2.get(), rounding_bias.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
        }
    }
    // Shift mantissa bits back; j is now round(v / (PI/2)) in fp32.
    j0 = j0 - 12582912.0f;
    if constexpr (TWO) {
        j1 = j1 - 12582912.0f;
    }

    sfpi::vFloat a0;
    {
        const sfpi::vFloat p0 = P0;
        a0 = v0 + j0 * p0;
        if constexpr (TWO) {
            a1 = v1 + j1 * p0;
        }
    }
    {
        const sfpi::vFloat p1 = P1;
        a0 = a0 + j0 * p1;
        if constexpr (TWO) {
            a1 = a1 + j1 * p1;
        }
    }
    a0 = a0 + j0 * sfpi::vConstFloatPrgm0;
    if constexpr (TWO) {
        a1 = a1 + j1 * sfpi::vConstFloatPrgm0;
    }
    a0 = a0 + j0 * sfpi::vConstFloatPrgm1;
    if constexpr (TWO) {
        a1 = a1 + j1 * sfpi::vConstFloatPrgm1;
    }

    // tan(a) = a + a * s * P(s), s = a*a, for a in [-PI/4, PI/4].
    sfpi::vFloat s0 = a0 * a0;
    if constexpr (TWO) {
        s1 = a1 * a1;
    }
    sfpi::vFloat t0;
    {
        const sfpi::vFloat k2 = TanPoly::BF16_C2;
        const sfpi::vFloat k1 = TanPoly::BF16_C1;
        t0 = k2 * s0 + k1;
        if constexpr (TWO) {
            t1 = k2 * s1 + k1;
        }
    }
    {
        const sfpi::vFloat k0 = TanPoly::BF16_C0;
        t0 = t0 * s0 + k0;
        if constexpr (TWO) {
            t1 = t1 * s1 + k0;
        }
    }
    t0 = t0 * s0;
    if constexpr (TWO) {
        t1 = t1 * s1;
    }
    sfpi::vFloat r0 = t0 * a0 + a0;
    sfpi::vFloat r1 = 0.0f;
    if constexpr (TWO) {
        r1 = t1 * a1 + a1;
    }

    // Odd quadrant: tan(x) = -1/tan(a), by approx_recip and one Newton-Raphson step that yields -1/r. The
    // reciprocal and residual are computed on every lane so the two rows' steps alternate; only the last
    // step is predicated. The parity is the mantissa LSB of the biased j, recomputed from Dest.
    sfpi::vFloat y0 = sfpi::approx_recip(r0);
    sfpi::vFloat y1 = 0.0f, e1 = 0.0f;
    if constexpr (TWO) {
        y1 = sfpi::approx_recip(r1);
    }
    sfpi::vFloat e0 = -r0 * y0 + 1.0f;
    if constexpr (TWO) {
        e1 = -r1 * y1 + 1.0f;
    }
    // Row 0 finishes before row 1's parity is formed: the bias literal needs an LReg, which is free only
    // once y0 and e0 are dead.
    {
        const sfpi::vFloat rounding_bias = 12582912.0f;
        sfpi::vFloat w0 = sfpi::dst_reg[0];
        sfpi::vInt i0 = sfpi::as<sfpi::vInt>(sfpi::vFloat(
            __builtin_rvtt_sfpmad(w0.get(), inv_pio2.get(), rounding_bias.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE)));
        i0 <<= 31;
        v_if(i0 < 0) { r0 = -y0 * e0 - y0; }
        v_endif;
    }
    if constexpr (TWO) {
        const sfpi::vFloat rounding_bias = 12582912.0f;
        sfpi::vFloat w1 = sfpi::dst_reg[1];
        sfpi::vInt i1 = sfpi::as<sfpi::vInt>(sfpi::vFloat(
            __builtin_rvtt_sfpmad(w1.get(), inv_pio2.get(), rounding_bias.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE)));
        i1 <<= 31;
        v_if(i1 < 0) { r1 = -y1 * e1 - y1; }
        v_endif;
    }

    r0 = sfpi::convert<sfpi::vFloat16b>(r0, sfpi::RoundMode::Nearest);
    if constexpr (TWO) {
        r1 = sfpi::convert<sfpi::vFloat16b>(r1, sfpi::RoundMode::Nearest);
    }
    sfpi::dst_reg[0] = r0;
    if constexpr (TWO) {
        sfpi::dst_reg[1] = r1;
    }
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_tangent() {
    if constexpr (is_fp32_dest_acc_en) {
        // Loop-invariant constants loaded once per call instead of per row (see TanPoly): the row leaves
        // three LRegs free (three fp32 coefficients, an SFPLOADI pair each). One more hoisted value fails
        // to compile ("there are too few lregs to hold live values").
        const auto rounding_bias = sfpi::sFloat16b(0x1.8p23f);
        const sfpi::vFloat c6 = TanPoly::FP32_C6;
        const sfpi::vFloat c5 = TanPoly::FP32_C5;
        const sfpi::vFloat c4 = TanPoly::FP32_C4;
        _calculate_tangent_rows_<ITERATIONS>(
            rounding_bias, c6, c5, c4, TanPoly::FP32_C3, TanPoly::FP32_C2, TanPoly::FP32_C1, TanPoly::FP32_C0);
    } else {
        for (int d = 0; d < ITERATIONS / 2; d++) {
            _tan_bf16_rows_<true>();
            sfpi::dst_reg += 2;
        }
        if constexpr (ITERATIONS % 2) {
            _tan_bf16_rows_<false>();
            sfpi::dst_reg++;
        }
    }
}

// sin(v) (COS false) or cos(v) (COS true) of Dest row 0, and of row 1 too when TWO.
//   sin: j = round(v / PI), a = v - j * PI.
//   cos: j = 2 * round(v / PI + 0.5) - 1 (odd), a = v - j * PI / 2, since cos(v) = sin(v + PI/2).
// Then sin(a) = a + a^3 (C0 + a^2 (C1 + a^2 (C2 + a^2 C3))) on [0, PI/2], negated for odd round(...).
// Each row runs the same SFPMAD/SFPADDI sequence as a one-row pass. With two rows one SFPLOADI of a
// constant serves both and their chains alternate, so no SFPMAD waits on the one before it. Two rows
// leave no LReg to hold the polynomial coefficients, so they are reloaded every pass.
template <bool is_fp32_dest_acc_en, bool COS, bool TWO>
sfpi_inline void _sincos_rows_() {
    // Four-stage Cody-Waite reduction by -PI (sin) or -PI/2 (cos) = P0 + P1 + vConstFloatPrgm0 + vConstFloatPrgm1.
    // P0 is representable as bf16 and P1 as fp16: one SFPLOADI each.
    constexpr float P0 = COS ? -0x1.92p+0f : -0x1.92p+1f;
    constexpr float P1 = COS ? -0x1.fbp-12f : -0x1.fbp-11f;

    sfpi::vFloat v0 = sfpi::dst_reg[0];
    sfpi::vFloat v1 = 0.0f, j1 = 0.0f, a1 = 0.0f, s1 = 0.0f, r1 = 0.0f, c1 = 0.0f;
    sfpi::vInt q1 = 0;
    if constexpr (TWO) {
        v1 = sfpi::dst_reg[1];
    }

    // vConstFloatPrgm2 is 1/PI. sin: j = v/PI + 1.5*2^23 leaves round(v/PI) in the mantissa bits. cos: j = v/PI
    // + 0.5, and the bias is added after. Both are one SFPMAD (#67160) with a literal addend: vConstFloatPrgm3
    // is LREG11, the -1 that compares lower to.
    const sfpi::vFloat inv_pi = sfpi::vConstFloatPrgm2;
    sfpi::vFloat j0;
    if constexpr (COS) {
        const sfpi::vFloat half = 0.5f;
        j0 = __builtin_rvtt_sfpmad(v0.get(), inv_pi.get(), half.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
        if constexpr (TWO) {
            j1 = __builtin_rvtt_sfpmad(v1.get(), inv_pi.get(), half.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
        }
        j0 = j0 + 12582912.0f;
        if constexpr (TWO) {
            j1 = j1 + 12582912.0f;
        }
    } else {
        const sfpi::vFloat rounding_bias = 12582912.0f;
        j0 = __builtin_rvtt_sfpmad(v0.get(), inv_pi.get(), rounding_bias.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
        if constexpr (TWO) {
            j1 = __builtin_rvtt_sfpmad(v1.get(), inv_pi.get(), rounding_bias.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
        }
    }
    // The mantissa LSB of the biased j gives the sign of the result.
    sfpi::vInt q0 = sfpi::as<sfpi::vInt>(j0);
    if constexpr (TWO) {
        q1 = sfpi::as<sfpi::vInt>(j1);
    }
    if constexpr (COS) {
        // (2j - 1.5*2^24) - 1 equals 2 * (j - 1.5*2^23) - 1 exactly (doubling is exact), with no 2.0 or -1.0 to load.
        j0 = j0 + j0;
        if constexpr (TWO) {
            j1 = j1 + j1;
        }
        j0 = j0 - 25165824.0f;
        if constexpr (TWO) {
            j1 = j1 - 25165824.0f;
        }
        j0 = j0 - 1.0f;
        if constexpr (TWO) {
            j1 = j1 - 1.0f;
        }
    } else {
        j0 = j0 - 12582912.0f;
        if constexpr (TWO) {
            j1 = j1 - 12582912.0f;
        }
    }

    sfpi::vFloat a0;
    {
        const sfpi::vFloat p0 = P0;
        a0 = v0 + j0 * p0;
        if constexpr (TWO) {
            a1 = v1 + j1 * p0;
        }
    }
    {
        const sfpi::vFloat p1 = P1;
        a0 = a0 + j0 * p1;
        if constexpr (TWO) {
            a1 = a1 + j1 * p1;
        }
    }
    a0 = a0 + j0 * sfpi::vConstFloatPrgm0;
    if constexpr (TWO) {
        a1 = a1 + j1 * sfpi::vConstFloatPrgm0;
    }
    a0 = a0 + j0 * sfpi::vConstFloatPrgm1;
    if constexpr (TWO) {
        a1 = a1 + j1 * sfpi::vConstFloatPrgm1;
    }

    q0 <<= 31;
    if constexpr (TWO) {
        q1 <<= 31;
    }
    sfpi::vFloat s0 = a0 * a0;
    if constexpr (TWO) {
        s1 = a1 * a1;
    }
    a0 = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(a0) ^ q0);
    if constexpr (TWO) {
        a1 = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(a1) ^ q1);
    }

    // Coefficients per destination precision, highest order first.
    sfpi::vFloat r0;
    if constexpr (is_fp32_dest_acc_en) {
        {
            const sfpi::vFloat k3 = 0x1.5dc908p-19f;
            const sfpi::vFloat k2 = -0x1.9f70fp-13f;
            r0 = k3 * s0 + k2;
            if constexpr (TWO) {
                r1 = k3 * s1 + k2;
            }
        }
        {
            const sfpi::vFloat k1 = 0x1.110edap-7f;
            r0 = r0 * s0 + k1;
            if constexpr (TWO) {
                r1 = r1 * s1 + k1;
            }
        }
    } else {
        const sfpi::vFloat k2 = -0x1.8b10a4p-13f;
        const sfpi::vFloat k1 = 0x1.10c2a2p-7f;
        r0 = k2 * s0 + k1;
        if constexpr (TWO) {
            r1 = k2 * s1 + k1;
        }
    }
    {
        const sfpi::vFloat k0 = is_fp32_dest_acc_en ? -0x1.55554cp-3f : -0x1.5554a4p-3f;
        sfpi::vFloat c0 = a0 * s0;
        r0 = r0 * s0 + k0;
        if constexpr (TWO) {
            c1 = a1 * s1;
            r1 = r1 * s1 + k0;
        }
        r0 = r0 * c0 + a0;
    }
    if constexpr (TWO) {
        r1 = r1 * c1 + a1;
    }
    if constexpr (!is_fp32_dest_acc_en) {
        r0 = sfpi::convert<sfpi::vFloat16b>(r0, sfpi::RoundMode::Nearest);
        if constexpr (TWO) {
            r1 = sfpi::convert<sfpi::vFloat16b>(r1, sfpi::RoundMode::Nearest);
        }
    }
    sfpi::dst_reg[0] = r0;
    if constexpr (TWO) {
        sfpi::dst_reg[1] = r1;
    }
}

template <bool is_fp32_dest_acc_en, bool COS, int ITERATIONS>
inline void _calculate_sincos_() {
    for (int d = 0; d < ITERATIONS / 2; d++) {
        _sincos_rows_<is_fp32_dest_acc_en, COS, true>();
        sfpi::dst_reg += 2;
    }
    if constexpr (ITERATIONS % 2) {
        _sincos_rows_<is_fp32_dest_acc_en, COS, false>();
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_sine() {
    _calculate_sincos_<is_fp32_dest_acc_en, false, ITERATIONS>();
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_cosine() {
    _calculate_sincos_<is_fp32_dest_acc_en, true, ITERATIONS>();
}

sfpi_inline sfpi::vFloat sfpu_atan_fp32(sfpi::vFloat x) {
    sfpi::vFloat r;
    sfpi::vFloat p;
    sfpi::vFloat s;
    sfpi::vFloat a;
    sfpi::vFloat ax;
    sfpi::vFloat pio2;

    ax = sfpi::setsgn(x, 0);
    a = ax;
    sfpi::vInt e = sfpi::exexp(a);

    v_if(e >= 0) {
        // Use a = 0 for the pi/2 asymptote; NaNs remain NaN.
        a = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(a) - 1) * 0.0f;

        // atan(|x|) rounds to pi/2 for |x| >= 2^26, so skip the reciprocal there.
        // This also avoids the inf * 0 residual produced when approx_recip
        // underflows to zero for very large finite values or infinity.
        v_if(e < 26) { a = _sfpu_reciprocal_gt0_<true>(ax); }
        v_endif;
    }
    v_endif;

    // Minimax approximation of atan(a) on [0, 1].
    {
        p = 0x1.01cp-8f;
        s = a * a;
        sfpi::vFloat c6 = -0x1.4bcp-6f;
        p = __builtin_rvtt_sfpmad(p.get(), s.get(), c6.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
        sfpi::vFloat c5 = 0x1.93p-5f;
        p = __builtin_rvtt_sfpmad(p.get(), s.get(), c5.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
        sfpi::vFloat c4 = -0x1.48cp-4f;
        p = __builtin_rvtt_sfpmad(p.get(), s.get(), c4.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
        sfpi::vFloat c3 = 0x1.bd4p-4f;
        p = __builtin_rvtt_sfpmad(p.get(), s.get(), c3.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
        sfpi::vFloat c2 = -0x1.24p-3f;
        p = __builtin_rvtt_sfpmad(p.get(), s.get(), c2.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
        sfpi::vFloat a3 = s * a;
        p = p * s + sfpi::vConstFloatPrgm1;
        p = p * s + sfpi::vConstFloatPrgm2;
        pio2 = PI_2;
        r = p * a3 + a;
    }

    // atan(|x|) = pi/2 - atan(1/|x|) for |x| >= 1.
    v_if(e >= 0) { r = pio2 - r; }
    v_endif;

    r = sfpi::copysgn(r, x);

    return r;
}

// 16-bit Dest body: rounds to the same bf16 as sfpu_atan_fp32 on every finite input (emulated), with one Newton
// step on the reciprocal and a degree-11 polynomial instead of two steps and degree 17. It works on
// a = -|x| or -1/|x| (the sign is restored by the final copysgn), so pi/2 folds into the |x| >= 1 branch as
// b = pi/2 + a and the second branch goes: atan(|x|) = b + a^3 * P(a^2).
sfpi_inline sfpi::vFloat sfpu_atan_bf16(sfpi::vFloat x, sfpi::vInt big, sfpi::vFloat c3) {
    sfpi::vFloat a = sfpi::setsgn(x, 1);
    sfpi::vFloat b = a;
    sfpi::vInt e = sfpi::exexp(a);

    v_if(e >= 0) {
        sfpi::vFloat na = a;
        // Use a = 0 for the pi/2 asymptote (|x| >= 2^26, where approx_recip(inf) = 0 would give inf * 0);
        // NaNs remain NaN.
        a = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(a) - 1) * 0.0f;
        v_if(e < big) {
            sfpi::vFloat y = sfpi::approx_recip(na);
            sfpi::vFloat t = -na * y + 1.0f;
            a = y * t + y;
        }
        v_endif;
        b = a + sfpi::vConstFloatPrgm0;
    }
    v_endif;

    // atan(a) = a + a^3 * P(a^2) on [0, 1], relative error 5.2e-6; the two high coefficients are fp16a-exact
    // (one SFPLOADI each), c3 stays in an LReg and the two lowest are in vConstFloatPrgm1..2 (atan_init).
    sfpi::vFloat s = a * a;
    sfpi::vFloat p = -0x1.c98p-7f * s + 0x1.e18p-5f;
    sfpi::vFloat a3 = s * a;
    p = p * s + c3;
    p = p * s + sfpi::vConstFloatPrgm1;
    p = p * s + sfpi::vConstFloatPrgm2;
    sfpi::vFloat r = p * a3 + b;

    return sfpi::copysgn(r, x);
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_atan() {
    const sfpi::vInt big = 26;
    const sfpi::vFloat c3 = -0x1.f5ce16p-4f;
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat in = sfpi::dst_reg[0];
        sfpi::vFloat result;

        if constexpr (is_fp32_dest_acc_en) {
            result = sfpu_atan_fp32(in);
        } else {
            result = sfpu_atan_bf16(in, big, c3);
            // copysgn gives a NaN the input's sign; force +NaN. |atan| <= pi/2, so the only non-finite result is a NaN.
            // Quasar: sfpi::is_finite spelled out (its nearby() compare leaves the lane mask
            // unchanged on Quasar, as in ckernel_sfpu_isinf_isnan.h).
            v_if(sfpi::exexp(result, sfpi::ExponentMode::Biased) >= 255) {
                result = sfpi::setsgn(result, 0 /* sgn */);
            }
            v_endif;
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }

        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

template <bool HW_SQRT = false>
sfpi_inline sfpi::vFloat sfpu_asin_fp32(sfpi::vFloat x) {
    sfpi::lreg_pressure _;

    sfpi::vFloat r;
    sfpi::vFloat ax = sfpi::abs(x);
    sfpi::vFloat d = 1.0f - ax;
    sfpi::vFloat cutoff = 0.5625f;
    sfpi::vFloat half_d = d * 0.5f;
    sfpi::vFloat t = ax - cutoff;

    // Reduce the endpoint region using asin(|x|) = pi/2 - 2*asin(sqrt((1 - |x|)/2)).
    sfpi::vFloat z;
    if constexpr (HW_SQRT) {
        z = _sfpu_sqrt_endpoint_bf16_(half_d);
    } else {
        z = _sfpu_sqrt_endpoint_(half_d);
    }

    v_if(t < 0.0f) { z = ax; }
    v_endif;

    // Minimax approximation of asin(z) on [0, 0.5625].
    sfpi::vFloat s = z * z;
    sfpi::vFloat p = 0x1.9e0000p-5f;
    sfpi::vFloat c = 0x1.364p-6f;
    p = __builtin_rvtt_sfpmad(p.get(), s.get(), c.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
    c = 0x1.7dcp-5f;
    p = __builtin_rvtt_sfpmad(p.get(), s.get(), c.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
    c = 0x1.329a74p-4f;
    p = __builtin_rvtt_sfpmad(p.get(), s.get(), c.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
    c = 0x1.55578cp-3f;
    p = __builtin_rvtt_sfpmad(p.get(), s.get(), c.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
    sfpi::vFloat neg_two = -2.0f;
    p *= s;
    sfpi::vFloat pio2 = PI_2;
    r = __builtin_rvtt_sfpmad(p.get(), z.get(), z.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);

    // Undo the endpoint reduction and restore the input sign.
    v_if(t >= 0.0f) { r = pio2 + neg_two * r; }
    v_endif;

    r = sfpi::copysgn(r, x);

    // Domain error for |x| > 1.
    v_if(half_d < 0.0f) { r = std::numeric_limits<float>::quiet_NaN(); }
    v_endif;

    return r;
}

template <bool HW_SQRT = false>
sfpi_inline sfpi::vFloat sfpu_acos_fp32(sfpi::vFloat x) {
    sfpi::vFloat r;
    sfpi::vFloat ax = sfpi::abs(x);
    sfpi::vFloat d = 1.0f - ax;
    sfpi::vFloat cutoff = 0.5625f;
    sfpi::vFloat half_d = d * 0.5f;
    sfpi::vFloat t = ax - cutoff;

    // Reduce the endpoint region with sqrt((1 - |x|)/2); the sign mapping below
    // reconstructs acos(x) for both signs of x.
    sfpi::vFloat z;
    if constexpr (HW_SQRT) {
        z = _sfpu_sqrt_endpoint_bf16_(half_d);
    } else {
        z = _sfpu_sqrt_endpoint_(half_d);
    }

    v_if(t < 0.0f) { z = ax; }
    v_endif;

    // Minimax approximation of asin(z) on [0, 0.5625].
    sfpi::vFloat s = z * z;
    sfpi::vFloat p = 0x1.830p-5f;
    sfpi::vFloat c = 0x1.ca0000p-8f;
    p = __builtin_rvtt_sfpmad(p.get(), s.get(), c.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
    c = 0x1.158p-5f;
    p = __builtin_rvtt_sfpmad(p.get(), s.get(), c.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
    c = 0x1.6acp-5f;
    p = __builtin_rvtt_sfpmad(p.get(), s.get(), c.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
    c = 0x1.33411ep-4f;
    p = __builtin_rvtt_sfpmad(p.get(), s.get(), c.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
    c = 0x1.555552p-3f;
    p = __builtin_rvtt_sfpmad(p.get(), s.get(), c.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
    sfpi::vUInt x_bits = sfpi::as<sfpi::vUInt>(x);
    sfpi::vUInt t_bits = sfpi::as<sfpi::vUInt>(t);
    x_bits ^= t_bits;
    p *= s;
    // copysgn observes the XORed sign bit: sign(z) = sign(x) XOR sign(t).
    // This selects the central pi/2 +/- asin(ax) mapping and the endpoint sign.
    z = sfpi::copysgn(z, sfpi::as<sfpi::vFloat>(x_bits));
    r = __builtin_rvtt_sfpmad(p.get(), z.get(), z.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);

    // Add pi/2 in the central interval and at the negative endpoint.
    sfpi::vUInt pio2_bits = sfpi::as<sfpi::vUInt>(z);
    pio2_bits |= t_bits;
    sfpi::vFloat pio2_pred = sfpi::as<sfpi::vFloat>(pio2_bits);
    v_if(pio2_pred < 0.0f) { r += PI_2; }
    v_endif;

    // Endpoint reconstruction.
    v_if(t >= 0.0f) { r += r; }
    v_endif;

    // Domain error for |x| > 1.
    v_if(half_d < 0.0f) { r = std::numeric_limits<float>::quiet_NaN(); }
    v_endif;

    return r;
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void calculate_asin() {
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat in = sfpi::dst_reg[0];
        sfpi::vFloat result;

        // The fp32 body is both faster and more accurate than the former bf16-only path
        // (sfpu_sqrt_custom, fp32 coefficient pairs): run it for every dest mode and round once
        // for a 16-bit Dest.
        result = sfpu_asin_fp32<!is_fp32_dest_acc_en>(in);
        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }

        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

// The bare inits do not know the dest mode, so they prime the 32-bit Dest endpoint sqrt's program
// registers as well (asin_acos_init ignores its template parameter).
inline void asin_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    asin_acos_init<false /* is_fp32_dest_acc_en, unused */>();
}

inline void acos_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    asin_acos_init<false /* is_fp32_dest_acc_en, unused */>();
}

// Whether BF16 DEST runs the generated acos kernel as one call over the whole tile.
inline constexpr bool acos_bf16_whole_tile = false;

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void calculate_acos() {
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat in = sfpi::dst_reg[0];
        sfpi::vFloat result;

        // The fp32 body is both faster and more accurate than the former bf16-only path
        // (sfpu_sqrt_custom, fp32 coefficient pairs): run it for every dest mode and round once
        // for a 16-bit Dest.
        result = sfpu_acos_fp32<!is_fp32_dest_acc_en>(in);
        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }

        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

// computes exp(abs(x))/4 without overflow. A 16-bit Dest caller passes k0, k1 and i_max as a vFloat / vInt
// bound before its row loop, so they stay LReg-resident instead of costing an SFPLOADI per row.
template <bool is_fp32_dest_acc_en, typename K0 = float, typename K1 = float, typename IMAX = int>
sfpi_inline sfpi::vFloat _sfpu_quarter_exp_abs_(
    sfpi::vFloat x, K0 k0 = 0.038877178f, K1 k1 = 0.168174848f, IMAX i_max = 255) {
    // j = x * log2(e); i = round(abs(j)); j = (float)i;
    sfpi::vFloat j = x * sfpi::vConstFloatPrgm0;
    sfpi::vFloat a = sfpi::setsgn(x, 0);
    // Rounds the absolute value of j, clamped to [0, 255].
    sfpi::vMag m = sfpi::convert<sfpi::vUInt8>(j, sfpi::RoundMode::Nearest);
    j = sfpi::convert<sfpi::vFloat>(m, sfpi::RoundMode::Nearest);
    sfpi::vInt i = m;

    sfpi::vFloat r, f;

    if constexpr (!is_fp32_dest_acc_en) {
        f = j * sfpi::vConstFloatPrgm1 + a;  // f = a - j * ln(2)

        r = k0;
        r = r * f + k1;
        i += 125;
        r = r * f + sfpi::vConstFloatPrgm2;
        r = r * f + 0.999963462f;

    } else {
        f = j * sfpi::vConstFloatPrgm1 + a;  // f = a - j * ln(2)_hi
        f = j * -1.42860677e-6f + f;         // f = f - j * ln(2)_lo

        r = 1.37805939e-3f;
        r = r * f + 8.37312452e-3f;
        r = r * f + 4.16695364e-2f;
        r = r * f + 1.66664720e-1f;
        r = r * f + sfpi::vConstFloatPrgm2;
        i += 125;
        r = r * f + 1.0f;
    }

    // Handle a * log2(e) >= 130, while propagating NaN.
    sfpi::vFloat y = a * std::numeric_limits<float>::infinity();
    r = r * f + 1.0f;

    v_if(i < i_max) {
        // Keep reconstruction quarter-scaled: scale is 0.25 * 2**i. Avoids
        // materialising 2**i directly near overflow boundary.
        y = r * sfpi::as<sfpi::vFloat>(i << 23);
    }
    v_endif;

    return y;
}

// t = exp(a); cosh(a) = 0.5 * (t + 1/t)
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_cosh() {
    if constexpr (is_fp32_dest_acc_en) {
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::vFloat x = sfpi::dst_reg[0];
            sfpi::vFloat a = sfpi::setsgn(x, 0);
            sfpi::vFloat q = _sfpu_quarter_exp_abs_<is_fp32_dest_acc_en>(a);
            sfpi::vFloat r = _sfpu_reciprocal_gt0_<is_fp32_dest_acc_en>(q);
            sfpi::vFloat y = q + q;
            r *= 0.125f;
            sfpi::vInt q_exp = sfpi::exexp(q);
            v_if(q_exp < 24) { y += r; }
            v_endif;

            sfpi::dst_reg[0] = y;
            sfpi::dst_reg++;
        }
    } else {
        // Loop-invariant constants held in LRegs; the sign of x is dropped inside _sfpu_quarter_exp_abs_ (the
        // vUInt8 conversion rounds |j|), so x goes in unmodified.
        const sfpi::vFloat k0 = 0.038877178f;
        const sfpi::vFloat k1 = 0.168174848f;
        const sfpi::vInt i_max = 255;
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::vFloat x = sfpi::dst_reg[0];
            sfpi::vFloat q = _sfpu_quarter_exp_abs_<is_fp32_dest_acc_en>(x, k0, k1, i_max);
            // y and q_exp do not depend on r: issued before it, they fill the Newton step's SFPMAD latencies.
            sfpi::vInt q_exp = sfpi::exexp(q);
            sfpi::vFloat y = q + q;
            sfpi::vFloat r = _sfpu_reciprocal_gt0_<is_fp32_dest_acc_en>(q);
            r *= 0.125f;
            v_if(q_exp < 24) { y += r; }
            v_endif;

            y = sfpi::convert<sfpi::vFloat16b>(y, sfpi::RoundMode::Nearest);
            sfpi::dst_reg[0] = y;
            sfpi::dst_reg++;
        }
    }
}

// computes expm1(abs(x))/4 without overflow
template <bool is_fp32_dest_acc_en>
sfpi_inline sfpi::vFloat _sfpu_quarter_expm1_abs_(sfpi::vFloat x) {
    sfpi::vFloat j = x * sfpi::vConstFloatPrgm0;  // j = x * log2(e)
    sfpi::vFloat a = sfpi::setsgn(x, 0);
    // Rounds the absolute value of j, clamped to [0, 255].
    sfpi::vMag m = sfpi::convert<sfpi::vUInt8>(j, sfpi::RoundMode::Nearest);
    j = sfpi::convert<sfpi::vFloat>(m, sfpi::RoundMode::Nearest);
    sfpi::vInt i = m;

    sfpi::vFloat r, s, f, w, y, scale, bias, c0;

    if constexpr (!is_fp32_dest_acc_en) {
        f = j * sfpi::vConstFloatPrgm1 + a;  // f = a - j * ln(2)

        r = 8.361816406e-03f;
        r = r * f + 4.177856445e-02f;
        s = f * f;  // hide SFPMAD latency
        r = r * f + sfpi::vConstFloatPrgm2;
        c0 = 0.5f;
        r = __builtin_rvtt_sfpmad(r.get(), f.get(), c0.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);

    } else {
        f = j * sfpi::vConstFloatPrgm1 + a;  // f = a - j * ln(2)_hi
        f = j * -1.42860677e-6f + f;         // f = f - j * ln(2)_lo

        r = 1.974105835e-04f;
        r = r * f + 1.393107930e-3f;
        r = r * f + 8.333439939e-3f;
        r = r * f + 4.166680202e-2f;
        s = f * f;  // hide SFPMAD latency
        r = r * f + sfpi::vConstFloatPrgm2;
        r = r * f + 4.999999702e-1f;
    }

    w = 0.25f;
    r = r * s + f;

    // Keep reconstruction quarter-scaled: scale is 0.25 * 2**i. Avoids
    // materialising 2**i directly near overflow boundary.
    scale = sfpi::as<sfpi::vFloat>((i << 23) + sfpi::as<sfpi::vInt>(w));
    bias = scale - w;
    // Handle a * log2(e) >= 130, while propagating NaN.
    y = a * std::numeric_limits<float>::infinity();

    v_if(i < 130) { y = r * scale + bias; }
    v_endif;

    return y;
}

// a = abs(x); t = expm1(a); sinh(a) = 0.5 * (t + t / (t + 1))
template <bool is_fp32_dest_acc_en>
sfpi_inline sfpi::vFloat _sfpu_sinh_(sfpi::vFloat x) {
    sfpi::vFloat q = _sfpu_quarter_expm1_abs_<is_fp32_dest_acc_en>(x);
    sfpi::vFloat e = 4.0f * q + 1.0f;

    sfpi::vFloat r = _sfpu_reciprocal_gt0_<is_fp32_dest_acc_en>(e);

    // t < 2^-25: t + 1 rounds to 1, so sinh(x) rounds to x. Since q = t / 4, this is q < 2^-27.
    sfpi::vFloat y = x;
    sfpi::vInt q_exp = sfpi::exexp(q);
    v_if(q_exp >= -27) {
        // t >= 2^25: t + 1 rounds to t, so sinh(abs(x)) = expm1(abs(x)) / 2 = 2q.
        y = q + q;
        v_if(q_exp < 23) {
            // Middle range: sinh(abs(x)) = 0.5t + 0.5t/(t+1), with t = 4q.
            y = y * r + y;
        }
        v_endif;
    }
    v_endif;
    return sfpi::copysgn(y, x);
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_sinh() {
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat y = _sfpu_sinh_<is_fp32_dest_acc_en>(sfpi::dst_reg[0]);

        if constexpr (!is_fp32_dest_acc_en) {
            y = sfpi::convert<sfpi::vFloat16b>(y, sfpi::RoundMode::Nearest);
        }

        sfpi::dst_reg[0] = y;
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE>
void sine_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    // P2 and P3 of four-part Cody-Waite reduction by PI.
    sfpi::vConstFloatPrgm0 = -0x1.51p-21f;
    sfpi::vConstFloatPrgm1 = -0x1.0b4612p-33f;

    sfpi::vConstFloatPrgm2 = FRAC_1_PI;
}

template <bool APPROXIMATION_MODE>
void cosine_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    // P2 and P3 of four-part Cody-Waite reduction by PI/2.
    sfpi::vConstFloatPrgm0 = -0x1.51p-22f;
    sfpi::vConstFloatPrgm1 = -0x1.0b4612p-34f;

    sfpi::vConstFloatPrgm2 = FRAC_1_PI;
}

template <bool APPROXIMATION_MODE>
void tangent_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    // P2 and P3 of four-part Cody-Waite reduction by PI/2.
    sfpi::vConstFloatPrgm0 = -0x1.51p-22f;
    sfpi::vConstFloatPrgm1 = -0x1.0b4612p-34f;

    sfpi::vConstFloatPrgm2 = FRAC_2_PI;
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en>
void cosh_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    sfpi::vConstFloatPrgm0 = 1.442695f;  // log2(e) == 1 / ln(2)
    if constexpr (is_fp32_dest_acc_en) {
        sfpi::vConstFloatPrgm1 = -0.693145752f;   // -ln(2)_hi
        sfpi::vConstFloatPrgm2 = 4.99999851e-1f;  // c2
    } else {
        sfpi::vConstFloatPrgm1 = -0.6931471805599453f;  // -ln(2)
        sfpi::vConstFloatPrgm2 = 0.500122011f;          // c2
    }
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en>
void sinh_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    sfpi::vConstFloatPrgm0 = 1.442695f;  // log2(e) == 1 / ln(2)
    if constexpr (is_fp32_dest_acc_en) {
        sfpi::vConstFloatPrgm1 = -0.693145752f;    // -ln(2)_hi
        sfpi::vConstFloatPrgm2 = 1.666667163e-1f;  // c1
    } else {
        sfpi::vConstFloatPrgm1 = -0.6931471805599453f;  // -ln(2)
        sfpi::vConstFloatPrgm2 = 1.666259766e-01f;      // c1
    }
}

// 32-bit Dest runs sfpu_atan_fp32, which reads its two lowest polynomial coefficients from vConstFloatPrgm1/2;
// 16-bit Dest runs sfpu_atan_bf16, which reads pi/2 from vConstFloatPrgm0 and its two lowest coefficients
// from vConstFloatPrgm1/2.
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en>
void atan_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    if constexpr (is_fp32_dest_acc_en) {
        sfpi::vConstFloatPrgm1 = 0x1.999384p-3f;
        sfpi::vConstFloatPrgm2 = -0x1.555552p-2f;
    } else {
        sfpi::vConstFloatPrgm0 = PI_2;
        sfpi::vConstFloatPrgm1 = 0x1.91c5cap-3f;
        sfpi::vConstFloatPrgm2 = -0x1.551508p-2f;
    }
}

template <bool APPROXIMATION_MODE>
sfpi_inline sfpi::vFloat _sfpu_sine_maclaurin_series_(sfpi::vFloat val) {
    // Good for [-pi:pi]
    // Maclaurin series = x - x^3/3! + x^5/5! - x^7/7! + x^9/9! - x^11/11!
    sfpi::vFloat tmp = val;
    // x
    sfpi::vFloat output = tmp;
    // x^3/3!
    tmp = tmp * val * val;
    output += -0.166666666 * tmp;
    // x^5/5!
    tmp = tmp * val * val;
    output += 0.0083333333 * tmp;
    // x^7/7!
    tmp = tmp * val * val;
    output += -0.0001984126 * tmp;
    if constexpr (not APPROXIMATION_MODE) {
        // x^9/9!
        tmp = tmp * val * val;
        output += 0.0000027557 * tmp;
        // x^11/11!
        tmp = tmp * val * val;
        output += -0.00000002505 * tmp;
    }

    // Write out output
    return output;
}

template <bool APPROXIMATION_MODE>
sfpi_inline sfpi::vFloat _sfpu_cosine_maclaurin_series_(sfpi::vFloat val) {
    // Good for [-pi:pi]
    // Maclaurin series = 1 - x^2/2! + x^4/4! - x^6/6! + x^8/8! - x^10/10! + x^12/12!
    // 1
    sfpi::vFloat output = 1.0f;
    // x^2/2!
    sfpi::vFloat tmp = val * val;
    output += -0.5 * tmp;
    // x^4/4!
    tmp = tmp * val * val;
    output += 0.0416666666 * tmp;
    // x^6/6!
    tmp = tmp * val * val;
    output += -0.0013888888 * tmp;
    if constexpr (not APPROXIMATION_MODE) {
        // x^8/8!
        tmp = tmp * val * val;
        output += 0.0000248015 * tmp;
        // x^10/10!
        tmp = tmp * val * val;
        output += -0.0000002755 * tmp;
    }

    // Write out output
    return output;
}

// Legacy implementation
// Candidate for removal in future versions. See https://github.com/tenstorrent/tt-llk/issues/225 for more details.
template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void _calculate_sine_(const int iterations) {
    // SFPU microcode
    for (int d = 0; d < iterations; d++) {
        sfpi::vFloat v = sfpi::dst_reg[0];
        v = 0.318309886183791f * v;  // *1/pi to get number of pi rads.
        auto whole_v = sfpi::convert<sfpi::vSMag16>(v, sfpi::RoundMode::Nearest);
        auto whole_v_float = sfpi::convert<sfpi::vFloat>(whole_v, sfpi::RoundMode::Nearest);
        v = v - whole_v_float;
        v *= 3.141592653589793f;  // fractional * pi to get it in [-pi:pi]
        v = _sfpu_sine_maclaurin_series_<APPROXIMATION_MODE>(v);
        v_if((whole_v & 1) != 0) {
            // odd so flip the sign
            v *= -1;
        }
        v_endif;
        sfpi::dst_reg[0] = v;
        sfpi::dst_reg++;
    }
}

// Legacy implementation, replaced by newer void _calculate_sine_() which produces more accurate results
// Candidate for removal in future versions. See https://github.com/tenstorrent/tt-llk/issues/225 for more details.
template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void _calculate_cosine_(const int iterations) {
    // SFPU microcode
    for (int d = 0; d < iterations; d++) {
        sfpi::vFloat v = sfpi::dst_reg[0];
        v = 0.318309886183791f * v;  // *1/pi to get number of pi rads.
        auto whole_v = sfpi::convert<sfpi::vSMag16>(v, sfpi::RoundMode::Nearest);
        auto whole_v_float = sfpi::convert<sfpi::vFloat>(whole_v, sfpi::RoundMode::Nearest);
        v = v - whole_v_float;
        v *= 3.141592653589793f;  // fractional * pi to get it in [-pi:pi]
        v = _sfpu_cosine_maclaurin_series_<APPROXIMATION_MODE>(v);
        v_if((whole_v & 1) != 0) {
            // odd so flip the sign
            v *= -1;
        }
        v_endif;
        sfpi::dst_reg[0] = v;
        sfpi::dst_reg++;
    }
}

// Self-contained square root for the inverse-hyperbolic kernels.
//
// The shared _calculate_sqrt_body_ stores its magic seed and Newton refinement
// constants in vConstIntPrgm0 / vConstFloatPrgm1 / vConstFloatPrgm2. Those same
// program registers are owned by the log1p polynomial (vConstFloatPrgm0/1/2)
// that asinh/acosh now route through, so the two cannot coexist in one pass.
// This helper bakes the magic seed and refinement constants in as immediates so
// it leaves the program registers untouched for log1p. Input is assumed >= 0
// (always true here: x*x + 1 for asinh, (x-1)*(x+1) for acosh with x >= 1).
template <bool is_fp32_dest_acc_en>
sfpi_inline sfpi::vFloat _sfpu_sqrt_ge0_(sfpi::vFloat x) {
    // Fast inverse-square-root seed (same constant the shared sqrt kernel uses
    // for the high-precision path) followed by Newton-Raphson refinement of
    // y ~= 1 / sqrt(x): y <- y * (1.5 - 0.5 * x * y * y).
    sfpi::vFloat half_x = sfpi::addexp(x, -1);  // 0.5 * x
    sfpi::vInt i = sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(x) >> 1);
    sfpi::vFloat y = sfpi::as<sfpi::vFloat>(0x5f1110a0 - i);

    y = y * (1.5f - half_x * y * y);
    y = y * (1.5f - half_x * y * y);
    if constexpr (is_fp32_dest_acc_en) {
        y = y * (1.5f - half_x * y * y);
    }

    // sqrt(x) = x / sqrt(x) = x * (1 / sqrt(x)). One Newton step on the product
    // form (a = x * y; a <- 0.5 * (a + x / a)) is folded as a <- a + 0.5 * (x - a*a) * y.
    sfpi::vFloat a = x * y;
    a = a + 0.5f * (x - a * a) * y;

    // sqrt(0) must be exactly 0; the reciprocal seed produces inf*0 = NaN there.
    v_if(x == 0.0f) { a = 0.0f; }
    v_endif;
    return a;
}

// Whether BF16 DEST runs the generated acosh kernel as one call over the whole tile.
inline constexpr bool acosh_bf16_whole_tile = false;

// acosh(x) = log(x + sqrt(x^2 - 1)), reformulated through log1p to remove the
// absorption error at x -> 1+ and the x^2 overflow at large x. Three regions:
//   x < 1            -> NaN
//   x == 1           -> +0
//   1 < x < 1.5      -> log1p((x - 1) + sqrt((x - 1) * (x + 1)))  (small-(x-1) stable)
//   1.5 <= x < 2^28  -> log1p((x + sqrt(x^2 - 1)) - 1)            (safe reconstruction)
//   x >= 2^28        -> ln(2x) = log1p(2x - 1)                    (avoids x^2 overflow)
// LOG1P_LARGE is the threshold past which x^2 - 1 == x^2 to working precision and
// acosh(x) == ln(2x) to <1 ulp; using log1p(2x - 1) also dodges the x^2 overflow
// that makes the classic form return +inf for x >= ~1.84e19.
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_acosh() {
    constexpr float LOG1P_LARGE = 268435456.0f;  // 2^28
    constexpr float LN2 = 0.6931471805599453f;
    // SFPU microcode
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat inp = sfpi::dst_reg[0];

        // Build the log1p argument per region, clamping the out-of-domain lanes
        // (x < 1) to a safe value so the shared log1p runs over the whole vector.
        // The x <= 1 lanes are overwritten with their exact results afterwards.
        //
        // arg = x - 1 is the common term in every region, so it is computed once
        // and the per-region sqrt term is accumulated onto it:
        //   x >= 2^28        -> arg = x - 1                 (large; acosh ~= LN2 +
        //                                                    log1p(x-1), +LN2 added later)
        //   1 < x < 2^28     -> arg += sqrt((x-1)(x+1))     (sqrt(x^2-1) without the
        //                                                    x^2-1 cancellation)
        // The large region falls through the predicated block and keeps arg = x-1.
        sfpi::vFloat arg = inp - 1.0f;
        v_if(inp < LOG1P_LARGE) { arg = arg + _sfpu_sqrt_ge0_<is_fp32_dest_acc_en>((inp + 1.0f) * arg); }
        v_endif;

        // [FIX] Pass arg directly to log1p. The prior code round-tripped through
        // dst_reg[0] (store arg, reload), but on Quasar that mid-kernel Dest
        // store->reload returns the STALE pre-store value, so log1p ran on the
        // original input instead of the reduced arg (acosh collapsed to ~ln(1+x)).
        sfpi::vFloat res = calculate_log1p_fp32<is_fp32_dest_acc_en>(arg);
        // Large region carries the extra ln(2) from acosh(x) ~= LN2 + ln(x).
        v_if(inp >= LOG1P_LARGE) { res = res + LN2; }
        v_endif;

        // Domain fix-ups: x == 1 -> +0, x < 1 -> NaN.
        v_if(inp == 1.0f) { res = 0.0f; }
        v_elseif(inp < 1.0f) { res = std::numeric_limits<float>::quiet_NaN(); }
        v_endif;

        if constexpr (!is_fp32_dest_acc_en) {
            res = sfpi::convert<sfpi::vFloat16b>(res, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[0] = res;
        sfpi::dst_reg++;
    }
}

// Whether BF16 DEST runs the generated asinh kernel as one call over the whole tile.
inline constexpr bool asinh_bf16_whole_tile = false;

// asinh(x) = sign(x) * log(|x| + sqrt(x^2 + 1)), reformulated to remove the
// cancellation at x -> 0 and the x^2 overflow at large |x|. Regions in a = |x|:
//   a < 0.75          -> a * P(a^2), degree-6 minimax polynomial (<=1 ulp)
//   0.75 <= a < 2^28  -> log1p(a + a*a / (1 + sqrt(1 + a*a)))  (cancellation-free)
//   a >= 2^28         -> ln(2a) = LN2 + log1p(a - 1)           (avoids x^2 overflow)
// Sign is restored at the end. The small region is a plain polynomial (no
// sqrt/reciprocal/log1p), which keeps SFPU register pressure within the reload
// budget. The mid region uses a + sqrt(1+a^2) - 1 = a + a^2 / (1 + sqrt(1+a^2))
// so the log1p argument never loses precision through a subtract-1 cancellation;
// the large region exits the x^2 regime entirely so |x| up to fp32 max no longer
// overflows (the old x^2 + 1 produced +inf at ~1.84e19).
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_asinh() {
    constexpr float LOG1P_LARGE = 268435456.0f;  // 2^28
    constexpr float LN2 = 0.6931471805599453f;
    // SFPU microcode
    for (int d = 0; d < ITERATIONS; d++) {
        // |x| is held up to log1p and recomputed after it, and x*x is recomputed at each use.
        // log1p uses seven of the eight LRegs, so only inp can stay live across it.
        // Build the log1p argument over |x|, run the shared log1p, then overwrite the
        // |x| < 0.75 lanes with the direct polynomial. Sign is restored from inp.
        sfpi::vFloat inp = sfpi::dst_reg[0];
        sfpi::vFloat a = sfpi::abs(inp);

        // Mid/large region (|x| >= 0.75): asinh(|x|) = log1p(arg). The large
        // sub-region drops the x^2 term (LN2 + log1p(|x| - 1)) to dodge fp32
        // overflow. For the safe sub-region use the cancellation-free identity
        //   |x| + sqrt(1+x^2) - 1 = |x| + x^2 / (1 + sqrt(1+x^2))
        // which avoids the subtract-1 cancellation that otherwise costs ~3-4 ulp
        // near the crossover. Lanes below 0.75 also take the mid formula, which stays
        // finite there, and are overwritten by the polynomial after log1p.
        sfpi::vFloat arg = a - 1.0f;
        v_if(a < LOG1P_LARGE) {
            sfpi::vFloat root = _sfpu_sqrt_ge0_<is_fp32_dest_acc_en>(inp * inp + 1.0f);
            arg = a + (inp * inp) * _sfpu_reciprocal_gt0_<is_fp32_dest_acc_en>(1.0f + root);
        }
        v_endif;

        // [FIX] Pass arg directly to log1p (see acosh): the Quasar mid-kernel Dest
        // store->reload returns the stale pre-store value.
        sfpi::vFloat res = calculate_log1p_fp32<is_fp32_dest_acc_en>(arg);
        // Recompute |x| rather than hold it across log1p, which leaves no LReg free.
        a = sfpi::abs(inp);
        v_if(a >= LOG1P_LARGE) { res = res + LN2; }
        v_endif;

        // Small region (|x| < 0.75): asinh(|x|) = |x| * P(x^2), a degree-6 (in x^2)
        // minimax fit (<=1 ulp on [0, 0.75]). No sqrt/reciprocal/log1p here.
        v_if(a < 0.75f) {
            sfpi::vFloat s = inp * inp;
            sfpi::vFloat p = 4.375355784e-03f;
            p = p * s + -1.484858524e-02f;
            p = p * s + 2.785361186e-02f;
            p = p * s + -4.417778924e-02f;
            p = p * s + 7.495806366e-02f;
            p = p * s + -1.666652262e-01f;
            p = p * s + 1.000000000e+00f;
            res = a * p;
        }
        v_endif;

        // res is asinh(|x|) >= 0; restore the original sign.
        res = sfpi::copysgn(res, inp);

        if constexpr (!is_fp32_dest_acc_en) {
            res = sfpi::convert<sfpi::vFloat16b>(res, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[0] = res;
        sfpi::dst_reg++;
    }
}

// atanh(x) = 0.5 * log((1 + x) / (1 - x)), reformulated as
// 0.5 * log1p(2 * x / (1 - x)) to remove the cancellation at x -> 0 and the
// (1 + x)/(1 - x) ratio that loses precision there.
//   |x| > 1   -> NaN
//   |x| == 1  -> copysgn(+inf, x)
//   else      -> sign(x) * 0.5 * log1p(2 * a / (1 - a)),  a = |x|
// Working with a = |x| keeps 1 - a positive (away from 0 except at the |x| == 1
// boundary, handled separately), and the sign is restored at the end.
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_atanh() {
    // SFPU microcode
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat inp = sfpi::dst_reg[0];
        sfpi::vFloat a = sfpi::abs(inp);

        // Clamp |x| >= 1 lanes to 0 so the interior formula stays finite there;
        // those lanes are overwritten by the boundary fix-up below.
        v_if(a >= 1.0f) { a = 0.0f; }
        v_endif;

        // Build the log1p argument. The boundary lanes are restored from `inp`
        // afterwards.
        sfpi::vFloat den = 1.0f - a;
        // [FIX] Pass arg directly to log1p (see acosh): the Quasar mid-kernel Dest
        // store->reload returns the stale pre-store value.
        sfpi::vFloat arg = (a + a) * _sfpu_reciprocal_gt0_<is_fp32_dest_acc_en>(den);

        sfpi::vFloat res = calculate_log1p_fp32<is_fp32_dest_acc_en>(arg);
        res = sfpi::copysgn(0.5f * res, inp);

        // Boundary fix-ups: |x| == 1 -> +/-inf, |x| > 1 -> NaN. abs(inp) is
        // recomputed inline here rather than cached in a register; a cached
        // |x| - 1 variant pushed the allocator past the reload budget.
        v_if(sfpi::abs(inp) > 1.0f) { res = std::numeric_limits<float>::quiet_NaN(); }
        v_elseif(sfpi::abs(inp) == 1.0f) {
            sfpi::vFloat inf = std::numeric_limits<float>::infinity();
            res = sfpi::copysgn(inf, inp);
        }
        v_endif;

        if constexpr (!is_fp32_dest_acc_en) {
            res = sfpi::convert<sfpi::vFloat16b>(res, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[0] = res;
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en>
void init_inverse_hyperbolic() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    // asinh/acosh route through calculate_log1p_fp32, which expects the log1p
    // polynomial constants in vConstFloatPrgm0/1/2. The sqrt used internally is
    // self-contained (_sfpu_sqrt_ge0_) and does not touch the program registers.
    log1p_init<APPROXIMATION_MODE, false, is_fp32_dest_acc_en>();
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en>
void init_atanh() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    // atanh routes through calculate_log1p_fp32; the reciprocal it uses is the
    // self-contained _sfpu_reciprocal_gt0_, so log1p owns the program registers.
    log1p_init<APPROXIMATION_MODE, false, is_fp32_dest_acc_en>();
}

// Single entry points for the trigonometry / inverse-hyperbolic family, matching
// the unary-SFPU harness contract (one init + one calculate, templated on the op).
// The if-constexpr switch selects the per-op body above; only the five ops in the
// harness is_trig_op set (sine/cosine/acosh/asinh/atanh) are valid.
template <SfpuType OPERATION, bool is_fp32_dest_acc_en>
inline void init_trigonometry() {
    static_assert(
        OPERATION == SfpuType::sine || OPERATION == SfpuType::cosine || OPERATION == SfpuType::acosh ||
            OPERATION == SfpuType::asinh || OPERATION == SfpuType::atanh,
        "init_trigonometry: OPERATION must be a trigonometry SfpuType (sine/cosine/acosh/asinh/atanh)");

    if constexpr (OPERATION == SfpuType::sine) {
        sine_init<false /* APPROXIMATION_MODE */>();
    } else if constexpr (OPERATION == SfpuType::cosine) {
        cosine_init<false /* APPROXIMATION_MODE */>();
    } else if constexpr (OPERATION == SfpuType::acosh || OPERATION == SfpuType::asinh) {
        init_inverse_hyperbolic<false /* APPROXIMATION_MODE */, is_fp32_dest_acc_en>();
    } else if constexpr (OPERATION == SfpuType::atanh) {
        init_atanh<false /* APPROXIMATION_MODE */, is_fp32_dest_acc_en>();
    }
}

template <SfpuType OPERATION, bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS = SFPU_ITERATIONS>
inline void calculate_trigonometry() {
    static_assert(
        OPERATION == SfpuType::sine || OPERATION == SfpuType::cosine || OPERATION == SfpuType::acosh ||
            OPERATION == SfpuType::asinh || OPERATION == SfpuType::atanh,
        "calculate_trigonometry: OPERATION must be a trigonometry SfpuType (sine/cosine/acosh/asinh/atanh)");
    static_assert(
        !APPROXIMATION_MODE || OPERATION == SfpuType::sine || OPERATION == SfpuType::cosine,
        "calculate_trigonometry: APPROXIMATION_MODE only affects sine/cosine; pass false for acosh/asinh/atanh");

    if constexpr (OPERATION == SfpuType::sine) {
        calculate_sine<APPROXIMATION_MODE, is_fp32_dest_acc_en, ITERATIONS>();
    } else if constexpr (OPERATION == SfpuType::cosine) {
        calculate_cosine<APPROXIMATION_MODE, is_fp32_dest_acc_en, ITERATIONS>();
    } else if constexpr (OPERATION == SfpuType::acosh) {
        calculate_acosh<APPROXIMATION_MODE, is_fp32_dest_acc_en, ITERATIONS>();
    } else if constexpr (OPERATION == SfpuType::asinh) {
        calculate_asinh<APPROXIMATION_MODE, is_fp32_dest_acc_en, ITERATIONS>();
    } else if constexpr (OPERATION == SfpuType::atanh) {
        calculate_atanh<APPROXIMATION_MODE, is_fp32_dest_acc_en, ITERATIONS>();
    }
}

}  // namespace ckernel::sfpu

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"

#include "sfpi.h"
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_recip.h"
#include "cmath_common.h"

namespace ckernel::sfpu {

// _sfpu_exp_21f_bf16_ for x < 8, where its overflow handling can't trigger, with the polynomial
// coefficients in Prgm1..3 (set by mish_init) instead of loaded every pass.
template <bool is_fp32_dest_acc_en>
sfpi_inline sfpi::vFloat _mish_exp_21f_(const sfpi::vFloat x) {
    constexpr float ONE_LN2 = 1.4426950216293334961f;
    sfpi::vFloat xlog2 = sfpi::max(x * ONE_LN2 + 127.f, 0.0f);
    sfpi::vFloat z = sfpi::as<sfpi::vFloat>(_float_to_int32_for_exp_21f_(xlog2));
    sfpi::vInt exponential_part = sfpi::exexp(z, sfpi::ExponentMode::Biased);
    sfpi::vMag fractional_part = sfpi::exman(z);
    sfpi::vFloat frac = sfpi::convert<sfpi::vFloat>(fractional_part, sfpi::RoundMode::Nearest);
    frac = PolynomialEvaluator::eval(frac, sfpi::vConstFloatPrgm1, sfpi::vConstFloatPrgm2, sfpi::vConstFloatPrgm3);
    sfpi::vFloat y = sfpi::setexp(frac, exponential_part);
    if constexpr (!is_fp32_dest_acc_en) {
        y = sfpi::convert<sfpi::vFloat16b>(y, sfpi::RoundMode::Nearest);
    }
    return y;
}

// bf16 accurate exp: z = 2^23 * (x / ln2 + 127) rounded to an integer and read as a float is
// 2^E * m with E = floor(x / ln2) and m = 1 + frac(x / ln2) in [1, 2), so exp(x) = z * 2^(m-1) / m.
// c(m) ~ 2^(m-1) / m on [1, 2) is a degree-3 minimax fit (relative error 6.6e-4).
constexpr float MISH_EXP_C0 = 1.7756023406982422f;    // LReg
constexpr float MISH_EXP_C1 = -1.377288579940796f;    // Prgm1
constexpr float MISH_EXP_C2 = 0.7074676752090454f;    // Prgm2
constexpr float MISH_EXP_C3 = -0.10644493252038956f;  // Prgm3
// 2^23 / ln2 (LReg) and 2^23 * 127 (bf16-exact).
constexpr float MISH_EXP_SCALE = 1.4426950216293334961f * 8388608.0f;
constexpr float MISH_EXP_BIAS = 127.0f * 8388608.0f;

// calculate_mish for bf16 Dest, accurate mode: x n / d for every x < 8 with one folded Newton step, and a
// cheaper exp: x / ln2 + 127 (fp32, clamped at 0 by the max) times 2^23 is an integer below 2^31 for x < 88,
// so one RNE cast gives exp_21f's integer; u is not rounded to bf16; n and d come from one u * a each.
template <int ITERATIONS>
inline void calculate_mish_bf16() {
    const sfpi::vFloat exp_scale = MISH_EXP_SCALE;
    const sfpi::vFloat exp_bias = MISH_EXP_BIAS;
    const sfpi::vFloat c0 = MISH_EXP_C0;
    const sfpi::vFloat sat_hi = 8.0f;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        // Below x = -88 q is negative; 0 gives z = 0 and u = 0.
        sfpi::vFloat q = sfpi::max(x * exp_scale + exp_bias, 0.0f);
        sfpi::vFloat z = sfpi::as<sfpi::vFloat>(sfpi::convert<sfpi::vSMag>(q, sfpi::RoundMode::NearestEven));
        sfpi::vFloat m = sfpi::setexp(z, 127);
        sfpi::vFloat c = m * sfpi::vConstFloatPrgm3 + sfpi::vConstFloatPrgm2;
        c = m * c + sfpi::vConstFloatPrgm1;
        c = m * c + c0;
        // u = exp(x), a = u + 2, n = u (u + 2), d = n + 2; tanh(softplus(x)) = n / d.
        sfpi::vFloat u = z * c;
        sfpi::vFloat a = z * c + sfpi::vConstFloatPrgm0;
        sfpi::vFloat n = u * a;
        sfpi::vFloat den = u * a + sfpi::vConstFloatPrgm0;
        // x * n goes between den and approx_recip so neither waits.
        sfpi::vFloat xn = x * n;
        sfpi::vFloat r0 = sfpi::approx_recip(den);
        // One Newton step folded into the product: x n / d ~ (x n r0) (2 - d r0).
        sfpi::vFloat p = xn * r0;
        sfpi::vFloat e = sfpi::vConstFloatPrgm0 - den * r0;
        // x >= 8 gives x in bf16; above x = 88 u overflows. The compare fills the wait for e.
        sfpi::vFloat result = x;
        v_if(x < sat_hi) { result = p * e; }
        v_endif;
        result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

// calculate_mish for fp32 Dest, accurate mode, two rows at a time
// so each row's dependent SFPMADs fill the other's waits, each constant loaded once per row pair.
// exp(a) for a >= -88 is _sfpu_exp_fp32_accurate_ (Cody-Waite, degree-6 polynomial, c4..c2 in Prgm1..3)
// except its tail: tmp = a / ln2 + 1.5 * 2^23 holds j = round(a / ln2) in its low mantissa bits, so
// (bits(tmp) + 127) << 23 is the float 2^j (the 0x4B4 high bits shift out) and u = r * 2^j. That equals
// setexp(r, exexp(r) + j) wherever it is normal and flushes to 0 where its e < 1 check gives 0
// (j >= -127 for a >= -88).
template <int ITERATIONS>
inline void calculate_mish_fp32() {
    static_assert(ITERATIONS % 2 == 0);
#pragma GCC unroll 4
    for (int d = 0; d < ITERATIONS; d += 2) {
        sfpi::vFloat a0 = sfpi::max(sfpi::dst_reg[0], -88.0f);
        sfpi::vFloat a1 = sfpi::max(sfpi::dst_reg[1], -88.0f);
        // Each constant is loaded once per row pair (SFPLOADI) and used by both rows.
        const sfpi::vFloat log2e = 1.442695f;
        const sfpi::vFloat rnd = 12582912.0f;
        sfpi::vFloat t0 = a0 * log2e + rnd;
        sfpi::vFloat t1 = a1 * log2e + rnd;
        sfpi::vFloat s0 = sfpi::as<sfpi::vFloat>((sfpi::as<sfpi::vInt>(t0) + 127) << 23);
        sfpi::vFloat s1 = sfpi::as<sfpi::vFloat>((sfpi::as<sfpi::vInt>(t1) + 127) << 23);
        t0 = t0 - 12582912.0f;
        t1 = t1 - 12582912.0f;
        const sfpi::vFloat neg_ln2_hi = -6.93145752e-1f;
        sfpi::vFloat f0 = t0 * neg_ln2_hi + a0;
        sfpi::vFloat f1 = t1 * neg_ln2_hi + a1;
        const sfpi::vFloat neg_ln2_lo = -1.42860677e-6f;
        f0 = t0 * neg_ln2_lo + f0;
        f1 = t1 * neg_ln2_lo + f1;
        const sfpi::vFloat c6 = 1.37805939e-3f;
        const sfpi::vFloat c5 = 8.37312452e-3f;
        sfpi::vFloat r0 = c6 * f0 + c5;
        sfpi::vFloat r1 = c6 * f1 + c5;
        r0 = r0 * f0 + sfpi::vConstFloatPrgm1;
        r1 = r1 * f1 + sfpi::vConstFloatPrgm1;
        r0 = r0 * f0 + sfpi::vConstFloatPrgm2;
        r1 = r1 * f1 + sfpi::vConstFloatPrgm2;
        r0 = r0 * f0 + sfpi::vConstFloatPrgm3;
        r1 = r1 * f1 + sfpi::vConstFloatPrgm3;
        r0 = r0 * f0 + 1.0f;
        r1 = r1 * f1 + 1.0f;
        r0 = r0 * f0 + 1.0f;
        r1 = r1 * f1 + 1.0f;
        sfpi::vFloat u0 = r0 * s0;
        sfpi::vFloat u1 = r1 * s1;
        // d = (u + 1)^2 + 1, n = u (u + 2)
        sfpi::vFloat d0 = u0 + 1.0f;
        sfpi::vFloat d1 = u1 + 1.0f;
        d0 = d0 * d0 + 1.0f;
        d1 = d1 * d1 + 1.0f;
        sfpi::vFloat n0 = u0 + sfpi::vConstFloatPrgm0;
        sfpi::vFloat n1 = u1 + sfpi::vConstFloatPrgm0;
        n0 = u0 * n0;
        n1 = u1 * n1;
        sfpi::vFloat i0 = sfpi::approx_recip(d0);
        sfpi::vFloat i1 = sfpi::approx_recip(d1);
        sfpi::vFloat e0 = sfpi::vConstFloatPrgm0 - d0 * i0;
        sfpi::vFloat e1 = sfpi::vConstFloatPrgm0 - d1 * i1;
        i0 = i0 * e0;
        i1 = i1 * e1;
        e0 = sfpi::vConstFloatPrgm0 - d0 * i0;
        e1 = sfpi::vConstFloatPrgm0 - d1 * i1;
        i0 = i0 * e0;
        i1 = i1 * e1;
        n0 = n0 * i0;
        n1 = n1 * i1;
        // t = n / d below 0, 1 - 2 / d from 0, 1 from 8 (x * 1 = x exactly).
        const sfpi::vFloat sat_hi = 8.0f;
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        v_if(x0 >= 0.0f) {
            n0 = 1.0f - sfpi::vConstFloatPrgm0 * i0;
            v_and(x0 >= sat_hi);
            n0 = 1.0f;
        }
        v_endif;
        sfpi::vFloat x1 = sfpi::dst_reg[1];
        v_if(x1 >= 0.0f) {
            n1 = 1.0f - sfpi::vConstFloatPrgm0 * i1;
            v_and(x1 >= sat_hi);
            n1 = 1.0f;
        }
        v_endif;
        n0 = x0 * n0;
        n1 = x1 * n1;
        sfpi::dst_reg[0] = n0;
        sfpi::dst_reg[1] = n1;
        sfpi::dst_reg += 2;
    }
}

/**
 * Mish activation function:  mish(x) = x * tanh(softplus(x)) = x * tanh(log(1+exp(x)))
 *
 * With u = exp(x), n = u (u + 2) and d = (1 + u)^2 + 1 = n + 2:
 *
 *     tanh(softplus(x)) = n / d = 1 - 2 / d
 *
 *     x >= 0:  mish(x) = x * (1 - 2 / d)
 *     x <  0:  mish(x) = x * (n / d)
 * The x >= 0 form avoids cancellation for large x, where the reciprocal's error would be scaled by x.
 * The approximate and fp32 paths select the form by sign; the bf16 accurate path uses n / d. x >= 8 returns x.
 */
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void calculate_mish() {
    constexpr float SAT_HI = 8.0f;
    if constexpr (!is_fp32_dest_acc_en && !APPROXIMATION_MODE) {
        calculate_mish_bf16<ITERATIONS>();
        return;
    }
    if constexpr (is_fp32_dest_acc_en && !APPROXIMATION_MODE) {
        calculate_mish_fp32<ITERATIONS>();
        return;
    }

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];

        sfpi::vFloat u = _mish_exp_21f_<is_fp32_dest_acc_en>(x);
        sfpi::vFloat denom = u + 1.0f;
        denom = denom * denom + 1.0f;
        // n goes before approx_recip so it fills the wait after the last SFPMAD.
        sfpi::vFloat n = u * (u + sfpi::vConstFloatPrgm0);
        sfpi::vFloat inv_denom = sfpi::approx_recip(denom);
        sfpi::vFloat t = n * inv_denom;
        v_if(x >= 0.0f) { t = 1.0f - sfpi::vConstFloatPrgm0 * inv_denom; }
        v_endif;
        sfpi::vFloat result = x * t;
        v_if(x >= SAT_HI) { result = x; }
        v_endif;

        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en>
inline void mish_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    // 2.0 for u + 2, 1 - 2 / d and the Newton steps.
    sfpi::vConstFloatPrgm0 = 2.0f;
    if constexpr (is_fp32_dest_acc_en && !APPROXIMATION_MODE) {
        // calculate_mish_fp32 exp coefficients.
        sfpi::vConstFloatPrgm1 = 4.16695364e-2f;
        sfpi::vConstFloatPrgm2 = 1.66664720e-1f;
        sfpi::vConstFloatPrgm3 = 4.99999851e-1f;
    } else if constexpr (!is_fp32_dest_acc_en && !APPROXIMATION_MODE) {
        // calculate_mish_bf16 coefficients.
        sfpi::vConstFloatPrgm1 = MISH_EXP_C1;
        sfpi::vConstFloatPrgm2 = MISH_EXP_C2;
        sfpi::vConstFloatPrgm3 = MISH_EXP_C3;
    } else {
        // _mish_exp_21f_ coefficients.
        sfpi::vConstFloatPrgm1 = EXP_21F_BF16_C0;
        sfpi::vConstFloatPrgm2 = EXP_21F_BF16_C1;
        sfpi::vConstFloatPrgm3 = EXP_21F_BF16_C2;
    }
}

}  // namespace ckernel::sfpu

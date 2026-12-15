// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cmath_common.h"  // math::reset_counters, p_setrwc
#include "ckernel_sfpu_sigmoid.h"
#include "ckernel_sfpu_recip.h"

namespace ckernel::sfpu {

// silu(x) = x * sigmoid(x). Below x = -87.34, sigmoid(x) is smaller than the smallest normal float, so the SFPU
// flushes it to 0 and the plain product is 0. But x * sigmoid(x) is still a normal float until x = -91.9.
// We scale by a power of two so that no intermediate value leaves the normal range.
constexpr float SILU_SCALE_BELOW = -87.0f;
constexpr int SILU_FP32_SHIFT = 64;
constexpr float SILU_FP32_SCALE = __builtin_ldexpf(1.0f, -SILU_FP32_SHIFT);  // 2^-64
constexpr int SILU_BF16_SHIFT = 32;
constexpr float SILU_BF16_SCALE = __builtin_ldexpf(1.0f, -SILU_BF16_SHIFT);  // 2^-32

// The exp_21f polynomial for the bf16 arm. Its coefficients work on a mantissa integer, so this code rescales them
// for a fraction f in [0, 1): c1 times 2^23 and c2 times 2^46. See _silu_exp2_.
constexpr float SILU_C1F = EXP_21F_C1 * 8388608.0f;
constexpr float SILU_C2F = EXP_21F_C2 * 70368744177664.0f;

// Returns 2^(xlog2 - 127) for xlog2 in [0, 255). i = trunc(xlog2) is the biased exponent.
// f = xlog2 - i is the fractional part in [0, 1). The exp_21f polynomial of f gives the significand.
template <typename C0, typename C1, typename C2>
sfpi_inline sfpi::vFloat _silu_exp2_(sfpi::vFloat xlog2, C0 c0, C1 c1f, C2 c2f) {
    sfpi::vSMag16 i = sfpi::convert<sfpi::vSMag16>(xlog2, sfpi::RoundMode::Zero);
    sfpi::vFloat f = xlog2 - sfpi::convert<sfpi::vFloat>(i, sfpi::RoundMode::Nearest);
    sfpi::vFloat p = PolynomialEvaluator::eval(f, c0, c1f, c2f);
    return sfpi::setexp(p, sfpi::as<sfpi::vInt>(i));
}

// t = e^-|x| is in (0, 1] and does not overflow.
//   sigmoid(x) = 1 / (1 + t)   for x >= 0
//   sigmoid(x) = t / (1 + t)   for x < 0
//   silu(x) is x / (1 + t) for x >= 0 and (x * t) / (1 + t) for x < 0.
// tk = t * 2^32 is a normal float until |x| = 110. So x * t = (x * tk) * 2^-32 is a normal float
// wherever silu(x) is one and 0 elsewhere.
template <typename C0, typename C1, typename C2>
sfpi_inline sfpi::vFloat _sfpu_silu_bf16_(sfpi::vFloat x, C0 c0, C1 c1f, C2 c2f) {
    sfpi::vFloat na = sfpi::setsgn(x, 1);  // -|x|
    sfpi::vFloat xlog2 = na * sfpi::vConstFloatPrgm1 + (127.0f + SILU_BF16_SHIFT);
    sfpi::vFloat inv = SILU_BF16_SCALE;
    xlog2 = sfpi::max(xlog2, 0.0f);
    sfpi::vFloat tk = _silu_exp2_(xlog2, c0, c1f, c2f);
    sfpi::vFloat d = tk * inv + 1.0f;  // 1 + t, in [1, 2]
    sfpi::vFloat y = sfpi::approx_recip(d);
    sfpi::vFloat nr = sfpi::vConstFloatPrgm0 - d * y;  // 2 - d * y: one Newton step
    // the numerator: x for x >= 0 and x * t for x < 0 (in place)
    v_if(x < 0.0f) { x = (x * tk) * inv; }
    v_endif;
    return (x * y) * nr;
}

// s = 2^-64 below x = -87.0 and 1 above it.
//   silu(x) = (x * s) / (e^-x * s + s)
// e^-x overflows fp32 below x = -88.72. So we compute e^-x * s.
template <typename H, typename P0, typename P1>
sfpi_inline sfpi::vFloat _sfpu_silu_fp32_(sfpi::vFloat x, H neg_ln2_hi, P0 p0, P1 p1) {
    sfpi::vFloat s = 1.0f;
    v_if(x < SILU_SCALE_BELOW) { s = SILU_FP32_SCALE; }
    v_endif;
    sfpi::vFloat exp_neg_x =
        _sfpu_exp_fp32_accurate_<false /*unsafe*/>(-x, sfpi::vConstFloatPrgm1, neg_ln2_hi, p0, p1, s);
    sfpi::vFloat denominator = exp_neg_x + s;  // (1 + e^-x) * s
    sfpi::vFloat y = sfpi::approx_recip(denominator);
    sfpi::vFloat xs = x * s;
    sfpi::vFloat t = denominator * y - sfpi::vConstFloatPrgm0;
    sfpi::vFloat y1 = y * -t - 0.0f;
    v_if(t < 0) {
        t = denominator * y1 - sfpi::vConstFloatPrgm0;
        y = y1 * -t - 0.0f;
    }
    v_endif;
    return xs * y;
}

template <bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_silu() {
    // Each arm loads its exp constants once, before the loop, and keeps them in LRegs (see _sfpu_sigmoid_prgm_).
    // 1/ln2 is Prgm1 from silu_init. The bf16 arm keeps its three polynomial coefficients. The fp32 arm keeps
    // one constant, neg_ln2_hi because x and s stay live across the exp.
    // p0 and p1 stay literals in each row, because sfpi runs out of LRegs when it hoists two constants.
    HoistedIf<!is_fp32_dest_acc_en> c0 = EXP_21F_C0, c1 = SILU_C1F, c2 = SILU_C2F;
    HoistedIf<is_fp32_dest_acc_en> neg_ln2_hi = EXP_FP32_NEG_LN2_HI;
    constexpr float p0 = EXP_FP32_P0;
    constexpr float p1 = EXP_FP32_P1;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];

        sfpi::vFloat result;
        if constexpr (is_fp32_dest_acc_en) {
            result = _sfpu_silu_fp32_(x, neg_ln2_hi, p0, p1);
        } else {
            // Round to bfloat16 if not in fp32 accumulation mode
            result = sfpi::convert<sfpi::vFloat16b>(_sfpu_silu_bf16_(x, c0, c1, c2), sfpi::RoundMode::Nearest);
        }

        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE>
inline void silu_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    // calculate_silu uses the non-approx sigmoid path, so we must use non-approx sigmoid_init: it programs
    // Prgm0 = 2.0f for the reciprocal and Prgm1 = 1/ln2 for the exp.
    sigmoid_init<false>();
}

}  // namespace ckernel::sfpu

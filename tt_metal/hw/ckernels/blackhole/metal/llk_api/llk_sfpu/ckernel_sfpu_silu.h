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
constexpr int SILU_FP32_SHIFT = 64;
constexpr float SILU_FP32_UNSCALE = __builtin_ldexpf(1.0f, -SILU_FP32_SHIFT);  // 2^-64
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

// fp32 arm. Let t = e^-|x|. It is in (0, 1] and never overflows. Then
//   silu(x) = x / (1 + t)         for x >= 0
//   silu(x) = (x * t) / (1 + t)   for x < 0
//
// Below x = -87.34 the value t is smaller than the smallest normal float and the SFPU flushes it to 0. The product
// x * t is still normal until x = -91.9. To keep it, the kernel holds tk = t * 2^64 and removes the 2^64 after
// the multiplication by x. The steps are:
//   1. tk comes from the same Cody-Waite reduction and polynomial as _sfpu_exp_fp32_accurate_. The 2^64 is added
//      to the exponent in the last step.
//   2. tk is a normal float while |x| < 131.7. Beyond that, its exponent field would wrap around, for which the
//      actual result is a subnormal. So tk is set to 0 and it also covers +/-inf.
//   3. For x >= 0 the result is x * (1 / d). For x < 0 it is (x * tk) * (2^-64 / d). Both factors are normal
//      floats. The factor 2^-64 is a power of two and scales exactly. A subnormal product is flushed to 0.
template <typename H, typename L, typename P1, typename C2, typename C3, typename C4>
sfpi_inline sfpi::vFloat _silu_exp_neg_scaled_fp32_(
    sfpi::vFloat na, H neg_ln2_hi, L neg_ln2_lo, P1 p1, C2 c2, C3 c3, C4 c4) {
    // j = round(na / ln2)
    // f = na - j * ln2
    sfpi::vFloat j = sfpi::vConstFloatPrgm1 * na;
    sfpi::vFloat r = EXP_FP32_P0;
    sfpi::vSMag16 sm = sfpi::convert<sfpi::vSMag16>(j, sfpi::RoundMode::Nearest);
    j = sfpi::convert<sfpi::vFloat>(sm, sfpi::RoundMode::Nearest);
    sfpi::vFloat f = j * neg_ln2_hi + na;
    f = j * neg_ln2_lo + f;

    // exp(f) on [-ln2/2, ln2/2]
    r = r * f + p1;
    r = r * f + c2;
    r = r * f + c3;
    r = r * f + c4;
    sfpi::vInt i = sfpi::abs(sfpi::as<sfpi::vInt>(sm));
    sfpi::vFloat y = r * f + 1.0f;
    i = sfpi::as<sfpi::vInt>(sfpi::copysgn(sfpi::as<sfpi::vFloat>(i), j));
    r = y * f + 1.0f;

    // tk = 2^(j + 64) * exp(f)
    sfpi::vInt e = sfpi::exexp(r, sfpi::ExponentMode::Biased) + i + SILU_FP32_SHIFT;
    sfpi::vFloat tk = sfpi::setexp(r, e);
    v_if(i < -160) { tk = 0.0f; }
    v_endif;
    return tk;
}

template <typename H, typename L, typename P1, typename C2, typename C3, typename C4>
sfpi_inline sfpi::vFloat _sfpu_silu_fp32_(sfpi::vFloat x, H neg_ln2_hi, L neg_ln2_lo, P1 p1, C2 c2, C3 c3, C4 c4) {
    sfpi::vFloat tk = _silu_exp_neg_scaled_fp32_(sfpi::setsgn(x, 1), neg_ln2_hi, neg_ln2_lo, p1, c2, c3, c4);

    sfpi::vFloat inv = SILU_FP32_UNSCALE;
    sfpi::vFloat d = tk * inv + 1.0f;  // 1 + t, in [1, 2]
    sfpi::vFloat y = sfpi::approx_recip(d);
    sfpi::vFloat e1 = 1.0f - d * y;
    y = y * e1 + y;
    e1 = 1.0f - d * y;
    y = y * e1 + y;

    // Read x again here. Keeping it alive in an LReg causes register spill.
    x = sfpi::dst_reg[0];
    v_if(x < 0.0f) {
        x = x * tk;
        y = y * inv;
    }
    v_endif;
    return x * y;
}

template <bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_silu() {
    // Each arm loads its constants once, before the loop, and keeps them in LRegs (see _sfpu_sigmoid_prgm_).
    // 1/ln2 is Prgm1 from silu_init. The bf16 arm keeps its three polynomial coefficients. The fp32 arm keeps
    // three of its constants. sfpi has eight LRegs and does not spill. A fourth constant makes the compile fail.
    // Prgm2 is not an option: the MoE gate kernels rely on it surviving across silu calls.
    HoistedIf<!is_fp32_dest_acc_en> c0 = EXP_21F_C0, c1 = SILU_C1F, c2 = SILU_C2F;
    HoistedIf<is_fp32_dest_acc_en> neg_ln2_hi = EXP_FP32_NEG_LN2_HI, neg_ln2_lo = -1.42860677e-6f, p1 = EXP_FP32_P1;
    constexpr float c2_fp32 = 4.16695364e-2f;  // 0x1.555b5ap-5
    constexpr float c3_fp32 = 1.66664720e-1f;  // 0x1.555450p-3
    constexpr float c4_fp32 = 4.99999851e-1f;  // 0x1.fffff6p-2
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];

        sfpi::vFloat result;
        if constexpr (is_fp32_dest_acc_en) {
            result = _sfpu_silu_fp32_(x, neg_ln2_hi, neg_ln2_lo, p1, c2_fp32, c3_fp32, c4_fp32);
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

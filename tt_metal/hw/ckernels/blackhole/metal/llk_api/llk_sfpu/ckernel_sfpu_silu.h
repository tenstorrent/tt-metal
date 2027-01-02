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
// The fp32 arm scales by 2^49 and its clamp value is -122.
constexpr int SILU_FP32_SHIFT = 49;
constexpr float SILU_FP32_UNSCALE = __builtin_ldexpf(1.0f, -SILU_FP32_SHIFT);  // 2^-49
constexpr float SILU_FP32_ONE_K = __builtin_ldexpf(1.0f, SILU_FP32_SHIFT);     // 2^49, 1.0 at the scale of tk
constexpr float SILU_FP32_CLAMP = -122.0f;

static_assert(
    SILU_FP32_CLAMP * EXP_FP32_LOG2E + SILU_FP32_SHIFT + 127 > -0.5f &&
        SILU_FP32_CLAMP * EXP_FP32_LOG2E + SILU_FP32_SHIFT + 127 < 0.5f,
    "P must be 0 at the clamp");

constexpr int SILU_BF16_SHIFT = 32;
constexpr float SILU_BF16_SCALE = __builtin_ldexpf(1.0f, -SILU_BF16_SHIFT);  // 2^-32
constexpr float SILU_BF16_ONE_K = __builtin_ldexpf(1.0f, SILU_BF16_SHIFT);   // 2^32, 1.0 at the scale of tk

// The exp_21f polynomial for the bf16 arm. Its coefficients work on a mantissa integer, so this code rescales them
// for a fraction f in [0, 1): c1 times 2^23 and c2 times 2^46. See _silu_exp2_.
constexpr float SILU_C1F = EXP_21F_C1 * 8388608.0f;
constexpr float SILU_C2F = EXP_21F_C2 * 70368744177664.0f;

// Returns 2^(xlog2 - 127) for xlog2 in [0, 255). i = trunc(xlog2) is the biased exponent.
// f = xlog2 - i is the fractional part in [0, 1). A polynomial of f gives the significand. It takes the
// coefficients c0, c1f, c2f and any further ones in ascending order. p must stay in [1, 2) for setexp.
template <typename C0, typename C1, typename C2, typename... Cn>
sfpi_inline sfpi::vFloat _silu_exp2_(sfpi::vFloat xlog2, C0 c0, C1 c1f, C2 c2f, Cn... cn) {
    sfpi::vSMag16 i = sfpi::convert<sfpi::vSMag16>(xlog2, sfpi::RoundMode::Zero);
    sfpi::vFloat f = xlog2 - sfpi::convert<sfpi::vFloat>(i, sfpi::RoundMode::Nearest);
    sfpi::vFloat p = PolynomialEvaluator::eval(f, c0, c1f, c2f, cn...);
    return sfpi::setexp(p, sfpi::as<sfpi::vInt>(i));
}

// t = e^-|x| is in (0, 1] and does not overflow.
//   sigmoid(x) = 1 / (1 + t)   for x >= 0
//   sigmoid(x) = t / (1 + t)   for x < 0
//   silu(x) is x / (1 + t) for x >= 0 and (x * t) / (1 + t) for x < 0.
// tk = t * 2^32 is a normal float until |x| = 109.5. So x * t = (x * tk) * 2^-32 is a normal float
// wherever silu(x) is one and 0 elsewhere.
//
// scaled = true returns silu(x) * 2^32 and leaves the 2^-32 to the caller. For x >= 0, the numerator is
// x * 2^32, so every lane carries the same scale. A caller that multiplies by a factor before it removes the
// scale keeps a result that is normal even when silu(x) alone is subnormal.
template <bool scaled = false, typename C0, typename C1, typename C2, typename... Cn>
sfpi_inline sfpi::vFloat _sfpu_silu_bf16_(sfpi::vFloat x, C0 c0, C1 c1f, C2 c2f, Cn... cn) {
    sfpi::vFloat na = sfpi::setsgn(x, 1 /*sgn*/);  // -|x|
    sfpi::vFloat xlog2 = na * sfpi::vConstFloatPrgm1 + (127.0f + SILU_BF16_SHIFT);
    sfpi::vFloat inv = SILU_BF16_SCALE;
    xlog2 = sfpi::max(xlog2, 0.0f);
    sfpi::vFloat tk = _silu_exp2_(xlog2, c0, c1f, c2f, cn...);
    sfpi::vFloat d = tk * inv + 1.0f;  // 1 + t, in [1, 2]
    sfpi::vFloat y = sfpi::approx_recip(d);
    sfpi::vFloat nr = sfpi::vConstFloatPrgm0 - d * y;  // 2 - d * y: one Newton step
    if constexpr (scaled) {
        v_if(x >= 0.0f) { tk = SILU_BF16_ONE_K; }
        v_endif;
        x = x * tk;
    } else {
        v_if(x < 0.0f) {
            x = x * tk;
            x = x * inv;
        }
        v_endif;
    }
    return (x * y) * nr;
}

// t = e^-|x| is in (0, 1] and does not overflow.
//   silu(x) = x / (1 + t)         for x >= 0
//   silu(x) = (x * t) / (1 + t)   for x < 0
//
// Below x = -87.34 the value t is smaller than the smallest normal float and the SFPU flushes it to 0. The product
// x * t is still normal until x = -91.9. To keep it, the kernel works with tk = t * 2^49 and removes the 2^49 after
// the multiplication by x. The steps are:
//   1. -|x| is clamped at -122. For |x| > 122, j = round(-122/ln2) = -176 (j is defined in step 2). Reduction stays
//      valid (f is tiny).
//   2. j = round(-|x|/ln2) and
//      f = -|x| - j * ln2 (Cody-Waite)
//      The polynomial r = exp(f) is the same as in _sfpu_exp_fp32_accurate_.
//   3. tk = r * P where P = 2^(j + 49)
//      P is built from its exponent field j + 176, which is 0 when j = -176. When |x| > 122, tk = 0.
//      So -inf gives x * tk = -inf * 0 = NaN and +inf gives denominator d = 1 + t = 1.
//      For x >= -91.9 (j >= -133) the field is at least 43 and P is a normal float.
//   4. t = r * Q where Q = P * 2^-49 = 2^j.
//      When 2^j is subnormal, Q flushes to 0 and d = 1 + t = 1.
//   5. For x < 0, the numerator is (x * tk) * 2^-49.
//      x * tk is 2^49 times larger than x * t, so it is a normal float. If x * tk is subnormal, the result flushes to
//      0.
//   6. 1/d is approx_recip(d) followed by two Newton steps y = y * (2 - d * y). The step y = y + y * (1 - d * y)
//      is a little more accurate on average. But it rounds x = 5.9375 to a bf16 value, which is one step off,
//      and that fails the 0 ULP budget of Silu Float16_b -> Float16_b in sfpu_accuracy_budget_bh.yaml.
//      accurate_recip selects that more accurate form. calculate_clamped_silu_glu uses it.
//
// scaled = true skips the multiplication by 2^-49 in step 5 and returns silu(x) * 2^49. For x >= 0, the numerator is
// x * 2^49.
//
// The order of the statements is deliberate. The compiler emits instructions as in the order below.
// A multiply-add does not have its result ready on the next cycle. If the next instruction uses that result,
// the SFPU stalls for one cycle. Since the polynomial is a chain of multiply-adds, each uses the result of
// the one before. Computing P and Q does not use those results. So they are placed between multiply-adds.
// Moving them makes the kernel slower.
template <bool accurate_recip = false, bool scaled = false, typename H, typename L, typename P1>
sfpi_inline sfpi::vFloat _sfpu_silu_fp32_(sfpi::vFloat x, H neg_ln2_hi, L neg_ln2_lo, P1 p1) {
    sfpi::vFloat na = sfpi::setsgn(x, 1 /*sgn*/);
    sfpi::vFloat nc = sfpi::max(na, SILU_FP32_CLAMP);
    sfpi::vFloat j = sfpi::vConstFloatPrgm1 * nc;
    sfpi::vFloat r = EXP_FP32_P0;
    sfpi::vSMag16 sm = sfpi::convert<sfpi::vSMag16>(j, sfpi::RoundMode::Nearest);
    j = sfpi::convert<sfpi::vFloat>(sm, sfpi::RoundMode::Nearest);
    sfpi::vFloat f = j * neg_ln2_hi + nc;
    // sm is sign-magnitude. abs and copysgn turn it into a two's complement integer.
    sfpi::vInt i = sfpi::abs(sfpi::as<sfpi::vInt>(sm));
    f = j * neg_ln2_lo + f;
    i = sfpi::as<sfpi::vInt>(sfpi::copysgn(sfpi::as<sfpi::vFloat>(i), j));
    sfpi::vInt e = i + (SILU_FP32_SHIFT + 127);
    r = r * f + p1;
    r = r * f + EXP_FP32_C2;
    r = r * f + EXP_FP32_C3;
    r = r * f + EXP_FP32_C4;
    sfpi::vFloat p = sfpi::setexp(sfpi::vFloat(1.0f), e);
    r = r * f + 1.0f;
    sfpi::vFloat q = p * SILU_FP32_UNSCALE;
    r = r * f + 1.0f;
    sfpi::vFloat d = r * q + 1.0f;  // 1 + t
    sfpi::vFloat tk = r * p;

    sfpi::vFloat n = x;
    sfpi::vFloat y = sfpi::approx_recip(d);
    sfpi::vFloat c;
    if constexpr (accurate_recip) {
        c = 1.0f - d * y;
    } else {
        c = d * y - sfpi::vConstFloatPrgm0;  // d * y - 2
    }
    if constexpr (scaled) {
        v_if(n >= 0.0f) { tk = SILU_FP32_ONE_K; }
        v_endif;
        n = n * tk;
    } else {
        v_if(n < 0.0f) {
            n = n * tk;
            n = n * SILU_FP32_UNSCALE;
        }
        v_endif;
    }
    if constexpr (accurate_recip) {
        y = y * c + y;
        c = 1.0f - d * y;
        y = y * c + y;
    } else {
        y = y * -c;
        c = d * y - sfpi::vConstFloatPrgm0;
        y = y * -c;
    }
    return n * y;
}

template <bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_silu() {
    // Each arm loads its constants once, before the loop, and keeps them in LRegs.
    // 1/ln2 is Prgm1 from silu_init. The bf16 arm keeps its three polynomial coefficients. The fp32 arm keeps
    // three of its constants. sfpi has eight LRegs and does not spill. A fourth constant makes the compile fail.
    // Prgm2 is not an option. The MoE gate topk kernels write LREG14 = Prgm2 between silu_init and the call to
    // calculate_silu. A constant that silu_init puts there would be overwritten.
    HoistedIf<!is_fp32_dest_acc_en> c0 = EXP_21F_C0, c1 = SILU_C1F, c2 = SILU_C2F;
    HoistedIf<is_fp32_dest_acc_en> neg_ln2_hi = EXP_FP32_NEG_LN2_HI, neg_ln2_lo = EXP_FP32_NEG_LN2_LO, p1 = EXP_FP32_P1;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];

        sfpi::vFloat result;
        if constexpr (is_fp32_dest_acc_en) {
            result = _sfpu_silu_fp32_(x, neg_ln2_hi, neg_ln2_lo, p1);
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
    // calculate_silu reads Prgm1 = 1/ln2 and Prgm0 = 2.0f in both arms, so we must use non-approx sigmoid_init.
    sigmoid_init<false>();
}

}  // namespace ckernel::sfpu

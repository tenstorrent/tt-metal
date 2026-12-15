// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <limits>
#include <type_traits>

#include "ckernel.h"
#include "ckernel_ops.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_srcs.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "llk_assert.h"
#include "llk_math_eltwise_unary_sfpu_init.h"
#include "sfpi.h"
#include "ckernel_sfpu_operand.h"
// After sfpi.h: the Blackhole 21f helpers below use PolynomialEvaluator.
#include "ckernel_sfpu_polyval.h"

namespace ckernel {
namespace sfpu {

// Round-to-nearest-even of a float to its integer value, returning both the rounded float (result)
// and the integer (k_int). Uses the Hacker's Delight 2^23 + 2^22 trick: adding that constant forces
// the fractional bits out, and differencing the raw bit patterns recovers the integer. Only uses
// add/sub plus a bit reinterpret, so it is portable to Quasar (unlike the sign-magnitude round the
// Blackhole kernel interleaves). Valid for |z| < 2^22, which covers exp's reduced argument.
sfpi_inline sfpi::vFloat _sfpu_round_to_nearest_int32_(sfpi::vFloat z, sfpi::vInt& k_int) {
    const sfpi::vFloat c231 = 12582912.0f;  // 2^23 + 2^22
    sfpi::vFloat tmp = z + c231;
    k_int = sfpi::as<sfpi::vInt>(tmp) - sfpi::as<sfpi::vInt>(c231);
    return tmp - c231;
}

/*
 * Branch-free float->int32 conversion for the 21f exp construction, taken from the Blackhole kernel of
 * the same name. Requires 0 <= val < 128.0f and assumes val was already divided by 2^23, so the result
 * is scaled by 2^23 (otherwise the shift would have to be exp - 23).
 *
 * Safe on Quasar: the exponent is non-negative over that range, so the shift amount reads the same in
 * sign-magnitude and two's complement.
 */
sfpi_inline sfpi::vInt _float_to_int32_for_exp_21f_(sfpi::vFloat val) {
    sfpi::vInt exp = sfpi::exexp(val);
    sfpi::vInt man =
        sfpi::exman(val, sfpi::MantissaMode::ImplicitOne);  // get mantissa with implicit bit (man in [1; 2])
    man = sfpi::shft(man, exp, sfpi::ShiftMode::Logical);
    return man;
}

// The Blackhole 21f bf16 exp helpers, carried over verbatim for the ported kernels that call them (i1,
// situ_glu). _float_to_int32_for_exp_21f_ above is the Quasar-safe version they rely on.
/*
 * Unsafe core of BF16 21f exp: skips the xlog2 clamp present in
 * _sfpu_exp_21f_bf16_. The caller MUST ensure `val * (1/ln2) + 127`
 * stays in [0, 256) (roughly val ∈ [-88.0, 88.7]) — otherwise the
 * implicit float→int conversion in _float_to_int32_for_exp_21f_ can
 * wrap and produce garbage.
 *
 * Use this variant when the caller has already clamped its input (e.g. i1's
 * asymptotic path operates on |x| ∈ [10, 88.5]).
 *
 * The overload taking c0, c1 and c2 is for a caller that evaluates it once per element
 * (e.g. logaddexp): it can load the fractional-part coefficients once, before its loop.
 * Each is a full fp32 value, two SFPLOADIs, which the one-argument form reloads on every
 * call. Pass EXP_21F_BF16_C0..C2, each as a float or as a vFloat already holding it: like
 * PolynomialEvaluator::eval, the overload takes either, so the one-argument form, which
 * passes floats, compiles exactly as it did before.
 *
 * @param val The input value, must be in the safe range described above.
 * @return sfpi::vFloat Result of exp(val), 21-bit accuracy (~3 FP32 ULP).
 */
constexpr float EXP_21F_BF16_C0 = 1.0017248f;
constexpr float EXP_21F_BF16_C1 = 7.839635491371155e-08f;
constexpr float EXP_21F_BF16_C2 = 4.791750143340323e-15f;

template <bool is_fp32_dest_acc_en, typename C0, typename C1, typename C2>
sfpi_inline sfpi::vFloat _sfpu_exp_21f_bf16_unsafe_(sfpi::vFloat val, C0 c0, C1 c1, C2 c2) {
    constexpr float ONE_LN2 = 1.4426950216293334961f;
    sfpi::vFloat xlog2 = (val * ONE_LN2 + 127.f);

    sfpi::vFloat z = sfpi::as<sfpi::vFloat>(_float_to_int32_for_exp_21f_(xlog2));

    sfpi::vInt exponential_part =
        sfpi::exexp(z, sfpi::ExponentMode::Biased);  // Extract exponent ( = 2**(integer part of val/ln2))
    sfpi::vMag fractional_part = sfpi::exman(z);     // Extract mantissa ( = leftover part, in [0; 1])

    sfpi::vFloat frac = sfpi::convert<sfpi::vFloat>(fractional_part, sfpi::RoundMode::Nearest);

    // To refine approximation of 2**(x_f), we use an approximation of 2**x on [0; 2^23]
    // This uses a 2nd degree polynomial adjustment of the fractional part
    frac = PolynomialEvaluator::eval(frac, c0, c1, c2);

    // Recombined exponent and mantissa: this is equivalent to 2**(x_i) * 2**(x_f)
    sfpi::vFloat y = sfpi::setexp(frac, exponential_part);

    if constexpr (!is_fp32_dest_acc_en) {
        // LRegs work on float32 data. If DST is bfloat16 then SFPSTORE will truncate it.
        // This can reduce accuracy: for instance, 9**2 = 80.8 gets round to 80.5
        // rather than 81 (which would have been correct).
        // To avoid this issue, we explicitly convert to bfloat16 using round-to-nearest.
        y = sfpi::convert<sfpi::vFloat16b>(y, sfpi::RoundMode::Nearest);
    }

    return y;
}

template <bool is_fp32_dest_acc_en>
sfpi_inline sfpi::vFloat _sfpu_exp_21f_bf16_unsafe_(sfpi::vFloat val) {
    return _sfpu_exp_21f_bf16_unsafe_<is_fp32_dest_acc_en>(val, EXP_21F_BF16_C0, EXP_21F_BF16_C1, EXP_21F_BF16_C2);
}

/*
 * This function implements the exponential function using a polynomial approximation algorithm
 * based on "Simple Multiple Precision Algorithms for Exponential Functions [Tips & Tricks]"
 * by Moroz et al. 2022 (https://doi.org/10.1109/MSP.2022.3157460).
 * More specifically, it is the implementation of the `exp_21f` algorithm described in Section 5
 *
 * @param val The input value (sfpi::vFloat vector), can be any floating point number
 *
 * @return sfpi::vFloat Result of exp(val)
 *
 * @see Moroz et al. 2022 - "Simple Multiple Precision Algorithms for Exponential Functions"
 *      ( https://doi.org/10.1109/MSP.2022.3157460 )
 */
template <bool is_fp32_dest_acc_en>
sfpi_inline sfpi::vFloat _sfpu_exp_21f_bf16_(sfpi::vFloat val) {
    // This function computes exp(x) by leveraging mathematic properties of exp(x):
    // That is, exp(x) = 2**(x / ln2) = 2**(x_i) * 2**(x_f) where
    // - z_i = trunc(x / ln2) (integer part)
    // - z_f = x/ln2 - trunc(x/ln2) (fractional part)
    //
    // The paper relies on the following formula (c.f. Section 2 and 3 of paper):
    // z = (bias + x * factor * N_m); where:
    // factor = log(2) * 2^23
    // bias = 127 * 2^23
    // Fundamentally, the formula in the paper computes
    // z = val * log(2) * 2^23 + 127 * 2^23
    // This formula prepares for the computation of exp(x) = 2^(x/log(2))
    //
    // In our case, we will let the multiplication by 2^23 be done implicitly in _float_to_int32_exp21f_ function
    constexpr float ONE_LN2 = 1.4426950216293334961f;
    sfpi::vFloat xlog2 = (val * ONE_LN2 + 127.f);

    // Intermediary values can overflow in xlog2 is outside of [0, 256[ which leads to invalid results instead of 0
    // (when input < -88.5) and +inf (when input > 88.5)
    // To avoid this, we clamp xlog2 to [0, 255]
    // (thresholds values are rounded to bf16, as it does not change result but only requires one SFPLOADI vs. two)
    xlog2 = sfpi::clamp(xlog2, 0.0f, 255.0f);

    sfpi::vFloat z = sfpi::as<sfpi::vFloat>(_float_to_int32_for_exp_21f_(xlog2));

    sfpi::vInt exponential_part =
        exexp(z, sfpi::ExponentMode::Biased);     // Extract exponent ( = 2**(integer part of val/ln2))
    sfpi::vMag fractional_part = sfpi::exman(z);  // Extract mantissa ( = leftover part, in [0; 1])

    sfpi::vFloat frac = sfpi::convert<sfpi::vFloat>(fractional_part, sfpi::RoundMode::Nearest);

    // To refine approximation of 2**(x_f), we use an approximation of 2**x on [0; 2^23]
    // This uses a 2nd degree polynomial adjustment of the fractional part
    frac = PolynomialEvaluator::eval(frac, 1.0017248f, 7.839635491371155e-08f, 4.791750143340323e-15f);

    // Recombined exponent and mantissa: this is equivalent to 2**(x_i) * 2**(x_f)
    sfpi::vFloat y = sfpi::setexp(frac, exponential_part);
    // Quasar: saturated inputs leave exponent field 255 under a nonzero mantissa, i.e. a NaN rather than
    // +inf. Blackhole's final bf16 rounding (SFPSTOCHRND) turns that NaN into +inf; Quasar's SFP_STOCH_RND
    // keeps the NaN, so saturate explicitly.
    v_if(exponential_part >= 255) { y = std::numeric_limits<float>::infinity(); }
    v_endif;

    if constexpr (!is_fp32_dest_acc_en) {
        // LRegs work on float32 data. If DST is bfloat16 then SFPSTORE will truncate it.
        // This can reduce accuracy: for instance, 9**2 = 80.8 gets round to 80.5
        // rather than 81 (which would have been correct).
        // To avoid this issue, we explicitly convert to bfloat16 using round-to-nearest.
        y = sfpi::convert<sfpi::vFloat16b>(y, sfpi::RoundMode::Nearest);
    }

    return y;
}

/*
 * The _sfpu_exp_fp32_accurate_ code is derived from code by Norbert Juffa.
 *
 * Copyright (c) 2015-2021, Norbert Juffa
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 * "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 * LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
 * A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
 * HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
 * SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
 * LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
 * DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
 * THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
constexpr float EXP_FP32_LOG2E = 1.442695f;
constexpr float EXP_FP32_NEG_LN2_HI = -6.93145752e-1f;
constexpr float EXP_FP32_NEG_LN2_LO = -1.42860677e-6f;
// exp(f) on [-ln2/2, ln2/2]: degree-6 minimax polynomial, coefficients of f^6 down to f^2; f^1 and f^0 are 1.
constexpr float EXP_FP32_COEFFS[] = {
    1.37805939e-3f,
    8.37312452e-3f,  // 0x1.125edcp-7
    4.16695364e-2f,  // 0x1.555b5ap-5
    1.66664720e-1f,  // 0x1.555450p-3
    4.99999851e-1f,  // 0x1.fffff6p-2
};

// Non-finite behaviour of this path:
//   +-NaN -> NaN    +Inf -> +Inf    -Inf -> 0
// unsafe = true drops the overflow/underflow guards, as the Blackhole template of the same name does;
// only for callers that already bound the argument inside exp's finite range.
//
// base_two = true computes 2^a instead of e^a. The reduction is then exact: j = round(a) and
// a - j are both representable, so the only rounding before the polynomial is one multiply by
// ln 2 on |a - j| <= 1/2. Passing a * ln2 to the base-e form instead rounds the argument,
// and that relative error grows into the result in proportion to |a| (tens of ULP near 2^-126).
template <bool unsafe = false, bool base_two = false>
sfpi_inline sfpi::vFloat _sfpu_exp_fp32_accurate_(sfpi::vFloat a) {
    sfpi::vInt i;
    sfpi::vFloat f, r, j;

    r = EXP_FP32_COEFFS[0];
    if constexpr (base_two) {
        // j = round(a) and i = the same value as an integer, f = (a - j) * ln2.
        j = _sfpu_round_to_nearest_int32_(a, i);
        f = (a - j) * 6.93147182e-1f;
    } else {
        // j = round(a / ln2) (as a float) and i = the same value as an integer.
        j = _sfpu_round_to_nearest_int32_(EXP_FP32_LOG2E * a, i);

        // f = a - j*ln2 (two-part Cody-Waite).
        f = j * EXP_FP32_NEG_LN2_HI + a;
        f = j * EXP_FP32_NEG_LN2_LO + f;
    }

    // r = exp(f) in Horner form.
    r = r * f + EXP_FP32_COEFFS[1];
    r = r * f + EXP_FP32_COEFFS[2];
    r = r * f + EXP_FP32_COEFFS[3];
    r = r * f + EXP_FP32_COEFFS[4];
    r = r * f + 1.0f;
    r = r * f + 1.0f;

    // exp(a) = 2^i * exp(f) (2^a = 2^i * exp(f) for base_two), applied via the result's biased
    // exponent e. The legal IEEE-754 range is 1..254, and i pushes e outside it for |a| beyond ~88
    // (~127 for base_two). Writing (i + 127) << 23 directly would wrap into the sign bit there --
    // Quasar's integer adder is 32-bit two's complement and SHFT discards the high bits
    // (Quasar/Trinity SFPU MAS), so base-e a = -100 yields i + 127 = -17 -> 0xF7800000 = -2^112
    // rather than ~0 (base_two wraps the same way from a ~ -128). Nothing routes large-magnitude
    // inputs away from this path (calculate_exponential selects purely on EN_32BIT_DEST /
    // APPROXIMATION_MODE).
    //
    // Seed y with the overflow result unpredicated, as the Blackhole source does, and take the
    // exponent path only when e is in range. Seeding from a (not from the polynomial, which in
    // base e is NaN for a = +-Inf because f = j*-ln2 + a is -Inf + Inf) keeps exp(+Inf) = +Inf in
    // either mode.
    //
    // NB: the earlier Quasar port bug was elsewhere -- the Blackhole kernel's sign-magnitude
    // rounding (abs(as<vInt>(convert<vSMag16>(x))) + copysgn feeding a two's-complement add),
    // which relies on Blackhole's integer-format behaviour. _sfpu_round_to_nearest_int32_ above
    // replaces that.
    sfpi::vInt e = sfpi::exexp(r, sfpi::ExponentMode::Biased) + i;
    if constexpr (unsafe) {
        return sfpi::setexp(r, e);
    }
    sfpi::vFloat y = a * std::numeric_limits<float>::infinity();
    v_if(e < 255) {
        y = sfpi::setexp(r, e);
        v_if(e < 1) { y = 0.0f; }  // underflow, incl. subnormals
        v_endif;
    }
    v_endif;
    return y;
}

sfpi_inline sfpi::vFloat _sfpu_exp_fp32_accurate_unsafe_(sfpi::vFloat x) { return _sfpu_exp_fp32_accurate_<true>(x); }

// 2^x with the overflow/underflow guards of the base-e form, for x that is not NaN. The only caller,
// logaddexp2, zeroes NaN gaps first.
sfpi_inline sfpi::vFloat _sfpu_exp_fp32_accurate_base2_(sfpi::vFloat x) {
    return _sfpu_exp_fp32_accurate_</*unsafe=*/false, /*base_two=*/true>(x);
}

template <bool is_fp32_dest_acc_en>
sfpi_inline sfpi::vFloat _sfpu_exp_accurate_(sfpi::vFloat val);

// is_fp32_dest_acc_en == false
template <>
sfpi_inline sfpi::vFloat _sfpu_exp_accurate_<false>(sfpi::vFloat val) {
    return _sfpu_exp_21f_bf16_<false>(val);
}

// is_fp32_dest_acc_en == true
template <>
sfpi_inline sfpi::vFloat _sfpu_exp_accurate_<true>(sfpi::vFloat val) {
    return _sfpu_exp_fp32_accurate_(val);
}

struct ExpHwLut {
    using value_type = sfpi::vFloat;
    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat x) { return sfpi::approx_exp(x); }
};

struct ExpFp32Accurate {
    using value_type = sfpi::vFloat;
    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat x) { return _sfpu_exp_fp32_accurate_(x); }
};

// The fp32-accurate path runs only for a 32-bit result without APPROXIMATION_MODE; everything else is the LUT.
template <bool APPROXIMATION_MODE, bool FP32_RESULT>
using ExpAlgo = std::conditional_t<(!FP32_RESULT || APPROXIMATION_MODE), ExpHwLut, ExpFp32Accurate>;

/** @brief Math of op::Exp on Dest and SrcS: a 32-bit result is an F32 layout. */
template <bool APPROXIMATION_MODE, sfpi::DataLayout LAYOUT>
struct math_for<op::Exp<APPROXIMATION_MODE>, LAYOUT> {
    using type = ExpAlgo<APPROXIMATION_MODE, LAYOUT == sfpi::DataLayout::F32>;
};

// _sfpu_exp_fp32_accurate_ on one or two Dest rows (TWO), bit for bit: the rows' steps alternate, so no SFPMAD waits
// on its predecessor and each constant is loaded once for both rows. vConstFloatPrgm0..2 hold three of the polynomial
// coefficients (_init_exp_fp32_). The input is reloaded for the overflow seed rather than kept live.
template <bool TWO>
sfpi_inline void _exp_fp32_rows_() {
    constexpr int N = TWO ? 2 : 1;
    sfpi::vFloat a[N], f[N], r[N], y[N];
    sfpi::vInt i[N];
#pragma GCC unroll 2
    for (int k = 0; k < N; k++) {
        a[k] = sfpi::dst_reg[k];
    }
    {
        const sfpi::vFloat log2e = EXP_FP32_LOG2E;
        const sfpi::vFloat c231 = 12582912.0f;
#pragma GCC unroll 2
        for (int k = 0; k < N; k++) {
            r[k] = a[k] * log2e + c231;
        }
#pragma GCC unroll 2
        for (int k = 0; k < N; k++) {
            i[k] = sfpi::as<sfpi::vInt>(r[k]) - sfpi::as<sfpi::vInt>(c231);
            r[k] = r[k] - c231;
        }
    }
    {
        const sfpi::vFloat ln2_hi = EXP_FP32_NEG_LN2_HI;
#pragma GCC unroll 2
        for (int k = 0; k < N; k++) {
            f[k] = r[k] * ln2_hi + a[k];
        }
    }
    {
        const sfpi::vFloat ln2_lo = EXP_FP32_NEG_LN2_LO;
#pragma GCC unroll 2
        for (int k = 0; k < N; k++) {
            f[k] = r[k] * ln2_lo + f[k];
        }
    }
    {
        const sfpi::vFloat c6 = EXP_FP32_COEFFS[0];
#pragma GCC unroll 2
        for (int k = 0; k < N; k++) {
            r[k] = c6 * f[k] + sfpi::vConstFloatPrgm0;
        }
    }
#pragma GCC unroll 2
    for (int k = 0; k < N; k++) {
        r[k] = r[k] * f[k] + sfpi::vConstFloatPrgm1;
    }
#pragma GCC unroll 2
    for (int k = 0; k < N; k++) {
        r[k] = r[k] * f[k] + sfpi::vConstFloatPrgm2;
    }
    {
        const sfpi::vFloat c2 = EXP_FP32_COEFFS[4];
#pragma GCC unroll 2
        for (int k = 0; k < N; k++) {
            r[k] = r[k] * f[k] + c2;
        }
    }
#pragma GCC unroll 2
    for (int k = 0; k < N; k++) {
        r[k] = r[k] * f[k] + 1.0f;
    }
#pragma GCC unroll 2
    for (int k = 0; k < N; k++) {
        r[k] = r[k] * f[k] + 1.0f;
    }
#pragma GCC unroll 2
    for (int k = 0; k < N; k++) {
        i[k] = sfpi::exexp(r[k], sfpi::ExponentMode::Biased) + i[k];
        y[k] = sfpi::vFloat(sfpi::dst_reg[k]) * std::numeric_limits<float>::infinity();
    }
#pragma GCC unroll 2
    for (int k = 0; k < N; k++) {
        v_if(i[k] < 255) {
            y[k] = sfpi::setexp(r[k], i[k]);
            v_if(i[k] < 1) { y[k] = 0.0f; }
            v_endif;
        }
        v_endif;
        sfpi::dst_reg[k] = y[k];
    }
}

/** @brief The polynomial coefficients _calculate_exp_fp32_ reads from vConstFloatPrgm0..2. */
inline void _init_exp_fp32_() {
    sfpi::vConstFloatPrgm0 = EXP_FP32_COEFFS[1];
    sfpi::vConstFloatPrgm1 = EXP_FP32_COEFFS[2];
    sfpi::vConstFloatPrgm2 = EXP_FP32_COEFFS[3];
}

template <int ITERATIONS>
inline void _calculate_exp_fp32_() {
    for (int d = 0; d < ITERATIONS / 2; d++) {
        _exp_fp32_rows_<true /*TWO*/>();
        sfpi::dst_reg += 2;
    }
    if constexpr (ITERATIONS % 2) {
        _exp_fp32_rows_<false /*TWO*/>();
        sfpi::dst_reg++;
    }
}

/** @brief EXP over a Dest span; macro-path entry, HW-implied layout. */
template <
    bool APPROXIMATION_MODE,
    bool EN_32BIT_DEST,
    [[maybe_unused]] bool SCALE_EN = false,
    int ITERATIONS = SFPU_ITERATIONS,
    [[maybe_unused]] bool CLAMP_NEGATIVE = true>
void calculate_exponential([[maybe_unused]] const std::uint32_t exp_base_scale_factor = p_sfpu::kCONST_1_FP16B) {
    static_assert(SCALE_EN == false, "Non-default SCALE_EN not supported in Quasar exp");
    static_assert(CLAMP_NEGATIVE == true, "Non-default CLAMP_NEGATIVE not supported in Quasar exp");
    LLK_ASSERT(
        exp_base_scale_factor == p_sfpu::kCONST_1_FP16B,
        "Scaling is not supported in the current version of exp on Quasar.");
    if constexpr (EN_32BIT_DEST && !APPROXIMATION_MODE) {
        _calculate_exp_fp32_<ITERATIONS>();
    } else {
        SfpuDestOp<ExpAlgo<APPROXIMATION_MODE, EN_32BIT_DEST>, sfpi::DataLayout::Default, ITERATIONS>::calculate();
    }
}

template <
    [[maybe_unused]] bool APPROXIMATION_MODE,
    [[maybe_unused]] std::uint32_t scale = 0x3F800000,
    [[maybe_unused]] bool CLAMP_NEGATIVE = true,
    [[maybe_unused]] bool EN_32BIT_DEST>
void exp_init() {
    static_assert(scale == 0x3F800000, "Non-default scale not supported in Quasar exp");
    static_assert(CLAMP_NEGATIVE == true, "Non-default CLAMP_NEGATIVE not supported in Quasar exp");
    llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>();
    if constexpr (EN_32BIT_DEST && !APPROXIMATION_MODE) {
        _init_exp_fp32_();
    }
}

#ifndef DISABLE_SFPLOADMACRO

/** @brief Replay slot holding the exp LOADMACROs, one per iteration. */
constexpr std::uint32_t EXP_LOADMACRO_REPLAY_SLOT = 0;
inline constexpr std::uint32_t _exp_loadmacro_replay_len_(const int num_sfpu_iterations) {
    return static_cast<std::uint32_t>(num_sfpu_iterations);
}

/**
 * @brief Record one self-contained macro per pass (load, EXP, store) into EXP_LOADMACRO_REPLAY_SLOT.
 *
 * @tparam STORE_OFFSET: Load-to-store distance in rows; must be compile-time for the store immediate.
 * @note The last macro's done bit resets the SrcS dvalids, so callers must not clear them.
 */
template <std::uint32_t STORE_OFFSET>
inline void _exp_init_loadmacro_(
    const std::uint32_t load_base_addr,
    const int num_sfpu_iterations,
    const std::uint32_t load_sfpmem,
    const std::uint32_t store_sfpmem) {
    // The store format comes from MACRO_CTRL, not from the captured SFPSTORE.
    TT_SFPCONFIG(store_sfpmem, p_sfpconfig::MACRO_CTRL, 0x1);
    TTI_SFPNOP(0, 0, 0);  // SFPCONFIG hazard: no instr may issue the cycle after SFPCONFIG

    // Instr reg 4: STG <- EXP[LREG]  (captured via the MACRO_CAPTURE backdoor, not executed)
    TTI_SFPNONLINEAR(p_sfpu::LREG0 /* VC */, p_sfpu::MACRO_CAPTURE_INSTR4 /* VD */, p_sfpnonlinear::EXP_MODE);

    // Instr reg 6: ST[addr + STORE_OFFSET] <- STG
    TT_SFPSTORE(p_sfpu::MACRO_CAPTURE_INSTR6, store_sfpmem, ADDR_MOD_0, 0b0, STORE_OFFSET);

    // Sequence 0: SIMPLE runs instr 4 into STG, STORE runs instr 6 from STG.
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, 0x0244);  // [MAD | SIMPLE]
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, 0xCE02);  // [STORE | ROUND]
    TTI_SFPCONFIG(0x0000, p_sfpconfig::MACRO_SEQ0, 0x0);
    TTI_SFPNOP(0, 0, 0);  // SFPCONFIG hazard: no instr may issue the cycle after SFPCONFIG

    load_replay_buf(
        EXP_LOADMACRO_REPLAY_SLOT,
        _exp_loadmacro_replay_len_(num_sfpu_iterations),
        false /*execute_while_loading*/,
        0 /*set_mutex*/,
        0 /*last*/,
        [load_base_addr, num_sfpu_iterations, load_sfpmem] {
            for (int d = 0; d < num_sfpu_iterations; d++) {
                const std::uint32_t done = (d == num_sfpu_iterations - 1);
                // addr is the [10:1] field, hence >> 1
                TT_SFPLOADMACRO(0, d & 3, load_sfpmem, ADDR_MOD_1, done, (load_base_addr + (d << 1)) >> 1, 0);
            }
        });
}

/**
 * @brief SrcS EXP via SFPLOADMACRO; LUT only, bit-identical to Sfpi.
 *
 * @note Owns EXP_LOADMACRO_REPLAY_SLOT and macro sequence 0.
 */
template <sfpi::DataLayout LAYOUT>
struct SfpuSrcsOp<ExpHwLut, LAYOUT, SfpuImpl::LoadMacro>
    : SfpuSrcsOpBase<SfpuSrcsOp<ExpHwLut, LAYOUT, SfpuImpl::LoadMacro>, 1 /*L1_INPUTS*/> {
    using Layout = SrcsLayout<LAYOUT>;
    static_assert(Layout::ops <= 4, "Replay cycles LREG0-3 (d & 3); >4 in-flight macros would reuse a live LREG");

    // The last macro's `done` bit hands both SrcS banks back.
    static constexpr bool hw_clears_valids = true;

    static void init_op() {
        // The folded store lands in the out slot: STORE_OFFSET is the input -> out distance in rows.
        constexpr std::uint32_t store_offset =
            static_cast<std::uint32_t>((Layout::out - Layout::input(0)) * ckernel::math::SFP_ROWS);
        _exp_init_loadmacro_<store_offset>(
            ckernel::math::SFPU_SRCS_BASE_ADDR + Layout::input(0) * ckernel::math::SFP_ROWS,
            Layout::ops,
            Layout::sfpmem,
            Layout::sfpmem);
    }

    static void calculate() {
        TTI_REPLAY(
            EXP_LOADMACRO_REPLAY_SLOT,
            _exp_loadmacro_replay_len_(Layout::ops),
            0 /*last*/,
            0 /*set_mutex*/,
            0 /*execute_while_loading*/,
            0 /*load_mode*/);
    }
};

#endif

// The LUT is the only exp math with a LoadMacro version: requesting LoadMacro needs APPROXIMATION_MODE or a
// 16-bit layout. Declared outside the guard so a request still compiles to Sfpi under DISABLE_SFPLOADMACRO.
template <>
inline constexpr bool srcs_has_loadmacro<ExpHwLut> = true;

}  // namespace sfpu
}  // namespace ckernel

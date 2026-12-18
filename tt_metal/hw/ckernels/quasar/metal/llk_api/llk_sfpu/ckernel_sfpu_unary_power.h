// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_conversions.h"
#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_polyval.h"

namespace ckernel {
namespace sfpu {

/**
 * @brief Computes base raised to the power of pow (base**pow)
 *
 * This function implements binary exponentiation using a polynomial approximation algorithm
 * based on "Simple Multiple Precision Algorithms for Exponential Functions [Tips & Tricks]"
 * by Moroz et al. 2022 (https://doi.org/10.1109/MSP.2022.3157460).
 * More specifically, it is the implementation of the `exp_21f` algorithm described in Section 5
 *
 * @param base The base value (sfpi::vFloat vector), can be any floating point number
 * @param pow The exponent/power value (sfpi::vFloat vector), can be any floating point number
 * @tparam IS_POSITIVE_EXPONENT If true, assumes exponent >= 0 (zero base maps to 0 rather than NaN)
 *
 * @return sfpi::vFloat Result of base**pow
 *
 * Special Cases:
 * - base = 0, pow > 0: Returns 0
 * - base = 0, pow < 0: Returns NaN (undefined)
 * - base < 0, pow = integer: Returns proper signed result (negative if odd power)
 * - base < 0, pow = non-integer: Returns NaN (complex result)
 * - Overflow/underflow: Clamped to appropriate limits
 *
 * @note This function assumes that the programmable constants are set to the following values:
 * - vConstFloatPrgm0 = 1.4426950408889634f;
 * - vConstFloatPrgm1 = -127.0f;
 * - vConstFloatPrgm2 = std::numeric_limits<float>::quiet_NaN();
 *
 * @see Moroz et al. 2022 - "Simple Multiple Precision Algorithms for Exponential Functions"
 *      ( https://doi.org/10.1109/MSP.2022.3157460 )
 */
template <bool IS_POSITIVE_EXPONENT>
sfpi_inline sfpi::vFloat _sfpu_unary_power_21f_(sfpi::vFloat base, sfpi::vFloat pow) {
    // The algorithm works in two steps:
    // 1) Compute log2(base)
    // 2) Compute base**pow = 2**(pow * log2(base))

    // Step 1: Compute log2(base)
    // Normalize base to calculation range
    sfpi::vFloat abs_base = sfpi::abs(base);       // set base as positive
    sfpi::vFloat x = sfpi::setexp(abs_base, 127);  // set exp to exp bias (put base in range of 1-2)

    // 3rd order polynomial approx - determined using rminimax over [1,2]
    sfpi::vFloat series_result =
        PolynomialEvaluator::eval(x, -0x1.952992p+0f, 0x2.4f5388p+0f, -0xd.e712ap-4f, 0x2.44734p-4f);

    // Convert exponent to float
    sfpi::vInt exp = sfpi::exexp(base);
    sfpi::vFloat exp_f32 = sfpi::convert<sfpi::vFloat>(sfpi::convert<sfpi::vSMag>(exp), sfpi::RoundMode::Nearest);

    // De-normalize to original range
    const sfpi::vFloat vConst1Ln2 = sfpi::vConstFloatPrgm0;           // vConst1Ln2 = 1.4426950408889634f;
    sfpi::vFloat log2_result = exp_f32 + series_result * vConst1Ln2;  // exp correction: ln(1+x) + exp*ln(2)

    // Step 2: Compute base**pow = 2**(pow * log2(base))
    // If (base, exponent) => (0, +inf) or (base, exponent) => (N, -inf) then output should be 0
    // However, intermediary values can overflow, which leads to output increasing again instead of
    // staying at 0.
    // This overflow happens when z_f32 < -127. Therefore, we clamp z_f32 to -127.
    sfpi::vFloat z_f32 = pow * log2_result;
    const sfpi::vFloat low_threshold = sfpi::vConstFloatPrgm1;
    v_if(z_f32 < low_threshold) { z_f32 = low_threshold; }
    v_endif;

    // The paper relies on the following formula (c.f. Sections 1 and 5):
    // z = (bias + x * log2(a)) * N_m; where:
    // N_m = 2**23
    // bias = 0x3f800000

    // In this case, we transform the formula to:
    // z = (bias) * N_m + (x * log2(a)) * N_m
    // where (bias + N_m) = 0x3f800000
    // and (x * log2(a)) * N_m = addexp(z_f32, 23)

    // Notes:
    // - N_m being a power of 2 ensures equivalent results
    // - addexp(z_f32, 23) is used because it translates to a single-cycle SFPDIVP2
    //   instruction with immediate operand (i.e. no extra register used).
    //   (vs. 1 cycle SFPLOADI + 2 cycles MAD)

    z_f32 = sfpi::addexp(z_f32, 23);  // equal to multiplying by 2**23
    const sfpi::vFloat bias = sfpi::vFloat(0x3f800000);
    sfpi::vInt z = _float_to_int32_positive_(z_f32 + bias);

    sfpi::vInt zii = sfpi::exexp(sfpi::as<sfpi::vFloat>(z));  // Note: z & 0x7f800000 in paper
    sfpi::vInt zif = sfpi::exman(sfpi::as<sfpi::vFloat>(z));  // Note: z & 0x007fffff in paper

    // Compute formula in Horner form
    sfpi::vFloat d1 = sfpi::vFloat(0.40196114e-7);
    sfpi::vFloat d2 =
        sfpi::convert<sfpi::vFloat>(sfpi::as<vSMag>(sfpi::vInt(0xf94ee7) + zif), sfpi::RoundMode::Nearest);
    sfpi::vFloat d3 = sfpi::convert<sfpi::vFloat>(sfpi::as<vSMag>(sfpi::vInt(0x560e) + zif), sfpi::RoundMode::Nearest);

    d2 = d1 * d2;
    zif = _float_to_int32_positive_(d2 * d3);

    // Restore exponent
    zii = sfpi::as<sfpi::vInt>(sfpi::setexp(sfpi::as<sfpi::vFloat>(zif), 127U + zii));

    sfpi::vFloat y = sfpi::as<sfpi::vFloat>(zii);

    // Negative base handling (for both positive and negative exponents)
    v_if(base < 0.0f) {
        // Post-processing: ensure that special values (e.g. 0**0, -1**0.5, ...) are handled correctly
        // Check valid base range
        auto pow_int = sfpi::convert<sfpi::vSMag16>(
            pow, sfpi::RoundMode::Nearest);  // int16 should be plenty, since large powers will approach 0/Inf
        auto pow_rounded = sfpi::convert<sfpi::vFloat>(pow_int, sfpi::RoundMode::Nearest);

        // If pow is odd integer then result is negative
        // If power is even, then result is positive
        y = sfpi::setsgn2(y, pow_int);

        // Check for integer power, if it is not then overwrite result with NaN
        v_if(pow_rounded != pow) {  // negative base and non-integer power => set to NaN
            y = sfpi::vConstFloatPrgm2;
        }
        v_endif;
    }
    v_endif;

    // setexp/exexp map 0 to log2 = -127, so 0**p evaluates as 2**(-127p).
    // Must follow the sign branch: SFPU `<` is sign-bit based, so v_if(base < 0)
    // fires on -0 and would replace the 0 result with NaN for non-integer p.
    // pow == 0 falls through the guard and keeps 1.
    if constexpr (IS_POSITIVE_EXPONENT) {
        v_if(abs_base == 0.f && pow > 0.f) { y = 0.0f; }
        v_endif;
    } else {
        v_if(abs_base == 0.f) {
            y = sfpi::vConstFloatPrgm2;  // negative powers of 0 are NaN, e.g. pow(0, -1.5)
        }
        v_endif;
    }

    // LRegs work on float32 data. If DST is bfloat16 then SFPSTORE will truncate it.
    // This can reduce accuracy: for instance, 9**2 = 80.8 gets round to 80.5
    // rather than 81 (which would have been correct).
    // To avoid this issue, we explicitly convert to bfloat16 using round-to-nearest.
    y = sfpi::convert<sfpi::vFloat16b>(y, sfpi::RoundMode::Nearest);

    return y;
}

sfpi_inline sfpi::vFloat _sfpu_pow2_f32_accurate_(sfpi::vFloat z) {
    // Handle underflow
    z = sfpi::max(z, -0x7e.ffff8p0f);

    sfpi::vInt k_int;
    sfpi::vFloat k = _sfpu_round_to_nearest_int32_(z, k_int);

    // Compute val = z * ln(2), then r = val - k*ln(2) in extended precision.
    constexpr float LN2 = 0.693147180559945309f;
    constexpr float LN2_HI = -0.6931152343750000f;
    constexpr float LN2_LO = -3.19461832987e-05f;

    sfpi::vFloat val = z * LN2;
    sfpi::vFloat r_hi = k * LN2_HI + val;
    sfpi::vFloat r = k * LN2_LO + r_hi;

    // Quasar: plain Horner as on Blackhole; the even/odd split needs more LRegs than this path has.
    sfpi::vFloat p = PolynomialEvaluator::eval<PolynomialEvaluator::NoSplit>(
        r, 1.0f, 1.0f, 0.5f, 1.0f / 6.0f, 1.0f / 24.0f, 1.0f / 120.0f, 1.0f / 720.0f, 1.0f / 5040.0f);

    sfpi::vFloat result = sfpi::setexp(p, sfpi::exexp(p, sfpi::ExponentMode::Biased) + k_int);

    // Handle overflow
    v_if(z >= 128.0f) { result = std::numeric_limits<float>::infinity(); }
    v_endif;

    return result;
}

// Computes 2**(z_hi + z_lo) where the argument is supplied as an unevaluated sum
// (double-float). For pow(x,y): z = y*log2(x) can be O(100) with a tiny but
// significant fractional tail. Rounding (z_hi + z_lo) into one fp32 before the
// reduction discards that tail (the 20-27 ULP error). A Dekker FastTwoSum keeps the
// residual, which is folded back into the reduced remainder r so no fractional bits
// are lost. FastTwoSum is exact under the precondition |z_hi| >= |z_lo| or z_hi == 0,
// which both pow callers satisfy: z_hi = pow*exponent(base) and z_lo carries the
// fractional log2 term (|z_lo| < ~0.5*|pow| plus a <=2**-12*|pow| Veltkamp remainder).
// When exponent(base) == 0 then z_hi == 0 exactly (the sum is already exact);
// otherwise |exponent(base)| >= 1 so |z_hi| >= |pow| > |z_lo|.
sfpi_inline sfpi::vFloat _sfpu_pow2_f32_accurate_hilo_(sfpi::vFloat z_hi, sfpi::vFloat z_lo) {
    sfpi::vFloat s = z_hi + z_lo;
    sfpi::vFloat e = z_lo - (s - z_hi);

    s = sfpi::max(s, -0x7e.ffff8p0f);

    sfpi::vInt k_int;
    sfpi::vFloat k = _sfpu_round_to_nearest_int32_(s, k_int);

    // ln2 split so that f*LN2_HI is exact for the small reduced |f| <= 0.5.
    constexpr float LN2_HI = 0.693359375f;
    constexpr float LN2_LO = -2.12194440e-4f;

    // Reduced fractional argument f = (s - k) + e. (s - k) is exact by Sterbenz since
    // k is the nearest integer to s and |s| < 2**23; adding the residual e restores the
    // fractional tail that a single-fp32 (z_hi+z_lo) would have discarded.
    sfpi::vFloat f = (s - k) + e;

    sfpi::vFloat r = f * LN2_HI + f * LN2_LO;

    // Quasar: plain Horner as on Blackhole; the even/odd split needs more LRegs than this path has.
    sfpi::vFloat p = PolynomialEvaluator::eval<PolynomialEvaluator::NoSplit>(
        r, 1.0f, 1.0f, 0.5f, 1.0f / 6.0f, 1.0f / 24.0f, 1.0f / 120.0f, 1.0f / 720.0f, 1.0f / 5040.0f);

    sfpi::vFloat result = sfpi::setexp(p, sfpi::exexp(p, sfpi::ExponentMode::Biased) + k_int);

    v_if(s >= 128.0f) { result = std::numeric_limits<float>::infinity(); }
    v_endif;

    return result;
}

template <bool IS_POSITIVE_EXPONENT>
sfpi_inline sfpi::vFloat _sfpu_unary_power_61f_updated_(const sfpi::vFloat& base, const sfpi::vFloat& pow) {
    // The algorithm works in two steps:
    // 1) Compute log2(base)
    // 2) Compute base**pow = 2**(pow * log2(base))

    // Step 1: Compute log2(base) using improved log
    // Normalize base to calculation range
    sfpi::vFloat abs_base = sfpi::abs(base);
    sfpi::vFloat m = sfpi::setexp(abs_base, 127);
    sfpi::vInt exp = sfpi::exexp(abs_base);

    // Range reduction: ensure m in [sqrt(2)/2, sqrt(2)] ≈ [0.707, 1.414]
    constexpr float SQRT2 = 1.4142135381698608f;
    v_if(m >= SQRT2) {
        m = sfpi::addexp(m, -1);
        exp = exp + 1;
    }
    v_endif;

    // Transform to z = (m - 1) / (m + 1)
    sfpi::vFloat m_plus_1 = m + 1.0f;  // t in [1.707, 2.414] since m in [sqrt(2)/2, sqrt(2)]
    // 1/t: initial guess 1.003f - 0.244f*t (linear interp on [1.7,2.4]), then Newton-Raphson y = y*(2 - t*y).
    sfpi::vFloat recip = 1.003f - 0.244f * m_plus_1;
    recip = recip * (2.0f - m_plus_1 * recip);  // 1st NR
    recip = recip * (2.0f - m_plus_1 * recip);  // 2nd NR
    // 3rd NR: two NR iterations leave a ~2 ULP reciprocal residual that, after the
    // atanh(z) log series and pow*log2 multiply, is the floor keeping 2.5 at 4 ULP.
    // One more quadratically-convergent step drives 1/(m+1) to full fp32 precision.
    recip = recip * (2.0f - m_plus_1 * recip);  // 3rd NR for float32
    // z = (m-1)*recip. The subtract is kept separate rather than folded into a multiply-add:
    // the range reduction above leaves m in [sqrt(2)/2, sqrt(2)], which is inside [0.5, 2], so
    // Sterbenz's lemma makes m - 1 exact for every representable m and the only rounding left is
    // the multiply. Written as m*recip - recip it is instead a subtraction of two nearly equal
    // quantities whenever the base is near 1.0, where m*recip and recip agree to ~24 bits. SFPMAD
    // is only partially fused -- the product keeps four bits beyond fp32, not the exact product a
    // true FMA would give -- so those four bits are all that survives the cancellation. The error
    // is then scaled by pow in pow*log2(base): 250 ULP at pow = 1000, 4.4% relative at 3e6.
    sfpi::vFloat z = (m - 1.0f) * recip;

    // Compute z**2 for polynomial evaluation
    sfpi::vFloat z2 = z * z;
    // Polynomial approximation using odd powers
    // Quasar: plain Horner as on Blackhole; the even/odd split needs more LRegs than this path has.
    sfpi::vFloat p = PolynomialEvaluator::eval<PolynomialEvaluator::NoSplit>(
        z2, 1.0f, 0.3333333333333333f, 0.2f, 0.14285714285714285f, 0.1111111111111111f, 0.09090909090909091f);
    sfpi::vFloat ln_m = 2.0f * (z * p);

    sfpi::vFloat exp_f32 = sfpi::convert<sfpi::vFloat>(sfpi::convert<sfpi::vSMag>(exp), sfpi::RoundMode::Nearest);

    // z = pow*log2(base) = pow*exp_f32 (large integer-ish part) + pow*(ln_m*ln2inv)
    // (fractional part). Summing both into one fp32 before 2**z squeezes out the
    // fractional mantissa bits for large |base| -- the source of the 20-27 ULP error.
    // Carry z as an unevaluated double-float (z_hi, z_lo); the helper's Knuth two-sum
    // preserves the fractional tail across the k=round(z) reduction.
    const sfpi::vFloat vConst1Ln2 = sfpi::vConstFloatPrgm0;

    // The residual after the two-sum is the fp32 rounding of the product pow*exp_f32
    // itself. exp_f32 is the (large) integer exponent of base and pow can carry a full
    // 24-bit mantissa (e.g. 1.7984), so pow*exp_f32 needs ~30 bits and drops its low
    // bits before the two-sum can see them. Because exp_f32 is a small integer, a
    // Veltkamp split of pow makes both partial products exact (a 12-bit half times a
    // <=7-bit integer fits a 24-bit significand):
    //   pow*exp_f32 = pow_hi*exp_f32 + pow_lo*exp_f32   (both exact)
    // pow_lo*exp_f32 rides in z_lo, so no bit of the large integer term is lost.
    // Splitting only pow (not the full Dekker two-product on log2(base)) keeps the
    // simultaneously-live vector count within the SFPU register budget.
    constexpr float VELTKAMP_SPLIT = 4097.0f;  // 2**12 + 1
    sfpi::vFloat pc = pow * VELTKAMP_SPLIT;
    sfpi::vFloat pow_hi = pc - (pc - pow);
    sfpi::vFloat pow_lo = pow - pow_hi;

    sfpi::vFloat z_hi = pow_hi * exp_f32;
    sfpi::vFloat z_lo = pow_lo * exp_f32 + pow * (ln_m * vConst1Ln2);
    sfpi::vFloat y = _sfpu_pow2_f32_accurate_hilo_(z_hi, z_lo);

    v_if(base < 0.0f) {  // negative base
        // Post-processing: ensure that special values (e.g. 0**0, -1**0.5, ...) are handled correctly
        // Check valid base range
        auto pow_int = sfpi::convert<sfpi::vSMag16>(
            pow, sfpi::RoundMode::Nearest);  // int16 should be plenty, since large powers will approach 0/Inf
        auto pow_rounded = sfpi::convert<sfpi::vFloat>(pow_int, sfpi::RoundMode::Nearest);

        // If pow is odd integer then result is negative
        // If power is even, then result is positive
        // To get the sign bit of result, we can shift last bit of pow_int to the 1st bit
        y = sfpi::setsgn2(y, pow_int);

        // Check for integer power, if it is not then overwrite result with NaN
        v_if(pow_rounded != pow) {  // negative base and non-integer power => set to NaN
            y = sfpi::vConstFloatPrgm2;
        }
        v_endif;
    }
    v_endif;

    // setexp/exexp map 0 to log2 = -127, so 0**p evaluates as 2**(-127p).
    // Must follow the sign branch: SFPU `<` is sign-bit based, so v_if(base < 0)
    // fires on -0 and would replace the 0 result with NaN for non-integer p.
    // pow == 0 falls through the guard and keeps 1.
    if constexpr (IS_POSITIVE_EXPONENT) {
        v_if(abs_base == 0.f && pow > 0.f) { y = 0.0f; }
        v_endif;
    } else {
        v_if(abs_base == 0.f) {
            y = sfpi::vConstFloatPrgm2;  // negative powers of 0 are NaN, e.g. pow(0, -1.5)
        }
        v_endif;
    }

    return y;
}

// The exponent, kept in a register across the rows.
struct UnaryPowerSetup {
    sfpi::vFloat pow;
};

// Unary power math: base ** pow, 61f if IS_FP32 else 21f. IS_POSITIVE_EXPONENT must match the sign of the exponent.
template <bool IS_FP32, bool IS_POSITIVE_EXPONENT>
struct UnaryPowerMath {
    using value_type = sfpi::vFloat;

    // The same type for both signs of the exponent.
    using Setup = UnaryPowerSetup;

    static void init_op() {
        sfpi::vConstFloatPrgm0 = 1.4426950408889634f;
        sfpi::vConstFloatPrgm1 = -127.0f;
        sfpi::vConstFloatPrgm2 = std::numeric_limits<float>::quiet_NaN();
    }

    // exponent: the exponent as an fp32 bit pattern.
    sfpi_inline static Setup setup(const std::uint32_t exponent) {
        LLK_ASSERT(
            (Converter::as_float(exponent) >= 0.0f) == IS_POSITIVE_EXPONENT,
            "UnaryPowerMath: IS_POSITIVE_EXPONENT must match the sign of the exponent");
        return {Converter::as_float(exponent)};
    }

    sfpi_inline static sfpi::vFloat apply(const Setup& setup, sfpi::vFloat base) {
        if constexpr (IS_FP32) {
            return _sfpu_unary_power_61f_updated_<IS_POSITIVE_EXPONENT>(base, setup.pow);
        } else {
            return _sfpu_unary_power_21f_<IS_POSITIVE_EXPONENT>(base, setup.pow);
        }
    }
};

/** @brief Math of op::UnaryPower<IS_POSITIVE_EXPONENT> on Dest and SrcS; value: the exponent as an fp32 bit pattern. */
template <bool IS_POSITIVE_EXPONENT, sfpi::DataLayout LAYOUT>
struct math_for<op::UnaryPower<IS_POSITIVE_EXPONENT>, LAYOUT> {
    using type = UnaryPowerMath<LAYOUT == sfpi::DataLayout::F32, IS_POSITIVE_EXPONENT>;
};

template <int ITERATIONS>
inline void _sfpu_unary_power_bf16_(const uint32_t exponent) {
    // Convert exponent to float
    const float pow_scalar = Converter::as_float(exponent);
    const sfpi::vFloat pow = pow_scalar;

    if (pow_scalar >= 0.0f) {
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::vFloat base = sfpi::dst_reg[0];
            sfpi::dst_reg[0] = _sfpu_unary_power_21f_<true>(base, pow);
            sfpi::dst_reg++;
        }
    } else {
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::vFloat base = sfpi::dst_reg[0];
            sfpi::dst_reg[0] = _sfpu_unary_power_21f_<false>(base, pow);
            sfpi::dst_reg++;
        }
    }
}

template <int ITERATIONS>
inline void _sfpu_unary_power_fp32_(const uint32_t exponent) {
    // Convert exponent to float
    const float pow_scalar = Converter::as_float(exponent);
    const sfpi::vFloat pow = pow_scalar;

    if (pow_scalar >= 0.0f) {
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::vFloat base = sfpi::dst_reg[0];
            sfpi::dst_reg[0] = _sfpu_unary_power_61f_updated_<true>(base, pow);
            sfpi::dst_reg++;
        }
    } else {
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::vFloat base = sfpi::dst_reg[0];
            sfpi::dst_reg[0] = _sfpu_unary_power_61f_updated_<false>(base, pow);
            sfpi::dst_reg++;
        }
    }
}

inline void power_init() {
    // calculate_unary_power_iterative's second store of a row pair advances Dest past both rows.
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2 * ckernel::math::SFP_ROWS}}.set(ADDR_MOD_6);
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
}

/**
 * @brief Compute power operation
 *
 * @param exponent The exponent as IEEE 754 float bits (reinterpreted as uint32_t)
 */
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_unary_power(const uint32_t exponent) {
    if constexpr (is_fp32_dest_acc_en) {
        _sfpu_unary_power_fp32_<ITERATIONS>(exponent);
    } else {
        _sfpu_unary_power_bf16_<ITERATIONS>(exponent);
    }
}

// Iterative power math: x ** exponent for a non-negative integer exponent, binary exponentiation on the RISC-V side.
// ROWS = 2 (exponent >= 1): each row's multiply covers the other's latency; only the second store may advance Dest.
template <int ROWS>
struct UnaryPowerIterativeMath {
    static_assert(ROWS == 1 || ROWS == 2, "one row, or the row pair of the Dest loop");
    using value_type = sfpi::vFloat;
    static constexpr int arity = 1;

    // Scalars that steer the walk; no register holds them.
    struct Setup {
        std::uint32_t exponent;
        // exponent - 1, which the walk follows. A row pair takes it here; one row takes it after its x^0 test.
        std::uint32_t exp_minus_one = 0;
    };

    sfpi_inline static Setup setup(const std::uint32_t exponent) {
        if constexpr (ROWS == 2) {
            return {exponent, exponent - 1};
        } else {
            return {exponent};
        }
    }

    // Value form, one row: x^0 and the walk return into the same store.
    sfpi_inline static sfpi::vFloat apply(const Setup& setup, sfpi::vFloat in) {
        // x^0 == 1 for every input
        if (setup.exponent == 0) {
            return 1.0f;
        }
        sfpi::vFloat result = in;
        for (std::uint32_t exp = setup.exponent - 1; exp > 0;) {
            if (exp & 1) {
                result *= in;
            }
            exp >>= 1;
            if (exp == 0) {
                break;
            }
            in *= in;
        }
        return result;
    }

    // Operand form, what the row loop calls.
    template <typename Input, typename Output>
    sfpi_inline static void apply(const Setup& setup, const Input& input, const Output& output, const int index) {
        if constexpr (ROWS == 2) {
            sfpi::vFloat in0 = input.load(index);
            sfpi::vFloat in1 = input.load(index + 1);
            sfpi::vFloat result0 = in0;
            sfpi::vFloat result1 = in1;
            for (std::uint32_t exp = setup.exp_minus_one; exp > 0;) {
                if (exp & 1) {
                    result0 *= in0;
                    result1 *= in1;
                }
                exp >>= 1;
                if (exp == 0) {
                    break;
                }
                in0 *= in0;
                in1 *= in1;
            }
            output.store_noinc(index, result0);
            output.store(index + 1, result1);
        } else {
            output.store(index, apply(setup, input.load(index)));
        }
    }
};

/** @brief Math of op::UnaryPowerIterative on Dest and SrcS; value: the non-negative integer exponent. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::UnaryPowerIterative, LAYOUT> {
    using type = UnaryPowerIterativeMath<1 /*ROWS*/>;
};

/**
 * @brief Raises two adjacent rows to the power (exp_minus_one + 1) by binary exponentiation; each row's
 *        multiply covers the other's latency, and the second store advances Dest through ADDR_MOD_6.
 */
sfpi_inline void _sfpu_unary_power_iterative_two_rows_(const uint32_t exp_minus_one) {
    sfpi::vFloat in0 = sfpi::dst_reg[0];
    sfpi::vFloat in1 = sfpi::dst_reg[1];
    sfpi::vFloat result0 = in0;
    sfpi::vFloat result1 = in1;
    for (uint32_t exp = exp_minus_one; exp > 0;) {
        if (exp & 1) {
            result0 *= in0;
            result1 *= in1;
        }
        exp >>= 1;
        if (exp == 0) {
            break;
        }
        in0 *= in0;
        in1 *= in1;
    }
    sfpi::dst_reg[0] = result0;
    sfpi::dst_reg[1].mode(ADDR_MOD_6) = result1;
}

/**
 * @brief Compute power operation using iterative approach
 *
 * @tparam APPROXIMATION_MODE Unused; the result is exact repeated multiplication in both modes.
 * @tparam ITERATIONS Number of Dest rows to process; must be even, since rows are processed in pairs.
 * @param exponent Non-negative integer exponent value
 * @note Call @ref power_init after any other SFPU init that writes ADDR_MOD_6; the row pairs advance Dest
 *       through it.
 */
template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_unary_power_iterative(const uint32_t exponent) {
    static_assert(ITERATIONS % 2 == 0, "rows are processed in pairs");
    // x^0 == 1 for every input
    if (exponent == 0) {
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::dst_reg[0] = 1.0f;
            sfpi::dst_reg++;
        }
        return;
    }
    // Iterative approach for positive integer exponents
    const uint32_t exp_minus_one = exponent - 1;
    if (__builtin_constant_p(exponent)) {
        // A constant exponent folds the walk to straight-line multiplies, which sfpi records into replay.
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d += 2) {
            _sfpu_unary_power_iterative_two_rows_(exp_minus_one);
        }
    } else if (exponent == 1) {
        // x^1 has no walk; the literal 0 keeps that true whenever the compiler resolves the test above.
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d += 2) {
            _sfpu_unary_power_iterative_two_rows_(0);
        }
    } else {
        // Runtime exponent: keep the row loop rolled so the bit walk is emitted once, not per row.
#pragma GCC unroll 1
        for (int d = 0; d < ITERATIONS; d += 2) {
            _sfpu_unary_power_iterative_two_rows_(exp_minus_one);
        }
    }
}

/** @brief Dest iterative power op type with its own ADDR_MOD_6 row-pair loop; ITERATIONS is even. */
template <sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<UnaryPowerIterativeMath<1 /*ROWS*/>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<UnaryPowerIterativeMath<1 /*ROWS*/>, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void init_op() { power_init(); }
    static void calculate(const std::uint32_t exponent) {
        static_assert(ITERATIONS % 2 == 0, "rows are processed in pairs");
        // x^0 == 1 for every input: no row is read, so there is no row pair to walk.
        if (exponent == 0) {
            using Output = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
#pragma GCC unroll 8
            for (int d = 0; d < ITERATIONS; d++) {
                Output{}.store(0, 1.0f);
                sfpi::dst_reg++;
            }
            return;
        }
        // Iterative approach for positive integer exponents
        using Math = UnaryPowerIterativeMath<2 /*ROWS*/>;
        using Input = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        using Output = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat, ADDR_MOD_6>>;
        const auto setup = math_setup<Math>(exponent);
        if (__builtin_constant_p(exponent)) {
            // A constant exponent folds the walk to straight-line multiplies, which sfpi records into replay.
#pragma GCC unroll 8
            for (int d = 0; d < ITERATIONS; d += 2) {
                calculate_operands<Math, 1 /*ITERATIONS*/>(setup, Output{}, Input{});
            }
        } else if (exponent == 1) {
            // x^1 has no walk; the literal 1 keeps that true whenever the compiler resolves the test above.
#pragma GCC unroll 8
            for (int d = 0; d < ITERATIONS; d += 2) {
                calculate_operands<Math, 1 /*ITERATIONS*/>(math_setup<Math>(1 /*exponent*/), Output{}, Input{});
            }
        } else {
            // Runtime exponent: keep the row loop rolled so the bit walk is emitted once, not per row.
#pragma GCC unroll 1
            for (int d = 0; d < ITERATIONS; d += 2) {
                calculate_operands<Math, 1 /*ITERATIONS*/>(setup, Output{}, Input{});
            }
        }
    }
};

inline void sfpu_unary_pow_init() {
    sfpi::vConstFloatPrgm0 = 1.4426950408889634f;
    sfpi::vConstFloatPrgm1 = -127.0f;
    sfpi::vConstFloatPrgm2 = std::numeric_limits<float>::quiet_NaN();
}

}  // namespace sfpu
}  // namespace ckernel

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"  // math::reset_counters, p_setrwc

#include "ckernel_sfpu_exp.h"  // For _sfpu_round_to_nearest_int32_
#include "ckernel_sfpu_polyval.h"
#include "ckernel_sfpu_recip.h"
#include "sfpu/ckernel_sfpu_load_config.h"
#include "ckernel_sfpu_erf.h"  // ERF_LUT, ERF_NUM_DEGREE, ERF_DEN_DEGREE (INP_FLOAT32 branch for FP32 path)
#include "ckernel_sfpu_piecewise_rational.h"
#include "ckernel_sfpu_tanh.h"  // _sfpu_tanh_fp32_accurate_ for gelu_tanh
#include "sfpi.h"
#include "ckernel_sfpu_gelu_tanh_bf16.h"

namespace ckernel::sfpu {

// =============================================================================
// Fused x * exp(t) for GELU negative tail - avoids intermediate underflow
// =============================================================================
// Computes x * exp(t) where t = -x²/2 for x in the negative region (-13.375, -5].
// Input range: t ∈ [-89.5, -12.5] (from t = -x²/2 where x ∈ [-13.375, -5])
// Output range: x * exp(t) ∈ [~-4e-38, ~-1.4e-6]
//
// This function combines specialized inline exp() with a key insight to avoid
// intermediate underflow. Advantages over _sfpu_exp_f32_accurate_():
// 1. No overflow check (never happens for negative t)
// 2. No NaN check (input is computed from valid x)
// 3. Simpler FTZ handling via exponent field check
// 4. Uses degree-5 Taylor (vs degree-7 in accurate version)
// 5. ~15-18 ops vs ~25-30 for general-purpose exp
// 6. Fused multiply avoids intermediate underflow (see below)
//
// Method:
// 1. Range reduction: t = k·ln(2) + r, where k = round(t/ln2), |r| < 0.5
// 2. Polynomial: exp(r) via degree-5 Taylor series
// 3. Fused multiply: x * poly BEFORE 2^k scaling
// 4. Scaling: (x * poly) * 2^k via exponent bit manipulation (FREE)
//
// KEY INSIGHT: exp(t) alone may underflow (e.g., exp(-88.6) ≈ 3e-39 < BF16 min normal),
// but x * exp(t) may NOT underflow (e.g., -13.3 * 3e-39 = -4e-38 > BF16 min normal).
//
// Solution: Multiply x by poly BEFORE applying the 2^k exponent shift.
//   exp(t) = 2^k * poly(r)
//   x * exp(t) = x * 2^k * poly = (x * poly) * 2^k
//
// Since |x| ≈ 5-13 and poly ≈ 0.7-1.0, x * poly has a larger exponent than poly alone.
// When we then shift by 2^k, we're less likely to underflow.
//
// Example for x = -13.3125, t = -88.62:
//   OLD: poly=0.67, k=-128 → exp = 0.67 * 2^(-128) ≈ 2e-39 → FTZ to 0!
//   NEW: x*poly=-8.9, k=-128 → x*exp = -8.9 * 2^(-128) ≈ -2.6e-38 → representable!
//
// Performance: ~15-18 operations, no external function calls
// Accuracy: Max ULP ≤ 1 across entire (-13.375, -5] range
// =============================================================================
sfpi_inline sfpi::vFloat x_times_exp_negative_tail(sfpi::vFloat x, sfpi::vFloat t) {
    // Cody-Waite constants for extended precision range reduction
    constexpr float INV_LN2 = 1.4426950408889634f;  // 1/ln(2)
    constexpr float LN2_HI = -0.6931152343750000f;  // -ln(2) high bits (exact in float)
    constexpr float LN2_LO = -3.19461832987e-05f;   // -ln(2) low bits

    // Step 1: Range reduction - split t into k*ln(2) + r
    sfpi::vFloat z = t * INV_LN2;
    sfpi::vInt k_int;
    sfpi::vFloat k = _sfpu_round_to_nearest_int32_(z, k_int);

    // Step 2: Extended precision range reduction (Cody-Waite)
    sfpi::vFloat r = k * LN2_HI + t;
    r = k * LN2_LO + r;

    // Step 3: Polynomial approximation of exp(r) for |r| < 0.5
    constexpr float C2 = 0.5f;
    constexpr float C3 = 0.166666667f;
    constexpr float C4 = 0.0416666667f;
    constexpr float C5 = 0.00833333333f;
    sfpi::vFloat poly = PolynomialEvaluator::eval(r, 1.0f, 1.0f, C2, C3, C4, C5);

    // Step 4: FUSED MULTIPLY - multiply by x BEFORE exponent shift!
    // This is the key to avoiding intermediate underflow.
    // x * exp(t) = x * 2^k * poly = (x * poly) * 2^k
    sfpi::vFloat x_poly = x * poly;  // x * poly ≈ -9 to -13 (safe range)

    // Step 5: Exponent bit manipulation on the FUSED result
    sfpi::vInt xpoly_exp = sfpi::exexp(x_poly, sfpi::ExponentMode::Biased);  // Extract exponent of x*poly
    sfpi::vInt new_exp = xpoly_exp + k_int;                                  // Shift by 2^k

    // Step 6: FTZ check on FINAL result (x * exp(t)), not intermediate exp(t)
    sfpi::vFloat result = 0.0f;
    v_if(new_exp > 0) { result = sfpi::setexp(x_poly, new_exp); }
    v_endif;

    return result;
}

// =============================================================================
// Forward GELU - Piecewise CDF Approximation
// =============================================================================
// GELU(x) = x * Phi(x) where Phi(x) = 0.5*(1+erf(x/sqrt(2))) is the CDF
//
// Three active regions (plus zero default):
//   x >= 2.78125:                  Identity (result = x)
//   -3.125 <= x < 2.78125:         Core CDF polynomial (degree-13 in u=x²)
//   -5.54259443 < x < -3.125:      Moroz exp_21f: GELU = x · round_to_grid(H), H = exp(-x²/2)·corr_H
//   x <= -5.54259443:               Zero (matches torch.gelu BF16 saturation)
//
// Deep-tail grid rounding: in the deep tail (-5.54259443, -4.828125] torch computes
// GELU(x) = x · float32(½·erfc(|x|/√2)) where the float32 ½·erfc is a *staircase*
// (multiple BF16 inputs share one float32 bucket). Every bucket is an exact integer
// multiple of 2⁻²⁵ (k ∈ {1..21}). A smooth polynomial diverges from this staircase by
// up to 116 BF16 ULP. Instead we compute the smooth H and round it to the nearest multiple
// of 2⁻²⁵ before multiplying by x — reproducing torch's exact bucket at 2 ops
// (vs a 27-op step-function cascade). Above -4.828125 the 2⁻²⁵ grid is far finer than
// BF16 so the rounding is lossless, letting one rounded multiply serve the whole exp region.
// Result: ULP ≤ 1 across the tail (0 ULP for almost all of it), with DKD below main.
//
// v_if/v_and narrowing: widest region first, each v_and overwrites for narrower set.
// =============================================================================

// Degree-13 CDF polynomial for Phi(x) over [-3.125, 2.78125]
// Phi(x) = 0.5 + x * p(x²); only odd powers, evaluated via u=x² Horner (7 MADs).
// Minimax-fitted with BF16-ULP weighting → MaxULP = 0.87 < 1.
constexpr float GELU_CDF_CORE_C0 = 5.000000000e-01f;
constexpr float GELU_CDF_CORE_C1 = 3.9894227818e-01f;
constexpr float GELU_CDF_CORE_C3 = -6.6361041488e-02f;
constexpr float GELU_CDF_CORE_C5 = 9.7720050615e-03f;
constexpr float GELU_CDF_CORE_C7 = -1.0717806322e-03f;
constexpr float GELU_CDF_CORE_C9 = 8.1812159812e-05f;
constexpr float GELU_CDF_CORE_C11 = -3.8082057209e-06f;
constexpr float GELU_CDF_CORE_C13 = 7.9821413868e-08f;

// Degree-3 H-form correction polynomial for the exp-based region (-5.54259443, -3.125].
// H(x) = ½·erfc(|x|/√2) ≈ exp(-x²/2) · corr_H(x), and GELU(x) = x · H(x).
// Fitted (uniform relative error) so the deep-tail snap is exact and the smooth
// region stays ULP ≤ 1. See deep-tail snap below for why the H-form matters.
constexpr float GELU_HCORR_C0 = 3.0369991064e-01f;
constexpr float GELU_HCORR_C1 = 9.5413386822e-02f;
constexpr float GELU_HCORR_C2 = 1.3809983619e-02f;
constexpr float GELU_HCORR_C3 = 7.5950479368e-04f;

// -0.5 / ln(2): folds the -x²/2 of the exp region into the exp_21f scale.
constexpr float GELU_NEG_HALF_ONE_LN2 = -0.72134752044f;

// Forward GELU Evaluation with CDF Polynomial Approximation
// GELU(x) = x * Phi(x) where Phi is approximated piecewise
//
// The loop-invariant constants the caller hoists are passed in (sfpi (through 7.89.0) never lifts a literal out of a
// loop by itself, so each fp32 literal otherwise costs an SFPLOADI pair per row): exp_21f's c0 and c1 are
// read from vConstFloatPrgm1/2 (programmed by gelu_init<false, false>); -0.5/ln2 and the two highest CDF
// coefficients are sfpi::vFloats the caller built once before its loop.
template <typename K, typename C13, typename C11>
sfpi_inline sfpi::vFloat calculate_gelu_piecewise(sfpi::vFloat x, K neg_half_one_ln2, C13 cdf13, C11 cdf11) {
    sfpi::vFloat result = 0.0f;  // Default: 0 for x <= -5.54259443 (torch saturation)
    sfpi::vFloat x2 = x * x;

    v_if(x > -5.54259443f) {
        // Shared smooth H ≈ ½·erfc(|x|/√2) via Moroz exp_21f · corr_H.
        sfpi::vFloat xlog2 = x2 * neg_half_one_ln2 + 127.0f;

        sfpi::vInt z = _float_to_int32_for_exp_21f_(xlog2);
        sfpi::vInt exponential_part = sfpi::exexp(sfpi::as<sfpi::vFloat>(z), sfpi::ExponentMode::Biased);
        sfpi::vMag fractional_part = sfpi::exman(sfpi::as<sfpi::vFloat>(z));

        sfpi::vFloat frac = sfpi::convert<sfpi::vFloat>(fractional_part, sfpi::RoundMode::Nearest);
        frac = PolynomialEvaluator::eval(frac, sfpi::vConstFloatPrgm1, sfpi::vConstFloatPrgm2, EXP_21F_C2);
        sfpi::vFloat exp_val = sfpi::setexp(frac, exponential_part);

        sfpi::vFloat H =
            exp_val * PolynomialEvaluator::eval(x, GELU_HCORR_C0, GELU_HCORR_C1, GELU_HCORR_C2, GELU_HCORR_C3);

        // Exp region (-5.54259443, -3.125]: GELU = x · round_to_grid(H).
        // Round H to the nearest multiple of 2⁻²⁵: adding 0.375 = (2²³+2²²)·2⁻²⁵ shifts H's
        // 2⁻²⁵ place to the FP32 round-to-nearest-even boundary (safe since H ∈ [3e-8, 9e-4] ≪ 0.25),
        // so (H + 0.375) - 0.375 == round(H / 2⁻²⁵) · 2⁻²⁵. In the deep tail (-5.5426, -4.828]
        // this reproduces torch's exact float32 ercc staircase (0 BF16 ULP); above -4.828 the
        // 2⁻²⁵ grid is far finer than BF16 so rounding is lossless. One constant serves the
        // whole exp region — no separate branch or multiply.
        constexpr float ROUND_TO_GRID = 0.375f;
        sfpi::vFloat Hs = (H + ROUND_TO_GRID) - ROUND_TO_GRID;
        result = x * Hs;

        // Core CDF region [-3.125, 2.78125): GELU = x · Phi_core(x).
        v_and(x >= -3.125f);
        sfpi::vFloat odd_poly = PolynomialEvaluator::eval(
            x2, GELU_CDF_CORE_C1, GELU_CDF_CORE_C3, GELU_CDF_CORE_C5, GELU_CDF_CORE_C7, GELU_CDF_CORE_C9, cdf11, cdf13);
        sfpi::vFloat phi = GELU_CDF_CORE_C0 + x * odd_poly;
        result = x * phi;

        // Identity region x >= 2.78125.
        v_and(x >= 2.78125f);
        result = x;
    }
    v_endif;

    return result;
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en>
void gelu_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    if constexpr (APPROXIMATION_MODE) {
        sfpi::vConstFloatPrgm0 = 0.5f;

        // Load the packed 6-segment LUT coefficients directly into the LRegs via sfpi.
        sfpi::l_reg[sfpi::LRegs::LReg0] = sfpi::vLut16ss(0.1928f, 0.4939f);
        sfpi::l_reg[sfpi::LRegs::LReg4] = sfpi::vLut16ii(-0.00010443f, -0.1604f);

        sfpi::l_reg[sfpi::LRegs::LReg1] = sfpi::vLut16ss(0.6188f, 0.6099f);
        sfpi::l_reg[sfpi::LRegs::LReg5] = sfpi::vLut16ii(-0.2795f, -0.2635f);

        sfpi::l_reg[sfpi::LRegs::LReg2] = sfpi::vLut16ss(0.5402f, 0.5f);
        sfpi::l_reg[sfpi::LRegs::LReg6] = sfpi::vLut16ii(-0.1194f, 0.0f);
    } else if constexpr (is_fp32_dest_acc_en) {
        // FP32 accurate mode: calculate_gelu_fp32 uses sfpu_reciprocal
        sfpu_reciprocal_init<false>();
    } else {
        // BF16 accurate mode: no reciprocal; Prgm1/2 hold exp_21f's c0 and c1 for calculate_gelu_piecewise
        // (its other loop constants live in LRegs, see calculate_gelu).
        sfpi::vConstFloatPrgm1 = EXP_21F_C0;
        sfpi::vConstFloatPrgm2 = EXP_21F_C1;
    }
}

template <int ITERATIONS>
inline void calculate_gelu_appx() {
    sfpi::vLut16ss s01 = sfpi::l_reg[sfpi::LRegs::LReg0];
    sfpi::vLut16ss s23 = sfpi::l_reg[sfpi::LRegs::LReg1];
    sfpi::vLut16ss s45 = sfpi::l_reg[sfpi::LRegs::LReg2];
    sfpi::vLut16ii i01 = sfpi::l_reg[sfpi::LRegs::LReg4];
    sfpi::vLut16ii i23 = sfpi::l_reg[sfpi::LRegs::LReg5];
    sfpi::vLut16ii i45 = sfpi::l_reg[sfpi::LRegs::LReg6];

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat in = sfpi::dst_reg[0];
        sfpi::vFloat half = sfpi::vConstFloatPrgm0;
        sfpi::vFloat half_in = in * half;
        sfpi::vFloat result = sfpi::lut(in, s01, i01, s23, i23, s45, i45, sfpi::LutSign::Update);
        result = half_in + result;

        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }

    sfpi::l_reg[sfpi::LRegs::LReg0] = s01;
    sfpi::l_reg[sfpi::LRegs::LReg1] = s23;
    sfpi::l_reg[sfpi::LRegs::LReg2] = s45;
    sfpi::l_reg[sfpi::LRegs::LReg4] = i01;
    sfpi::l_reg[sfpi::LRegs::LReg5] = i23;
    sfpi::l_reg[sfpi::LRegs::LReg6] = i45;
}

// =============================================================================
// FP32 accurate GELU (fp32 Dest). GELU(x) = x * Phi(x), against the true function (float64), not torch.
// The former form x * (0.5 + 0.5 * erf(x / sqrt2)) cancels for x < -3.8 (1 + erf -> 0), which left up to
// 1.7e8 ULP and a non-monotone tail (#56490). Here Phi is never formed as 1 + erf on the negative side:
//  - core, -0.5 <= x <= 1: GELU = x/2 + u R(u), u = x^2 (odd part of Phi, degree-7 fit in u);
//  - otherwise, a = |x| and Phi(-a) = erfc(a / sqrt2) / 2 is computed directly in the
//    Shepherd & Laframboise (1981) form also used by Juffa's erfcf:
//        Phi(-a) = exp(-a^2/2) * T / (2a + c2),   T = 1 + d P(d),   d = (2a + c4) / (2a + c2),
//    T = erfcx(a / sqrt2) / 2 * (2a + c2) stays within [0.88, 1.34], so P only adds a correction.
//    exp(-a^2/2) = 2^n (1 + e2): a is split so that a_hi^2 is exact, then a Cody-Waite reduction and a
//    degree-7 Taylor polynomial. x / (2a + c2) is kept as xr + xl (xl takes the rounding of x * rk and,
//    through the residual 1 - (2a + c2) rk, the reciprocal's own error), and both "1 +" are merged into
//    the last SFPMADs, so that only the last rounding counts in full:
//        x < 0:  GELU = 2^n (xr + xl)(1 + z),   x >= 0:  GELU = x - 2^n (xr + xl)(1 + z),
//    with 1 + z = T (1 + e2), so -|m| 2^n + max(x, 0) covers both signs (m has the sign of x).
//  - x <= -13.25: |GELU| < 2^-126, flushed: x - x gives 0, and NaN for NaN and -inf (as before).
// The steps where two products meet go through gelu_fp32_mad(), one SFPMAD each, and the residual
// does not reuse x * rk, so that the compiled code matches the bit-exact model the error figures
// come from.
constexpr float GELU_FP32_TAIL_END = -13.25f;
constexpr float GELU_FP32_CORE_LO = -0.5f;
constexpr float GELU_FP32_CORE_HI = 1.0f;
constexpr float GELU_FP32_C2 = 2.8284270763397217f;  // 2 sqrt2
constexpr float GELU_FP32_C4 = -9.17741870880127f;   // T(a) = 1 at a = -c4/2
constexpr float GELU_FP32_NEG_LOG2E = -1.44269504f;
constexpr float GELU_FP32_ROUND = 12582912.0f;               // 1.5 * 2^23: rounds to an integer, kept in the mantissa
constexpr float GELU_FP32_NEG_LN2_HI = -0.693145751953125f;  // 16 bits: n * ln2_hi is exact
constexpr float GELU_FP32_NEG_LN2_LO = -1.42860677e-6f;
// T = 1 + d P(d), P(d) = sum P[k] d^k
constexpr float GELU_FP32_P[10] = {
    -0.2061682492494583f,
    -0.007150455843657255f,
    0.01119319163262844f,
    0.0011088321916759014f,
    -0.0009243203094229102f,
    -0.0002816914930008352f,
    4.9176320317201316e-05f,
    5.127296390128322e-05f,
    1.3451865015667863e-05f,
    1.3184690033085644e-06f};
// Phi(x) = 1/2 + x R(x^2) on the core
constexpr float GELU_FP32_R[8] = {
    0.3989422917366028f,
    -0.06649038195610046f,
    0.009973556734621525f,
    -0.0011873256880789995f,
    0.00011542669381015003f,
    -9.430228601559065e-06f,
    6.507834768854082e-07f,
    -3.246868729434027e-08f};
// exp(r) = 1 + r Q(r), Taylor
constexpr float GELU_FP32_Q[7] = {1.0f, 0.5f, 0.16666667f, 0.041666668f, 0.008333334f, 0.0013888889f, 0.00019841270f};

sfpi_inline sfpi::vFloat gelu_fp32_mad(sfpi::vFloat a, sfpi::vFloat b, sfpi::vFloat c) {
    return __builtin_rvtt_sfpmad(a.get(), b.get(), c.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
}

// Reads the input from dst_reg[0] where it needs it and writes the result there, rather than keeping
// either in an LReg: with the reciprocal's own temporaries there is none to spare across the sequence.
sfpi_inline void calculate_gelu_fp32() {
    sfpi::vFloat x = sfpi::dst_reg[0];
    v_if(x > GELU_FP32_TAIL_END) {
        sfpi::vFloat a = sfpi::min(sfpi::abs(x), -GELU_FP32_TAIL_END);

        // exp(-a^2/2) = 2^n (1 + e2), with -a^2/2 - n ln2 = r1 + rl and r1 exact
        sfpi::vFloat ah = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vUInt>(a) & 0xFFFFF000u);
        sfpi::vFloat al = a - ah;                 // exact
        sfpi::vFloat hh = ah * (ah * 0.5f);       // exact
        sfpi::vFloat hl = al * (al * 0.5f + ah);  // a^2/2 = hh + hl
        sfpi::vFloat q = hh * GELU_FP32_NEG_LOG2E + GELU_FP32_ROUND;
        sfpi::vFloat nf = q - GELU_FP32_ROUND;
        // n in [-127, 0] sits in the low mantissa bits of q: its 9 low bits + 127, shifted into the
        // exponent field, are 2^n (n = -127 gives +0, as the result flushes there anyway).
        sfpi::vFloat s = sfpi::as<sfpi::vFloat>((sfpi::as<sfpi::vInt>(q) + 127) << 23);
        sfpi::vFloat r1 = nf * GELU_FP32_NEG_LN2_HI - hh;
        sfpi::vFloat rl = nf * GELU_FP32_NEG_LN2_LO - hl;
        sfpi::vFloat r = r1 + rl;
        sfpi::vFloat qp = GELU_FP32_Q[6] * r + GELU_FP32_Q[5];
        qp = qp * r + GELU_FP32_Q[4];
        qp = qp * r + GELU_FP32_Q[3];
        qp = qp * r + GELU_FP32_Q[2];
        qp = qp * r + GELU_FP32_Q[1];
        qp = qp * r + GELU_FP32_Q[0];
        sfpi::vFloat e2 = gelu_fp32_mad(r1, qp, rl * qp);

        // d = (2a + c4) / (2a + c2), x / (2a + c2) = xr + xl
        sfpi::vFloat sk = a * 2.0f + GELU_FP32_C2;
        sfpi::vFloat rk = sfpu_reciprocal<false>(sk);
        sfpi::vFloat t = gelu_fp32_mad(-sk, rk, sfpi::vFloat(1.0f));  // 1 - sk rk, one rounding
        sfpi::vFloat d = (a * 2.0f + GELU_FP32_C4) * rk;
        // min(x, 13.25): x is above -13.25 here; for x > 13.25 the product below is far under x anyway, and
        // +inf would turn the residual into inf - inf.
        sfpi::vFloat xi = sfpi::min(sfpi::dst_reg[0], -GELU_FP32_TAIL_END);
        sfpi::vFloat xr = xi * rk;
        sfpi::vFloat xl = xr * t + gelu_fp32_mad(xi, rk, -xr);
        sfpi::vFloat p = GELU_FP32_P[9] * d + GELU_FP32_P[8];
        p = p * d + GELU_FP32_P[7];
        p = p * d + GELU_FP32_P[6];
        p = p * d + GELU_FP32_P[5];
        p = p * d + GELU_FP32_P[4];
        p = p * d + GELU_FP32_P[3];
        p = p * d + GELU_FP32_P[2];
        p = p * d + GELU_FP32_P[1];
        p = p * d + GELU_FP32_P[0];
        sfpi::vFloat e1 = d * p;  // T - 1

        sfpi::vFloat z = e1 * e2 + (e1 + e2);                     // T (1 + e2) - 1
        sfpi::vFloat m = gelu_fp32_mad(xr, z, xl * z + xl) + xr;  // (xr + xl)(1 + z)
        sfpi::vFloat xc = sfpi::dst_reg[0];
        sfpi::vFloat result = sfpi::setsgn(m, 1) * s + sfpi::max(xc, 0.0f);

        v_if(xc >= GELU_FP32_CORE_LO && xc <= GELU_FP32_CORE_HI) {
            sfpi::vFloat u = xc * xc;
            sfpi::vFloat rp = GELU_FP32_R[7] * u + GELU_FP32_R[6];
            rp = rp * u + GELU_FP32_R[5];
            rp = rp * u + GELU_FP32_R[4];
            rp = rp * u + GELU_FP32_R[3];
            rp = rp * u + GELU_FP32_R[2];
            rp = rp * u + GELU_FP32_R[1];
            rp = rp * u + GELU_FP32_R[0];
            result = gelu_fp32_mad(u, rp, xc * 0.5f);
        }
        v_endif;
        sfpi::dst_reg[0] = result;
    }
    v_else {
        // |GELU| < 2^-126 (flushed): x - x is 0, and NaN for NaN and -inf.
        sfpi::vFloat xs = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = xs - xs;
    }
    v_endif;
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void calculate_gelu() {
    if constexpr (APPROXIMATION_MODE) {
        calculate_gelu_appx<ITERATIONS>();
    } else if constexpr (is_fp32_dest_acc_en) {
        // FP32 accurate mode: see calculate_gelu_fp32 above.
#pragma GCC unroll 0
        for (int d = 0; d < ITERATIONS; d++) {
            calculate_gelu_fp32();
            sfpi::dst_reg++;
        }
    } else {
        // BF16 accurate mode: piecewise CDF with Max ULP=1 vs true GELU.
        // unroll 8 fills the SFPU pipeline across 8 independent dst-tile chains.
        // -0.5/ln2 and the two highest CDF coefficients are loaded once and kept in LRegs for the whole
        // loop; the exp_21f coefficients come from Prgm1/2 (gelu_init). Prgm0 is left alone: the LReg form
        // is one instruction shorter here and keeps the reciprocal's convention for that register.
        sfpi::vFloat neg_half_one_ln2 = GELU_NEG_HALF_ONE_LN2;
        sfpi::vFloat cdf13 = GELU_CDF_CORE_C13, cdf11 = GELU_CDF_CORE_C11;
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::vFloat in = sfpi::dst_reg[0];
            sfpi::vFloat result = calculate_gelu_piecewise(in, neg_half_one_ln2, cdf13, cdf11);
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
            sfpi::dst_reg[0] = result;
            sfpi::dst_reg++;
        }
    }
}

// =============================================================================
// GELU tanh approximation in FP32:
//   0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
// =============================================================================

template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void calculate_gelu_tanh() {
    if constexpr (!is_fp32_dest_acc_en) {
        // 16-bit DEST holds BF16 here, as this body's own BF16 store assumes: the fitted kernel
        // (ckernel_sfpu_gelu_tanh_bf16.h) runs on every thread. FP32 DEST keeps this body.
        calculate_gelu_tanh_bf16<ITERATIONS>();
        return;
    }
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    constexpr float GELU_TANH_K = 0.044715f;

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];

        sfpi::vFloat x2 = x * x;
        sfpi::vFloat p = GELU_TANH_K * x2 + 1.0f;
        sfpi::vFloat q = x * p;
        sfpi::vFloat u = SQRT_2_OVER_PI * q;
        sfpi::vFloat t = _sfpu_tanh_fp32_accurate_(u);

        // reload due to register pressure
        x = sfpi::dst_reg[0];
        sfpi::vFloat half_x = 0.5f * x;
        sfpi::vFloat result = half_x * t + half_x;

        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

// The BF16 DEST kernel (ckernel_sfpu_gelu_tanh_bf16.h) reads none of the state tanh_init<false, true> writes.
template <bool is_fp32_dest_acc_en = true>
inline void gelu_tanh_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    if constexpr (is_fp32_dest_acc_en) {
        // initialise constants for _sfpu_tanh_fp32_accurate_
        tanh_init<false, true>();
    }
}

// =============================================================================
// Fast GELU tanh approximation (opt-in, BF16-grade):
//   0.5 * x * (1 + tanh(u)) == x * sigmoid(2u) == x / (1 + exp(-2u)),  u = sqrt(2/pi) * (x + 0.044715 * x^3)
// exp(-2u) = 2^(-2u * log2(e)) uses the exp_21f bit trick (_float_to_int32_for_exp_21f_) with a degree-4
// polynomial for 2^f (max relative error 1.5e-5, below; exp_21f's quadratic is 1.7e-3), then two Newton steps on
// the reciprocal. Max error vs torch gelu(approximate="tanh") is ~1e-6 absolute, <= 1 BF16 ULP, in about
// 22 SFPU ops against ~38 for calculate_gelu_tanh. For FP32 outputs, prefer calculate_gelu_tanh.
// =============================================================================

// 2^f on [0, 1) as 1 + c1 f + ... + c4 f^4, fitted for relative error (max 1.5e-5) with zero mean error: a one-sided
// error biases |GELU| in one direction, which accumulates through a residual stream. c0 = 1 and c2..c4 are rounded
// to BF16 so each loads with one SFPLOADI; c1 lives in a programmable constant. The 2^-23 mantissa scale is folded in
// (c_k * 2^(-23k), which keeps them BF16-exact). setexp() below overwrites the exponent, so the polynomial must stay
// in [1, 2) for every mantissa: it spans [1, 1.99997] over all 2^23.
constexpr float GELU_TANH_FAST_EXP2_C1 = 8.2622300113e-08f;  // vConstFloatPrgm2
constexpr float GELU_TANH_FAST_EXP2_C2 = 3.4278135885e-15f;
constexpr float GELU_TANH_FAST_EXP2_C3 = 8.8508325543e-23f;
constexpr float GELU_TANH_FAST_EXP2_C4 = 2.7117093617e-30f;
// log2 of exp(-2u) = x * (A + B * x^2), u = sqrt(2/pi) * (x + 0.044715 * x^3).
constexpr float GELU_TANH_FAST_A = -2.3022081852e+00f;  // -2 * sqrt(2/pi) * log2(e), vConstFloatPrgm0
constexpr float GELU_TANH_FAST_B = -1.0294324160e-01f;  // A * 0.044715, vConstFloatPrgm1

template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void calculate_gelu_tanh_fast() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];

        // Biased log2 of exp(-2u). Clamped so the exponent stays finite: 0 gives exp(-2u) ~ 0 (result x),
        // 254 gives exp(-2u) ~ 2^127, whose reciprocal flushes to 0 (result 0).
        sfpi::vFloat x2 = x * x;
        sfpi::vFloat t = x2 * sfpi::vConstFloatPrgm1 + sfpi::vConstFloatPrgm0;
        sfpi::vFloat xlog2 = x * t + 127.0f;
        xlog2 = sfpi::clamp(xlog2, 0.0f, 254.0f);

        sfpi::vFloat z = sfpi::as<sfpi::vFloat>(_float_to_int32_for_exp_21f_(xlog2));
        sfpi::vInt exponential_part = sfpi::exexp(z, sfpi::ExponentMode::Biased);
        sfpi::vMag fractional_part = sfpi::exman(z);
        sfpi::vFloat frac = sfpi::convert<sfpi::vFloat>(fractional_part, sfpi::RoundMode::Nearest);
        frac = PolynomialEvaluator::eval(
            frac, 1.0f, sfpi::vConstFloatPrgm2, GELU_TANH_FAST_EXP2_C2, GELU_TANH_FAST_EXP2_C3, GELU_TANH_FAST_EXP2_C4);
        sfpi::vFloat e = sfpi::setexp(frac, exponential_part);

        // d >= 1, so no zero/inf/NaN cases: approximate reciprocal plus two branch-free Newton steps. Each step
        // lands at or below 1/d, so a single step would bias |GELU| low; the second makes that bias negligible.
        sfpi::vFloat den = e + 1.0f;
        sfpi::vFloat r = sfpi::approx_recip(den);
        r = r * (2.0f - den * r);
        r = r * (2.0f - den * r);
        sfpi::vFloat result = x * r;

        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

inline void gelu_tanh_fast_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpi::vConstFloatPrgm0 = GELU_TANH_FAST_A;
    sfpi::vConstFloatPrgm1 = GELU_TANH_FAST_B;
    sfpi::vConstFloatPrgm2 = GELU_TANH_FAST_EXP2_C1;
}

// =============================================================================
// GELU Derivative - Polynomial Approximation
// =============================================================================
// GELU'(x) = Φ(x) + x*φ(x) where Φ is CDF, φ is PDF of standard normal
//
// Uses the identity GELU'(x) + GELU'(-x) = 1 (provable from Φ(x) + Φ(-x) = 1
// and φ(x) = φ(-x)), so GELU'(x) - 0.5 is an odd function of x, expressible as
// x * h(x²) for some function h. This halves the polynomial degree.
//
// Three active regions (plus zero default):
//   x >= 3.1719:          Saturation to 1
//   -3 <= x < 3.1719:     Core: 0.5 + x * h(x²), degree-8 in u=x²
//   -13.375 < x < -3:     Asymptotic: x * exp(-x²/2) with Mills ratio correction
//   x <= -13.375:          Zero (BF16 natural saturation)
// =============================================================================

// Degree-8 polynomial h(u) for GELU'(x) = 0.5 + x * h(x²) over [-3, 3.1719]
// Exploits odd-function decomposition: only 9 coefficients instead of 17.
// Evaluation: 1 MUL (u=x²) + 9 MAD (Horner on u) + 1 MUL (x*h) + 1 ADD (+0.5)
// = ~12 ops, vs ~32 ops for degree-16 in x.
// Coefficients from Sollya fpminimax.
constexpr float GELU_DERIV_H0 = 7.9788309336e-01f;
constexpr float GELU_DERIV_H1 = -2.6593554020e-01f;
constexpr float GELU_DERIV_H2 = 5.9766173363e-02f;
constexpr float GELU_DERIV_H3 = -9.4142099842e-03f;
constexpr float GELU_DERIV_H4 = 1.1061388068e-03f;
constexpr float GELU_DERIV_H5 = -9.7448595625e-05f;
constexpr float GELU_DERIV_H6 = 6.0921474869e-06f;
constexpr float GELU_DERIV_H7 = -2.3764030743e-07f;
constexpr float GELU_DERIV_H8 = 4.2734988881e-09f;

// Saturation threshold: GELU'(x) rounds to exactly 1 in BF16 for x >= 3.1719. Both destination
// arms below test it (the fp32 arm as -x <= -GELU_DERIV_SAT_ONE), so it lives in one place.
constexpr float GELU_DERIV_SAT_ONE = 3.1719f;

// GELU Derivative Evaluation with Polynomial Approximation
// Saturation thresholds derived from exhaustive BF16 research (DAZ+FTZ model):
// - Zero saturation: x <= -13.375 (GELU'(x) becomes 0 in BF16)
// - One saturation: x >= 3.1719 (GELU'(x) becomes exactly 1 in BF16)
// Note: GELU'(x) has a "hump" exceeding 1.0 for x in [0.77, 3.16]
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en>
sfpi_inline sfpi::vFloat calculate_gelu_derivative_simple(sfpi::vFloat x) {
    sfpi::vFloat result = 0.0f;  // Default: 0 for x <= -13.375

    // NaN (fp32 destination only). The region tests are sign-magnitude ordered compares, which
    // sort +NaN above +inf and -NaN below -inf, so +NaN used to saturate to 1.0 and -NaN to fall
    // through to 0 (tenstorrent/tt-llk#1701 item 12). x*1 and x*-1 are exact for every other
    // input (a denormal flushes to a zero, which lands in the same region) and turn every NaN
    // into the canonical +NaN. Testing -x <= -GELU_DERIV_SAT_ONE then keeps NaN out of the
    // saturation region, and x >= -3 sends it into the polynomial, which propagates it.
    // Hoisting x*x, which both remaining regions computed separately before, offsets one of the
    // two SFPMADs; net +1 instruction per row.
    // The products must be raw SFPMADs: written as x * 1.0f / -x, sfpi is free to fold the
    // multiply by one away and to lower the negation to a sign flip, neither of which touches
    // a NaN, and the canonicalisation would silently be lost.
    // A bfloat16 destination keeps the plain compares: convert<vFloat16b> below (SFPSTOCHRND)
    // turns any NaN into an infinity, so that arm could not return NaN anyway.
    sfpi::vFloat neg_x, x2;
    if constexpr (is_fp32_dest_acc_en) {
        sfpi::vFloat zero = 0.0f;
        sfpi::vFloat one = 1.0f;
        sfpi::vFloat neg_one = -1.0f;
        neg_x = __builtin_rvtt_sfpmad(x.get(), neg_one.get(), zero.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
        x = __builtin_rvtt_sfpmad(x.get(), one.get(), zero.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
        x2 = x * x;
    }

    // For x >= GELU_DERIV_SAT_ONE, output saturates to 1 (verified saturation threshold)
    v_if(is_fp32_dest_acc_en ? sfpi::vBool(neg_x <= -GELU_DERIV_SAT_ONE) : sfpi::vBool(x >= GELU_DERIV_SAT_ONE)) { result = 1.0f; }
    // Core region [-3, 3.1719]: GELU'(x) = 0.5 + x * h(x²)
    // Odd-function decomposition: GELU'(x) + GELU'(-x) = 1, so GELU'(x) - 0.5
    // is odd and can be written as x * h(x²). Degree-8 in u=x² (~12 ops vs ~32).
    v_elseif(x >= -3.0f) {
        sfpi::vFloat u = is_fp32_dest_acc_en ? x2 : x * x;
        sfpi::vFloat h = PolynomialEvaluator::eval(
            u,
            GELU_DERIV_H0,
            GELU_DERIV_H1,
            GELU_DERIV_H2,
            GELU_DERIV_H3,
            GELU_DERIV_H4,
            GELU_DERIV_H5,
            GELU_DERIV_H6,
            GELU_DERIV_H7,
            GELU_DERIV_H8);
        result = 0.5f + x * h;
    }
    // Tail region (-13.375, -3): asymptotic formula with fused x*exp(t)
    // LEFT polynomial eliminated — the asymptotic formula achieves Max ULP ≤ 1
    // across the entire (-13.375, -3) range.
    // GELU'(x) ≈ φ(x) * (x - 1/x + 1/x³) where φ(x) = exp(-x²/2) / sqrt(2π)
    //
    // Uses x_times_exp_negative_tail() for fused x * exp(t) to avoid intermediate
    // underflow. Cody-Waite range reduction + degree-5 Taylor + direct exponent
    // bit manipulation.
    //
    // For APPROXIMATION_MODE=true: use simple x*φ(x) (~1% relative error)
    // For APPROXIMATION_MODE=false: use Mills ratio correction (<0.01% relative error)
    v_elseif(x > -13.375f) {
        constexpr float INV_SQRT_2PI = 0.3989422804014327f;  // 1/sqrt(2*pi)

        if constexpr (!is_fp32_dest_acc_en) {
            x2 = x * x;
        }
        sfpi::vFloat t = x2 * (-0.5f);  // t = -x²/2

        sfpi::vFloat x_exp = x_times_exp_negative_tail(x, t);

        if constexpr (APPROXIMATION_MODE) {
            result = x_exp * INV_SQRT_2PI;
        } else {
            // 1 NR step suffices for BF16 (7 mantissa bits); FP32 needs 2 steps (23 bits).
            sfpi::vFloat inv_x2 = sfpu_reciprocal_iter<is_fp32_dest_acc_en ? 2 : 1>(x2);  // 1/x²
            sfpi::vFloat inv_x4 = inv_x2 * inv_x2;                                        // 1/x⁴
            sfpi::vFloat correction = 1.0f - inv_x2 + inv_x4;
            result = x_exp * INV_SQRT_2PI * correction;
        }
    }
    // For x <= -13.375, saturate to 0
    v_endif;

    return result;
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void calculate_gelu_derivative_polynomial() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat val = sfpi::dst_reg[0];
        sfpi::vFloat result = calculate_gelu_derivative_simple<APPROXIMATION_MODE, is_fp32_dest_acc_en>(val);
        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE>
inline void gelu_derivative_polynomial_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    if constexpr (!APPROXIMATION_MODE) {
        // Call sfpu_reciprocal_init directly: gelu derivative uses sfpu_reciprocal_iter
        // inline (not _calculate_reciprocal_internal_), so SFPLOADMACRO fast-path init is
        // not needed. On BH, _init_reciprocal_ omits sfpu_reciprocal_init (it only
        // configures SFPLOADMACRO macros), so vConstFloatPrgm0=2.0f would be unset.
        //
        // Not keyed on is_fp32_dest_acc_en: the template arg to sfpu_reciprocal_iter<N>
        // selects the Newton-Raphson step count (2 for FP32, 1 for BF16), but
        // sfpu_reciprocal_init only seeds the initial estimate and does not vary
        // with N. A single <false> call therefore covers both precisions. The
        // asymmetry vs gelu_init() (which gained an fp32-specific branch) is
        // intentional — the derivative path has no LUT to load.
        sfpu_reciprocal_init<false>();
    }
}

}  // namespace ckernel::sfpu

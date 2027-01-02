// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_ops.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_exp.h"  // _float_to_int32_for_exp_21f_ (BF16 CDF path)
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_polyval.h"
#include "ckernel_sfpu_recip.h"
#include "ckernel_sfpu_tanh.h"  // _sfpu_tanh_fp32_accurate_ for gelu_tanh
#include "ckernel_sfpu_gelu_tanh_bf16.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "sfpi.h"

namespace ckernel::sfpu {

// =============================================================================
// Approximate GELU - 6-segment piecewise-linear LUT
// =============================================================================
// GELU(x) ~= 0.5 * x + f(|x|), f from the SFPU LUT unit; same table and math as Blackhole.
// gelu_init loads the table into the LUT config registers, overwriting the SFPU constants in
// LReg9-12, so no sfpi code that needs them may run between the init and the loop.
//
// Passes are pipelined (4 slots each): the next pass's load and the previous pass's store sit
// between the MAD and the LUT. The store advances Dest through ADDR_MOD_6, set by gelu_init<true>.
// Values carried between passes are pinned through l_reg[] so the recorded body ends in the state it
// starts in. Quasar cannot execute while recording, so the body is recorded, then replayed per pass.
// =============================================================================

// Approximate GELU math: 0.5 * x + f(|x|), f from the SFPU LUT. init_op() overwrites the SFPU constants in LReg9-14
// with the table: no sfpi code that needs them may run between it and the rows.
struct GeluAppxMath {
    using value_type = sfpi::vFloat;

    // 0.5, kept in a register across the rows.
    struct Setup {
        sfpi::vFloat half;
    };

    static void init_op() {
        // Segment slopes/intercepts, packed hi/lo the way SFPLUTFP32's FP16 6-entry mode 1 reads
        // them. Same values as the Blackhole table (l_reg0 = 0x37E7322B, l_reg4 = 0xB12286D8, ...).
        sfpi::lut_init(
            sfpi::sLut16si(0.1928f, -0.00010443f),
            sfpi::sLut16si(0.4939f, -0.1604f),
            sfpi::sLut16si(0.6188f, -0.2795f),
            sfpi::sLut16si(0.6099f, -0.2635f),
            sfpi::sLut16si(0.5402f, -0.1194f),
            sfpi::sLut16si(0.5000f, 0.0f));
    }

    sfpi_inline static Setup setup() { return {0.5f}; }

    sfpi_inline static sfpi::vFloat apply(const Setup& setup, sfpi::vFloat in) {
        return in * setup.half + sfpi::lut<sfpi::LutMode::Fp16x6_HWM3>(in, sfpi::LutSign::Update);
    }
};

inline constexpr sfpi::LRegs GELU_APPX_HALF_LREG = sfpi::LRegs::LReg0;
inline constexpr sfpi::LRegs GELU_APPX_RESULT_LREG = sfpi::LRegs::LReg1;
inline constexpr unsigned GELU_APPX_REPLAY_START = 0;
inline constexpr unsigned GELU_APPX_REPLAY_LEN = 4;

template <int ITERATIONS = SFPU_ITERATIONS>
inline void calculate_gelu_appx() {
    static_assert(ITERATIONS >= 1, "calculate_gelu_appx needs at least one pass");

    sfpi::l_reg[GELU_APPX_HALF_LREG] = sfpi::vFloat(0.5f);
    {
        sfpi::vFloat half = sfpi::l_reg[GELU_APPX_HALF_LREG];
        sfpi::vFloat in = sfpi::dst_reg[0];
        sfpi::l_reg[GELU_APPX_RESULT_LREG] =
            in * half + sfpi::lut<sfpi::LutMode::Fp16x6_HWM3>(in, sfpi::LutSign::Update);
        sfpi::l_reg[GELU_APPX_HALF_LREG] = half;
    }
    // Body for pass r: load pass r+1, store pass r (Dest += SFP_ROWS), lut pass r+1, mad pass r+1.
    TTI_REPLAY(GELU_APPX_REPLAY_START, GELU_APPX_REPLAY_LEN, 0, 0, 0, 1);
    {
        sfpi::vFloat half = sfpi::l_reg[GELU_APPX_HALF_LREG];
        sfpi::vFloat result = sfpi::l_reg[GELU_APPX_RESULT_LREG];
        sfpi::vFloat in = sfpi::dst_reg[1];
        sfpi::dst_reg[0].mode(ADDR_MOD_6) = result;
        sfpi::l_reg[GELU_APPX_RESULT_LREG] =
            in * half + sfpi::lut<sfpi::LutMode::Fp16x6_HWM3>(in, sfpi::LutSign::Update);
        sfpi::l_reg[GELU_APPX_HALF_LREG] = half;
    }
#pragma GCC unroll 8
    for (int d = 1; d < ITERATIONS; d++) {
        TTI_REPLAY(GELU_APPX_REPLAY_START, GELU_APPX_REPLAY_LEN, 0, 0, 0, 0);
    }
    sfpi::dst_reg[0].mode(ADDR_MOD_6) = sfpi::vFloat(sfpi::l_reg[GELU_APPX_RESULT_LREG]);
}

// =============================================================================
// Forward GELU - Piecewise CDF Approximation
// =============================================================================
// GELU(x) = x * Phi(x) where Phi(x) = 0.5*(1+erf(x/sqrt(2))) is the CDF
//
// Three active regions (plus zero default):
//   x >= 2.78125:                  Identity (result = x)
//   -3.125 <= x < 2.78125:         Core CDF polynomial (degree-13 in u=x²)
//   -5.54259443 < x < -3.125:      Moroz exp_21f: GELU = x · round_to_grid(H), H = 2^(Q(x) - 127)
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

// Every constant is reloaded each pass: one SFPLOADI if it is exact in bf16 or fp16a, two otherwise.
// So all coefficients are fitted on those grids, except the four marked Prgm, which gelu_init puts in
// the programmable constant registers. Fitted on all bf16 inputs for the fewest results that differ
// from torch: 37 of 58298 normal inputs, each by 1 ULP.

// Degree-13 CDF polynomial for Phi(x) over [-3.125, 2.78125]
// Phi(x) = 0.5 + x * p(x²); only odd powers.
constexpr float GELU_CDF_CORE_C0 = 5.000000000e-01f;
constexpr float GELU_CDF_CORE_C1 = 3.9887374640e-01f;    // Prgm0
constexpr float GELU_CDF_CORE_C3 = -6.6067621112e-02f;   // Prgm1
constexpr float GELU_CDF_CORE_C5 = 9.5703462139e-03f;    // Prgm2
constexpr float GELU_CDF_CORE_C7 = -1.0137557983e-03f;   // fp16a
constexpr float GELU_CDF_CORE_C9 = 7.3492527008e-05f;    // fp16a
constexpr float GELU_CDF_CORE_C11 = -3.2186508179e-06f;  // bf16
constexpr float GELU_CDF_CORE_C13 = 6.3329935074e-08f;   // bf16

// Exp region: H(x) = ½·erfc(|x|/√2) = 2^(Q(x) - 127), Q quadratic in x (log2 error 1.7e-3).
constexpr float GELU_EXP_Q0 = 1.2540007019e+02f;   // Prgm3
constexpr float GELU_EXP_Q1 = 5.7226562500e-01f;   // bf16
constexpr float GELU_EXP_Q2 = -6.9091796875e-01f;  // fp16a
// 2^frac ≈ 1 + C1·m + C2·m², m the 23-bit mantissa as an integer.
constexpr float GELU_EXP_C1 = 7.8231096268e-08f;  // bf16
constexpr float GELU_EXP_C2 = 4.7739590059e-15f;  // bf16

// Same bf16 inputs as -5.54259443 (the first x where libm erff = -1), but fp16a-exact.
constexpr float GELU_SAT_BF16 = -5.546875f;

// Forward GELU Evaluation with CDF Polynomial Approximation
// GELU(x) = x * Phi(x) where Phi is approximated piecewise
sfpi_inline sfpi::vFloat calculate_gelu_piecewise(sfpi::vFloat x) {
    sfpi::vFloat result = 0.0f;  // Default: 0 for x <= -5.54259443 (torch saturation)
    sfpi::vFloat x2 = x * x;

    v_if(x > GELU_SAT_BF16) {
        // Core polynomial first, as an interleaved even/odd split in x⁴, so its MADs overlap the exp
        // chain below. PolynomialEvaluator's split of 7 coefficients would add a C11 + x⁴·0 MAD.
        sfpi::vFloat x4 = x2 * x2;
        sfpi::vFloat even = GELU_CDF_CORE_C9 + x4 * GELU_CDF_CORE_C13;
        sfpi::vFloat odd = GELU_CDF_CORE_C7 + x4 * GELU_CDF_CORE_C11;
        even = sfpi::vConstFloatPrgm2 + x4 * even;
        odd = sfpi::vConstFloatPrgm1 + x4 * odd;
        even = sfpi::vConstFloatPrgm0 + x4 * even;
        sfpi::vFloat odd_poly = even + x2 * odd;
        sfpi::vFloat phi = GELU_CDF_CORE_C0 + x * odd_poly;

        // H = 2^(Q(x) - 127) via Moroz exp_21f.
        sfpi::vFloat xlog2 = PolynomialEvaluator::eval(x, sfpi::vConstFloatPrgm3, GELU_EXP_Q1, GELU_EXP_Q2);

        sfpi::vInt z = _float_to_int32_for_exp_21f_(xlog2);
        sfpi::vInt exponential_part = sfpi::exexp(sfpi::as<sfpi::vFloat>(z), sfpi::ExponentMode::Biased);
        sfpi::vMag fractional_part = sfpi::exman(sfpi::as<sfpi::vFloat>(z));

        sfpi::vFloat frac = sfpi::convert<sfpi::vFloat>(fractional_part, sfpi::RoundMode::Nearest);
        frac = PolynomialEvaluator::eval(frac, 1.0f, GELU_EXP_C1, GELU_EXP_C2);
        sfpi::vFloat H = sfpi::setexp(frac, exponential_part);

        // Exp region (-5.54259443, -3.125]: GELU = x · round_to_grid(H).
        // Round H to the nearest multiple of 2⁻²⁵: adding 0.375 = (2²³+2²²)·2⁻²⁵ shifts H's
        // 2⁻²⁵ place to the FP32 round-to-nearest-even boundary (safe since H ∈ [3e-8, 9e-4] ≪ 0.25),
        // so (H + 0.375) - 0.375 == round(H / 2⁻²⁵) · 2⁻²⁵. In the deep tail (-5.5426, -4.828]
        // this reproduces torch's exact float32 erfc staircase (0 BF16 ULP); above -4.828 the
        // 2⁻²⁵ grid is far finer than BF16 so rounding is lossless. One constant serves the
        // whole exp region — no separate branch or multiply.
        constexpr float ROUND_TO_GRID = 0.375f;
        sfpi::vFloat Hs = (H + ROUND_TO_GRID) - ROUND_TO_GRID;
        result = x * Hs;

        // Core CDF region (-3.125, 2.78125]: GELU = x · Phi_core(x).
        // Blackhole narrows with >=. Strict > here because a float >= is unreliable at the boundary
        // itself on Quasar (issue #50208), and each fit is closed at its own end anyway: the H-form
        // covers (-5.54259443, -3.125] and the core polynomial [-3.125, 2.78125].
        v_and(x > -3.125f);
        result = x * phi;

        // Identity region x > 2.78125.
        v_and(x > 2.78125f);
        result = x;
    }
    v_endif

    return result;
}

// =============================================================================
// FP32 accurate GELU - rational erf, coefficients kept out of the per-pass SFPLOADIs
// =============================================================================
// GELU(x) = x * (0.5 + x * P(t) / Q(t)), t = x^2; erf rational of Blackhole's ERF_LUT [2..35] with coefficient j
// scaled by 2^-j (and 0.5/sqrt(2) for P).
// A coefficient costs two SFPLOADIs per pass, so the first 3 stay in Prgm1..3 (gelu_init; Prgm0 holds Newton's 2.0)
// and the next 4 in LRegs for the unrolled call.
constexpr int GELU_FP32_NUM_TERMS = 8;
constexpr int GELU_FP32_DEN_TERMS = 8;
constexpr double GELU_FP32_NUM_SCALE = 0.35355339059327376;  // 0.5 / sqrt(2)
// p0..p7 and q1..q8 of the rational in s = x^2 / 2, as in Blackhole's ERF_LUT.
constexpr float GELU_ERF_P[GELU_FP32_NUM_TERMS] = {
    1.1283791065e+00f,
    2.1477432549e-01f,
    6.2133435160e-02f,
    5.6230435148e-03f,
    6.1307044234e-04f,
    1.7678321456e-05f,
    2.7384647439e-08f,
    -2.8632063387e-10f};
constexpr float GELU_ERF_Q[GELU_FP32_DEN_TERMS] = {
    5.2367275953e-01f,
    1.2961706519e-01f,
    1.9642570987e-02f,
    1.9545555115e-03f,
    1.3179056987e-04f,
    1.3156344494e-06f,
    -3.5153888689e-09f,
    -6.7350725691e-12f};

constexpr double gelu_fp32_pow2_neg(int j) {
    double v = 1.0;
    for (int i = 0; i < j; i++) {
        v *= 0.5;
    }
    return v;
}

// Slot 2i is numerator p[7 - i], slot 2i + 1 is denominator q[8 - i], in the order the Horner chains use them.
constexpr float gelu_fp32_slot_value(int slot) {
    const int i = slot / 2;
    if (slot % 2 == 0) {
        const int j = GELU_FP32_NUM_TERMS - 1 - i;  // p_j
        return static_cast<float>(static_cast<double>(GELU_ERF_P[j]) * gelu_fp32_pow2_neg(j) * GELU_FP32_NUM_SCALE);
    }
    const int j = GELU_FP32_DEN_TERMS - i;  // q_j
    return static_cast<float>(static_cast<double>(GELU_ERF_Q[j - 1]) * gelu_fp32_pow2_neg(j));
}

// Evaluated at compile time, so no double arithmetic reaches the TRISC.
template <int SLOT>
inline constexpr float gelu_fp32_slot_v = gelu_fp32_slot_value(SLOT);

struct GeluFp32LRegs {
    sfpi::vFloat h0, h1, h2, h3;
};

// No coefficient kept in an LReg: slots 3..6 are loaded on each pass. For rows that hold x in an LReg (SrcS).
struct GeluFp32NoLRegs {};

template <int SLOT>
sfpi_inline sfpi::vFloat gelu_fp32_coeff(const GeluFp32LRegs& r) {
    if constexpr (SLOT == 0) {
        return sfpi::vConstFloatPrgm1;
    } else if constexpr (SLOT == 1) {
        return sfpi::vConstFloatPrgm2;
    } else if constexpr (SLOT == 2) {
        return sfpi::vConstFloatPrgm3;
    } else if constexpr (SLOT == 3) {
        return r.h0;
    } else if constexpr (SLOT == 4) {
        return r.h1;
    } else if constexpr (SLOT == 5) {
        return r.h2;
    } else if constexpr (SLOT == 6) {
        return r.h3;
    } else {
        return gelu_fp32_slot_v<SLOT>;
    }
}

template <int SLOT>
sfpi_inline sfpi::vFloat gelu_fp32_coeff(const GeluFp32NoLRegs&) {
    if constexpr (SLOT == 0) {
        return sfpi::vConstFloatPrgm1;
    } else if constexpr (SLOT == 1) {
        return sfpi::vConstFloatPrgm2;
    } else if constexpr (SLOT == 2) {
        return sfpi::vConstFloatPrgm3;
    } else {
        return gelu_fp32_slot_v<SLOT>;
    }
}

// Horner step I adds the next coefficient to both chains; Q has one more step, its constant 1. The two chains
// alternate so no SFPMAD waits on the one right before it.
template <int I>
sfpi_inline void gelu_fp32_horner(sfpi::vFloat& numer, sfpi::vFloat& denom, sfpi::vFloat t, const GeluFp32LRegs& r) {
    if constexpr (I < GELU_FP32_DEN_TERMS) {
        denom = denom * t + gelu_fp32_coeff<2 * I + 1>(r);
    } else if constexpr (I == GELU_FP32_DEN_TERMS) {
        denom = denom * t + 1.0f;  // 1.0 is a constant register, no load
    }
    if constexpr (I < GELU_FP32_NUM_TERMS) {
        numer = numer * t + gelu_fp32_coeff<2 * I>(r);
    }
    if constexpr (I < GELU_FP32_DEN_TERMS || I + 1 < GELU_FP32_NUM_TERMS) {
        gelu_fp32_horner<I + 1>(numer, denom, t, r);
    }
}

// Horner step I of gelu_fp32_rational and the steps after it, for the coefficients of REGS (GeluFp32LRegs or
// GeluFp32NoLRegs). A step adds the next coefficient to both chains; Q has one more step, its constant 1. The two
// chains alternate so no SFPMAD waits on the one right before it.
template <int I, typename REGS>
sfpi_inline void gelu_fp32_rational_step(sfpi::vFloat& numer, sfpi::vFloat& denom, sfpi::vFloat t, const REGS& r) {
    if constexpr (I < GELU_FP32_DEN_TERMS) {
        denom = denom * t + gelu_fp32_coeff<2 * I + 1>(r);
    } else if constexpr (I == GELU_FP32_DEN_TERMS) {
        denom = denom * t + 1.0f;  // 1.0 is a constant register, no load
    }
    if constexpr (I < GELU_FP32_NUM_TERMS) {
        numer = numer * t + gelu_fp32_coeff<2 * I>(r);
    }
    if constexpr (I < GELU_FP32_DEN_TERMS || I + 1 < GELU_FP32_NUM_TERMS) {
        gelu_fp32_rational_step<I + 1, REGS>(numer, denom, t, r);
    }
}

// First float above -5.54259443 (0xc0b15cef), the first x where libm erff=-1.0; x below it gives 0.
constexpr float GELU_FP32_SAT_NEXT = -5.54259396f;  // 0xc0b15cee

// The P and Q chains at t = min(x^2, 200). Clamping x^2 at 200 clamps |x/√2| at 10, where erf is already +-1, and
// keeps the chains finite for inf.
template <typename REGS>
sfpi_inline void gelu_fp32_rational(sfpi::vFloat t, const REGS& r, sfpi::vFloat& numer, sfpi::vFloat& denom) {
    denom = gelu_fp32_coeff<1>(r) * t + gelu_fp32_coeff<3>(r);
    numer = gelu_fp32_coeff<0>(r) * t + gelu_fp32_coeff<2>(r);
    gelu_fp32_rational_step<2, REGS>(numer, denom, t, r);
}

// The CDF phi from numer = x * P(t) and denom = Q(t).
sfpi_inline sfpi::vFloat gelu_fp32_cdf(sfpi::vFloat numer, sfpi::vFloat denom) {
    // Q >= 1, so 1/Q needs no 0 / inf / NaN guard. Two Newton steps on the LUT seed.
    sfpi::vFloat y = sfpi::approx_recip(denom);
    y = y * (sfpi::vConstFloatPrgm0 - denom * y);
    y = y * (sfpi::vConstFloatPrgm0 - denom * y);

    // numer * y = 0.5 * erf(x/√2), so phi = 0.5 + numer * y is the CDF, from one SFPMAD. Blackhole
    // rounds erf_val to fp32 first, which puts phi on a 2^-25 grid, and guards the level where it
    // rounds erf to -1.0 with
    //   v_if (erf_val == -1.0f) { result = x * 2^-25; }
    // Without the rounded erf_val, the negative tail here is not bit-identical to Blackhole or
    // torch fp32. The 2^-25 floor still gives Blackhole's x * 2^-25 where phi falls below it, and
    // min(phi, 1) stands in for Blackhole's clamp of erf_val at 1.
    constexpr float HALF_ULP_AT_1 = 2.9802322387695313e-08f;  // 2^-25
    sfpi::vFloat phi = numer * y + 0.5f;
    phi = sfpi::max(phi, HALF_ULP_AT_1);  // phi < 2^-25: Blackhole's erf_val == -1 level
    phi = sfpi::min(phi, 1.0f);           // erf_val >= 1, and x > 10*sqrt(2), where t is clamped but x is not
    return phi;
}

// Accurate GELU math. IS_FP32: the fp32 rational-erf path; false takes the piecewise CDF and rounds to bf16.
template <bool IS_FP32>
struct GeluMath {
    using value_type = sfpi::vFloat;

    static void init_op() {
        if constexpr (IS_FP32) {
            // FP32 accurate mode: Newton's 2.0 in Prgm0, and the first three erf coefficients in Prgm1..3.
            _init_reciprocal_<false /*APPROXIMATION_MODE*/>();
            sfpi::vConstFloatPrgm1 = gelu_fp32_slot_v<0>;
            sfpi::vConstFloatPrgm2 = gelu_fp32_slot_v<1>;
            sfpi::vConstFloatPrgm3 = gelu_fp32_slot_v<2>;
        } else {
            // BF16 accurate mode: the full-fp32 coefficients of calculate_gelu_piecewise.
            sfpi::vConstFloatPrgm0 = GELU_CDF_CORE_C1;
            sfpi::vConstFloatPrgm1 = GELU_CDF_CORE_C3;
            sfpi::vConstFloatPrgm2 = GELU_CDF_CORE_C5;
            sfpi::vConstFloatPrgm3 = GELU_EXP_Q0;
        }
    }

    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat x) {
        if constexpr (IS_FP32) {
            // FP32 accurate mode: GELU(x) = x * (0.5 + 0.5 * erf(x/√2)) with an 8/8 rational in t = x^2 from
            // Blackhole's ERF_LUT (see above); test_gelu_accurate_fp32_bounds holds it to FP64.
            // x stays in an LReg here, so no coefficient does: see SfpuDestOp<GeluMath<true>> for the Dest loop that
            // keeps four.
            sfpi::vFloat t = sfpi::min(x * x, 200.0f);
            sfpi::vFloat numer, denom;
            gelu_fp32_rational(t, GeluFp32NoLRegs{}, numer, denom);
            sfpi::vFloat phi = gelu_fp32_cdf(numer * x, denom);
            sfpi::vFloat result = x * phi;
            v_if(x < GELU_FP32_SAT_NEXT) { result = 0.0f; }  // x <= -5.54259443: torch saturation
            v_endif;
            return result;
        } else {
            // BF16 accurate mode: piecewise CDF with Max ULP=1 vs true GELU.
            sfpi::vFloat result = calculate_gelu_piecewise(x);
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
            return result;
        }
    }
};

/** @brief Math of op::Gelu<APPROXIMATION_MODE> on Dest and SrcS: the LUT math, or the accurate one of the layout. */
template <bool APPROXIMATION_MODE, sfpi::DataLayout LAYOUT>
struct math_for<op::Gelu<APPROXIMATION_MODE>, LAYOUT> {
    using type = std::conditional_t<APPROXIMATION_MODE, GeluAppxMath, GeluMath<LAYOUT == sfpi::DataLayout::F32>>;
};

/**
 * @brief Program the constants the selected GELU implementation reads.
 *
 * @tparam APPROXIMATION_MODE: Select the LUT path (loads the 6-segment table), values = <true/false>
 * @tparam is_fp32_dest_acc_en: For the non-approximate path, select the fp32 rational-erf variant. It
 *         programs Newton's 2.0 into vConstFloatPrgm0 and the first three erf coefficients into
 *         vConstFloatPrgm1..3; an op chained after gelu must program any of them it reads.
 * @note The surrounding @ref llk_math_eltwise_unary_sfpu_init resets the counters, so unlike the
 *       Blackhole kernel this init only programs constants.
 */
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en>
inline void gelu_init() {
    if constexpr (APPROXIMATION_MODE) {
        // calculate_gelu_appx stores through ADDR_MOD_6: Dest += SFP_ROWS per pass.
        addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = ckernel::math::SFP_ROWS}}.set(ADDR_MOD_6);

        // Segment slopes/intercepts, packed hi/lo the way SFPLUTFP32's FP16 6-entry mode 1 reads
        // them. Same values as the Blackhole table (l_reg0 = 0x37E7322B, l_reg4 = 0xB12286D8, ...).
        sfpi::lut_init(
            sfpi::sLut16si(0.1928f, -0.00010443f),
            sfpi::sLut16si(0.4939f, -0.1604f),
            sfpi::sLut16si(0.6188f, -0.2795f),
            sfpi::sLut16si(0.6099f, -0.2635f),
            sfpi::sLut16si(0.5402f, -0.1194f),
            sfpi::sLut16si(0.5000f, 0.0f));
    } else if constexpr (is_fp32_dest_acc_en) {
        // FP32 accurate mode: Newton's 2.0 in Prgm0, and the first three erf coefficients in Prgm1..3.
        _init_reciprocal_<false>();
        sfpi::vConstFloatPrgm1 = gelu_fp32_slot_v<0>;
        sfpi::vConstFloatPrgm2 = gelu_fp32_slot_v<1>;
        sfpi::vConstFloatPrgm3 = gelu_fp32_slot_v<2>;
    } else {
        // BF16 accurate mode: the full-fp32 coefficients of calculate_gelu_piecewise.
        sfpi::vConstFloatPrgm0 = GELU_CDF_CORE_C1;
        sfpi::vConstFloatPrgm1 = GELU_CDF_CORE_C3;
        sfpi::vConstFloatPrgm2 = GELU_CDF_CORE_C5;
        sfpi::vConstFloatPrgm3 = GELU_EXP_Q0;
    }
}

/**
 * @brief Compute GELU in-place over a Dest tile.
 *
 * @tparam APPROXIMATION_MODE: Select the LUT path, values = <true/false>
 * @tparam is_fp32_dest_acc_en: 32-bit Dest; selects the fp32 rational-erf path and skips the
 *         round-to-nearest-bf16 conversion the 16-bit Dest store needs.
 * @tparam ITERATIONS: Number of SFPU loop iterations over the Dest face.
 * @note Call @ref gelu_init with matching template args first.
 */
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS = SFPU_ITERATIONS>
inline void calculate_gelu() {
    if constexpr (APPROXIMATION_MODE) {
        calculate_gelu_appx<ITERATIONS>();
    } else if constexpr (is_fp32_dest_acc_en) {
        // FP32 accurate mode: GELU(x) = x * (0.5 + 0.5 * erf(x/√2)) with an 8/8 rational in t = x^2 from
        // Blackhole's ERF_LUT (see above gelu_init); test_gelu_accurate_fp32_bounds holds it to FP64.
        // First float above -5.54259443 (0xc0b15cef), the first x where libm erff=-1.0; x below it gives 0.
        constexpr float GELU_SAT_NEXT = -5.54259396f;  // 0xc0b15cee
        const GeluFp32LRegs r = {gelu_fp32_slot_v<3>, gelu_fp32_slot_v<4>, gelu_fp32_slot_v<5>, gelu_fp32_slot_v<6>};
        // Unrolled so the coefficients above stay in LRegs; the compiler replays one pass.
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::vFloat x = sfpi::dst_reg[0];
            // Clamping x^2 at 200 clamps |x/√2| at 10, where erf is already +-1, and keeps the chains finite for inf.
            sfpi::vFloat t = sfpi::min(x * x, 200.0f);

            sfpi::vFloat denom = gelu_fp32_coeff<1>(r) * t + gelu_fp32_coeff<3>(r);
            sfpi::vFloat numer = gelu_fp32_coeff<0>(r) * t + gelu_fp32_coeff<2>(r);
            gelu_fp32_horner<2>(numer, denom, t, r);

            // x is read again from Dest instead of kept in an LReg, which frees one for a coefficient.
            numer = numer * sfpi::vFloat(sfpi::dst_reg[0]);

            // Q >= 1, so 1/Q needs no 0 / inf / NaN guard. Two Newton steps on the LUT seed.
            sfpi::vFloat y = sfpi::approx_recip(denom);
            y = y * (sfpi::vConstFloatPrgm0 - denom * y);
            y = y * (sfpi::vConstFloatPrgm0 - denom * y);

            // numer * y = 0.5 * erf(x/√2), so phi = 0.5 + numer * y is the CDF, from one SFPMAD. Blackhole
            // rounds erf_val to fp32 first, which puts phi on a 2^-25 grid, and guards the level where it
            // rounds erf to -1.0 with
            //   v_if (erf_val == -1.0f) { result = x * 2^-25; }
            // Without the rounded erf_val, the negative tail here is not bit-identical to Blackhole or
            // torch fp32. The 2^-25 floor still gives Blackhole's x * 2^-25 where phi falls below it, and
            // min(phi, 1) stands in for Blackhole's clamp of erf_val at 1.
            constexpr float HALF_ULP_AT_1 = 2.9802322387695313e-08f;  // 2^-25
            sfpi::vFloat phi = numer * y + 0.5f;
            phi = sfpi::max(phi, HALF_ULP_AT_1);  // phi < 2^-25: Blackhole's erf_val == -1 level
            phi = sfpi::min(phi, 1.0f);           // erf_val >= 1, and x > 10*sqrt(2), where t is clamped but x is not

            sfpi::vFloat xr = sfpi::dst_reg[0];
            sfpi::vFloat result = xr * phi;
            v_if(xr < GELU_SAT_NEXT) { result = 0.0f; }  // x <= -5.54259443: torch saturation
            v_endif
            sfpi::dst_reg[0] = result;
            sfpi::dst_reg++;
        }
    } else {
        // BF16 accurate mode: piecewise CDF with Max ULP=1 vs true GELU.
        // unroll 8 fills the SFPU pipeline across 8 independent dst-tile chains.
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::vFloat in = sfpi::dst_reg[0];
            sfpi::vFloat result = calculate_gelu_piecewise(in);
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
            sfpi::dst_reg[0] = result;
            sfpi::dst_reg++;
        }
    }
}

/** @brief Dest approximate GELU op type: its own pipelined ADDR_MOD_6 loop. */
template <sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<GeluAppxMath, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<GeluAppxMath, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void init_op() {
        // row_loop() stores through ADDR_MOD_6: Dest += SFP_ROWS per pass.
        addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = ckernel::math::SFP_ROWS}}.set(ADDR_MOD_6);

        GeluAppxMath::init_op();
    }

    static void calculate() { row_loop(); }

    // The rows of one face. Passes are pipelined (4 slots each) and the store advances Dest through ADDR_MOD_6.
    // calculate() only calls it: run() takes the address of calculate(), and a calculate() that holds the loop is also
    // emitted out of line.
    static void row_loop() {
        static_assert(ITERATIONS >= 1, "approximate GELU needs at least one pass");
        using Input = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        using Output = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat, ADDR_MOD_6>>;

        const auto setup = math_setup<GeluAppxMath>();
        sfpi::vFloat result = GeluAppxMath::apply(setup, Input{}.load(0));
        // Pass r: load pass r+1, store pass r (Dest += SFP_ROWS), lut pass r+1, mad pass r+1.
#pragma GCC unroll 8
        for (int d = 1; d < ITERATIONS; d++) {
            sfpi::vFloat in = Input{}.load(1);
            Output{}.store(0, result);
            result = GeluAppxMath::apply(setup, in);
        }
        Output{}.store(0, result);
    }
};

/** @brief Dest accurate fp32 GELU op type: its own row loop, which keeps coefficients in LRegs. */
template <sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<GeluMath<true /*IS_FP32*/>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<GeluMath<true /*IS_FP32*/>, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void init_op() { GeluMath<true /*IS_FP32*/>::init_op(); }
    static void calculate() { row_loop(); }

    // The rows of one face. calculate() only calls it: run() takes the address of calculate(), and a calculate() that
    // holds the loop is also emitted out of line.
    static void row_loop() {
        // The math of GeluMath<true>::apply with four more coefficients in LRegs across the rows.
        using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        const Operand io{};
        const GeluFp32LRegs r = {gelu_fp32_slot_v<3>, gelu_fp32_slot_v<4>, gelu_fp32_slot_v<5>, gelu_fp32_slot_v<6>};
        // Unrolled so the coefficients above stay in LRegs; the compiler replays one pass.
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::vFloat x = io.load(0);
            sfpi::vFloat t = sfpi::min(x * x, 200.0f);
            sfpi::vFloat numer, denom;
            gelu_fp32_rational(t, r, numer, denom);

            // x is read again from Dest instead of kept in an LReg, which frees one for a coefficient.
            numer = numer * io.load(0);
            sfpi::vFloat phi = gelu_fp32_cdf(numer, denom);

            sfpi::vFloat xr = io.load(0);
            sfpi::vFloat result = xr * phi;
            v_if(xr < GELU_FP32_SAT_NEXT) { result = 0.0f; }  // x <= -5.54259443: torch saturation
            v_endif;
            io.store_noinc(0, result);
            sfpi::dst_reg++;
        }
    }
};

// x * exp(t), t = -x^2 / 2, for the GELU derivative's tail x in (-13.375, -3). x is multiplied in before
// the 2^k scaling, so the product stays normal where exp(t) alone would underflow.
sfpi_inline sfpi::vFloat x_times_exp_negative_tail(sfpi::vFloat x, sfpi::vFloat t) {
    // Cody-Waite constants for extended precision range reduction
    constexpr float INV_LN2 = 1.4426950408889634f;  // 1/ln(2)
    constexpr float LN2_HI = -0.6931152343750000f;  // -ln(2) high bits (exact in float)
    constexpr float LN2_LO = -3.19461832987e-05f;   // -ln(2) low bits

    // Range reduction: t = k * ln(2) + r
    sfpi::vFloat z = t * INV_LN2;
    sfpi::vInt k_int;
    sfpi::vFloat k = _sfpu_round_to_nearest_int32_(z, k_int);

    // Two-part ln(2): k * LN2_HI is exact, LN2_LO carries the rest
    sfpi::vFloat r = k * LN2_HI + t;
    r = k * LN2_LO + r;

    // exp(r), degree-5 Taylor
    constexpr float C2 = 0.5f;
    constexpr float C3 = 0.166666667f;
    constexpr float C4 = 0.0416666667f;
    constexpr float C5 = 0.00833333333f;
    sfpi::vFloat poly = PolynomialEvaluator::eval(r, 1.0f, 1.0f, C2, C3, C4, C5);

    // x * exp(t) = (x * poly) * 2^k: multiply first, then scale through the exponent field
    sfpi::vFloat x_poly = x * poly;

    sfpi::vInt xpoly_exp = sfpi::exexp(x_poly, sfpi::ExponentMode::Biased);
    sfpi::vInt new_exp = xpoly_exp + k_int;

    // Flush to zero when the scaled product underflows
    sfpi::vFloat result = 0.0f;
    v_if(new_exp > 0) { result = sfpi::setexp(x_poly, new_exp); }
    v_endif

    return result;
}

// =============================================================================
// GELU tanh approximation in FP32:
//   0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
// =============================================================================

template <bool is_fp32_dest_acc_en, int ITERATIONS = SFPU_ITERATIONS>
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

// The two arms share the constant registers and fill them with different values: _init_tanh_fp32_accurate_
// writes Prgm0-2 with tanh coefficients, and the BF16 kernel (ckernel_sfpu_gelu_tanh_bf16.h) reads Prgm0-3
// as its own. So calculate_gelu_tanh<D> is correct only after gelu_tanh_init<D>. The parameter has no default
// for that reason: a mismatched pair must fail to compile rather than quietly read the wrong coefficients.
template <bool is_fp32_dest_acc_en>
inline void gelu_tanh_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    if constexpr (is_fp32_dest_acc_en) {
        // initialise constants for _sfpu_tanh_fp32_accurate_ (Quasar's tanh_init loads the polynomial
        // coefficients instead)
        _init_tanh_fp32_accurate_();
    } else {
        // Four of the BF16 kernel's 32-bit coefficients, each two SFPLOADIs per row as a literal.
        sfpi::vConstFloatPrgm0 = GELU_TANH_BF16_G1;
        sfpi::vConstFloatPrgm1 = GELU_TANH_BF16_G0;
        sfpi::vConstFloatPrgm2 = GELU_TANH_BF16_W3;
        sfpi::vConstFloatPrgm3 = GELU_TANH_BF16_W2;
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

template <bool is_fp32_dest_acc_en, int ITERATIONS = SFPU_ITERATIONS>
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
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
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
//   x >= 3.1719:          Saturation to 1 (fp32 destination: 1 - GELU'(-x))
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

// Saturation threshold: x >= 3.1719 returns 1. GELU'(x) is still above 1 there, by at most 7.5e-3 (at
// the threshold, under one bf16 ulp of 1); calculate_gelu_derivative_polynomial evaluates both tails for an
// fp32 destination. Both destination arms below test it (the fp32 arm as -x <= -GELU_DERIV_SAT_ONE).
constexpr float GELU_DERIV_SAT_ONE = 3.1719f;

// Tail of GELU'(x) for x in (-13.375, -3], x2 = x * x. See calculate_gelu_derivative_simple.
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en>
sfpi_inline sfpi::vFloat gelu_derivative_negative_tail(sfpi::vFloat x, sfpi::vFloat x2) {
    constexpr float INV_SQRT_2PI = 0.3989422804014327f;  // 1/sqrt(2*pi)

    if constexpr (APPROXIMATION_MODE) {
        sfpi::vFloat t = x2 * (-0.5f);  // t = -x²/2
        sfpi::vFloat x_exp = x_times_exp_negative_tail(x, t);
        return x_exp * INV_SQRT_2PI;
    } else {
        // 1/x² from the reciprocal seed plus Newton steps: 1 for a BF16 result, 2 for FP32.
        sfpi::vFloat inv_x2 = _sfpu_reciprocal_<is_fp32_dest_acc_en ? 2 : 1>(x2);  // 1/x²
        sfpi::vFloat inv_x4 = inv_x2 * inv_x2;                                     // 1/x⁴
        sfpi::vFloat correction = 1.0f - inv_x2 + inv_x4;
        sfpi::vFloat t = x2 * (-0.5f);  // t = -x²/2
        // The scale INV_SQRT_2PI * correction is folded into x before the fused exponential, so one
        // value fewer stays live across x_times_exp_negative_tail (scaling its result instead runs
        // out of LRegs). Its flush-to-zero check therefore applies to the final product.
        return x_times_exp_negative_tail(x * (correction * INV_SQRT_2PI), t);
    }
}

// GELU'(x) for one row of lanes:
// - x <= -13.375 returns 0 (|GELU'(x)| < 1e-38 there)
// - x >= 3.1719 returns 1 (see GELU_DERIV_SAT_ONE)
// GELU'(x) exceeds 1 for every x above 0.7518, peaking at 1.1289 at x = sqrt(2), and tends to 1 from above.
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en>
sfpi_inline sfpi::vFloat calculate_gelu_derivative_simple(sfpi::vFloat x) {
    sfpi::vFloat result = 0.0f;  // Default: 0 for x <= -13.375

    // fp32 Dest: x*1 and x*-1 as raw SFPMADs (sfpi would fold them away) turn any NaN into +NaN, which the
    // compares below then route into the polynomial, so NaN propagates instead of saturating.
    sfpi::vFloat neg_x, x2;
    if constexpr (is_fp32_dest_acc_en) {
        sfpi::vFloat zero = 0.0f;
        sfpi::vFloat one = 1.0f;
        sfpi::vFloat neg_one = -1.0f;
        neg_x = __builtin_rvtt_sfpmad(x.get(), neg_one.get(), zero.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
        x = __builtin_rvtt_sfpmad(x.get(), one.get(), zero.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
        x2 = x * x;
    }

    // For x >= GELU_DERIV_SAT_ONE, output saturates to 1
    v_if(is_fp32_dest_acc_en ? sfpi::vBool(neg_x <= -GELU_DERIV_SAT_ONE) : sfpi::vBool(x >= GELU_DERIV_SAT_ONE)) {
        result = 1.0f;
    }
    // Core region [-3, 3.1719]: GELU'(x) = 0.5 + x * h(x²)
    // Odd-function decomposition: GELU'(x) + GELU'(-x) = 1, so GELU'(x) - 0.5
    // is odd and can be written as x * h(x²). Degree-8 in u=x² (~12 ops vs ~32).
    v_elseif(x >= -3.0f) {
        sfpi::vFloat u = is_fp32_dest_acc_en ? x2 : x * x;
        // The lowest coefficients come from the constant registers gelu_derivative_polynomial_init
        // programs; the rest are literals, as there is no register left to hold them. The exact path
        // spends Prgm0 on the reciprocal's Newton constant, so only the approximation gets a fourth.
        sfpi::vFloat h = PolynomialEvaluator::eval(
            u,
            sfpi::vConstFloatPrgm1,
            sfpi::vConstFloatPrgm2,
            sfpi::vConstFloatPrgm3,
            APPROXIMATION_MODE ? sfpi::vFloat(sfpi::vConstFloatPrgm0) : sfpi::vFloat(GELU_DERIV_H3),
            GELU_DERIV_H4,
            GELU_DERIV_H5,
            GELU_DERIV_H6,
            GELU_DERIV_H7,
            GELU_DERIV_H8);
        result = 0.5f + x * h;
    }
    // Tail region (-13.375, -3): GELU'(x) = Φ(x) + x φ(x), φ(x) = exp(-x²/2) / sqrt(2π), from the
    // asymptotic (Mills ratio) series Φ(x) ≈ φ(x) (-1/x + 1/x³), with x * exp(-x²/2) from
    // x_times_exp_negative_tail, which does not underflow before the final product.
    // - APPROXIMATION_MODE=false: φ(x) (x - 1/x + 1/x³). The dropped -3/x⁵ term bounds the relative
    //   error by 3/x⁶: 0.4% at x = -3, falling fast with |x|.
    // - APPROXIMATION_MODE=true: x φ(x), i.e. Φ(x) is dropped: absolute error Φ(x) <= Φ(-3) = 1.35e-3
    //   (11% relative at x = -3, 0.6% at x = -13.375).
    v_elseif(x > -13.375f) {
        if constexpr (!is_fp32_dest_acc_en) {
            x2 = x * x;
        }
        if constexpr (!is_fp32_dest_acc_en) {
            result = gelu_derivative_negative_tail<APPROXIMATION_MODE, is_fp32_dest_acc_en>(x, x2);
        }
    }
    // For x <= -13.375, saturate to 0
    v_endif

    return result;
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS = SFPU_ITERATIONS>
inline void calculate_gelu_derivative_polynomial() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat val = sfpi::dst_reg[0];
        sfpi::vFloat result = calculate_gelu_derivative_simple<APPROXIMATION_MODE, is_fp32_dest_acc_en>(val);
        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        } else {
            // Both tails share one evaluation at -|x|. GELU'(x) = 1 - GELU'(-x) gives the positive side, where
            // GELU'(x) is above 1 (1.0075 at 3.1719, 1 + 6e-8 at 5.9). Past 13.375 it is 1 in fp32.
            // Done here, on the input read back from Dest: inside calculate_gelu_derivative_simple the kernel runs
            // out of LRegs. The bounds are false for a NaN, which keeps the NaN result.
            sfpi::vFloat x = sfpi::dst_reg[0];
            v_if((x >= GELU_DERIV_SAT_ONE && x < 13.375f) || (x < -3.0f && x > -13.375f)) {
                sfpi::vFloat neg = sfpi::setsgn(x, 1);
                result = gelu_derivative_negative_tail<APPROXIMATION_MODE, true>(neg, neg * neg);
                // The sign is read from Dest again: keeping x live across the tail runs out of LRegs.
                sfpi::vFloat in = sfpi::dst_reg[0];
                v_if(in > 0.0f) { result = 1.0f - result; }
                v_endif;
            }
            v_endif;
        }
        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE>
inline void gelu_derivative_polynomial_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    if constexpr (!APPROXIMATION_MODE) {
        // _init_reciprocal_<false> programs vConstFloatPrgm0 = 2.0f, the Newton-Raphson constant
        // _sfpu_reciprocal_<N> reads. Not keyed on is_fp32_dest_acc_en: N only selects the
        // Newton step count (2 for FP32, 1 for BF16).
        _init_reciprocal_<false>();
    } else {
        // The approximation never reaches _sfpu_reciprocal_, so Prgm0 is free on this path and
        // takes the fourth coefficient the exact path has to leave as a literal.
        sfpi::vConstFloatPrgm0 = GELU_DERIV_H3;
    }
    // The lowest h coefficients, which the core region reads on every row. Each costs two SFPLOADIs
    // as a literal, where a constant register costs nothing.
    sfpi::vConstFloatPrgm1 = GELU_DERIV_H0;
    sfpi::vConstFloatPrgm2 = GELU_DERIV_H1;
    sfpi::vConstFloatPrgm3 = GELU_DERIV_H2;
}

}  // namespace ckernel::sfpu

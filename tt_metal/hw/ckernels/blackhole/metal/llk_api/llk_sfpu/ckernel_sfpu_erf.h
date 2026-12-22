// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "sfpu/ckernel_sfpu_converter.h"

#include "ckernel_sfpu_piecewise_rational.h"
#include "cmath_common.h"

namespace ckernel::sfpu {

// ======================================================================
// LUT-based erf via piecewise rational P(x)/Q(x)
//
// BF16: n8/d8, 1 segment, range [-10.0, 10.0] (parity x²-Horner)
// FP32: n16/d16, 1 segment, range [-10.0, 10.0] (parity x²-Horner)
// ======================================================================

#ifdef INP_FLOAT32
constexpr uint32_t ERF_NUM_DEGREE = 16;
constexpr uint32_t ERF_DEN_DEGREE = 16;
constexpr uint32_t ERF_NUM_SEGMENTS = 1;
constexpr uint32_t ERF_LUT_SIZE = 36;
constexpr std::array<float, ERF_LUT_SIZE> ERF_LUT = {
    {-1.0000000000e+01f, 1.0000000000e+01f, 0.0000000000e+00f,  1.1283791065e+00f,  0.0000000000e+00f,
     2.1477432549e-01f,  0.0000000000e+00f, 6.2133435160e-02f,  0.0000000000e+00f,  5.6230435148e-03f,
     0.0000000000e+00f,  6.1307044234e-04f, 0.0000000000e+00f,  1.7678321456e-05f,  0.0000000000e+00f,
     2.7384647439e-08f,  0.0000000000e+00f, -2.8632063387e-10f, 0.0000000000e+00f,  1.0000000000e+00f,
     0.0000000000e+00f,  5.2367275953e-01f, 0.0000000000e+00f,  1.2961706519e-01f,  0.0000000000e+00f,
     1.9642570987e-02f,  0.0000000000e+00f, 1.9545555115e-03f,  0.0000000000e+00f,  1.3179056987e-04f,
     0.0000000000e+00f,  1.3156344494e-06f, 0.0000000000e+00f,  -3.5153888689e-09f, 0.0000000000e+00f,
     -6.7350725691e-12f}};

#else

// n8/d8 rational, coefficients aligned with WH v3 on-device refit (see PR #42540).
constexpr uint32_t ERF_NUM_DEGREE = 8;
constexpr uint32_t ERF_DEN_DEGREE = 8;
constexpr uint32_t ERF_NUM_SEGMENTS = 1;
constexpr uint32_t ERF_LUT_SIZE = 20;
constexpr std::array<float, ERF_LUT_SIZE> ERF_LUT = {
    {-1.0000000000e+01f, 1.0000000000e+01f, 0.0000000000e+00f, 1.1280932447e+00f, 0.0000000000e+00f,
     2.7609212279e-01f,  0.0000000000e+00f, 4.5400281738e-02f, 0.0000000000e+00f, 7.4481184425e-04f,
     0.0000000000e+00f,  1.0000000000e+00f, 0.0000000000e+00f, 5.7439188334e-01f, 0.0000000000e+00f,
     1.3675764810e-01f,  0.0000000000e+00f, 8.2844606784e-03f, 0.0000000000e+00f, 2.4813862145e-05f}};

#endif

}  // namespace ckernel::sfpu

#include "ckernel_sfpu_erf_bf16.h"

namespace ckernel::sfpu {

// Whether BF16 DEST runs the generated erf kernel as one call over the whole tile.
inline constexpr bool erf_bf16_whole_tile = true;

// |x| is clamped to this bound before the rational is evaluated (erf is odd, the fit is exact at the bound).
constexpr float ERF_INPUT_BOUND = 10.0f;

// The rational of ERF_LUT in x^2-Horner form: P(x) = x * N(x^2) with the odd coefficients of the numerator,
// Q(x) = D(x^2) with the even coefficients of the denominator (the other coefficients of the table are zero).
// Same indices as piecewise_rational_eval_parity_numer_denom.
constexpr int ERF_NUM_TOP = (ERF_NUM_DEGREE % 2 == 1) ? ERF_NUM_DEGREE : ERF_NUM_DEGREE - 1;
constexpr int ERF_DEN_TOP = (ERF_DEN_DEGREE % 2 == 0) ? ERF_DEN_DEGREE : ERF_DEN_DEGREE - 1;
constexpr int ERF_NUM_STEPS = (ERF_NUM_TOP - 1) / 2;
constexpr int ERF_DEN_STEPS = ERF_DEN_TOP / 2;
constexpr uint32_t ERF_NUM_OFFSET = ERF_NUM_SEGMENTS + 1;
constexpr uint32_t ERF_DEN_OFFSET = ERF_NUM_OFFSET + ERF_NUM_DEGREE + 1;
static_assert(ERF_NUM_STEPS >= 1 && ERF_DEN_STEPS >= 1, "calculate_erf starts both Horner chains with a multiply-add");

/**
 * @brief erf(x) for ITERATIONS dest rows: x is clamped to [-10, 10], the rational P(x)/Q(x) of ERF_LUT is
 *        evaluated in x^2-Horner form and the result is saturated to [-1, 1].
 *        Two rows are evaluated per trip. Every Horner step is issued for both rows back to back, so one
 *        coefficient load serves two rows and the second row's SFPMAD fills the first row's dependency stall.
 *        The numerators are finished before the denominators start, which leaves one LREG free for a coefficient.
 * @tparam APPROXIMATION_MODE: true uses the hardware reciprocal estimate, false adds two Newton steps.
 * @tparam ITERATIONS: Dest rows to process; must be even.
 * @tparam is_fp32_dest_acc_en: false with ITERATIONS == 32 selects the BF16 whole-tile kernel at run time.
 * @note The body programs vConstFloatPrgm1-2 itself (leading numerator and denominator coefficients) and, in
 *       approximation mode, vConstFloatPrgm0 (the input bound). Without approximation vConstFloatPrgm0 stays the
 *       2.0 that erf_init loads for sfpu_reciprocal. An op that relies on these registers must re-run its init
 *       after erf. Both stores go through ADDR_MOD_6 (dest += 2, one sfpi row, the Blackhole SFPU invariant),
 *       which advances dest two rows per trip.
 */
template <bool APPROXIMATION_MODE, int ITERATIONS = 8, bool is_fp32_dest_acc_en = true>
inline void calculate_erf() {
    if constexpr (!is_fp32_dest_acc_en && ITERATIONS == 32) {
        if (bf16_dest_erf()) {
            calculate_erf_bf16<ITERATIONS>();
            return;
        }
    }
    constexpr int ROWS_PER_TRIP = 2;
    static_assert(ITERATIONS % ROWS_PER_TRIP == 0, "calculate_erf processes two rows per trip");

    sfpi::vConstFloatPrgm1 = ERF_LUT[ERF_NUM_OFFSET + ERF_NUM_TOP];
    sfpi::vConstFloatPrgm2 = ERF_LUT[ERF_DEN_OFFSET + ERF_DEN_TOP];
    if constexpr (APPROXIMATION_MODE) {
        sfpi::vConstFloatPrgm0 = ERF_INPUT_BOUND;
    }
    const sfpi::vFloat den_second = ERF_LUT[ERF_DEN_OFFSET + ERF_DEN_TOP - 2];

    // Not unrolled: the two-row body is longer than the 32 replay slots, so it could not be replayed as a whole.
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d += ROWS_PER_TRIP) {
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        sfpi::vFloat x1 = sfpi::dst_reg[1];
        // symmetric_clamp(x, ERF_INPUT_BOUND), with the bound read from vConstFloatPrgm0 where that is free.
        if constexpr (APPROXIMATION_MODE) {
            x0 = sfpi::copysgn(sfpi::min(sfpi::abs(x0), sfpi::vFloat(sfpi::vConstFloatPrgm0)), x0);
            x1 = sfpi::copysgn(sfpi::min(sfpi::abs(x1), sfpi::vFloat(sfpi::vConstFloatPrgm0)), x1);
        } else {
            x0 = sfpi::symmetric_clamp(x0, ERF_INPUT_BOUND);
            x1 = sfpi::symmetric_clamp(x1, ERF_INPUT_BOUND);
        }
        sfpi::vFloat t0 = x0 * x0;
        sfpi::vFloat t1 = x1 * x1;

        // Numerators: N(t) by Horner, then P(x) = N(t) * x.
        sfpi::vFloat c = ERF_LUT[ERF_NUM_OFFSET + ERF_NUM_TOP - 2];
        sfpi::vFloat n0 = sfpi::vConstFloatPrgm1 * t0 + c;
        sfpi::vFloat n1 = sfpi::vConstFloatPrgm1 * t1 + c;
#pragma GCC unroll 64
        for (int k = 2; k <= ERF_NUM_STEPS; k++) {
            c = ERF_LUT[ERF_NUM_OFFSET + ERF_NUM_TOP - 2 * k];
            n0 = n0 * t0 + c;
            n1 = n1 * t1 + c;
        }
        n0 = n0 * x0;
        n1 = n1 * x1;

        // Denominators: Q(x) = D(t) by Horner.
        sfpi::vFloat q0 = sfpi::vConstFloatPrgm2 * t0 + den_second;
        sfpi::vFloat q1 = sfpi::vConstFloatPrgm2 * t1 + den_second;
#pragma GCC unroll 64
        for (int k = 2; k <= ERF_DEN_STEPS; k++) {
            c = ERF_LUT[ERF_DEN_OFFSET + ERF_DEN_TOP - 2 * k];
            q0 = q0 * t0 + c;
            q1 = q1 * t1 + c;
        }

        sfpi::vFloat r0 = n0 * sfpu_reciprocal<APPROXIMATION_MODE>(q0);
        sfpi::vFloat r1 = n1 * sfpu_reciprocal<APPROXIMATION_MODE>(q1);
        // Saturate to [-1, 1]: rational fit is not bounded and overshoots by
        // up to ~3e-8 (FP32) / ~2e-4 (BF16 LUT) in the tail. Persists in FP32
        // dest register and biases downstream ops (e.g. decomposed GELU in CLIP).
        r0 = sfpi::clamp(r0, -1.0f, +1.0f);
        r1 = sfpi::clamp(r1, -1.0f, +1.0f);
        sfpi::dst_reg[0].mode(ADDR_MOD_6) = r0;
        sfpi::dst_reg[0].mode(ADDR_MOD_6) = r1;
    }
}

template <bool APPROXIMATION_MODE>
void erf_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpu_reciprocal_init<APPROXIMATION_MODE>();
}

}  // namespace ckernel::sfpu

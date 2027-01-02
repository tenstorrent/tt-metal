// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "sfpu/ckernel_sfpu_converter.h"
#include "ckernel_sfpu_log.h"
#include "ckernel_sfpu_recip.h"

#include "ckernel_sfpu_piecewise_rational.h"
#include "cmath_common.h"

namespace ckernel::sfpu {

// ======================================================================
// LUT-based digamma via piecewise rational P(x)/Q(x)
//
// BF16: n6/d5, 1 segment, range [0.01, 102.0]
// FP32: n10/d9, 2 segment(s), range [0.01, 102.0]
// ======================================================================

#ifdef INP_FLOAT32
constexpr uint32_t DIGAMMA_NUM_DEGREE = 10;
constexpr uint32_t DIGAMMA_DEN_DEGREE = 9;
constexpr uint32_t DIGAMMA_NUM_SEGMENTS = 2;
constexpr uint32_t DIGAMMA_LUT_SIZE = 45;
constexpr std::array<float, 45> DIGAMMA_LUT = {
    {1.0000000000e-02f,  5.1005000000e+01f, 1.0200000000e+02f, -4.2596286535e-01f, -1.2459139824e+00f,
     -7.0374596119e-01f, 3.5418295860e-01f, 3.9686101675e-01f, 1.0760356486e-01f,  1.1159370653e-02f,
     4.5299832709e-04f,  6.4513715188e-06f, 2.3348954770e-08f, 3.3629592167e-12f,  -6.3762914866e-08f,
     4.2596703768e-01f,  1.0000000000e+00f, 8.2736301422e-01f, 3.0081826448e-01f,  4.9985647202e-02f,
     3.7117889151e-03f,  1.1463041301e-04f, 1.2610012732e-06f, 3.3732798776e-09f,  1.3856337913e+05f,
     -2.7915017828e+05f, 5.5189096727e+04f, 2.6230285816e+04f, 2.0102400217e+03f,  5.4774037756e+01f,
     6.1410588531e-01f,  2.8495312547e-03f, 4.9248967852e-06f, 2.2963254970e-09f,  3.8530168912e-14f,
     -1.6724299601e+05f, 1.0000000000e+00f, 6.3677231206e+04f, 1.1013851737e+04f,  5.9383811201e+02f,
     1.2890647910e+01f,  1.2061770104e-01f, 4.7490052009e-04f, 6.9240316615e-07f,  2.5925175628e-10f}};

#else

constexpr uint32_t DIGAMMA_NUM_DEGREE = 6;
constexpr uint32_t DIGAMMA_DEN_DEGREE = 5;
constexpr uint32_t DIGAMMA_NUM_SEGMENTS = 1;
constexpr uint32_t DIGAMMA_LUT_SIZE = 15;
// Layout: [range_lo, range_hi], then num coeffs a0..a6 (ascending degree), then den coeffs b0..b5.
constexpr std::array<float, 15> DIGAMMA_LUT = {
    {1.0000000000e-02f,
     1.0200000000e+02f,
     -3.3767190625e+05f,
     -6.0287050000e+05f,
     2.1532992188e+05f,
     2.1398454688e+05f,
     1.9496867188e+04f,
     2.4847094727e+02f,
     8.7151519954e-02f,
     1.0000000000e+00f,
     3.3760150000e+05f,
     4.0892268750e+05f,
     9.9775718750e+04f,
     5.1246479492e+03f,
     4.1351390839e+01f}};

#endif

// Bernoulli terms of the large-x series: 1/12 and 1/120.
constexpr float DIGAMMA_BERNOULLI_1_12 = 0.0833333333f;
constexpr float DIGAMMA_BERNOULLI_1_120 = 0.0083333333f;

constexpr uint32_t DIGAMMA_NUM_OFFSET = DIGAMMA_NUM_SEGMENTS + 1;
constexpr uint32_t DIGAMMA_DEN_OFFSET = DIGAMMA_NUM_OFFSET + DIGAMMA_NUM_DEGREE + 1;
static_assert(
    DIGAMMA_NUM_DEGREE >= 1 && DIGAMMA_DEN_DEGREE >= 1, "digamma_horner_two_rows_ starts with a multiply-add");

/**
 * @brief One polynomial of DIGAMMA_LUT's first segment by Horner's rule, for two rows: every step is issued
 *        for both rows back to back, so one coefficient load serves both and the second row's SFPMAD fills
 *        the first row's dependency stall. Same steps per row as piecewise_rational_eval_numer_denom.
 * @tparam DEGREE: degree of the polynomial.
 * @param coeffs: DEGREE + 1 coefficients, ascending.
 * @param x0, x1: the two rows' arguments.
 * @param p0, p1: the two rows' results.
 */
template <uint32_t DEGREE>
sfpi_inline void digamma_horner_two_rows_(
    const float* coeffs, sfpi::vFloat x0, sfpi::vFloat x1, sfpi::vFloat& p0, sfpi::vFloat& p1) {
    sfpi::vFloat top = coeffs[DEGREE];
    sfpi::vFloat c = coeffs[DEGREE - 1];
    p0 = top * x0 + c;
    p1 = top * x1 + c;
#pragma GCC unroll 64
    for (int i = static_cast<int>(DEGREE) - 2; i >= 0; i--) {
        c = coeffs[i];
        p0 = p0 * x0 + c;
        p1 = p1 * x1 + c;
    }
}

/**
 * @brief The segments of DIGAMMA_LUT after the first, for one row: piecewise_rational_unroll_segment from
 *        segment 1 on, which replaces numer and denom in the lanes where x lies in a later segment.
 * @param x: the row's argument.
 * @param numer, denom: the row's numerator and denominator from the first segment; updated in place.
 */
sfpi_inline void digamma_further_segments_(sfpi::vFloat x, sfpi::vFloat& numer, sfpi::vFloat& denom) {
    piecewise_rational_unroll_segment<
        1 /*SEG*/,
        DIGAMMA_NUM_DEGREE,
        DIGAMMA_DEN_DEGREE,
        DIGAMMA_NUM_SEGMENTS,
        DIGAMMA_LUT_SIZE>(DIGAMMA_LUT, x, numer, denom);
}

/**
 * @brief Large-x asymptotic (Bernoulli series), replacing result where x > 102.
 *
 * Above the LUT fit range the rational extrapolates poorly (issue #45520: "behaves bad for x>1000"); the
 * asymptotic digamma(x) = ln(x) - 1/(2x) - 1/(12x^2) + 1/(120x^4) - ... is ~exact for large x
 * (truncation error ~8e-11 at x=102), restoring the (1, inf) support the pre-LUT composite op provided.
 * Crossover at the LUT's upper bound 102 is seamless.
 * NOTE: uses the register-free (bf16-grade) log body, so large-x fp32 is only bf16-accurate. #45520 targets
 * bf16 ULP; an fp32-accurate log here would collide with the reciprocal's vConstFloatPrgm0, so fp32 large-x
 * is intentionally left as-is.
 *
 * @param x: the row's input.
 * @param result: the rational's result for the row; overwritten in the lanes with x > 102.
 * @note Reads 1/12 from vConstFloatPrgm1 and 1/120 from vConstFloatPrgm2 (see DIGAMMA_BERNOULLI_*), and
 *       vConstFloatPrgm0 = 2.0 through sfpu_reciprocal_iter; digamma_init programs all three.
 */
sfpi_inline void digamma_large_x_(sfpi::vFloat x, sfpi::vFloat& result) {
    v_if(x > 102.0f) {
        sfpi::vFloat inv_x = sfpu_reciprocal_iter<2>(x);
        sfpi::vFloat inv_x2 = inv_x * inv_x;
        // ln(x) - inv_x*0.5 - inv_x2*(1/12 - inv_x2/120).
        // ln(x) - inv_x*0.5 goes first: the logarithm's temporaries and inv_x are gone before the
        // Bernoulli term is formed, so the row fits next to the other row's result.
        sfpi::vFloat log_term = _calculate_log_body_no_init_(x) - inv_x * sfpi::vFloat(0.5f);
        sfpi::vFloat bern = sfpi::vConstFloatPrgm1 - inv_x2 * sfpi::vConstFloatPrgm2;
        result = log_term - inv_x2 * bern;
        // digamma(+inf) = +inf; the log approximation clamps inf to a finite value, so
        // restore it explicitly.
        v_if(sfpi::is_inf(x)) { result = std::numeric_limits<float>::infinity(); }
        v_endif;
    }
    v_endif;
}

/**
 * @brief digamma(x) for ITERATIONS SFPU rows: the piecewise rational of DIGAMMA_LUT (fit on [0.01, 102]),
 *        and the asymptotic series where x > 102. An SFPU row is one SFPLOAD/SFPSTORE vector, which is two
 *        Dest rows; "row" below means an SFPU row.
 *        Two rows per trip. The first segment's numerators and denominators are evaluated for both rows
 *        together (see digamma_horner_two_rows_); further segments, the reciprocal and the large-x arm run
 *        row by row. x is not kept across the reciprocal: each row reads it again from Dest for its large-x
 *        arm, which leaves the LREGs for the other row's result.
 * @tparam APPROXIMATION_MODE: unused.
 * @tparam ITERATIONS: SFPU rows to process (8 per face, 32 per tile); must be even.
 * @tparam is_fp32_dest_acc_en: unused here: digamma_tile passes it on every arch, and Quasar picks its coefficients
 *         with it.
 * @note digamma_init must have run before this, with no other op's init in between that programs
 *       vConstFloatPrgm0-2: the body reads 2.0 for the reciprocal from vConstFloatPrgm0 and the two Bernoulli
 *       constants of the large-x arm from vConstFloatPrgm1-2, and programs none of them itself. An op that
 *       relies on these registers must re-run its init after digamma_init.
 *       Both stores go through ADDR_MOD_6 (dest += 2: one SFPU row, two Dest rows; the Blackhole SFPU
 *       invariant), so a trip advances Dest by two SFPU rows, which is four Dest rows.
 */
template <bool APPROXIMATION_MODE, int ITERATIONS = 8, bool is_fp32_dest_acc_en = true>
inline void calculate_digamma() {
    constexpr int ROWS_PER_TRIP = 2;
    static_assert(ITERATIONS % ROWS_PER_TRIP == 0, "calculate_digamma processes two rows per trip");

    // Not unrolled: the two-row body is longer than the 32 replay slots, so it could not be replayed as a whole.
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d += ROWS_PER_TRIP) {
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        sfpi::vFloat x1 = sfpi::dst_reg[1];

        sfpi::vFloat n0, n1, q0, q1;
        digamma_horner_two_rows_<DIGAMMA_NUM_DEGREE>(&DIGAMMA_LUT[DIGAMMA_NUM_OFFSET], x0, x1, n0, n1);
        digamma_horner_two_rows_<DIGAMMA_DEN_DEGREE>(&DIGAMMA_LUT[DIGAMMA_DEN_OFFSET], x0, x1, q0, q1);
        // Further segments replace numerator and denominator where x is in their range, row by row.
        if constexpr (DIGAMMA_NUM_SEGMENTS > 1) {
            digamma_further_segments_(x0, n0, q0);
        }
        sfpi::vFloat r0 = n0 * sfpu_reciprocal<false /*APPROXIMATE*/>(q0);
        if constexpr (DIGAMMA_NUM_SEGMENTS > 1) {
            // Row 1's x was not kept across row 0's segments (they need its LREG): read it again.
            x1 = sfpi::dst_reg[1];
            digamma_further_segments_(x1, n1, q1);
        }
        sfpi::vFloat r1 = n1 * sfpu_reciprocal<false /*APPROXIMATE*/>(q1);

        digamma_large_x_(sfpi::dst_reg[0], r0);
        sfpi::dst_reg[0].mode(ADDR_MOD_6) = r0;
        // dest has stepped: row 1 is at offset 0 now
        digamma_large_x_(sfpi::dst_reg[0], r1);
        sfpi::dst_reg[0].mode(ADDR_MOD_6) = r1;
    }
}

template <bool APPROXIMATION_MODE>
void digamma_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    // sfpu_reciprocal_init programs vConstFloatPrgm0 = 2.0 for the reciprocal's Newton steps.
    sfpu_reciprocal_init();
    // The two Bernoulli constants of the large-x arm (digamma_large_x_). They are programmed here, once per
    // init, and not in calculate_digamma, which digamma_tile runs once per face.
    sfpi::vConstFloatPrgm1 = DIGAMMA_BERNOULLI_1_12;
    sfpi::vConstFloatPrgm2 = DIGAMMA_BERNOULLI_1_120;
}

}  // namespace ckernel::sfpu

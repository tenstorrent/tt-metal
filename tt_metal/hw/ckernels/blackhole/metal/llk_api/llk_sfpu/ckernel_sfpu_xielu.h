// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sfpu/ckernel_sfpu_converter.h"
#include "ckernel_sfpu_exp.h"

namespace ckernel::sfpu {

/*
 * This function implements the xIELU (Expanded Integral of ELU) activation function,
 * a trainable piecewise function with learnable alpha_p and alpha_n parameters.
 * based on "Deriving Activation Functions Using Integration"
 *
 * @see "Deriving Activation Functions Using Integration" (https://arxiv.org/abs/2411.13010)
 *
 * @param x : The input tensor
 * @param alpha_p : The positive alpha parameter
 * @param alpha_n : The negative alpha parameter
 *
 * Positive input
 * if x > 0 :  alpha_p * x * x + beta * x
 * Negative input
 * if x < 0 : alpha_n * expm1(minimum(x, eps)) - alpha_n * x + beta * x
 *        --> alpha_n * (expm1(minimum(x, eps)) - x) + beta * x
 *
 * The four ranges of x are
 *   x > 0                : result = (alpha_p * x) * x + beta * x
 *   eps <= x <= 0        : exp_term = expm1(eps) - x
 *   -0.5 < x < eps       : exp_term = x^2 * P(x)          (Taylor series, avoids cancellation)
 *   otherwise            : exp_term = exp(x) - 1 - x
 * with result = alpha_n * exp_term + beta * x for the last three.
 *
 * A predicated instruction costs the same as an unpredicated one, so a v_if / v_elseif ladder pays for every
 * arm in every row, plus its flag instructions and a rounding step and a store per arm. The row below writes the
 * result of the last range for all lanes and then overrides it under the condition of each narrower range, in
 * the reverse order of the ladder: the last override that applies wins, which is the first arm of the ladder
 * that applies. One rounding step and one store serve all four ranges. Every range keeps its own expression
 * (multiplier * term + beta * x) written as before, so each lane gets the same operations on the same operands
 * in the same order as with the ladder. The results are bit-identical.
 *
 * Statements are ordered so that an instruction that does not depend on a multiply-add follows it wherever one
 * is available: a multiply-add writes its result one cycle later than other instructions and its reader would
 * otherwise wait for it. Keep that order when editing. The store advances Dest through ADDR_MOD_6 (dest += 2,
 * set by the hw configure) instead of a separate dst_reg++.
 */
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void calculate_xielu(const uint32_t param0, const uint32_t param1) {
    sfpi::vFloat alpha_p = Converter::as_float(param0);
    sfpi::vFloat alpha_n = Converter::as_float(param1);
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];

        // ---- exp(x) - 1 - x, for all lanes. Only the lanes that no range below overrides keep it.
        //
        // Step 1: Compute k = round(x / ln(2))
        // z = x / ln(2) = x * (1/ln(2))
        sfpi::vFloat z = x * sfpi::vConstFloatPrgm0;

        // Clamp z to -126.5: exp(x) underflows to 0 for large negative x
        constexpr float UNDERFLOW_THRESHOLD = -126.5f;
        z = sfpi::max(z, UNDERFLOW_THRESHOLD);

        // Round z to nearest integer using round-to-nearest (Hacker's Delight):
        //   k = (z + c231) - c231, k_int = int32(z + c231) - int32(c231), c231 = 0x4B400000 (2^23 + 2^22)
        // These are the operations of _sfpu_round_to_nearest_int32_ (ckernel_sfpu_exp.h), with k_int taken
        // before k so that k overwrites the sum and no copy of it is needed.
        constexpr float C231 = __builtin_bit_cast(float, 0x4B400000U);
        sfpi::vFloat k = z + C231;
        const sfpi::vFloat c231 = C231;
        sfpi::vInt k_int = sfpi::as<sfpi::vInt>(k) - sfpi::as<sfpi::vInt>(c231);
        k = k - C231;

        // Step 2: Cody-Waite range reduction
        // Compute r = x - k*ln(2) in extended precision
        // r = x - k*LN2_HI - k*LN2_LO
        // This provides better accuracy than simple r = x - k*ln(2)
        // Cody-Waite constants: ln(2) split into high and low parts for extended precision.
        // LN2_HI is chosen so that k*LN2_HI can be computed exactly for integer k in the valid range.
        // LN2_LO contains the remainder: LN2_HI + LN2_LO ~= -ln(2)
        //
        // The constants are negated so that each step is a single SFPMAD on Wormhole too:
        // 1) r_hi = x + k * (-LN2_HI)
        // 2) r = r_hi + k * (-LN2_LO)
        constexpr float LN2_HI = -0.6931152343750000f;  // High bits of ln(2)
        constexpr float LN2_LO = -3.19461832987e-05f;   // Low bits of ln(2)
        sfpi::vFloat r = k * LN2_HI + x;
        r = k * LN2_LO + r;

        // Step 3: Polynomial approximation for exp(r) using Taylor series
        // exp(r) ~= 1 + r + r^2/2! + r^3/3! + r^4/4! + r^5/5! + r^6/6! + r^7/7!
        // 7th order polynomial (Taylor series coefficients) for < 1 ULP accuracy, by Horner's method.
        sfpi::vFloat p = PolynomialEvaluator::eval(
            r,
            0.5f,           // c2 = 1/2!
            1.0f / 6.0f,    // c3 = 1/3!
            1.0f / 24.0f,   // c4 = 1/4!
            1.0f / 120.0f,  // c5 = 1/5!
            1.0f / 720.0f,  // c6 = 1/6!
            1.0f / 5040.0f  // c7 = 1/7!
        );
        // The last two Horner steps (c1 = 1, c0 = 1) take their addend from a constant register, so nothing
        // would separate them: beta * x and x * x go in between.
        p = 1.0f + r * p;
        sfpi::vFloat beta_mul_x = 0.5f * x;
        p = 1.0f + r * p;
        sfpi::vFloat x2 = x * x;

        // Step 4: Scale by 2^k using exponent manipulation
        // ldexp(p, k_int) = p * 2^k: add k_int to the biased exponent of p.
        sfpi::vInt new_exp = sfpi::exexp(p, sfpi::ExponentMode::Biased) + k_int;

        // Guard against exponent underflow.  The clamp on z above stops the Cody-Waite
        // range reduction short for very negative inputs, so p keeps a small exponent
        // while k_int stays pinned near the clamp, which leaves new_exp <= 0.  setexp
        // writes only the low bits of new_exp into the exponent field, so a negative
        // new_exp wraps to a large positive exponent and the result would be a huge
        // value or Inf where the true result underflows to zero.  exp_x is already
        // initialised to 0.0f, which is the correct underflow answer.
        //
        // This mirrors the guard in _sfpu_exp_fp32_accurate_ (ckernel_sfpu_exp.h).
        // Only the underflow half is needed: the lanes that keep this value have
        // negative inputs, so exp(x) < 1 and the exponent cannot overflow.
        sfpi::vFloat exp_x = 0.0f;
        v_if(new_exp > 0) { exp_x = sfpi::setexp(p, new_exp); }
        v_endif;

        sfpi::vFloat exp_term = exp_x - 1.0f;

        // ---- -0.5 < x: Taylor series to avoid catastrophic cancellation.
        // Polynomial coefficients found using Sollya with the following commands:
        // > fpminimax(exp(x)-1, [|1,2,3,4,5,6,7|], [|single...|], [-0.5; -2^(-40)] + [2^(-40); 0.5], relative);
        // expm1(x) = 0 + x + c2*x^2 + c3*x^3 + ... + c7*x^7
        // Hence, expm1(x)-x = c2*x^2 + ... + c7*x^7 = x^2 * (c2 + c3*x + c4*x^2 + ... + c7*x^5)
        // The polynomial is computed for all lanes (only the override below reads it); its coefficient loads
        // separate the two subtractions above and below it.
        sfpi::vFloat poly = PolynomialEvaluator::eval(
            x,
            0.500000059604644775390625f,
            0.16666667163372039794921875f,
            4.16650883853435516357421875e-2f,
            8.333188481628894805908203125e-3f,
            1.400390756316483020782470703125e-3f,
            1.99588379473425447940826416015625e-4f);
        exp_term = exp_term - x;
        const sfpi::vFloat neg_half = -0.5f;

        // ---- result = alpha_n * exp_term + beta * x, overridden range by range
        sfpi::vFloat result = alpha_n * exp_term + beta_mul_x;

        // Each override below keeps its whole expression inside the predicated block, as the arm of the ladder
        // had it: with a literal alpha of 1.0 or -1.0 the compiler folds the multiply or the sign into the
        // neighbouring instruction (one SFPMAD rounds differently from a multiply followed by an add), and it
        // only does so within one block.
        v_if(x > neg_half) { result = alpha_n * (x2 * poly) + beta_mul_x; }
        v_endif;

        // eps <= x: very small negative
        v_if(x >= sfpi::vConstFloatPrgm1) { result = alpha_n * (sfpi::vConstFloatPrgm2 - x) + beta_mul_x; }
        v_endif;

        // 0 < x: alpha_p * x * x + beta * x
        v_if(x > 0.0f) { result = (alpha_p * x) * x + beta_mul_x; }
        v_endif;

        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[0].mode(ADDR_MOD_6) = result;
    }
}

template <bool APPROXIMATION_MODE>
void xielu_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpi::vConstFloatPrgm0 = 1.4426950408889634f;   // 1/ln(2)
    sfpi::vConstFloatPrgm1 = -1e-6f;                // eps value
    sfpi::vConstFloatPrgm2 = -0.0000009999995427f;  // expm1(eps)
}

}  // namespace ckernel::sfpu

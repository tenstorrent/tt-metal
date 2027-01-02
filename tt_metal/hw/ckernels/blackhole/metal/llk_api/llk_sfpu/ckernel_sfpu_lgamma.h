// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_log.h"
#include "cmath_common.h"

#include "sfpi.h"
#include "ckernel_sfpu_recip.h"

namespace ckernel::sfpu {

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void calculate_lgamma_stirling() {
    constexpr float LOG_SQRT_2PI = 0.9189385332046727f;

    // Minimal coefficients for 0-3 ULP
    constexpr float r0 = 0.0833333333f;   // 1/12
    constexpr float r1 = -0.0027777777f;  // -1/360

    // Two of the log body's constants and log(sqrt(2*pi)) are bound here and held in LREGs across the
    // loop; as literals inside the loop they would be re-materialised on every row. Three is what this
    // loop has room for next to the reciprocal, and only because the input is not kept in an LREG across
    // it (it is read again from dest for the final test).
    const sfpi::vFloat log_ln2 = LogPolyNoInit::LN2;
    const sfpi::vFloat log_d = LogPolyNoInit::D;
    const sfpi::vFloat log_sqrt_2pi = LOG_SQRT_2PI;
    // The Bernoulli coefficients are read from the programmable constants.
    sfpi::vConstFloatPrgm1 = r0;
    sfpi::vConstFloatPrgm2 = r1;

    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat z = sfpi::dst_reg[0];

        // 1. Reflection for x < 0.5
        v_if(z < 0.5f) { z = 1.0f - z; }
        v_endif;

        // 2. Stirling base: (z - 0.5) * log(z) - z + log(sqrt(2*pi)). The last addition is issued below,
        //    between two steps of the correction that would otherwise wait for each other.
        sfpi::vFloat res = (z - 0.5f) * _calculate_log_body_no_init_(z, log_ln2, log_d) - z;

        // 3. Bernoulli correction: (1/z)(r0 + r1/z^2).
        sfpi::vFloat inv_z = sfpu_reciprocal_iter<2>(z);
        sfpi::vFloat inv_z2 = inv_z * inv_z;
        res = res + log_sqrt_2pi;
        sfpi::vFloat correction = sfpi::vConstFloatPrgm1 + inv_z2 * sfpi::vConstFloatPrgm2;
        // The input again, for the test below; the load also separates the two multiply-adds.
        sfpi::vFloat in = sfpi::dst_reg[0];
        res = res + inv_z * correction;

        // TODO: use a polynomial bridge here instead
        v_if(in == 1.0f || in == 2.0f) { res = 0.0f; }
        v_endif;

        // reflection adjustment for inputs < 0.5 are done in calculate_lgamma_adjusted.

        if constexpr (!is_fp32_dest_acc_en) {
            res = sfpi::convert<sfpi::vFloat16b>(res, sfpi::RoundMode::Nearest);
        }

        // The store steps dest through ADDR_MOD_6 (dest += 2, one sfpi row, the Blackhole SFPU invariant).
        sfpi::dst_reg[0].mode(ADDR_MOD_6) = res;
    }
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void calculate_lgamma_adjusted(
    const uint dst_index_in0,  // lgamma_stirling result
    const uint dst_index_in1,  // log|sin(pi * frac(x))| with integer adjustments
    const uint dst_index_in2,  // input x
    const uint dst_index_out) {
    // size of each tile in Dest is 64/SFP_DESTREG_STRIDE = 32 rows when using sfpi to load/store
    constexpr uint dst_tile_size_sfpi = 32;

    // ln(pi) and the reflection threshold are held in LREGs across the loop; as literals inside the loop
    // they would be loaded again on every row. The row needs four LREGs, so two more are free throughout.
    const sfpi::vFloat ln_pi = 1.1447298858f;
    const sfpi::vFloat reflection_threshold = 0.5f;

    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat res_stirling = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi];
        sfpi::vFloat log_sin_pi_x = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi];
        sfpi::vFloat in = sfpi::dst_reg[dst_index_in2 * dst_tile_size_sfpi];

        // ln(pi) - log|sin(pi * frac(x))|
        sfpi::vFloat reflection_adj = ln_pi - log_sin_pi_x;

        sfpi::vFloat result = res_stirling;

        // For x < 0.5: lgamma(x) = reflection_adj - lgamma(1-x); otherwise use res_stirling.
        v_if(in < reflection_threshold) {
            result = reflection_adj - res_stirling;
            // At a pole (x a non-positive integer) log|sin| is -inf, so reflection_adj is +inf and
            // lgamma is +inf whatever res_stirling holds. For x <= about -4e36 (every float that
            // large is an integer) res_stirling itself overflows to +inf, and inf - inf is NaN:
            // let the pole win.
            v_if(sfpi::is_inf(reflection_adj)) { result = reflection_adj; }
            v_endif;
        }
        v_endif;

        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }

        // Stirling's (z - 0.5) * log(z) - z is inf - inf for an infinite z. in = +inf never enters
        // the reflection arm, so only this override repairs it; in = -inf is a pole (floor(-inf) is
        // -inf) that the arm above already returns +inf for. The override runs in both Dest modes:
        // +inf is exact in bf16 and fp32 alike, and lgamma(+-inf) = +inf.
        v_if(sfpi::is_inf(in)) { result = std::numeric_limits<float>::infinity(); }
        v_endif;

        // The store steps dest through ADDR_MOD_6 (dest += 2, one sfpi row, the Blackhole SFPU invariant).
        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi].mode(ADDR_MOD_6) = result;
    }
}

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_lgamma_stirling_fp32(
    const uint dst_index_in0, const uint dst_index_in1, const uint dst_index_out) {
    constexpr float LOG_SQRT_2PI = 0.9189385332046727f;
    constexpr float LOG_SQRT_PI = 0.57236494f;  // lgamma(0.5) = ln(sqrt(pi))
    constexpr uint dst_tile_size_sfpi = 32;

    // Minimal coefficients for 0-3 ULP
    constexpr float r0 = 0.0833333333f;   // 1/12
    constexpr float r1 = -0.0027777777f;  // -1/360
    constexpr float r2 = 0.0007936507f;   // 1/1260
    constexpr float r3 = -0.0005952380f;  // -1/1680

    // Taylor expansion around z=1 (d = z - 1.0)
    constexpr float p0 = -0.57721566f;  // -gamma
    constexpr float p1 = 0.82246703f;   // zeta(2)/2
    constexpr float p2 = -0.40068563f;  // -zeta(3)/3
    constexpr float p3 = 0.27058081f;   // zeta(4)/4
    constexpr float p4 = -0.20738555f;  // -zeta(5)/5

    // Constants that every row needs are loaded once per call: the two leading coefficients of the
    // expansion around z=1 into the programmable constants, lgamma(0.5) into the one LREG the row leaves free.
    sfpi::vConstFloatPrgm1 = p4;
    sfpi::vConstFloatPrgm2 = p3;
    const sfpi::vFloat log_sqrt_pi = LOG_SQRT_PI;

    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat in = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi];
        sfpi::vFloat log_z = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi];
        sfpi::vFloat z = in;

        // 1. Reflection for x < 0.5
        v_if(in < 0.5f) { z = 1.0f - in; }
        v_endif;

        sfpi::vFloat d1 = z - 1.0f;
        sfpi::vFloat d2 = z - 2.0f;
        sfpi::vFloat abs_range1 = sfpi::abs(d1);
        sfpi::vFloat abs_range2 = sfpi::abs(d2);

        sfpi::vFloat res = z;

        // Polynomial bridge for small range inputs (z near 1 or 2 only)

        v_if(abs_range1 <= 0.25f) {
            // Taylor expansion around z=1: res = d * (p0 + d * (p1 + d * (p2 + d * (p3 + d * p4))));
            res = d1 * PolynomialEvaluator::eval(d1, p0, p1, p2, sfpi::vConstFloatPrgm2, sfpi::vConstFloatPrgm1);
        }
        v_elseif(abs_range2 <= 0.25f) {
            // Taylor Expansion around z=2 (d = z - 2.0)
            constexpr float q0 = 0.42278434f;   // 1 - gamma
            constexpr float q1 = 0.32246703f;   // (zeta(2)-1)/2
            constexpr float q2 = -0.06735230f;  // -(zeta(3)-1)/3
            constexpr float q3 = 0.02058081f;   // (zeta(4)-1)/4
            constexpr float q4 = -0.00738555f;  // -(zeta(5)-1)/5
            res = d2 * PolynomialEvaluator::eval(d2, q0, q1, q2, q3, q4);
        }
        v_else {
            // Stirling base + Bernoulli correction
            res = ((z - 0.5f) * log_z - z + LOG_SQRT_2PI);
            sfpi::vFloat inv_z = sfpu_reciprocal_iter<2>(z);
            sfpi::vFloat inv_z2 = (inv_z * inv_z);
            // Bernoulli correction: r0 + inv_z2 * (inv_z2 * (r2 + inv_z2 * r3) + r1);
            sfpi::vFloat correction = PolynomialEvaluator::eval(inv_z2, r0, r1, r2, r3);
            res = res + inv_z * correction;
        }
        v_endif;

        // Handle boundary case
        sfpi::vFloat dist = z - 0.5f;
        sfpi::vFloat boundary_width = 0.01f;
        v_if(sfpi::abs(dist) < boundary_width) { res = log_sqrt_pi; }
        v_endif;

        // reflection adjustment for inputs < 0.5 are done in calculate_lgamma_adjusted.
        // The store steps dest through ADDR_MOD_6 (dest += 2, one sfpi row, the Blackhole SFPU invariant).
        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi].mode(ADDR_MOD_6) = res;
    }
}

template <bool APPROXIMATION_MODE>
void lgamma_stirling_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    // init for sfpu_reciprocal_iter<2> for Blackhole
    sfpi::vConstFloatPrgm0 = 2.0f;
    // calculate_lgamma_stirling and calculate_lgamma_stirling_fp32 program vConstFloatPrgm1/2 themselves, once
    // per call; an op that relies on those registers must re-run its init after them.
}

}  // namespace ckernel::sfpu

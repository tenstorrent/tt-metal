// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "ckernel.h"
#include "ckernel_defs.h"

#include "sfpi.h"
#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_polyval.h"
#include "ckernel_sfpu_recip.h"
#include "cmath_common.h"

namespace ckernel::sfpu {

// Polygamma math: (-1)^(n+1) * n! * sum over k of 1/(x+k)^(n+1), NUM_TERMS terms exact, then the Euler-Maclaurin tail.
template <bool APPROXIMATION_MODE, bool IS_FP32>
struct PolygammaMath {
    using value_type = sfpi::vFloat;

    // The order, the scale and the tail coefficients: scalars computed once for the rows.
    struct Setup {
        int n;
        float scale;
        float inv_nf;
        float c_b2;
        float c_b4;
        float c_b6;
    };

    // Newton-Raphson constant of the inline reciprocal.
    static void init_op() { _init_reciprocal_<APPROXIMATION_MODE>(); }

    // n_packed / scale_packed: the order n and (-1)^(n+1) * n! as fp32 bit patterns.
    sfpi_inline static Setup setup(const std::uint32_t n_packed, const std::uint32_t scale_packed) {
        // Unpack parameters using Converter (union-based type punning supported by SFPU compiler)
        int n = int(Converter::as_float(n_packed));
        float scale = Converter::as_float(scale_packed);

        // Precompute Bernoulli-related coefficients for asymptotic tail
        // B_2 = 1/6 → coeff = (n+1)/12  (from B_2/(2!) * s*(s-1)... but simplified)
        // B_4 = -1/30 → coeff = -(n+1)(n+2)(n+3)/720
        // B_6 = 1/42  → coeff = (n+1)(n+2)(n+3)(n+4)(n+5)/30240
        float n1 = n + 1;
        float n2 = n + 2;
        float n3 = n + 3;
        float n4 = n + 4;
        float n5 = n + 5;
        float nf = n;
        float inv_nf = 1.0f / nf;
        float c_b2 = n1 / 12.0f;                           // B_2 term coefficient
        float c_b4 = -(n1 * n2 * n3) / 720.0f;             // B_4 term coefficient
        float c_b6 = (n1 * n2 * n3 * n4 * n5) / 30240.0f;  // B_6 term coefficient
        return {n, scale, inv_nf, c_b2, c_b4, c_b6};
    }

    sfpi_inline static sfpi::vFloat apply(const Setup& setup, sfpi::vFloat in) {
        // Exact terms (k=0..NUM_TERMS-1). The Euler-Maclaurin tail (with B2,B4,B6 corrections)
        // is applied at z = x + NUM_TERMS. For the supported domain (x >= 0.5) this puts
        // z >= 6.5, where the asymptotic remainder is far below bfloat16 precision, so 6 exact
        // terms are sufficient. Reduced from 11 to save ~5 reciprocals (+power chains) per element.
        constexpr int NUM_TERMS = 6;

        constexpr auto RECIP = APPROXIMATION_MODE ? 0 : IS_FP32 ? 2 : 1;

        auto power = [] __attribute__((always_inline)) (sfpi::vFloat x, int pwr, sfpi::vFloat val = 1.0f) {
            for (;;) {
                if (pwr & 1) {
                    val *= x;
                }
                pwr >>= 1;
                if (!pwr) {
                    break;
                }
                x *= x;
            }
            return val;
        };

        sfpi::vFloat x = in;
        sfpi::vFloat sum = 0.0f;

        // Part 1: Exact summation of first NUM_TERMS terms
        // Σ_{k=0}^{NUM_TERMS-1} 1/(x+k)^(n+1)
        for (int k = 0; k < NUM_TERMS; k++) {
            sfpi::vFloat xi = x + float(k);

            // Compute reciprocal first, then raise to power (avoids overflow of large intermediates)
            sfpi::vFloat inv_xi = _sfpu_reciprocal_<RECIP>(xi);
            sfpi::vFloat inv_power = power(inv_xi, setup.n, inv_xi);

            sum += inv_power;
        }

        // Part 2: Euler-Maclaurin asymptotic tail correction
        // For the remaining sum Σ_{k=NUM_TERMS}^{∞} 1/(x+k)^(n+1)
        // at z = x + NUM_TERMS:
        sfpi::vFloat z = x + float(NUM_TERMS);
        sfpi::vFloat inv_z = _sfpu_reciprocal_<RECIP>(z);
        sfpi::vFloat inv_z2 = inv_z * inv_z;

        // Use PolynomialEvaluator for the Bernoulli polynomial in the tail:
        // E = inv_nf + c_b2*inv_z2 + c_b4*inv_z2^2 + c_b6*inv_z2^3
        sfpi::vFloat E = PolynomialEvaluator::eval(inv_z2, setup.inv_nf, setup.c_b2, setup.c_b4, setup.c_b6);
        sfpi::vFloat tail = E + 0.5f * inv_z;

        // Scale by inv_z^n, taking advantage of inv_z^2's
        // computation above
        int pwr = setup.n;
        if (pwr & 1) {
            tail *= inv_z;
        }
        pwr >>= 1;
        if (pwr) {
            // x^2n == (x^2)^n
            tail = power(inv_z2, pwr, tail);
        }

        sum += tail;

        // Apply scale: (-1)^(n+1) * n!
        sfpi::vFloat result = sum * setup.scale;

        if constexpr (!IS_FP32) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        return result;
    }
};

// Math of op::Polygamma on Dest and SrcS; the result is rounded to bfloat16 unless the layout is F32.
template <bool APPROXIMATION_MODE, sfpi::DataLayout LAYOUT>
struct math_for<op::Polygamma<APPROXIMATION_MODE>, LAYOUT> {
    using type = PolygammaMath<APPROXIMATION_MODE, LAYOUT == sfpi::DataLayout::F32>;
};

/**
 * Fused SFPU kernel for polygamma function: ψ^(n)(x)
 *
 * Computes: ψ^(n)(x) = (-1)^(n+1) * n! * Σ_{k=0}^{∞} 1/(x+k)^(n+1)
 *
 * Uses exact summation for the first NUM_TERMS terms, then adds an
 * Euler-Maclaurin asymptotic tail correction for the remaining infinite sum.
 * This dramatically improves accuracy vs plain truncation (e.g. trigamma
 * max ULP drops from ~108 to ~1).
 *
 * Tail at z = x + NUM_TERMS (Euler-Maclaurin remainder with B₂, B₄, B₆ corrections):
 *   tail = 1/(n·z^n) + 1/(2·z^(n+1)) + B₂·(n+1)/(z^(n+2))
 *          + B₄·(n+1)(n+2)(n+3)/(z^(n+4))
 *          + B₆·(n+1)(n+2)(n+3)(n+4)(n+5)/(z^(n+6))
 * where B₂=1/6, B₄=-1/30, B₆=1/42 are Bernoulli numbers, giving coefficients
 *   (n+1)/12, -(n+1)(n+2)(n+3)/720, (n+1)(n+2)(n+3)(n+4)(n+5)/30240
 *
 * Parameters are passed as bit-cast uint32_t values:
 *   n_packed:     order n (as float bits)
 *   scale_packed: precomputed (-1)^(n+1) * n! (as float bits)
 */
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void calculate_polygamma(std::uint32_t n_packed, std::uint32_t scale_packed) {
    // Exact terms (k=0..NUM_TERMS-1). The Euler-Maclaurin tail (with B2,B4,B6 corrections)
    // is applied at z = x + NUM_TERMS. For the supported domain (x >= 0.5) this puts
    // z >= 6.5, where the asymptotic remainder is far below bfloat16 precision, so 6 exact
    // terms are sufficient. Reduced from 11 to save ~5 reciprocals (+power chains) per element.
    constexpr int NUM_TERMS = 6;

    // Unpack parameters using Converter (union-based type punning supported by SFPU compiler)
    int n = int(Converter::as_float(n_packed));
    float scale = Converter::as_float(scale_packed);

    // Precompute Bernoulli-related coefficients for asymptotic tail
    // B_2 = 1/6 → coeff = (n+1)/12  (from B_2/(2!) * s*(s-1)... but simplified)
    // B_4 = -1/30 → coeff = -(n+1)(n+2)(n+3)/720
    // B_6 = 1/42  → coeff = (n+1)(n+2)(n+3)(n+4)(n+5)/30240
    float n1 = n + 1;
    float n2 = n + 2;
    float n3 = n + 3;
    float n4 = n + 4;
    float n5 = n + 5;
    float nf = n;
    float inv_nf = 1.0f / nf;
    float c_b2 = n1 / 12.0f;                           // B_2 term coefficient
    float c_b4 = -(n1 * n2 * n3) / 720.0f;             // B_4 term coefficient
    float c_b6 = (n1 * n2 * n3 * n4 * n5) / 30240.0f;  // B_6 term coefficient

    constexpr auto RECIP = APPROXIMATION_MODE ? 0 : is_fp32_dest_acc_en ? 2 : 1;

    auto power = [] __attribute__((always_inline)) (sfpi::vFloat x, int pwr, sfpi::vFloat val = 1.0f) {
        for (;;) {
            if (pwr & 1) {
                val *= x;
            }
            pwr >>= 1;
            if (!pwr) {
                break;
            }
            x *= x;
        }
        return val;
    };

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat sum = 0.0f;

        // Part 1: Exact summation of first NUM_TERMS terms
        // Σ_{k=0}^{NUM_TERMS-1} 1/(x+k)^(n+1)
        for (int k = 0; k < NUM_TERMS; k++) {
            sfpi::vFloat xi = x + float(k);

            // Compute reciprocal first, then raise to power (avoids overflow of large intermediates)
            sfpi::vFloat inv_xi = _sfpu_reciprocal_<RECIP>(xi);
            sfpi::vFloat inv_power = power(inv_xi, n, inv_xi);

            sum += inv_power;
        }

        // Part 2: Euler-Maclaurin asymptotic tail correction
        // For the remaining sum Σ_{k=NUM_TERMS}^{∞} 1/(x+k)^(n+1)
        // at z = x + NUM_TERMS:
        sfpi::vFloat z = x + float(NUM_TERMS);
        sfpi::vFloat inv_z = _sfpu_reciprocal_<RECIP>(z);
        sfpi::vFloat inv_z2 = inv_z * inv_z;

        // Use PolynomialEvaluator for the Bernoulli polynomial in the tail:
        // E = inv_nf + c_b2*inv_z2 + c_b4*inv_z2^2 + c_b6*inv_z2^3
        sfpi::vFloat E = PolynomialEvaluator::eval(inv_z2, inv_nf, c_b2, c_b4, c_b6);
        sfpi::vFloat tail = E + 0.5f * inv_z;

        // Scale by inv_z^n, taking advantage of inv_z^2's
        // computation above
        int pwr = n;
        if (pwr & 1) {
            tail *= inv_z;
        }
        pwr >>= 1;
        if (pwr) {
            // x^2n == (x^2)^n
            tail = power(inv_z2, pwr, tail);
        }

        sum += tail;

        // Apply scale: (-1)^(n+1) * n!
        sfpi::vFloat result = sum * scale;

        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE>
void polygamma_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    _init_reciprocal_<APPROXIMATION_MODE>();
}

}  // namespace ckernel::sfpu

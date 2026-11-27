// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_log.h"
#include "ckernel_sfpu_polyval.h"
#include "cmath_common.h"

#include "sfpi.h"
#include "ckernel_sfpu_log.h"
#include "ckernel_sfpu_recip.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

namespace ckernel::sfpu {

/** @brief Lgamma (Stirling) math policy, shared by Dest and SrcS. */
template <bool IS_FP32>
struct LgammaStirlingMath {
    using value_type = sfpi::vFloat;

    static void init_op() {
        // Newton-Raphson constant of the inline reciprocal.
        _init_reciprocal_<false /*APPROXIMATION_MODE*/>();
    }

    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat in) {
        constexpr float LOG_SQRT_2PI = 0.9189385332046727f;
        constexpr float r0 = 0.0833333333f;   // 1/12
        constexpr float r1 = -0.0027777777f;  // -1/360

        sfpi::vFloat z = in;

        // 1. Reflection for x < 0.5
        v_if(in < 0.5f) { z = 1.0f - in; }
        v_endif;

        // 2. Stirling base: (z - 0.5) * log(z) - z + log(sqrt(2*pi))
        sfpi::vFloat res = ((z - 0.5f) * _calculate_log_body_no_init_(z) - z + LOG_SQRT_2PI);

        // 3. Bernoulli correction: (1/z)(r0 + r1/z^2).
        sfpi::vFloat inv_z = _sfpu_reciprocal_<2>(z);
        sfpi::vFloat correction = inv_z * (r0 + (inv_z * inv_z) * r1);
        res = res + correction;

        // TODO: use a polynomial bridge here instead
        v_if(in == 1.0f || in == 2.0f) { res = 0.0f; }
        v_endif;

        // reflection adjustment for inputs < 0.5 are done in calculate_lgamma_adjusted.

        if constexpr (!IS_FP32) {
            res = sfpi::convert<sfpi::vFloat16b>(res, sfpi::RoundMode::Nearest);
        }

        return res;
    }
};

/**
 * @brief Lgamma (Stirling) of a Dest span in place.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @note Call @ref lgamma_stirling_init before this.
 */
template <
    bool APPROXIMATION_MODE,
    bool is_fp32_dest_acc_en,
    int ITERATIONS = 8,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_lgamma_stirling() {
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    // Minimal coefficients for 0-3 ULP
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<LgammaStirlingMath<is_fp32_dest_acc_en>, 1 /*ITERATIONS*/>(Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief SrcS lgamma (Stirling) op type; Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using LgammaStirlingSrcs = SrcsUnary<
    LgammaStirlingMath<SrcsLayout<LAYOUT>::is_32bit>,
    LAYOUT,
    resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void calculate_lgamma_adjusted(
    const std::uint32_t dst_index_in0,  // lgamma_stirling result
    const std::uint32_t dst_index_in1,  // log|sin(pi * frac(x))| with integer adjustments
    const std::uint32_t dst_index_in2,  // input x
    const std::uint32_t dst_index_out) {
    // size of each tile in Dest is 64/SFP_DESTREG_STRIDE = 32 rows when using sfpi to load/store
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
    constexpr float ln_pi = 1.1447298858f;

    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat res_stirling = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi];
        sfpi::vFloat log_sin_pi_x = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi];
        sfpi::vFloat in = sfpi::dst_reg[dst_index_in2 * dst_tile_size_sfpi];

        // ln(pi) - log|sin(pi * frac(x))|
        sfpi::vFloat reflection_adj = ln_pi - log_sin_pi_x;

        sfpi::vFloat result = res_stirling;

        // For x < 0.5: lgamma(x) = reflection_adj - lgamma(1-x); otherwise use res_stirling.
        v_if(in < 0.5f) { result = reflection_adj - res_stirling; }
        v_endif;

        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        } else {
            // Quasar: sfpi::is_inf spelled out. SFPI lowers its nearby() compare to a CC-only SFPIADD into
            // read-only LREG8, which leaves the lane mask unchanged on Quasar.
            v_if(sfpi::exexp(in, sfpi::ExponentMode::Biased) >= 255 && sfpi::exman(in) == 0) {
                result = std::numeric_limits<float>::infinity();
            }
            v_endif;
        }

        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi] = result;
        sfpi::dst_reg++;
    }
}

/**
 * @brief Lgamma (Stirling, fp32) math policy (inputs: x, log z), shared by Dest and SrcS.
 *
 * @note fp32 math: the result is not rounded to bfloat16 for a 16-bit register.
 */
struct LgammaStirlingFp32Math {
    using value_type = sfpi::vFloat;

    static void init_op() {
        // Newton-Raphson constant of the inline reciprocal.
        _init_reciprocal_<false /*APPROXIMATION_MODE*/>();
    }

    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat in, sfpi::vFloat log_z) {
        constexpr float LOG_SQRT_2PI = 0.9189385332046727f;
        constexpr float LOG_SQRT_PI = 0.57236494f;  // lgamma(0.5) = ln(sqrt(pi))

        // Minimal coefficients for 0-3 ULP
        constexpr float r0 = 0.0833333333f;   // 1/12
        constexpr float r1 = -0.0027777777f;  // -1/360
        constexpr float r2 = 0.0007936507f;   // 1/1260
        constexpr float r3 = -0.0005952380f;  // -1/1680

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
            // Taylor Expansion around z=1 (d = z - 1.0)
            constexpr float p0 = -0.57721566f;  // -gamma
            constexpr float p1 = 0.82246703f;   // zeta(2)/2
            constexpr float p2 = -0.40068563f;  // -zeta(3)/3
            constexpr float p3 = 0.27058081f;   // zeta(4)/4
            constexpr float p4 = -0.20738555f;  // -zeta(5)/5
            // res = d * (p0 + d * (p1 + d * (p2 + d * (p3 + d * p4))));
            res = d1 * PolynomialEvaluator::eval(d1, p0, p1, p2, p3, p4);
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
            sfpi::vFloat inv_z = _sfpu_reciprocal_<2>(z);
            sfpi::vFloat inv_z2 = (inv_z * inv_z);
            // Bernoulli correction: r0 + inv_z2 * (inv_z2 * (r2 + inv_z2 * r3) + r1);
            sfpi::vFloat correction = PolynomialEvaluator::eval(inv_z2, r0, r1, r2, r3);
            res = res + inv_z * correction;
        }
        v_endif;

        // Handle boundary case
        v_if(sfpi::abs(z - 0.5f) < 0.01f) { res = LOG_SQRT_PI; }
        v_endif;

        // reflection adjustment for inputs < 0.5 are done in calculate_lgamma_adjusted.
        return res;
    }
};

/**
 * @brief Lgamma (Stirling, fp32) over two Dest operand tiles into a result tile.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @param dst_index_in0: Dest tile index of x.
 * @param dst_index_in1: Dest tile index of log(z), z = x < 0.5 ? 1 - x : x.
 * @param dst_index_out: Dest tile index the result is written to.
 * @note Call @ref lgamma_stirling_init before this.
 */
template <bool APPROXIMATION_MODE, int ITERATIONS = 8, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_lgamma_stirling_fp32(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    const Operand in0{static_cast<int>(dst_index_in0 * dst_tile_size_sfpi)};
    const Operand in1{static_cast<int>(dst_index_in1 * dst_tile_size_sfpi)};
    const Operand out{static_cast<int>(dst_index_out * dst_tile_size_sfpi)};

    for (int d = 0; d < ITERATIONS; d++) {
        calculate_binary_operands<LgammaStirlingFp32Math, 1 /*ITERATIONS*/>(in0, in1, out);
        sfpi::dst_reg++;
    }
}

/** @brief SrcS lgamma (Stirling, fp32) op type (inputs: x, log z); Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using LgammaStirlingFp32Srcs =
    SrcsBinary<LgammaStirlingFp32Math, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

template <bool APPROXIMATION_MODE>
void lgamma_stirling_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    LgammaStirlingFp32Math::init_op();
}

}  // namespace ckernel::sfpu

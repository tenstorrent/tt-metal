// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"

#include "sfpi.h"
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_recip.h"
#include "cmath_common.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

namespace ckernel::sfpu {

/**
 * Mish activation function:  mish(x) = x * tanh(softplus(x)) = x * tanh(log(1+exp(x)))
 *
 * Reducing to algebraic identity:
 *
 *     tanh(softplus(x)) = u (u + 2) / (u^2 + 2u + 2),  where u = exp(x)
 *                       = 1 - 2 / (u^2 + 2u + 2)
 * In order to avoid catastrophic cancellation for sufficiently large positive x,
 * for x >= 0, we use the rewritten form while for x < 0, we use the original form.
 *     x >= 0:  mish(x) = x * (1 - 2 / (u^2 + 2u + 2))
 *     x <  0:  mish(x) = x * u(u+2) / (u^2 + 2u + 2)
 *
 * The second form causes numerator ≈ denominator for sufficiently large positive x,
 * so any relative error in reciprocal is amplified by x. This is because _sfpu_reciprocal_<0>
 * calls sfpi::approx_recip (~7-bit mantissa, ~0.4% relative error). By using the first form
 * the relative error in reciprocal is scaled by 2 / denom instead of by x.
 * The equivalent form x - 2x * inv_denom gives recip-error scaled as |x|·(2/denom) instead of 2/denom.
 * WH does not need this rearrangement since we use Sollya quadratic (~1e-5 relative error).
 *
 * Saturation: For x >= 8.0, mish(x) is approximated as x.
 */
/** @brief Mish math policy, shared by Dest and SrcS. */
template <bool APPROXIMATION_MODE, bool IS_FP32>
struct MishMath {
    using value_type = sfpi::vFloat;

    static void init_op() {
        // Newton-Raphson constant of the inline reciprocal.
        _init_reciprocal_<APPROXIMATION_MODE>();
    }

    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat x) {
        constexpr float SAT_HI = 8.0f;

        // x >= SAT_HI: mish(x) ≈ x
        sfpi::vFloat result = x;

        v_if(x < SAT_HI) {
            sfpi::vFloat u;
            if constexpr (APPROXIMATION_MODE) {
                u = _sfpu_exp_21f_bf16_<IS_FP32>(x);
            } else {
                u = _sfpu_exp_accurate_<IS_FP32>(x);
            }

            // denominator = (1 + u)^2 + 1 = u^2 + 2u + 2
            sfpi::vFloat one_plus_u = u + 1.0f;
            sfpi::vFloat denom = one_plus_u * one_plus_u + 1.0f;

            sfpi::vFloat inv_denom;
            if constexpr (APPROXIMATION_MODE) {
                inv_denom = _sfpu_reciprocal_<0>(denom);
            } else if constexpr (IS_FP32) {
                inv_denom = _sfpu_reciprocal_<2>(denom);
            } else {
                inv_denom = _sfpu_reciprocal_<1>(denom);
            }

            v_if(x >= 0.0f) {
                // x * (1 - 2/denom)
                result = x * (1.0f - 2.0f * inv_denom);
            }
            v_else {
                // Stable for x < 0: output x * u(u+2) / denom is itself small
                sfpi::vFloat numerator = u * (u + 2.0f);
                result = x * (numerator * inv_denom);
            }
            v_endif;
        }
        v_endif;

        if constexpr (!IS_FP32) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        return result;
    }
};

/**
 * @brief Mish of a Dest span in place.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @note Call @ref mish_init before this.
 */
template <
    bool APPROXIMATION_MODE,
    bool is_fp32_dest_acc_en,
    int ITERATIONS = 8,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_mish() {
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<MishMath<APPROXIMATION_MODE, is_fp32_dest_acc_en>, 1 /*ITERATIONS*/>(
            Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief SrcS mish op type; Sfpi only. */
template <sfpi::DataLayout LAYOUT, bool APPROXIMATION_MODE = false, SfpuImpl IMPL = SfpuImpl::Sfpi>
using MishSrcs = SrcsUnary<
    MishMath<APPROXIMATION_MODE, SrcsLayout<LAYOUT>::is_32bit>,
    LAYOUT,
    resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

template <bool APPROXIMATION_MODE>
inline void mish_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    // exp does not need an init.
    // calculate_mish uses the inline _sfpu_reciprocal_<N>, not _calculate_reciprocal_internal_
    // so the SFPLOADMACRO fast-path init is not needed. But, we need _init_reciprocal_'s
    // vConstFloatPrgm0 = 2.0f for the inline NR step. So, call it directly.
    _init_reciprocal_<APPROXIMATION_MODE>();
}

}  // namespace ckernel::sfpu

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_ops.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "llk_math_eltwise_unary_sfpu_init.h"
#include "sfpi.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

namespace ckernel {
namespace sfpu {

// Computes the reciprocal of a floating point value x.
// max_iter selects the accuracy:
//   0    -> approximate reciprocal only (sfpi::approx_recip, ~7-bit mantissa)
//   1/2  -> Newton-Raphson refinement on top of the approximation (near full precision)
template <int max_iter = 2>
sfpi_inline sfpi::vFloat _sfpu_reciprocal_(const sfpi::vFloat x) {
    static_assert(max_iter >= 0 && max_iter <= 2, "max_iter must be between 0 and 2");

    // sfpi::approx_recip(x) will return ±0 for x = ±inf or x ≥ ±2**126, and ±inf for x = ±0.
    sfpi::vFloat y = sfpi::approx_recip(x);

    // Optionally improve the approximation using Newton-Raphson.
    if constexpr (max_iter > 0) {
        // Normally, t = 2.0 - x * y, but we negate this (and negate again using y = y * -t later).
        // When x=0 and y=infinity (and vice versa), t=+NaN regardless of the operand signs.
        // Negating the meaning of t makes it easier to detect NaN using a trivial sign check t>=0.
        sfpi::vFloat t = x * y - sfpi::vConstFloatPrgm0;

        if constexpr (max_iter == 2) {
            sfpi::vFloat y1 = y * -t - 0.0f;
            // If t=NaN, then t>=0.  This check consumes the SFPNOP slot of the preceding SFPMAD.
            v_if(t < 0) {
                t = x * y1 - sfpi::vConstFloatPrgm0;
                y = y1 * -t - 0.0f;
            }
            v_endif;
        } else {
            // If t=NaN, then t>=0.  This check cannot be hidden in a SFPNOP slot as it depends on the result of the
            // preceding SFPMAD.
            v_if(t < 0) { y = y * -t - 0.0f; }
            v_endif;
        }
    }

    return y;
}

// Programs vConstFloatPrgm0 = 2.0f, the Newton-Raphson constant read only by the non-approximate path.
template <bool APPROXIMATION_MODE>
inline void _init_reciprocal_() {
    if constexpr (!APPROXIMATION_MODE) {
        sfpi::vConstFloatPrgm0 = 2.0f;
    }
}

/**
 * @brief Reciprocal math policy, shared by Dest and SrcS.
 *
 * @tparam APPROXIMATION_MODE: LUT only, no Newton refinement.
 * @tparam EN_32BIT_DEST: 32-bit register; refines the LUT seed unless APPROXIMATION_MODE.
 */
template <bool APPROXIMATION_MODE, bool EN_32BIT_DEST>
struct RecipMath {
    using value_type = sfpi::vFloat;

    static void init_op() { _init_reciprocal_<APPROXIMATION_MODE>(); }

    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat val) {
        constexpr int max_iter = (!EN_32BIT_DEST || APPROXIMATION_MODE) ? 0 : 2;
        return _sfpu_reciprocal_<max_iter>(val);
    }
};

/**
 * @brief Compute the reciprocal (1/x) in-place over a Dest tile.
 *
 * Quasar exposes exactly two implementations: an approximate reciprocal from the HW nonlinear
 * lookup table (sfpi::approx_recip), and a full-precision result that refines the LUT seed with
 * Newton-Raphson. The LUT is already ~1 ULP once the result lands in a bf16 Dest, so the Newton
 * path only runs for a 32-bit Dest in non-approximate mode; every bf16 case (and any explicit
 * approx request) uses the LUT alone.
 *
 * @tparam APPROXIMATION_MODE: Force the LUT-only path (skip Newton refinement), values = <true/false>
 * @tparam EN_32BIT_DEST: is_fp32_dest_acc_en; when true and not APPROXIMATION_MODE, run the
 *         Newton-Raphson refinement for a full-precision 32-bit Dest result.
 * @tparam ITERATIONS: Number of SFPU loop iterations over the Dest tile.
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @note Call @ref recip_init with matching template args first — it programs the Newton-Raphson
 *       constant (vConstFloatPrgm0) that @ref _sfpu_reciprocal_ refines with.
 */
template <
    bool APPROXIMATION_MODE,
    bool EN_32BIT_DEST,
    int ITERATIONS = SFPU_ITERATIONS,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_reciprocal() {
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<RecipMath<APPROXIMATION_MODE, EN_32BIT_DEST>, 1 /*ITERATIONS*/>(Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief SrcS reciprocal op type; Sfpi only. */
template <sfpi::DataLayout LAYOUT, bool APPROXIMATION_MODE = false, SfpuImpl IMPL = SfpuImpl::Sfpi>
using RecipSrcs = SrcsUnary<
    RecipMath<APPROXIMATION_MODE, SrcsLayout<LAYOUT>::is_32bit>,
    LAYOUT,
    resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

template <bool APPROXIMATION_MODE, bool EN_32BIT_DEST /*maybe_unused*/>
void recip_init() {
    llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal>();
    // Program the Newton-Raphson constant the non-approximate reciprocal refines with.
    _init_reciprocal_<APPROXIMATION_MODE>();
}

}  // namespace sfpu
}  // namespace ckernel

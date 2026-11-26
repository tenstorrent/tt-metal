// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sfpi.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_relu.h"
#include "ckernel_sfpu_srcs.h"

namespace ckernel::sfpu {

/** @brief Hardsigmoid math policy (clamp(x / 6 + 0.5, 0, 1)), shared by Dest and SrcS. */
struct HardsigmoidMath {
    using value_type = sfpi::vFloat;

    // Slope and offset, read by apply().
    static void init_op() {
        sfpi::vConstFloatPrgm0 = 0.1666666716337204f;
        sfpi::vConstFloatPrgm1 = 0.5f;
    }

    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat v) {
        const sfpi::vFloat tmp = (v * sfpi::vConstFloatPrgm0) + sfpi::vConstFloatPrgm1;
        return _relu_max_body_(tmp, 1.0f);
    }
};

// Math policy of an ActivationType.
template <ActivationType ACTIVATION_TYPE>
struct activation_math;
template <>
struct activation_math<ActivationType::Hardsigmoid> {
    using type = HardsigmoidMath;
};

/**
 * @brief Apply an activation to a Dest span in place.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @note Call the activation's init (@ref hardsigmoid_init) before this.
 */
template <
    bool APPROXIMATION_MODE,
    ActivationType ACTIVATION_TYPE,
    int ITERATIONS,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_activation() {
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<typename activation_math<ACTIVATION_TYPE>::type, 1 /*ITERATIONS*/>(
            Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE>
void hardsigmoid_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    HardsigmoidMath::init_op();
}

/** @brief SrcS hardsigmoid op type; Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using HardsigmoidSrcs = SrcsUnary<HardsigmoidMath, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

}  // namespace ckernel::sfpu

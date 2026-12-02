// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sfpi.h"
#include "ckernel_sfpu_dest.h"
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

/** @brief Math of op::Hardsigmoid on Dest and SrcS. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Hardsigmoid, LAYOUT> {
    using type = HardsigmoidMath;
};

// Math policy of an ActivationType.
template <ActivationType ACTIVATION_TYPE>
struct activation_math;
template <>
struct activation_math<ActivationType::Hardsigmoid> {
    using type = HardsigmoidMath;
};

// Activation of a Dest span in place; call the activation's init (hardsigmoid_init) first.
template <
    bool APPROXIMATION_MODE,
    ActivationType ACTIVATION_TYPE,
    int ITERATIONS,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_activation() {
    SfpuDestOp<typename activation_math<ACTIVATION_TYPE>::type, LAYOUT, ITERATIONS>::calculate();
}

template <bool APPROXIMATION_MODE>
void hardsigmoid_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    HardsigmoidMath::init_op();
}

}  // namespace ckernel::sfpu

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

// General template structure to implement activations
template <bool APPROXIMATION_MODE, ActivationType ACTIVATION_TYPE>
struct ActivationImpl;

// Specialization for HARDSIGMOID activation
template <bool APPROXIMATION_MODE>
struct ActivationImpl<APPROXIMATION_MODE, ActivationType::Hardsigmoid> {
    static inline void apply(sfpi::vFloat& v) {
        sfpi::vFloat tmp = (v * sfpi::vConstFloatPrgm0) + sfpi::vConstFloatPrgm1;
        v = _relu_max_body_(tmp, 1.0f);
    }
};

// Dispatch wrapper function
template <bool APPROXIMATION_MODE, ActivationType ACTIVATION_TYPE>
inline void apply_activation(sfpi::vFloat& v) {
    ActivationImpl<APPROXIMATION_MODE, ACTIVATION_TYPE>::apply(v);
}

// Whether BF16 DEST runs the generated hardsigmoid kernel as one call over the whole tile.
inline constexpr bool hardsigmoid_bf16_whole_tile = false;

template <bool APPROXIMATION_MODE, ActivationType ACTIVATION_TYPE, int ITERATIONS, bool is_fp32_dest_acc_en = true>
inline void calculate_activation() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat v = sfpi::dst_reg[0];
        apply_activation<APPROXIMATION_MODE, ACTIVATION_TYPE>(v);
        sfpi::dst_reg[0] = v;
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE>
void hardsigmoid_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    // For hardsigmoid slope is 1/6, FP32 IEEE 754 representation.
    sfpi::vConstFloatPrgm0 = 0.1666666716337204f;
    sfpi::vConstFloatPrgm1 = 0.5f;
}

}  // namespace ckernel::sfpu

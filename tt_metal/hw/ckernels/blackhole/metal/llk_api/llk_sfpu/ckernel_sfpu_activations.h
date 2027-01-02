// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sfpi.h"
#include "ckernel_sfpu_relu.h"

namespace ckernel::sfpu {

// General template structure to implement activations
template <bool APPROXIMATION_MODE, ActivationType ACTIVATION_TYPE, bool is_fp32_dest_acc_en>
struct ActivationImpl;

// Specialization for HARDSIGMOID activation
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en>
struct ActivationImpl<APPROXIMATION_MODE, ActivationType::Hardsigmoid, is_fp32_dest_acc_en> {
    static inline void apply(sfpi::vFloat& v) {
        sfpi::vFloat tmp;
        if constexpr (is_fp32_dest_acc_en) {
            // (v + 3) / 6: v * (1/6) + 0.5 cancels just above x = -3, where the result is near 0.
            tmp = (v + sfpi::vConstFloatPrgm1) * sfpi::vConstFloatPrgm0;
        } else {
            // One MAD. BF16 inputs are too far apart near x = -3 for the cancellation to matter.
            tmp = (v * sfpi::vConstFloatPrgm0) + sfpi::vConstFloatPrgm1;
        }
        // clamp(tmp, 0, 1) as two SFPSWAP folds against the constant registers (threshold first,
        // then the relu clamp, so a NaN lands on 1.0): 7 instructions per row, 10 as two v_if
        // blocks. Kept as the shared relu_max body rather than sfpi::clamp, which folds in the
        // other order and would change what a NaN or a -0.0 lane returns.
        v = _relu_max_body_(tmp, 1.0f);
    }
};

// Dispatch wrapper function
template <bool APPROXIMATION_MODE, ActivationType ACTIVATION_TYPE, bool is_fp32_dest_acc_en>
inline void apply_activation(sfpi::vFloat& v) {
    ActivationImpl<APPROXIMATION_MODE, ACTIVATION_TYPE, is_fp32_dest_acc_en>::apply(v);
}

template <bool APPROXIMATION_MODE, ActivationType ACTIVATION_TYPE, int ITERATIONS, bool is_fp32_dest_acc_en = false>
inline void calculate_activation() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat v = sfpi::dst_reg[0];
        apply_activation<APPROXIMATION_MODE, ACTIVATION_TYPE, is_fp32_dest_acc_en>(v);
        sfpi::dst_reg[0] = v;
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en = false>
void hardsigmoid_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    // For hardsigmoid slope is 1/6, FP32 IEEE 754 representation.
    sfpi::vConstFloatPrgm0 = 0.1666666716337204f;
    sfpi::vConstFloatPrgm1 = is_fp32_dest_acc_en ? 3.0f : 0.5f;
}

}  // namespace ckernel::sfpu

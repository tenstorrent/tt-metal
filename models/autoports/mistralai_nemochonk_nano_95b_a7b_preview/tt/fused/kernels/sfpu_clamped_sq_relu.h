// SPDX-License-Identifier: Apache-2.0
// Clamped squared ReLU of the model's FFNs: y = relu(16 * tanh(x / 16))^2, in fp32 on the SFPU (MATH thread),
// over the two output faces of a custom_mm [R,32] output tile (VectorMode::R, full faces).
#pragma once

#include "ckernel_sfpu_tanh.h"
#include "llk_math_eltwise_unary_sfpu_init.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpu_round.h"

namespace ncf_sfpu {

template <int ITERATIONS, bool ROUND>
inline void calculate_clamped_sq_relu() {
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat t = ckernel::sfpu::_sfpu_tanh_fp32_accurate_(x * 0.0625f) * 16.0f;
        v_if(t < 0.0f) { t = 0.0f; }
        v_endif;
        t = t * t;
        if constexpr (ROUND) {
            t = round_srcb(t);
        }
        sfpi::dst_reg[0] = t;
        sfpi::dst_reg++;
    }
}

inline void clamped_sq_relu_init() {
    ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::tanh>(ckernel::sfpu::tanh_init<false, true>);
}

template <bool ROUND = false>
inline void clamped_sq_relu_tile(uint32_t dst_index) {
    _llk_math_eltwise_unary_sfpu_params_(calculate_clamped_sq_relu<8, ROUND>, dst_index, VectorMode::R);
}

}  // namespace ncf_sfpu

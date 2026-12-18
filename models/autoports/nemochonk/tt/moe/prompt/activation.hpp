// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifdef NEMO_PROMPT_ACTIVATION
// The precise tanh used by tanh_tile operates on FP32 destination
// registers. Keep the two power-of-two factors on their original sides
// of tanh and square, and touch each active face only once.
#ifdef TRISC_MATH
inline void prompt_face() {
    for (int i = 0; i < 8; ++i) {
        auto x = sfpi::vFloat(sfpi::dst_reg[0]) * 0.0625f;
        auto y = sfpi::max(ckernel::sfpu::_sfpu_tanh_fp32_accurate_(x), 0.0f);
        sfpi::dst_reg[0] = (y * y) * 256.0f;
        sfpi::dst_reg++;
    }
}
#endif
template <int Rows>
inline void activate_prompt(uint32_t tile) {
    static_assert(Rows == 16 || Rows == 32);
    MATH((_llk_math_eltwise_unary_sfpu_params_(prompt_face, tile, Rows == 16 ? VectorMode::R : VectorMode::RC)));
}
#endif

// SPDX-License-Identifier: Apache-2.0
#pragma once
// Decode matmuls have just one live row. Use the same accurate FP32
// tanh as tanh_tile, visiting the two top faces and their even and odd
// register lanes. Keep all multipliers in the same order as the control.
#ifdef NEMO_ROW_ACTIVATION
#if defined(TRISC_MATH) || (defined(TRISC_PACK) && (NEMO_PUBLISH & 2))
inline void row_activation(uint32_t score) {
    for (uint32_t i = 0; i < 2; ++i) {
        auto x = sfpi::vFloat(sfpi::dst_reg[0]) * 0.0625f;
        auto y = sfpi::max(ckernel::sfpu::_sfpu_tanh_fp32_accurate_(x), 0.0f);
        auto value = (y * y) * 256.0f;
        sfpi::dst_reg[0] = value * sfpi::vFloat(__builtin_bit_cast(float, score));
        sfpi::dst_reg++;
    }
}
#endif
inline void activate(uint32_t score = 0x3f800000) {
#if !defined(NEMO_STEADY_UP) || NEMO_STEADY_UP != 2
    tanh_tile_init();
#endif
    MATH((_llk_math_eltwise_unary_sfpu_params_(row_activation, 0, VectorMode::R, score)));
}
#else
void activate() {
    binop_with_scalar_tile_init();
    mul_unary_tile(0, 0x3d800000);
    tanh_tile_init();
    tanh_tile(0);
    relu_tile_init();
    relu_tile(0);
    mul_binary_tile_init();
    mul_binary_tile(0, 0, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, 0x43800000);
}

#endif

inline void activate_expert() {
    uint32_t score = 0;
#ifndef NEMO_ROW_ACTIVATION
#ifndef NEMO_SKIP_SFPU_PROBE
    activate();
#endif
    MATH(score = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    binop_with_scalar_tile_init();
    mul_unary_tile(0, score);
#else
    MATH(score = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
#ifndef NEMO_SKIP_SFPU_PROBE
    activate(score);
#endif
#endif
}

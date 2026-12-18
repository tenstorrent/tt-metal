// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/compute/eltwise_unary/binop_with_scalar.h"

// DST 0..2 are retained residuals, DST 3 the update. Gains occupy runtime slots 6..8.
#ifdef TRISC_MATH
inline void residual_gains(uint32_t a, uint32_t b, uint32_t c) {
    const auto x = sfpi::vFloat(__builtin_bit_cast(float, a));
    const auto y = sfpi::vFloat(__builtin_bit_cast(float, b));
    const auto z = sfpi::vFloat(__builtin_bit_cast(float, c));
#pragma GCC unroll 2
    for (uint32_t i = 0; i < 8; ++i) {
        const auto update = sfpi::vFloat(sfpi::dst_reg[96]);
        auto left = update * x;
        auto middle = update * y;
        auto right = update * z;
        // Keep the three multiply roundings independent of the additions.
        sfpi::dst_reg[0] = sfpi::vFloat(sfpi::dst_reg[0]) + sfpi::copysgn(left, left);
        sfpi::dst_reg[32] = sfpi::vFloat(sfpi::dst_reg[32]) + sfpi::copysgn(middle, middle);
        sfpi::dst_reg[64] = sfpi::vFloat(sfpi::dst_reg[64]) + sfpi::copysgn(right, right);
        sfpi::dst_reg++;
    }
}
#endif

ALWI void add_residual_gains() {
    binop_with_scalar_tile_init();
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        residual_gains,
        0,
        VectorMode::RC,
        get_arg_val<uint32_t>(6),
        get_arg_val<uint32_t>(7),
        get_arg_val<uint32_t>(8))));
}

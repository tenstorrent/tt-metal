// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/compute/eltwise_binary_sfpu.h"

// Four contiguous FP32 destinations, with the existing pairwise addition order.
#ifdef TRISC_MATH
inline void four_sum_face() {
#pragma GCC unroll 4
    for (uint32_t i = 0; i < 8; ++i) {
        const auto x = sfpi::vFloat(sfpi::dst_reg[0]) + sfpi::vFloat(sfpi::dst_reg[32]);
        const auto y = sfpi::vFloat(sfpi::dst_reg[64]) + sfpi::vFloat(sfpi::dst_reg[96]);
        sfpi::dst_reg[0] = x + y;
        sfpi::dst_reg++;
    }
}
#endif

ALWI void four_sum() {
    add_binary_tile_init();
    MATH((_llk_math_eltwise_unary_sfpu_params_(four_sum_face, 0, VectorMode::RC)));
}

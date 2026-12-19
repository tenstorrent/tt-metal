// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#ifdef NEMO_FFN_TP
#include "ffn_tp.hpp"
#endif

// Full DST. The first four tiles hold one output from each TP rank.
// The next three hold independently weighted FP32 residuals. The sum
// in tile 0 also feeds the unscaled, BF16 diagnostic output.
#ifdef TRISC_MATH
inline void sum_gains_face(uint32_t a, uint32_t b, uint32_t c) {
    using namespace sfpi;
    const auto x = vFloat(__builtin_bit_cast(float, a));
    const auto y = vFloat(__builtin_bit_cast(float, b));
    const auto z = vFloat(__builtin_bit_cast(float, c));
    for (uint32_t i = 0; i < 8; ++i) {
#ifdef NEMO_FFN_TP
        const auto update = vFloat(dst_reg[0]);
#else
        const auto lo = vFloat(dst_reg[0]) + vFloat(dst_reg[32]);
        const auto hi = vFloat(dst_reg[64]) + vFloat(dst_reg[96]);
        const auto update = lo + hi;
        dst_reg[0] = update;
#endif
        const auto left = update * x;
        const auto middle = update * y;
        const auto right = update * z;
        // As in residual_gains, round each multiply before adding.
        dst_reg[128] = vFloat(dst_reg[128]) + sfpi::copysgn(left, left);
        dst_reg[160] = vFloat(dst_reg[160]) + sfpi::copysgn(middle, middle);
        dst_reg[192] = vFloat(dst_reg[192]) + sfpi::copysgn(right, right);
        dst_reg++;
    }
}
#endif

ALWI void sum_gains() {
#ifdef NEMO_FFN_TP
    // Finish the rank sum before loading the three broadcast gains.
    // Together these exceed the SFPU local register budget.
    ffn_tp::reduce();
#else
    binop_with_scalar_tile_init();
#endif
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        sum_gains_face,
        0,
        VectorMode::RC,
        get_arg_val<uint32_t>(6),
        get_arg_val<uint32_t>(7),
        get_arg_val<uint32_t>(8))));
}

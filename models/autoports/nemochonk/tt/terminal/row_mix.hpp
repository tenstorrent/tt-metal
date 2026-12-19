// SPDX-License-Identifier: Apache-2.0
#pragma once

// Register plan for the prompt's three-stream readout. Keep the sum of
// squares in tile 0 and the three scaled numerators in 1..3. The upper
// half holds only the current three residual tiles and their gamma.
#ifdef TRISC_MATH
template <uint32_t t>
inline void accumulate_row_face(uint32_t a, uint32_t b, uint32_t c) {
    using namespace sfpi;
    const auto x = vFloat(__builtin_bit_cast(float, a));
    const auto y = vFloat(__builtin_bit_cast(float, b));
    const auto z = vFloat(__builtin_bit_cast(float, c));
    for (uint32_t i = 0; i < 8; ++i) {
        const auto l = vFloat(dst_reg[128]) * x;
        const auto m = vFloat(dst_reg[160]) * y;
        const auto r = vFloat(dst_reg[192]) * z;
        const auto value = (sfpi::copysgn(l, l) + sfpi::copysgn(m, m)) + sfpi::copysgn(r, r);
        const auto square = value * value;
        dst_reg[32 * (1 + t)] = value * vFloat(dst_reg[224]);
        if constexpr (t == 0) {
            dst_reg[0] = square;
        } else {
            // The reference stores each rounded square before addition.
            dst_reg[0] = vFloat(dst_reg[0]) + sfpi::copysgn(square, square);
        }
        dst_reg++;
    }
}
#endif

template <uint32_t t, uint32_t base>
ALWI void row_part() {
#ifdef NEMO_FP32_IN
    reconfig_data_format_srca(3);
    copy_init(3);
#endif
    for (uint32_t j = 0; j < 3; ++j) {
        copy_tile(3, 3 * j + t, j + 4);
    }
#ifdef NEMO_FP32_IN
    reconfig_data_format_srca(5);
    copy_init(5);
#endif
    copy_tile(5, t, 7);
    binop_with_scalar_tile_init();
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        accumulate_row_face<t>,
        0,
        VectorMode::RC,
        get_arg_val<uint32_t>(base),
        get_arg_val<uint32_t>(base + 1),
        get_arg_val<uint32_t>(base + 2))));
}

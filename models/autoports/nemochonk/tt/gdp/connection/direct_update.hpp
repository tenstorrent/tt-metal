// SPDX-License-Identifier: Apache-2.0
#pragma once

// Keep the rank-ordered update in DST0 through all three writes.
// The three other destinations are free after four_sum().
#ifdef TRISC_MATH
inline void direct_update_face(uint32_t r0, uint32_t r1, uint32_t r2, uint32_t g0, uint32_t g1, uint32_t g2) {
    using namespace sfpi;
    const auto a = vFloat(__builtin_bit_cast(float, r0));
    const auto b = vFloat(__builtin_bit_cast(float, r1));
    const auto c = vFloat(__builtin_bit_cast(float, r2));
    const auto x = vFloat(__builtin_bit_cast(float, g0));
    const auto y = vFloat(__builtin_bit_cast(float, g1));
    const auto z = vFloat(__builtin_bit_cast(float, g2));
    for (uint32_t i = 0; i < 8; ++i) {
        auto apply = [](uint32_t index, vFloat retain, vFloat gain) {
            const auto old = vFloat(dst_reg[index]) * retain;
            const auto inc = vFloat(dst_reg[0]) * gain;
            // Preserve both multiply roundings before adding.
            dst_reg[index] = sfpi::copysgn(old, old) + sfpi::copysgn(inc, inc);
        };
        apply(32, a, x);
        apply(64, b, y);
        apply(96, c, z);
        dst_reg++;
    }
}
#endif

#ifdef NEMO_DIRECT_UPDATE
template <bool routed = false>
ALWI void combine() {
    constexpr uint32_t stride = routed ? 4 : 3;
    cb_wait_front(received, 4 * stride);
    cb_wait_front(res, 9);
    cb_reserve_back(update, 3);
    cb_reserve_back(out, 9);
    for (uint32_t t = 0; t < 3; ++t) {
        tile_regs_acquire();
        reconfig_data_format_srca(received);
        copy_init(received);
        for (uint32_t j = 0; j < 4; ++j) {
            copy_tile(received, stride * j + t, j);
        }
#ifdef NEMO_GDP_PROMPT_TP
        static_assert(!routed);
        ffn_tp::reduce();
#else
        four_sum();
#endif
        if constexpr (routed) {
            copy_init(14);
            copy_tile(14, t, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        reconfig_data_format_srca(res);
        copy_init(res);
        for (uint32_t j = 0; j < 3; ++j) {
            copy_tile(res, j * 3 + t, j + 1);
        }
        binop_with_scalar_tile_init();
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            direct_update_face,
            0,
            VectorMode::RC,
            get_arg_val<uint32_t>(3),
            get_arg_val<uint32_t>(4),
            get_arg_val<uint32_t>(5),
            get_arg_val<uint32_t>(6),
            get_arg_val<uint32_t>(7),
            get_arg_val<uint32_t>(8))));
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(update);
        pack_tile(0, update);
        pack_reconfig_data_format(out);
        for (uint32_t j = 0; j < 3; ++j) {
            pack_tile<true>(j + 1, out, j * 3 + t);
        }
        tile_regs_release();
    }
    cb_push_back(update, 3);
    cb_pop_front(received, 4 * stride);
    cb_wait_front(update, 3);
    cb_push_back(out, 9);
    cb_pop_front(res, 9);
    cb_pop_front(update, 3);
}
#endif

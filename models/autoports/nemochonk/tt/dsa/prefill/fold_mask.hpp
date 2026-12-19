// SPDX-License-Identifier: Apache-2.0
// Included in namespace pf. The reader duplicates each mix coefficient
// across the left and right faces. Use one load for both faces, with the
// same FP32 multiplication and three MADs on each. Two independent rows
// share the rotation loop. The floating point mask sums are exact.
#pragma once
template <uint32_t W, uint32_t R>
ALWI sfpi::vFloat blend_columns() {
    using namespace sfpi;
    const vFloat w0 = dst_reg[W + R];
    auto a = sfpi::max(vFloat(dst_reg[R]), 0.0f) * w0;
    auto b = sfpi::max(vFloat(dst_reg[R + 8]), 0.0f) * w0;
#pragma GCC unroll 3
    for (uint32_t i = 1; i < 4; ++i) {
        auto off = R + 4 * (i & 1) + 16 * (i >> 1);
        const vFloat w = dst_reg[W + off];
        a = sfpi::max(vFloat(dst_reg[off]), 0.0f) * w + a;
        b = sfpi::max(vFloat(dst_reg[8 + off]), 0.0f) * w + b;
    }
    dst_reg[R] = a;
    dst_reg[R + 8] = b;
    const vFloat lower = dst_reg[W + 32 + R];
    vFloat x = dst_reg[W + 40 + R];
    vFloat y = dst_reg[W + 48 + R];
    v_if(a < lower) { x = 0.0f; }
    v_endif;
    v_if(b < lower) { y = 0.0f; }
    v_endif;
    return x + y;
}

template <uint32_t Distance>
ALWI void pair_shift(sfpi::vFloat& a, sfpi::vFloat& b) {
    auto c = a, d = b;
#pragma GCC unroll 4
    for (uint32_t i = 0; i < Distance; ++i) {
        c = sfpi::subvec_shflror1(c);
        d = sfpi::subvec_shflror1(d);
    }
    a = a + c;
    b = b + d;
}

template <uint32_t W>
inline void blend_and_mask() {
    static_assert(QUERIES == 8);
#pragma GCC unroll 2
    for (uint32_t r = 0; r < 2; ++r) {
        auto a = blend_columns<W, 0>();
        auto b = blend_columns<W, 1>();
        pair_shift<1>(a, b);
        pair_shift<2>(a, b);
        pair_shift<4>(a, b);
        sfpi::dst_reg[4] = a + 8388608.0f;
        sfpi::dst_reg[5] = b + 8388608.0f;
        sfpi::dst_reg++;
        sfpi::dst_reg++;
    }
}

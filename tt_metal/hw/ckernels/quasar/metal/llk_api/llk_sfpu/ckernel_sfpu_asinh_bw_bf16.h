// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <limits>
#include "sfpi.h"

namespace ckernel::sfpu {

template <int ITERATIONS = 32>
inline void calculate_asinh_bw_bf16() {
    using namespace sfpi;
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        vFloat r;
        {
            vFloat x = dst_reg[d];
            vFloat q = x * x + 1.0f;
            vInt i = as<vInt>(as<vUInt>(q) >> 1);
            vFloat y = as<vFloat>(vInt(0x5f1110a0) - i);
            vFloat c = -y * (q * y);
            y = y * (c * (c + 2.253304958343506f) + 2.2825186252593994f);
            vFloat one_minus_xyy = -y * (q * y) + 1.0f;
            r = one_minus_xyy * addexp(y, -1) + y;
        }
        vFloat factor = r;
        vFloat grad = dst_reg[32 + d];
        vFloat product = grad * factor;
        vFloat result = convert<vFloat16b>(product, RoundMode::Nearest);
        v_if(setsgn(product, 0) == 0.0f) {
            vFloat scaled = (grad * 1.8446744073709552e+19f) * factor;
            result = 0.0f;
            v_if(setsgn(scaled, 0) >= 2.1599340154984659e-19f) {
                result = copysgn(vFloat(1.1754943508222875e-38f), scaled);
            }
            v_endif;
        }
        v_endif;
        {
            vFloat x = dst_reg[d];
            v_if(setsgn(x, 0) >= 1.8446744073709552e+19f) { result = 0.0f; }
            v_endif;
        }
        // An infinite x takes the derivative's limit and a NaN gives NaN.
        // Quasar: classify x by its float value, not by Blackhole's swizzled raw 16-bit Dest bits.
        vFloat x_class = dst_reg[d];
        vInt x_exp = exexp(x_class, ExponentMode::Biased);
        v_if(x_exp >= 255) {
            result = 0.0f;
            v_if(exman(x_class) != 0) { result = std::numeric_limits<float>::quiet_NaN(); }
            v_endif;
        }
        v_endif;
        // torch's grad * f'(x): a NaN or infinite gradient times a zero derivative (an infinite x, or one
        // the evaluation flushes) is NaN, where the paths above give 0.
        v_if(setsgn(result, 0) == 0.0f && exexp(grad, ExponentMode::Biased) >= 255) {
            result = std::numeric_limits<float>::quiet_NaN();
        }
        v_endif;
        dst_reg[d] = result;
    }
}

}  // namespace ckernel::sfpu

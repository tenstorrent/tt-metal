// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <limits>
#include "sfpi.h"

namespace ckernel::sfpu {

template <int ITERATIONS = 32>
inline void calculate_sqrt_bw_bf16() {
    using namespace sfpi;
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        vFloat r;
        {
            vFloat x = dst_reg[d];
            vFloat q = x + 0.0f;
            vInt i = as<vInt>(as<vUInt>(q) >> 1);
            vFloat y = as<vFloat>(vInt(0x5f1110a0) - i);
            vFloat c = -y * (q * y);
            y = y * (c * (c + 2.253304958343506f) + 2.2825186252593994f);
            vFloat one_minus_xyy = -y * (q * y) + 1.0f;
            r = one_minus_xyy * addexp(y, -1) + y;
        }
        vFloat factor = r * 0.5f;
        vFloat grad = dst_reg[32 + d];
        // A NaN gradient of either sign gives torch's positive NaN: the pole's copysgn would keep a
        // negative one's sign.
        // Quasar: sfpi::is_nan spelled out; its nearby() compare lowers to an SFPIADD into read-only LREG8.
        v_if(exexp(grad, ExponentMode::Biased) >= 255 && exman(grad) != 0) {
            grad = std::numeric_limits<float>::quiet_NaN();
        }
        v_endif;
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
            vFloat q = x + 0.0f;
            v_if(q < 0.0f) { result = std::numeric_limits<float>::quiet_NaN(); }
            v_endif;
            v_if(setsgn(q, 0) == 0.0f) {
                vFloat infinity = sFloat16b(std::numeric_limits<float>::infinity());
                result = copysgn(infinity, grad);
                // At x = -0 torch's 1 / x is -inf: the infinity takes the zero's sign too.
                v_if(as<vInt>(x) < 0) { result = -result; }
                v_endif;
                // A NaN gradient stays NaN at the pole, as torch's grad / x does; the copysgn above would make it inf.
                v_if(setsgn(grad, 0) == 0.0f || as<vInt>(setsgn(grad, 0)) > 0x7f800000) {
                    result = std::numeric_limits<float>::quiet_NaN();
                }
                v_endif;
            }
            v_endif;
        }
        // An infinite x takes the derivative's limit and a NaN gives NaN.
        // Quasar: classify x by its float value, not by Blackhole's swizzled raw 16-bit Dest bits.
        vFloat x_class = dst_reg[d];
        vInt x_exp = exexp(x_class, ExponentMode::Biased);
        v_if(x_exp >= 255) {
            result = 0.0f;
            v_if(x_class < 0.0f) { result = std::numeric_limits<float>::quiet_NaN(); }
            v_endif;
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

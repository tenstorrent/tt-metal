// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <limits>
#include "sfpi.h"

namespace ckernel::sfpu {

template <int ITERATIONS = 32>
inline void calculate_elu_bw_bf16() {
    using namespace sfpi;
#pragma GCC unroll 4
    for (int d = 0; d < ITERATIONS; d++) {
        vFloat x = dst_reg[d];
        vFloat grad = dst_reg[32 + d];
        // Quasar: sfpi::is_nan spelled out; its nearby() compare lowers to an SFPIADD into read-only LREG8.
        v_if(exexp(grad, ExponentMode::Biased) >= 255 && exman(grad) != 0) {
            grad = std::numeric_limits<float>::quiet_NaN();
        }
        v_endif;
        vFloat e0s_t = x * 1.4426950216293335f;
        v_if(e0s_t < -191.0f) { e0s_t = -191.0f; }
        v_elseif(e0s_t > 127.0f) { e0s_t = 127.0f; }
        v_endif;
        vFloat e0s_f = e0s_t + 12582912.0f;
        vFloat e0s_n = e0s_f - 12582912.0f;
        vInt e0s_k = as<vInt>(e0s_f) - 1262485504;
        vFloat e0s_r = e0s_t - e0s_n;
        vFloat e0s = 0.05500870198011398f;
        e0s = e0s * e0s_r + 0.24221089482307434f;
        e0s = e0s * e0s_r + 0.693282961845398f;
        e0s = e0s * e0s_r + 1.0f;
        vInt e0s_e = exexp(e0s, ExponentMode::Biased) + e0s_k + 64;
        v_if(e0s_e <= 0) { e0s = 0.0f; }
        v_else { e0s = setexp(e0s, e0s_e); }
        v_endif;
        vFloat e0 = e0s * 5.421010862427522e-20f;
        vFloat product0 = grad * (e0);
        v_if(e0s_t < -100.0f) {
            product0 = convert<vFloat16b>(grad * (e0s), RoundMode::Nearest) * 5.421010862427522e-20f;
        }
        v_endif;
        v_if(e0s == 0.0f) { product0 = 0.0f; }
        v_endif;
        vFloat scaled0 = convert<vFloat16b>(product0, RoundMode::Nearest);
        vFloat result = grad;
        v_if(x <= 0.0f) { result = scaled0; }
        v_endif;
        // Quasar: classify x by its float value, not by Blackhole's swizzled raw 16-bit Dest bits.
        vInt x_exp = exexp(x, ExponentMode::Biased);
        v_if(x_exp >= 255 && exman(x) != 0) { result = std::numeric_limits<float>::quiet_NaN(); }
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

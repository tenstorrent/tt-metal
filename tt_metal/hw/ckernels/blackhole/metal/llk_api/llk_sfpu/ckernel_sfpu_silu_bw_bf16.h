// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <limits>
#include "ckernel_sfpu_sigmoid_pair.h"
#include "sfpi.h"

namespace ckernel::sfpu {

inline void calculate_silu_bw_bf16_init() { sigmoid_pair_init(); }

template <int ITERATIONS = 32>
inline void calculate_silu_bw_bf16() {
    using namespace sfpi;
#pragma GCC unroll 2
    for (int d = 0; d < ITERATIONS; d++) {
        // s(x) and s(-x) are P and N in the order of x's sign; es = exp(-|x|) * 2^64.
        vFloat es = sigmoid_pair_exp(dst_reg[d]);
        vFloat P;
        vFloat N;
        sigmoid_pair(es, P, N);
        vFloat x = dst_reg[d];
        vFloat S = P;
        vFloat T = N;
        v_if(x < 0.0f) {
            S = N;
            T = P;
        }
        v_endif;
        vFloat product = dst_reg[32 + d] * (S * (1.0f + (T * x)));
        v_if(setsgn(x, 0) >= 69.31472778320312f && x < 0.0f) {
            vFloat Ss = es * P;
            product = convert<vFloat16b>(dst_reg[32 + d] * (Ss * (1.0f + (T * x))), RoundMode::Nearest) *
                      5.421010862427522e-20f;
            v_if(es == 0.0f) { product = 0.0f; }
            v_endif;
        }
        v_endif;
        vFloat result = convert<vFloat16b>(product, RoundMode::Nearest);
        // DEST holds x as BF16 bits: exponent 7:0, mantissa 14:8, sign 15 (not the encoding's 0x7f80, 0x007f).
        vUInt raw = dst_reg[d].mode<::sfpi::DataLayout::U16>();
        // A NaN or an infinite x selects NaN: exponent all ones.
        v_if((raw & 0x00ff) == 0x00ff) { result = std::numeric_limits<float>::quiet_NaN(); }
        v_endif;
        dst_reg[d] = result;
    }
}

}  // namespace ckernel::sfpu

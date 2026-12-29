// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cmath_common.h"
#include "sfpi.h"
#include "sfpu/ckernel_sfpu_converter.h"

namespace ckernel::sfpu {

inline void softshrink_init() { math::reset_counters(p_setrwc::SET_ABD_F); }

}  // namespace ckernel::sfpu

#include "ckernel_sfpu_softshrink_bf16.h"

namespace ckernel::sfpu {

// The param0 the generated softshrink kernel is fitted for, as FP32 bits; any other param0 runs the stock kernel.
inline constexpr std::uint32_t softshrink_bf16_param0_bits = 0x3f000000u;
// Whether BF16 DEST runs the generated softshrink kernel as one call over the whole tile.
inline constexpr bool softshrink_bf16_whole_tile = true;
template <bool APPROXIMATION_MODE, int ITERATIONS, bool is_fp32_dest_acc_en = true>
inline void calculate_softshrink(uint32_t param0) {
    if constexpr (!is_fp32_dest_acc_en && ITERATIONS == 32) {
        if (bf16_dest_softshrink() && param0 == ckernel::sfpu::softshrink_bf16_param0_bits) {
            calculate_softshrink_bf16<ITERATIONS>();
            return;
        }
    }
    // Softshrink(x) = x - λ if x > λ, x + λ if x < -λ, else 0
    // SFPU microcode
    // One store per row: the result starts as 0.0 and the two arms overwrite it under their condition. The store
    // steps Dest through ADDR_MOD_6, so there is no INCRWC, and -λ is formed once per call.
    sfpi::vFloat lambda = Converter::as_float(param0);
    sfpi::vFloat neg_lambda = -lambda;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat v = sfpi::dst_reg[0];
        sfpi::vFloat result = 0.0f;
        v_if(v > lambda) { result = v - lambda; }
        v_elseif(v < neg_lambda) { result = v + lambda; }
        v_endif;
        sfpi::dst_reg[0].mode(ADDR_MOD_6) = result;
    }
}

}  // namespace ckernel::sfpu

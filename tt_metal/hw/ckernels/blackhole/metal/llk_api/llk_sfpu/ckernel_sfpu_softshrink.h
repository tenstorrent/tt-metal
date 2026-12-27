// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cmath_common.h"
#include "sfpi.h"
#include "sfpu/ckernel_sfpu_converter.h"

namespace ckernel::sfpu {

inline void softshrink_init() { math::reset_counters(p_setrwc::SET_ABD_F); }

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_softshrink(uint32_t param0) {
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

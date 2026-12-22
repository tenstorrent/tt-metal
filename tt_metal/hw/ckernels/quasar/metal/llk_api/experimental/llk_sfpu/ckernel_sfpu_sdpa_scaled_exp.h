// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "sfpi.h"

namespace ckernel::sfpu {

// exp(x * scale) in one SFPU pass: same LUT exp as exp_tile on a 16-bit Dest, without storing x * scale to Dest
// in between. scale is fp32 bits.
template <bool APPROXIMATION_MODE, int ITERATIONS>
void calculate_sdpa_scaled_exp(std::uint32_t scale) {
    const sfpi::vFloat s = __builtin_bit_cast(float, scale);
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::dst_reg[0] = sfpi::approx_exp(sfpi::vFloat(sfpi::dst_reg[0]) * s);
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu

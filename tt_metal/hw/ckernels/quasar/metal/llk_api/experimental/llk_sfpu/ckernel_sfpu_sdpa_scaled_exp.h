// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "sfpi.h"

namespace ckernel::sfpu {

/**
 * @brief Computes exp(x * scale) in one SFPU pass: the same LUT exp as exp_tile<true>, without storing x * scale to
 * Dest in between.
 *
 * @tparam APPROXIMATION_MODE: must be true; there is no accurate variant.
 * @tparam ITERATIONS: number of SFPU passes over the tile.
 * @param scale: the scale as an fp32 bit pattern.
 */
template <bool APPROXIMATION_MODE, int ITERATIONS>
void calculate_sdpa_scaled_exp(std::uint32_t scale) {
    static_assert(APPROXIMATION_MODE, "sdpa_scaled_exp has only the LUT exp");
    const sfpi::vFloat s = __builtin_bit_cast(float, scale);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::dst_reg[0] = sfpi::approx_exp(sfpi::vFloat(sfpi::dst_reg[0]) * s);
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu

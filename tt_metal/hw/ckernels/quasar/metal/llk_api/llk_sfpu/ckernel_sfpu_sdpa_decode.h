// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "sfpi.h"

namespace ckernel::sfpu {

// exp(x * scale) in one pass over a Dest face: Quasar's exp takes no scale, and a separate scale multiply pass
// costs more than the exp itself.
template <std::uint32_t scale_fp32, int ITERATIONS = 8>
inline void sdpa_calculate_scaled_exp() {
    const sfpi::vFloat scale = __builtin_bit_cast(float, scale_fp32);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::dst_reg[0] = sfpi::approx_exp(sfpi::dst_reg[0] * scale);
        sfpi::dst_reg++;
    }
}

// Dest tiles from idst: 0 prev_max -> exp_prev, 1 cur_max, 2 prev_sum -> prev_sum * exp_prev + cur_sum (tile 3).
template <std::uint32_t scale_fp32, int ITERATIONS = 8>
inline void sdpa_calculate_lazy_stats() {
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
    const sfpi::vFloat scale = __builtin_bit_cast(float, scale_fp32);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vFloat pm = sfpi::dst_reg[0];
        const sfpi::vFloat cm = sfpi::dst_reg[dst_tile_size_sfpi];
        const sfpi::vFloat ps = sfpi::dst_reg[2 * dst_tile_size_sfpi];
        const sfpi::vFloat cs = sfpi::dst_reg[3 * dst_tile_size_sfpi];
        const sfpi::vFloat e = sfpi::approx_exp((pm - cm) * scale);
        sfpi::dst_reg[0] = e;
        sfpi::dst_reg[2 * dst_tile_size_sfpi] = ps * e + cs;
        sfpi::dst_reg++;
    }
}

// Dest tiles from idst: 0 prev_max -> exp_prev, 1 worker_max -> exp_worker, 2 cur_max, 3 prev_sum -> cur_sum,
// worker_sum at idst + wsum (read before tile 2 is written).
template <std::uint32_t scale_fp32, std::uint32_t wsum, int ITERATIONS = 8>
inline void sdpa_calculate_correction() {
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
    const sfpi::vFloat scale = __builtin_bit_cast(float, scale_fp32);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vFloat pm = sfpi::dst_reg[0];
        const sfpi::vFloat wm = sfpi::dst_reg[dst_tile_size_sfpi];
        const sfpi::vFloat ws = sfpi::dst_reg[wsum * dst_tile_size_sfpi];
        sfpi::vFloat cm = pm;
        v_if(wm > pm) { cm = wm; }
        v_endif;
        const sfpi::vFloat ep = sfpi::approx_exp((pm - cm) * scale);
        const sfpi::vFloat ew = sfpi::approx_exp((wm - cm) * scale);
        sfpi::dst_reg[0] = ep;
        sfpi::dst_reg[dst_tile_size_sfpi] = ew;
        sfpi::dst_reg[2 * dst_tile_size_sfpi] = cm;
        const sfpi::vFloat ps = sfpi::dst_reg[3 * dst_tile_size_sfpi];
        sfpi::dst_reg[3 * dst_tile_size_sfpi] = ps * ep + ws * ew;
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu

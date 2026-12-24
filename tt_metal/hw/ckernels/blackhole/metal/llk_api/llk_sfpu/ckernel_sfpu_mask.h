// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sfpi.h"
#include "ckernel_sfpu_is_fp16_zero.h"

using namespace sfpi;

namespace ckernel {
namespace sfpu {

inline void mask_init() { math::reset_counters(p_setrwc::SET_ABD_F); }

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_mask() {
    const int mask_val_idx = 32;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        vFloat mask = dst_reg[mask_val_idx];
        // The store steps Dest (ADDR_MOD_6: dest += 2) whatever the lane flags are, so no dst_reg++.
        v_if(_sfpu_is_fp16_zero_(mask)) { dst_reg[0].mode(ADDR_MOD_6) = 0.0f; }
        v_endif;
    }
}

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_int_mask() {
    const int mask_idx = 32;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        vInt mask = dst_reg[mask_idx];
        // As in calculate_mask: the store steps Dest through ADDR_MOD_6.
        v_if(mask == 0) { dst_reg[0].mode(ADDR_MOD_6) = 0.0f; }
        v_endif;
    }
}

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_mask_posinf() {
    const int mask_val_idx = 32;
    // Bound before the loop so the SFPLOADI of +Inf is loop-invariant; as a literal in the
    // predicated store it is re-materialised on every row.
    const vFloat pos_inf = std::numeric_limits<float>::infinity();
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        vFloat mask = dst_reg[mask_val_idx];
        // As in calculate_mask: the store steps Dest through ADDR_MOD_6.
        v_if(_sfpu_is_fp16_zero_(mask)) { dst_reg[0].mode(ADDR_MOD_6) = pos_inf; }
        v_endif;
    }
}

}  // namespace sfpu
}  // namespace ckernel

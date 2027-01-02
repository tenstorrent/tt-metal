// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_sfpu_recip.h"
#include "cmath_common.h"

namespace ckernel::sfpu {

// SFPARECIP returns 0 for inputs >= 2^126, so the denominator is scaled by this power of two
// and the result scaled back. The last multiply is by the scale so that small v do not flush.
constexpr float SOFTSIGN_SCALE = 0x1p-64f;

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_softsign() {
    // SFPU microcode
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat v = sfpi::dst_reg[0];
        sfpi::vFloat tmp = sfpi::abs(v) * sfpi::vConstFloatPrgm1 + sfpi::vConstFloatPrgm1;
        tmp = sfpu_reciprocal<APPROXIMATION_MODE>(tmp);
        sfpi::dst_reg[0] = v * tmp * sfpi::vConstFloatPrgm1;
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE>
void init_softsign() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpu_reciprocal_init<APPROXIMATION_MODE>();
    sfpi::vConstFloatPrgm1 = SOFTSIGN_SCALE;
}

}  // namespace ckernel::sfpu

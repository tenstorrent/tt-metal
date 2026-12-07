// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC pre mix of one column tile in one SFPI pass (a42 "prev3", compute_mhc_mix.cpp MHC_MODE 4):
//   out = ((c_0 x_0 + c_1 x_1) + c_2 x_2) + c_3 x_3      (per token = per tile row, fp32; mode 0's order)
// Products of bf16 values are exact in fp32, so each acc + c x rounds once as in mode 0 (as postv2 / postv3). The
// coefficients come from one compact tile (magi_post_v3_sfpu.hpp's layout: column c holds coefficient
// 2 (c / 16) + c % 2 of each row). DST (fp32, full sync): 0..3 = x_0..3 (out -> slot 0), 4 = the compact tile.
#pragma once

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {

inline void magi_pre_v3_mix() {
    constexpr int PT = 32;
    constexpr int X0 = 0, X1 = PT, X2 = 2 * PT, X3 = 3 * PT, C = 4 * PT;
#pragma GCC unroll 1
    for (int g = 0; g < 8; g++) {
        const int base = 16 * (g >> 2) + 2 * (g & 3);
#pragma GCC unroll 4
        for (int s = 0; s < 4; s++) {
            const int p = base + 8 * (s >> 1) + (s & 1);
            sfpi::vFloat acc = sfpi::dst_reg[X0 + p] * sfpi::dst_reg[C + base];
            acc = acc + sfpi::dst_reg[X1 + p] * sfpi::dst_reg[C + base + 1];
            acc = acc + sfpi::dst_reg[X2 + p] * sfpi::dst_reg[C + base + 8];
            acc = acc + sfpi::dst_reg[X3 + p] * sfpi::dst_reg[C + base + 9];
            sfpi::dst_reg[X0 + p] = acc;
        }
    }
}

}  // namespace ckernel::sfpu
#endif  // TRISC_MATH

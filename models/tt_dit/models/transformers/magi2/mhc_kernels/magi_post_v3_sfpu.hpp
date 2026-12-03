// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC post mix, two output streams of one column tile per SFPI pass (a42 "postv3"):
//   out_o = (((c_o0 x_0 + c_o1 x_1) + c_o2 x_2) + c_o3 x_3) + p_o y      (per token = per tile row, fp32)
// in compute_mhc_mix.cpp mode 0's order (the first product, then each later term added; every product is of two bf16
// values, exact in fp32, so acc + c x rounds once as SFPMAD or SFPMUL + SFPADD: the arithmetic of a36's postv2,
// which was bitwise mode 0). The caller rounds the outputs to bf16 with the same typecast as mode 0.
// Unlike postv2 the coefficients need no per-tile broadcast: the reader writes "compact" coefficient tiles whose
// column c holds coefficient k = 2 (c / 16) + c % 2 of each row, so in the fp32 dest plane (2 fr + fc) * 8 + 2 band
// + par (rows 16 fr + 4 band + 0..3, columns 16 fc + 2 j + par) holds coefficient 2 fc + par of those rows on every
// lane: coefficient k of row group (fr, band) is plane 16 fr + 2 band + 8 (k / 2) + k % 2.
// DST (fp32, full sync, 8 tiles): 0..3 = x_0..3 (out_a -> slot 0, out_b -> slot 1, in place), 4 = y,
// 5 = c_a0..3, 6 = c_b0..3, 7 = (p_a, p_b, -, -).
#pragma once

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {

namespace mgv3 {
constexpr int PT = 32;
constexpr int X0 = 0, X1 = PT, X2 = 2 * PT, X3 = 3 * PT, Y = 4 * PT, CA = 5 * PT, CB = 6 * PT, CP = 7 * PT;
}  // namespace mgv3

inline void magi_post_v3_pair() {
    using namespace mgv3;
#pragma GCC unroll 1
    for (int g = 0; g < 8; g++) {
        const int base = 16 * (g >> 2) + 2 * (g & 3);
#pragma GCC unroll 4
        for (int s = 0; s < 4; s++) {
            const int p = base + 8 * (s >> 1) + (s & 1);
            const sfpi::vFloat x0 = sfpi::dst_reg[X0 + p], x1 = sfpi::dst_reg[X1 + p];
            const sfpi::vFloat x2 = sfpi::dst_reg[X2 + p], x3 = sfpi::dst_reg[X3 + p];
            const sfpi::vFloat yv = sfpi::dst_reg[Y + p];
            sfpi::vFloat acc = x0 * sfpi::dst_reg[CA + base];
            acc = acc + x1 * sfpi::dst_reg[CA + base + 1];
            acc = acc + x2 * sfpi::dst_reg[CA + base + 8];
            acc = acc + x3 * sfpi::dst_reg[CA + base + 9];
            acc = acc + yv * sfpi::dst_reg[CP + base];
            sfpi::dst_reg[X0 + p] = acc;
            sfpi::vFloat acc2 = x0 * sfpi::dst_reg[CB + base];
            acc2 = acc2 + x1 * sfpi::dst_reg[CB + base + 1];
            acc2 = acc2 + x2 * sfpi::dst_reg[CB + base + 8];
            acc2 = acc2 + x3 * sfpi::dst_reg[CB + base + 9];
            acc2 = acc2 + yv * sfpi::dst_reg[CP + base + 1];
            sfpi::dst_reg[X1 + p] = acc2;
        }
    }
}

// The unit's sum of squares (compute_mhc_stats.cpp's order: acc = x_0 * x_0, then acc + x_k * x_k one tile after the
// other; squares of bf16 values are exact, so each step rounds once as addcmul): acc in dest slot 0, the next
// COUNT tiles in slots 1 .. COUNT. FIRST: acc starts as slot 1's square.
template <int COUNT, bool FIRST>
inline void magi_post_v3_sumsq() {
    constexpr int PT = 32;
#pragma GCC unroll 1
    for (int p = 0; p < PT; p++) {
        sfpi::vFloat x = sfpi::dst_reg[PT + p];
        sfpi::vFloat acc;
        if constexpr (FIRST) {
            acc = x * x;
        } else {
            acc = sfpi::dst_reg[p];
            acc = acc + x * x;
        }
#pragma GCC unroll 7
        for (int i = 2; i <= COUNT; i++) {
            x = sfpi::dst_reg[i * PT + p];
            acc = acc + x * x;
        }
        sfpi::dst_reg[p] = acc;
    }
}

// fixed-count wrappers (the SFPU call macros take a plain function name): 16 tiles = 7 + 7 + 2
inline void magi_ss_f7() { magi_post_v3_sumsq<7, true>(); }
inline void magi_ss_m7() { magi_post_v3_sumsq<7, false>(); }
inline void magi_ss_m2() { magi_post_v3_sumsq<2, false>(); }

}  // namespace ckernel::sfpu
#endif  // TRISC_MATH

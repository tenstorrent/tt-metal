// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// POLYNOMIAL SiLU (NOT bit-identical to silu_tile; gated by the accuracy gate, not by bit equality).
//   silu(x) = x * (0.5 + sign(x) * g(min(|x|, 7))),  g(u) = u*(c1 + c2 u + ... + c6 u^5) ~ sigmoid(u) - 0.5
// g is a near-minimax fit on [0, 7]: |sigmoid error| <= 5.7e-4 everywhere (incl. the |x| > 7 tail); bf16-rounded
// output rel-L2 error 1.68e-3 vs 1.57e-3 for exact-then-bf16 (numpy sim of this exact sequence, notes).
// 16 SFPU instructions per row (+1 SFPSWAP stall) vs 23 (+2 stalls) for silu_tti_face2: two rows interleaved.
// Registers: L0/L1 x, L2/L3 u, L4/L5 acc; coefficients c6 = L7, c5 = L6 (reloaded per face), c4 = L11, c3 = L14,
// c2 = L13, c1 = L12 (SFPCONFIG, silu_poly_init). L11 is the SFPI -1.0 constant: call silu_poly_done() after the
// last silu_poly_face2 and before any other SFPU code. Uses L0 in init/done (not live across them).
#pragma once
#if defined(TRISC_MATH) || defined(TRISC_PACK)
#include "llk_math_eltwise_unary_sfpu_macros.h"
namespace ckernel::sfpu {
inline void silu_poly_init() {
    TTI_SFPLOADI(0, 10, 0xd8c7);
    TTI_SFPLOADI(0, 8, 0x3bf2);
    TTI_SFPCONFIG(0, 11, 0);  // c4 = 0.0074110958
    TTI_SFPLOADI(0, 10, 0x2378);
    TTI_SFPLOADI(0, 8, 0xbcd5);
    TTI_SFPCONFIG(0, 14, 0);  // c3 = -0.026017889
    TTI_SFPLOADI(0, 10, 0x1c66);
    TTI_SFPLOADI(0, 8, 0xbb30);
    TTI_SFPCONFIG(0, 13, 0);  // c2 = -0.0026872396
    TTI_SFPLOADI(0, 10, 0x7e2d);
    TTI_SFPLOADI(0, 8, 0x3e81);
    TTI_SFPCONFIG(0, 12, 0);  // c1 = 0.25291577
}
inline void silu_poly_done() {
    TTI_SFPLOADI(0, 10, 0x0000);
    TTI_SFPLOADI(0, 8, 0xbf80);
    TTI_SFPCONFIG(0, 11, 0);  // L11 = -1.0 again (SFPI vConstNeg1)
}
inline void silu_poly_face2() {
    TTI_SFPLOADI(7, 10, 0x70bb);  // c6 = 3.5629357e-05 (0x381570bb)
    TTI_SFPLOADI(7, 8, 0x3815);
    TTI_SFPLOADI(6, 10, 0x7e50);  // c5 = -0.00084493030 (0xba5d7e50)
    TTI_SFPLOADI(6, 8, 0xba5d);
#pragma GCC unroll 0
    for (int p = 0; p < 4; p++) {
        TTI_SFPLOAD(0, 0, 7, 0);
        TTI_SFPLOAD(1, 0, 7, 2);
        TTI_SFPABS(0, 0, 2, 1);  // u = |x|
        TTI_SFPABS(0, 1, 3, 1);
        TTI_SFPLOADI(4, 0, 0x40e0);  // 7.0
        TTI_SFPLOADI(5, 0, 0x40e0);
        TTI_SFPSWAP(0, 4, 2, 1);  // u = min(u, 7)
        TTI_SFPSWAP(0, 5, 3, 1);
        TTI_SFPMAD(7, 2, 6, 4, 0);  // acc = c6 * u + c5
        TTI_SFPMAD(7, 3, 6, 5, 0);
        TTI_SFPMAD(4, 2, 11, 4, 0);  // acc = acc * u + c4
        TTI_SFPMAD(5, 3, 11, 5, 0);
        TTI_SFPMAD(4, 2, 14, 4, 0);  // + c3
        TTI_SFPMAD(5, 3, 14, 5, 0);
        TTI_SFPMAD(4, 2, 13, 4, 0);  // + c2
        TTI_SFPMAD(5, 3, 13, 5, 0);
        TTI_SFPMAD(4, 2, 12, 4, 0);  // + c1
        TTI_SFPMAD(5, 3, 12, 5, 0);
        TTI_SFPMUL(4, 2, 9, 4, 0);  // g = acc * u
        TTI_SFPMUL(5, 3, 9, 5, 0);
        TTI_SFPSETSGN(0, 4, 0, 0);  // x <- |g| with the sign of x
        TTI_SFPSETSGN(0, 5, 1, 0);
        TTI_SFPADDI(0x3f00, 0, 0);  // s = 0.5 + sign(x) g
        TTI_SFPADDI(0x3f00, 1, 0);
        TTI_SFPLOAD(2, 0, 7, 0);  // x again
        TTI_SFPLOAD(3, 0, 7, 2);
        TTI_SFPMUL(2, 0, 9, 2, 0);  // x * s
        TTI_SFPMUL(3, 1, 9, 3, 0);
        TTI_SFP_STOCH_RND(0, 0, 9, 2, 2, 1);  // -> bf16 (RNE)
        TTI_SFP_STOCH_RND(0, 0, 9, 3, 3, 1);
        TTI_SFPSTORE(2, 0, 7, 0);
        TTI_SFPSTORE(3, 0, 7, 2);
        TTI_INCRWC(0, 4, 0, 0);
    }
}

}  // namespace ckernel::sfpu
#endif

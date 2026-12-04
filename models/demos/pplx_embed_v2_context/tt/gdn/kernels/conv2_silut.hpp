// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// the conv2 SILUT=2 SiLU (conv2_compute.cpp silu_tti_face, CONV2_SILUT=2 resolved) for other kernels:
// calculate_silu<false> (bf16-grade) as hand-issued instruction words, two rows interleaved, bit-identical.
// Needs Prgm0 = 2, Prgm1 = 1/ln2 (silu_init / sigmoid_init<false>) and Prgm2 = EXP_21F_C2 set before the call.
// Use: SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, true, silu_tti_face2, tile, VectorMode::RC) on the SFPU thread.
#pragma once
#if defined(TRISC_MATH) || defined(TRISC_PACK)
#include "ckernel_sfpu_silu.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
namespace ckernel::sfpu {
inline void silu_tti_face2() {
    TTI_SFPLOADI(2, 2, 0x3885);  // c0 = 1.0017248 (0x3f803885)
    TTI_SFPLOADI(2, 8, 0x3f80);
    TTI_SFPLOADI(4, 2, 0x5ada);  // c1 = 7.8396e-08 (0x33a85ada)
    TTI_SFPLOADI(4, 8, 0x33a8);
#pragma GCC unroll 0
    for (int p = 0; p < 4; p++) {
        TTI_SFPLOAD(6, 0, 7, 0);
        TTI_SFPLOAD(7, 0, 7, 2);
        TTI_SFPLOADI(0, 0, 0x42fe);  // 127
        TTI_SFPLOADI(1, 0, 0x42fe);
        TTI_SFPMAD(6, 13, 0, 0, 1);  // P = -x / ln2 + 127
        TTI_SFPMAD(7, 13, 1, 1, 1);
        // v2: upper clamp 254 instead of 255 keeps E = 1 + exp(-x) finite (<= ~2^128), so t = E * P - 2 is never NaN
        // and the guard v_if (t < 0) is always true: the Newton step runs unconditionally (no SFPGT / SFPENCC) with
        // its -0.0 addend as -L9 (NEGATE_VC). For xlog2 in [254, 255] both forms give P = arecip(E >= 2^126) = 0.
        TTI_SFPLOADI(5, 0, 0x437e);  // 254
        TTI_SFPLOADI(3, 0, 0x437e);
        TTI_SFPSWAP(0, 0, 9, 1);  // P = max(P, 0)
        TTI_SFPSWAP(0, 1, 9, 1);
        TTI_SFPSWAP(0, 5, 0, 1);  // P = min(P, 255)
        TTI_SFPSWAP(0, 3, 1, 1);
        TTI_SFPEXEXP(0, 0, 5, 0);
        TTI_SFPEXEXP(0, 1, 3, 0);
        TTI_SFPEXMAN(0, 0, 0, 0);
        TTI_SFPEXMAN(0, 1, 1, 0);
        TTI_SFPSHFT(0, 5, 0, 0);
        TTI_SFPSHFT(0, 3, 1, 0);
        TTI_SFPEXEXP(0, 0, 5, 1);
        TTI_SFPEXEXP(0, 1, 3, 1);
        TTI_SFPEXMAN(0, 0, 0, 1);
        TTI_SFPEXMAN(0, 1, 1, 1);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPCAST(1, 1, 0);
        TTI_SFPMAD(0, 14, 4, 6, 0);  // T = f * c2 + c1
        TTI_SFPMAD(1, 14, 4, 7, 0);
        TTI_SFPMAD(0, 6, 2, 0, 0);  // P = f * T + c0
        TTI_SFPMAD(1, 7, 2, 1, 0);
        TTI_SFPSETEXP(0, 0, 5, 0);  // E = exp(-x)
        TTI_SFPSETEXP(0, 1, 3, 0);
        TTI_SFPADD(10, 5, 10, 5, 0);  // E = 1 + exp(-x)
        TTI_SFPADD(10, 3, 10, 3, 0);
        TTI_SFPARECIP(0, 5, 0, 0);  // P = ~1 / E
        TTI_SFPARECIP(0, 3, 1, 0);
        TTI_SFPMAD(5, 0, 12, 5, 2);  // E = E * P - 2
        TTI_SFPMAD(3, 1, 12, 3, 2);
        TTI_SFPMAD(5, 0, 9, 0, 3);  // P = -E * P - 0
        TTI_SFPMAD(3, 1, 9, 1, 3);
        TTI_SFPLOAD(6, 0, 7, 0);  // x again
        TTI_SFPLOAD(7, 0, 7, 2);
        TTI_SFPMUL(6, 0, 9, 6, 0);  // x * sigmoid(x)
        TTI_SFPMUL(7, 1, 9, 7, 0);
        TTI_SFP_STOCH_RND(0, 0, 9, 6, 6, 1);  // -> bf16 (RNE)
        TTI_SFP_STOCH_RND(0, 0, 9, 7, 7, 1);
        TTI_SFPSTORE(6, 0, 7, 0);
        TTI_SFPSTORE(7, 0, 7, 2);
        TTI_INCRWC(0, 4, 0, 0);
    }
}

}  // namespace ckernel::sfpu
#endif

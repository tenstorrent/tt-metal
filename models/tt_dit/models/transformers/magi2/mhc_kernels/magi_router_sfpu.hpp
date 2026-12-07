// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 router logits (compute_router2.cpp with RT_SFPI, a38): one step of every output tile of a unit in ONE SFPI
// pass instead of 2 * GR mul_binary_tile / addcmul_tile calls (each reloading its two operand tiles plane by plane).
// Bit-identical: the first step is the same SFPU multiply x * g as mul_binary_tile (fp32 dest: in0 * in1, no
// rounding step), the later ones the same single SFPMAD acc + x * g as addcmul_tile(acc, x, g, acc, 1.0)
// ((1.0 * x) * g + acc: 1.0 * x is x).
// DST (fp32, full sync, 32 SFPU planes per tile): slot 0 / 1 = g of expert tiles 0 / 1 (ROW broadcast: every row
// g[j, 0..31]), 2 (/ 3) = x of row tile 0 (/ 1) (COLUMN broadcast: every column x[0..31, j]), 4 + 2 ri + k = the
// accumulator of row tile ri, expert tile k. Plane p = (2 fr + fc) * 8 + 2 band + par covers tile rows
// 16 fr + 4 band + (0..3) and columns 16 fc + 2 c + par (c = 0..7) (magi_post_v2_sfpu.hpp), so a ROW-broadcast tile
// has 4 distinct planes (fc, par: plane 8 fc + par) and a COLUMN-broadcast tile 8 (fr, band: plane 16 fr + 2 band):
// each operand plane is loaded once per (fc, par) / (fr, band) and serves every accumulator plane it meets.
#pragma once

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {

namespace mrt {
constexpr int PT = 32;
}  // namespace mrt

template <int GR, bool FIRST>
inline void magi_router_step_t() {
    using namespace mrt;
#pragma GCC unroll 4
    for (int fcp = 0; fcp < 4; ++fcp) {
        const int fc = fcp >> 1, par = fcp & 1;
        const sfpi::vFloat g0 = sfpi::dst_reg[0 * PT + 8 * fc + par];
        const sfpi::vFloat g1 = sfpi::dst_reg[1 * PT + 8 * fc + par];
#pragma GCC unroll 8
        for (int frb = 0; frb < 8; ++frb) {
            const int fr = frb >> 2, band = frb & 3;
            const int p = (2 * fr + fc) * 8 + 2 * band + par;
#pragma GCC unroll 2
            for (int ri = 0; ri < GR; ++ri) {
                const sfpi::vFloat xv = sfpi::dst_reg[(2 + ri) * PT + 16 * fr + 2 * band];
                if constexpr (FIRST) {
                    sfpi::dst_reg[(4 + 2 * ri) * PT + p] = xv * g0;
                    sfpi::dst_reg[(5 + 2 * ri) * PT + p] = xv * g1;
                } else {
                    sfpi::dst_reg[(4 + 2 * ri) * PT + p] = xv * g0 + sfpi::dst_reg[(4 + 2 * ri) * PT + p];
                    sfpi::dst_reg[(5 + 2 * ri) * PT + p] = xv * g1 + sfpi::dst_reg[(5 + 2 * ri) * PT + p];
                }
            }
        }
    }
}

inline void magi_router_first() { magi_router_step_t<RT_GR, true>(); }
inline void magi_router_mad() { magi_router_step_t<RT_GR, false>(); }

// RT_COMPACT: 4 steps per call from compact operand tiles (no broadcast unpacks): slot 0 = g, plane 8 s + 4 k + fcp
// = g[j_s, expert tile k, columns 16 fc + 2 c + par] in lane (i, c) for every i (writer: reader_router_gate3.cpp);
// slots 1 (, 2) = x of row tile ri, plane 8 s + frb = x[16 fr + 4 band + i, j_s] in lane (i, c) for every c
// (writer_router_x3.cpp). Step s of the chunk: the same products / SFPMADs as magi_router_step_t, steps in order.
template <int GR, bool FIRST>
inline void magi_router_chunk_t() {
    using namespace mrt;
#pragma GCC unroll 1
    for (int s = 0; s < 4; ++s) {
#pragma GCC unroll 4
        for (int fcp = 0; fcp < 4; ++fcp) {
            const int fc = fcp >> 1, par = fcp & 1;
            const sfpi::vFloat g0 = sfpi::dst_reg[8 * s + fcp];
            const sfpi::vFloat g1 = sfpi::dst_reg[8 * s + 4 + fcp];
#pragma GCC unroll 8
            for (int frb = 0; frb < 8; ++frb) {
                const int fr = frb >> 2, band = frb & 3;
                const int p = (2 * fr + fc) * 8 + 2 * band + par;
#pragma GCC unroll 2
                for (int ri = 0; ri < GR; ++ri) {
                    const sfpi::vFloat xv = sfpi::dst_reg[(1 + ri) * PT + 8 * s + frb];
                    if (FIRST && s == 0) {
                        sfpi::dst_reg[(4 + 2 * ri) * PT + p] = xv * g0;
                        sfpi::dst_reg[(5 + 2 * ri) * PT + p] = xv * g1;
                    } else {
                        sfpi::dst_reg[(4 + 2 * ri) * PT + p] = xv * g0 + sfpi::dst_reg[(4 + 2 * ri) * PT + p];
                        sfpi::dst_reg[(5 + 2 * ri) * PT + p] = xv * g1 + sfpi::dst_reg[(5 + 2 * ri) * PT + p];
                    }
                }
            }
        }
    }
}

// RT_GC: g from a precomputed compact tile (slot 0, the layout of magi_router_chunk_t, step S of 4), x from the
// COLUMN-broadcast tiles of this step (slots 1 (, 2): planes 16 fr + 2 band), accumulators 4 + 2 ri + k.
template <int GR, bool FIRST, int S>
inline void magi_router_gc_t() {
    using namespace mrt;
#pragma GCC unroll 4
    for (int fcp = 0; fcp < 4; ++fcp) {
        const int fc = fcp >> 1, par = fcp & 1;
        const sfpi::vFloat g0 = sfpi::dst_reg[8 * S + fcp];
        const sfpi::vFloat g1 = sfpi::dst_reg[8 * S + 4 + fcp];
#pragma GCC unroll 8
        for (int frb = 0; frb < 8; ++frb) {
            const int fr = frb >> 2, band = frb & 3;
            const int p = (2 * fr + fc) * 8 + 2 * band + par;
#pragma GCC unroll 2
            for (int ri = 0; ri < GR; ++ri) {
                const sfpi::vFloat xv = sfpi::dst_reg[(1 + ri) * PT + 16 * fr + 2 * band];
                if constexpr (FIRST) {
                    sfpi::dst_reg[(4 + 2 * ri) * PT + p] = xv * g0;
                    sfpi::dst_reg[(5 + 2 * ri) * PT + p] = xv * g1;
                } else {
                    sfpi::dst_reg[(4 + 2 * ri) * PT + p] = xv * g0 + sfpi::dst_reg[(4 + 2 * ri) * PT + p];
                    sfpi::dst_reg[(5 + 2 * ri) * PT + p] = xv * g1 + sfpi::dst_reg[(5 + 2 * ri) * PT + p];
                }
            }
        }
    }
}

// RT_GC with one row tile (GR = 1): two steps S, S + 1 per pass, x of step S in slot 1 and of S + 1 in slot 2; each
// accumulator plane loaded / stored once per two steps (the same SFPMADs in the same order)
template <bool FIRST, int S>
inline void magi_router_gc2_t() {
    using namespace mrt;
#pragma GCC unroll 2
    for (int k = 0; k < 2; ++k) {
#pragma GCC unroll 4
        for (int fcp = 0; fcp < 4; ++fcp) {
            const int fc = fcp >> 1, par = fcp & 1;
            const sfpi::vFloat ga = sfpi::dst_reg[8 * S + 4 * k + fcp];
            const sfpi::vFloat gb = sfpi::dst_reg[8 * (S + 1) + 4 * k + fcp];
#pragma GCC unroll 8
            for (int frb = 0; frb < 8; ++frb) {
                const int fr = frb >> 2, band = frb & 3;
                const int p = (2 * fr + fc) * 8 + 2 * band + par;
                const sfpi::vFloat xa = sfpi::dst_reg[1 * PT + 16 * fr + 2 * band];
                const sfpi::vFloat xb = sfpi::dst_reg[2 * PT + 16 * fr + 2 * band];
                sfpi::vFloat a;
                if constexpr (FIRST) {
                    a = xa * ga;
                } else {
                    a = xa * ga + sfpi::dst_reg[(4 + k) * PT + p];
                }
                a = xb * gb + a;
                sfpi::dst_reg[(4 + k) * PT + p] = a;
            }
        }
    }
}

// a42 RT_GC4 (one row tile): the 4 steps of a compact g tile in ONE pass with the accumulators held in an LREG across
// them: slot 0 = g (plane 8 s + 4 k + fcp), slots 1 .. 4 = x of steps 0 .. 3 (COLUMN broadcast), accumulators of
// expert tile k in slot 5 + k. Per accumulator plane: the same products / SFPMADs in step order (bit-identical).
template <bool FIRST>
inline void magi_router_gc4_t() {
    using namespace mrt;
#pragma GCC unroll 1
    for (int frb = 0; frb < 8; ++frb) {
        const int fr = frb >> 2, band = frb & 3;
        const int xp = 16 * fr + 2 * band;
        const sfpi::vFloat x0 = sfpi::dst_reg[1 * PT + xp], x1 = sfpi::dst_reg[2 * PT + xp];
        const sfpi::vFloat x2 = sfpi::dst_reg[3 * PT + xp], x3 = sfpi::dst_reg[4 * PT + xp];
#pragma GCC unroll 4
        for (int fcp = 0; fcp < 4; ++fcp) {
            const int fc = fcp >> 1, par = fcp & 1;
            const int p = (2 * fr + fc) * 8 + 2 * band + par;
#pragma GCC unroll 2
            for (int k = 0; k < 2; ++k) {
                sfpi::vFloat a;
                if constexpr (FIRST) {
                    a = x0 * sfpi::dst_reg[4 * k + fcp];
                } else {
                    a = x0 * sfpi::dst_reg[4 * k + fcp] + sfpi::dst_reg[(5 + k) * PT + p];
                }
                a = x1 * sfpi::dst_reg[8 + 4 * k + fcp] + a;
                a = x2 * sfpi::dst_reg[16 + 4 * k + fcp] + a;
                a = x3 * sfpi::dst_reg[24 + 4 * k + fcp] + a;
                sfpi::dst_reg[(5 + k) * PT + p] = a;
            }
        }
    }
}

inline void magi_router_gc4_first() { magi_router_gc4_t<true>(); }
inline void magi_router_gc4() { magi_router_gc4_t<false>(); }

inline void magi_router_gc2_first() { magi_router_gc2_t<true, 0>(); }
inline void magi_router_gc2_0() { magi_router_gc2_t<false, 0>(); }
inline void magi_router_gc2_2() { magi_router_gc2_t<false, 2>(); }

inline void magi_router_gc_first() { magi_router_gc_t<RT_GR, true, 0>(); }
inline void magi_router_gc_0() { magi_router_gc_t<RT_GR, false, 0>(); }
inline void magi_router_gc_1() { magi_router_gc_t<RT_GR, false, 1>(); }
inline void magi_router_gc_2() { magi_router_gc_t<RT_GR, false, 2>(); }
inline void magi_router_gc_3() { magi_router_gc_t<RT_GR, false, 3>(); }

inline void magi_router_chunk_first() { magi_router_chunk_t<RT_GR, true>(); }
inline void magi_router_chunk() { magi_router_chunk_t<RT_GR, false>(); }

}  // namespace ckernel::sfpu
#endif  // TRISC_MATH

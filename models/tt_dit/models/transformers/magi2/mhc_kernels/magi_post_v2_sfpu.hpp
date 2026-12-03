// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC post mix of one column tile in ONE SFPI pass (a36; after the GLM-5.3 mhc_post v2 kernel,
// models/autoports/zai_org_glm_5_3_flash/tt/kernels/mhc_post/mhc_post_v2_sfpu.hpp), in place over the 4 stream tiles:
//   out_o = (((c_o0 x_0 + c_o1 x_1) + c_o2 x_2) + c_o3 x_3) + p_o y       (per token = per tile row, fp32)
// in compute_mhc_mix.cpp mode 0's order: the first product, then each later term added. Every product is of two bf16
// values (exact in fp32), so acc + c x rounds once whether it compiles to SFPMAD or to SFPMUL + SFPADD: bit-identical
// to mode 0. The caller rounds the outputs to bf16 (typecast) as mode 0 does.
// DST (fp32, full sync): slots 0..3 = x_0..3 -> out_0..3, slot 4 = y, slot 5 = the compact coefficient tile (plane k =
// coefficient k: h_res[o][i] at 4 o + i, h_post[o] at 16 + o; lane 8 (t % 4) + t / 4 = token t, written by
// reader_mhc_post_stats.cpp), slot 6 = the 20 per-band coefficient broadcasts (planes 0..19) and the column masks
// (planes 24..31). Plane p of a tile = (2 fr + fc) * 8 + 2 band + par covers rows 16 fr + 4 band + (0..3), columns
// 16 fc + 2 c + par (c = 0..7); a band's 4 tokens sit in SFPU column bb of a coefficient plane and are spread over
// their sub-rows by a masked rotate-and-add (exact: one value plus seven zeros).
#pragma once

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {

namespace mgv2 {
constexpr int PT = 32;
constexpr int X = 0, Y = 4 * PT, COEF = 5 * PT, BC = 6 * PT, MASK = 6 * PT + 24;
constexpr int sp(int bb, int cg) { return (2 * (bb >> 2) + (cg >> 1)) * 8 + 2 * (bb & 3) + (cg & 1); }
}  // namespace mgv2

sfpi_inline sfpi::vFloat mgv2_ror(sfpi::vFloat v) { return sfpi::vFloat(sfpi::subvec_shflror1(v)); }

// every lane of a sub-row <- the sum of its 8 lanes (spreads the single non-zero lane of a masked value)
sfpi_inline sfpi::vFloat mgv2_rowsum8(sfpi::vFloat v) {
    v = v + mgv2_ror(v);
    v = v + mgv2_ror(mgv2_ror(v));
    const sfpi::vFloat t = mgv2_ror(mgv2_ror(v));
    v = v + mgv2_ror(mgv2_ror(t));
    return v;
}

inline void magi_post_v2_mix() {
    using namespace mgv2;
    const sfpi::vInt col = (sfpi::vConstTileId >> 1) & 7;
#pragma GCC unroll 8
    for (int c = 0; c < 8; c++) {
        sfpi::vFloat m = 0.0f;
        v_if(col == c) { m = 1.0f; }
        v_endif;
        sfpi::dst_reg[MASK + c] = m;
    }
#pragma GCC unroll 1
    for (int bb = 0; bb < 8; bb++) {
        const sfpi::vFloat mk = sfpi::dst_reg[MASK + bb];
#pragma GCC unroll 20
        for (int k = 0; k < 20; k++) {
            sfpi::dst_reg[BC + k] = mgv2_rowsum8(sfpi::dst_reg[COEF + k] * mk);
        }
#pragma GCC unroll 4
        for (int cg = 0; cg < 4; cg++) {
            const int p = sp(bb, cg);
            const sfpi::vFloat x0 = sfpi::dst_reg[X + 0 * PT + p], x1 = sfpi::dst_reg[X + 1 * PT + p];
            const sfpi::vFloat x2 = sfpi::dst_reg[X + 2 * PT + p], x3 = sfpi::dst_reg[X + 3 * PT + p];
            const sfpi::vFloat yv = sfpi::dst_reg[Y + p];
#pragma GCC unroll 4
            for (int o = 0; o < 4; o++) {
                sfpi::vFloat acc = x0 * sfpi::dst_reg[BC + 4 * o];
                acc = acc + x1 * sfpi::dst_reg[BC + 4 * o + 1];
                acc = acc + x2 * sfpi::dst_reg[BC + 4 * o + 2];
                acc = acc + x3 * sfpi::dst_reg[BC + 4 * o + 3];
                acc = acc + yv * sfpi::dst_reg[BC + 16 + o];
                sfpi::dst_reg[X + o * PT + p] = acc;
            }
        }
    }
}

}  // namespace ckernel::sfpu
#endif  // TRISC_MATH

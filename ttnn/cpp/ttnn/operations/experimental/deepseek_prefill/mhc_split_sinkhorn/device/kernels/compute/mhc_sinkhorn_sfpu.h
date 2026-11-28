// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The comb Sinkhorn of mhc_split_sinkhorn for n = 4 streams as one SFPU pass over a Dst tile, in fp32 registers
// (after DeepSeek V4's hc_comb_sinkhorn, with sfpi-level transposes and Newton reciprocals so it also builds for
// Wormhole, which has no SFPARECIP). It replaces ~120 serial tile ops (two matmuls, reciprocals and multiplies per
// normalization) with a few hundred SFPU instructions.
//
// Dst tile 0 holds the TRANSPOSED comb logits: row e = 4 i + j (entry C[i][j]), column t = token. An SFPU vector
// dst_reg[2 r4 + p] (+8 for face 1) covers rows 4 r4 .. 4 r4 + 3 in its four lane groups and the 8 tokens of column
// parity p in the lanes of a group, so for each (face, parity) block the vectors at offsets 0, 2, 4, 6 are the matrix
// ROWS i = 0..3 with column j in lane group j ("row view"). One subvec_transp turns them into the COLUMNS j with row
// i in lane group i ("column view"). A lanewise sum over the four vectors is then a column sum (row view) or a row
// sum (column view), every lane its own token: 32 tokens per tile in four blocks.
//
// The steps match the tile-op path: softmax over each row (max-shifted), + eps, column norm (sum + eps), then
// ITERS - 1 (row norm, column norm) pairs, all with + eps. The result is left in the same transposed layout. Dst
// tile 1 is scratch.

#pragma once

#include <cstdint>

#ifdef TRISC_MATH
#include "llk_math_eltwise_sfpu_common.h"
#include "sfpi.h"
#include "sfpu/ckernel_sfpu_converter.h"
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_recip.h"

namespace ckernel::sfpu {

// v[k] /= (sum_k v[k] [+ eps]) for the four vectors of a block (offsets 0, 2, 4, 6 from base).
template <bool WITH_EPS>
sfpi_inline void mhc_norm4_(std::uint32_t base, std::uint32_t eps_bits) {
    sfpi::vFloat s = sfpi::dst_reg[base];
    s += sfpi::dst_reg[base + 2];
    s += sfpi::dst_reg[base + 4];
    s += sfpi::dst_reg[base + 6];
    if constexpr (WITH_EPS) {
        s += Converter::as_float(eps_bits);
    }
    const sfpi::vFloat r = sfpu_reciprocal_iter<2>(s);
#pragma GCC unroll 4
    for (std::uint32_t k = 0; k < 4; ++k) {
        sfpi::dst_reg[base + 2 * k] = sfpi::dst_reg[base + 2 * k] * r;
    }
}

// Row view <-> column view of a block, in place.
sfpi_inline void mhc_transp4_(std::uint32_t base) {
    sfpi::vFloat a = sfpi::dst_reg[base];
    sfpi::vFloat b = sfpi::dst_reg[base + 2];
    sfpi::vFloat c = sfpi::dst_reg[base + 4];
    sfpi::vFloat d = sfpi::dst_reg[base + 6];
    sfpi::vFloat e = 0.0f;
    sfpi::vFloat f = 0.0f;
    sfpi::vFloat g = 0.0f;
    sfpi::vFloat h = 0.0f;
    sfpi::subvec_transp(a, b, c, d, e, f, g, h);
    sfpi::dst_reg[base] = a;
    sfpi::dst_reg[base + 2] = b;
    sfpi::dst_reg[base + 4] = c;
    sfpi::dst_reg[base + 6] = d;
}

template <std::uint32_t ITERS, std::uint32_t EPS_BITS>
inline void mhc_comb_sinkhorn_t() {
    static_assert(ITERS >= 1);
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 1
    for (std::uint32_t blk = 0; blk < 4; ++blk) {
        const std::uint32_t base = 8 * (blk >> 1) + (blk & 1);
        // ---- softmax over each row (over j), in the column view; the row max parks in Dst tile 1 ----
        mhc_transp4_(base);
        {
            sfpi::vFloat m = sfpi::dst_reg[base];
            m = sfpi::max(m, sfpi::vFloat(sfpi::dst_reg[base + 2]));
            m = sfpi::max(m, sfpi::vFloat(sfpi::dst_reg[base + 4]));
            m = sfpi::max(m, sfpi::vFloat(sfpi::dst_reg[base + 6]));
            sfpi::dst_reg[32 + base] = m;
        }
#pragma GCC unroll 1
        for (std::uint32_t k = 0; k < 4; ++k) {
            const sfpi::vFloat x = sfpi::vFloat(sfpi::dst_reg[base + 2 * k]) - sfpi::vFloat(sfpi::dst_reg[32 + base]);
            sfpi::dst_reg[base + 2 * k] = _sfpu_exp_fp32_accurate_<false>(x);
        }
        sfpu_reciprocal_init<false>();
        mhc_norm4_<false>(base, EPS_BITS);
#pragma GCC unroll 4
        for (std::uint32_t k = 0; k < 4; ++k) {
            sfpi::dst_reg[base + 2 * k] =
                sfpi::vFloat(sfpi::dst_reg[base + 2 * k]) + sfpi::vFloat(Converter::as_float(EPS_BITS));
        }
        // ---- column norm, then ITERS - 1 (row, column) pairs ----
        mhc_transp4_(base);
        mhc_norm4_<true>(base, EPS_BITS);
#pragma GCC unroll 1
        for (std::uint32_t it = 1; it < ITERS; ++it) {
            mhc_transp4_(base);
            mhc_norm4_<true>(base, EPS_BITS);
            mhc_transp4_(base);
            mhc_norm4_<true>(base, EPS_BITS);
        }
    }
    _llk_math_eltwise_sfpu_done_();
}

}  // namespace ckernel::sfpu
#endif  // TRISC_MATH

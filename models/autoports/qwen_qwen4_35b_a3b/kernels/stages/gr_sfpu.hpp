// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// GR glue: row reductions / broadcasts of [32, 32] fp32 tiles in DST with the SFPU (exact fp32; no FPU / matmul).
// DST plane p (32 per tile), lane t <-> face p / 8, row ((p % 8) / 2) * 4 + t / 8, column 2 (t % 8) + p % 2 (the
// face-major tile image; gdn_common.hpp plane_off). A row's 16 columns of one face are planes 2k, 2k + 1, lanes
// 8 (row % 4) .. + 7; faces 0 | 1 hold rows 0..15 (columns 0..15 | 16..31), faces 2 | 3 rows 16..31.
// "Packed" row tile (4 per-row values): value v of row r sits on every lane of its row in face (2 (r / 16) + v / 2),
// plane parity v % 2.
#pragma once

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {

sfpi_inline sfpi::vFloat gr_ror(sfpi::vFloat v) { return sfpi::vFloat(sfpi::subvec_shflror1(v)); }

// sum over the 8 lanes of each row group, broadcast to all 8
sfpi_inline sfpi::vFloat gr_rowsum8(sfpi::vFloat v) {
    v = v + gr_ror(v);
    v = v + gr_ror(gr_ror(v));
    const sfpi::vFloat t = gr_ror(gr_ror(v));
    v = v + gr_ror(gr_ror(t));
    return v;
}

// slot PS <- packed row sums of slots 0..3 (value b = full row sum of slot b)
template <int PS>
inline void gr_rowsum4() {
#pragma GCC unroll 2
    for (int fp = 0; fp < 2; fp++) {
#pragma GCC unroll 4
        for (int k = 0; k < 4; k++) {
#pragma GCC unroll 4
            for (int b = 0; b < 4; b++) {
                const int base = b * 32 + fp * 16 + 2 * k;
                const sfpi::vFloat a0 = sfpi::dst_reg[base], a1 = sfpi::dst_reg[base + 1];
                const sfpi::vFloat a8 = sfpi::dst_reg[base + 8], a9 = sfpi::dst_reg[base + 9];
                const sfpi::vFloat v = (a0 + a1) + (a8 + a9);
                sfpi::dst_reg[PS * 32 + fp * 16 + 2 * k + (b & 1) + (b >> 1) * 8] = gr_rowsum8(v);
            }
        }
    }
}

// slot Y <- value V of packed slot X on every column
template <int X, int Y, int V>
inline void gr_unpack_value() {
#pragma GCC unroll 2
    for (int fp = 0; fp < 2; fp++) {
#pragma GCC unroll 4
        for (int k = 0; k < 4; k++) {
            const sfpi::vFloat v = sfpi::dst_reg[X * 32 + fp * 16 + 2 * k + (V & 1) + (V >> 1) * 8];
            const int o = Y * 32 + fp * 16 + 2 * k;
            sfpi::dst_reg[o] = v;
            sfpi::dst_reg[o + 1] = v;
            sfpi::dst_reg[o + 8] = v;
            sfpi::dst_reg[o + 9] = v;
        }
    }
}

// slot Y <- column COL (0..15) of slot X on every column; slot M: lane mask (1 where t % 8 == COL / 2, any plane)
template <int X, int Y, int COL, int M>
inline void gr_col_bcast() {
#pragma GCC unroll 2
    for (int fp = 0; fp < 2; fp++) {
#pragma GCC unroll 4
        for (int k = 0; k < 4; k++) {
            const int p = fp * 16 + 2 * k;
            const sfpi::vFloat xv = sfpi::dst_reg[X * 32 + p + (COL & 1)], mv = sfpi::dst_reg[M * 32 + p];
            const sfpi::vFloat v = gr_rowsum8(xv * mv);
            const int o = Y * 32 + p;
            sfpi::dst_reg[o] = v;
            sfpi::dst_reg[o + 1] = v;
            sfpi::dst_reg[o + 8] = v;
            sfpi::dst_reg[o + 9] = v;
        }
    }
}

}  // namespace ckernel::sfpu
#endif  // TRISC_MATH

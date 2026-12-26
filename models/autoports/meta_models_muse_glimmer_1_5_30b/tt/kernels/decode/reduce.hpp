// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Partial sums of a user in strips of 8 rows x 16 columns (fp32, 512 B; 8 of them are a 32 x 32 tile): the V sums of a member are one
// tile, strip 2 i + f = face f of q tile i; its exp sums are column 0 of one strip, and the strips of 8 members one tile. So 8 members
// are 9 copies to DEST and not 40.
#pragma once
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
namespace strips {
// 4 q tiles in DEST 0-3, products in halves (attend.hpp) -> their sums in strips in tile 5
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en>
inline void calculate_fold() {
#pragma GCC unroll 8
    for (int s = 0; s < 8; ++s) {
#pragma GCC unroll 4
        for (int v = 0; v < 4; ++v) {
            const int from = 32 * (s / 2) + 8 * (s % 2) + v;
            sfpi::dst_reg[5 * 32 + 4 * s + v] = sfpi::vFloat(sfpi::dst_reg[from]) + sfpi::vFloat(sfpi::dst_reg[from + 4]);
        }
    }
}
// strips of tile 0 -> q tiles 1-4
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en>
inline void calculate_spread() {
#pragma GCC unroll 8
    for (int s = 0; s < 8; ++s) {
#pragma GCC unroll 4
        for (int v = 0; v < 4; ++v) {
            sfpi::dst_reg[32 + 32 * (s / 2) + 8 * (s % 2) + v] = sfpi::vFloat(sfpi::dst_reg[4 * s + v]);
        }
    }
}
// tile 0 += tiles 1 .. N, in this order
template <int N>
inline void calculate_add() {
    for (int v = 0; v < 32; ++v) {
        sfpi::vFloat a = sfpi::dst_reg[0];
#pragma GCC unroll 8
        for (int j = 1; j <= N; ++j) {
            a = a + sfpi::vFloat(sfpi::dst_reg[32 * j]);
        }
        sfpi::dst_reg[0] = a;
        sfpi::dst_reg++;
    }
}
// column 0 of tile 7: strip 0 = the sum of the strips in `mask`, in order
inline void calculate_add_strips(const uint32_t mask) {
    bool first = true;
#pragma GCC unroll 8
    for (int m = 0; m < 8; ++m) {
        if (!(mask >> m & 1)) {
            continue;
        }
        if (!first) {
            sfpi::dst_reg[0] = sfpi::vFloat(sfpi::dst_reg[0]) + sfpi::vFloat(sfpi::dst_reg[4 * m]);
            sfpi::dst_reg[2] = sfpi::vFloat(sfpi::dst_reg[2]) + sfpi::vFloat(sfpi::dst_reg[4 * m + 2]);
        } else if (m) {
            sfpi::dst_reg[0] = sfpi::vFloat(sfpi::dst_reg[4 * m]);
            sfpi::dst_reg[2] = sfpi::vFloat(sfpi::dst_reg[4 * m + 2]);
        }
        first = false;
    }
}
template <typename F, typename... A>
inline void run(F f, uint32_t t, A... a) {
    _llk_math_eltwise_unary_sfpu_params_(f, t, VectorMode::None, a...);
}
inline void add(uint32_t n) {
    switch (n) {
        case 1: run(calculate_add<1>, 0); break;
        case 2: run(calculate_add<2>, 0); break;
        case 3: run(calculate_add<3>, 0); break;
        case 4: run(calculate_add<4>, 0); break;
        case 5: run(calculate_add<5>, 0); break;
        case 6: run(calculate_add<6>, 0); break;
        default: break;
    }
}
}  // namespace strips
#endif
namespace strips {
ALWI void init() { MATH(SFPU_UNARY_INIT(unused)); }
ALWI void fold() { MATH((run(calculate_fold<false, DST_ACCUM_MODE>, 0))); }
ALWI void spread() { MATH((run(calculate_spread<false, DST_ACCUM_MODE>, 0))); }
// DEST 0 = the sum of tiles v0 + m of `values`, DEST 7 strip 0 = that of the strips m of tile s0 of `sums`, over the members m in
// `mask` in ascending order. Both CBs hold fp32 tiles of 32 x 32, and the unpacker is set to them. DEST 1-6: scratch.
inline void reduce(uint32_t values, uint32_t v0, uint32_t sums, uint32_t s0, uint32_t mask) {
    init();
    uint32_t n = 0;
    for (uint32_t m = 0; m < 8; ++m) {
        if (mask >> m & 1) {
            copy_tile(values, v0 + m, n);
            if (++n == 7) {
                MATH((add(6)));
                n = 1;
            }
        }
    }
    MATH((add(n - 1)));
    copy_tile(sums, s0, 7);
    MATH((run(calculate_add_strips, 7, mask)));
}
}  // namespace strips

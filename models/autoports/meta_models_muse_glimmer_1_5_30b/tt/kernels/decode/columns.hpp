// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Zeroes columns from .. to - 1 of an 8 x 32 tile in fp32 DEST. Lanes: ckernel_sfpu_row_sum.h (lane 8 j + k = row j of the band,
// column 2 k of the even vector, 2 k + 1 of the odd one; vectors 2 b, 2 b + 1 hold band b of the left face, + 8 of the right one).
#pragma once
#include "api/compute/common.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
namespace ckernel::sfpu {
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en>
inline void calculate_drop_columns(const int from, const int to) {
    for (int f = 0; f < 2; ++f) {
        for (int odd = 0; odd < 2; ++odd) {
            const int base = 16 * f + odd, v = 8 * f + odd;
            sfpi::vInt c = sfpi::vConstTileId & 15;
            v_if(c >= from - base && c < to - base) {
                sfpi::dst_reg[v] = 0.0f;
                sfpi::dst_reg[v + 2] = 0.0f;
            }
            v_endif;
        }
    }
}
}  // namespace ckernel::sfpu
#endif
ALWI void drop_columns(uint32_t t, int from, int to) {
    MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_drop_columns, (false, DST_ACCUM_MODE), t, VectorMode::None, from, to)));
}
ALWI void drop_columns_init() { MATH(SFPU_UNARY_INIT(unused)); }

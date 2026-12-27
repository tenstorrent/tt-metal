// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// The maximum of every row of a DEST tile of 32 columns, put into one column of another tile: column 2 K of tile OUT gets the maxima of
// tile IN. Lanes: ckernel_sfpu_row_sum.h (lane 8 j + k = row j of the band, column 2 k).
#pragma once
#include "api/compute/common.h"
#ifdef TRISC_MATH
#include "ckernel_sfpu_row_sum.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
namespace ckernel::sfpu {
sfpi_inline sfpi::vFloat larger(sfpi::vFloat a, sfpi::vFloat b) {
    v_if(a < b) { a = b; }
    v_endif;
    return a;
}
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, std::uint32_t BANDS>
inline void calculate_row_max(const std::uint32_t k, const std::uint32_t out) {
    for (std::uint32_t b = 0; b < BANDS; ++b) {
        const std::uint32_t v0 = 2 * b + b / 4 * 8;  // rows 16-31: faces 2 and 3
        sfpi::vFloat v = larger(sfpi::dst_reg[v0], sfpi::dst_reg[v0 + 1]);
        v = larger(v, sfpi::dst_reg[v0 + 8]);
        v = larger(v, sfpi::dst_reg[v0 + 9]);
        sfpi::vFloat t = sfpi::subvec_shflror1(v);
        v = larger(v, t);
        t = sfpi::subvec_shflror1(v);
        t = sfpi::subvec_shflror1(t);
        v = larger(v, t);
        t = sfpi::subvec_shflror1(v);
        t = sfpi::subvec_shflror1(t);
        t = sfpi::subvec_shflror1(t);
        t = sfpi::subvec_shflror1(t);
        v = larger(v, t);
        v_if((sfpi::vConstTileId & 15) == static_cast<int>(2 * k)) { sfpi::dst_reg[out + v0] = v; }
        v_endif;
    }
}
}  // namespace ckernel::sfpu
#endif
// column 2 k of DEST tile in + away = the row maxima of DEST tile in
ALWI void row_max(uint32_t in, uint32_t k, uint32_t away) {
    MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_row_max, (false, DST_ACCUM_MODE, (ROWS + 3) / 4), in, VectorMode::None, k, 32 * away)));
}
ALWI void row_max_init() { MATH(SFPU_UNARY_INIT(unused)); }

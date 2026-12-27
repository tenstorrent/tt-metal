// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// DEST tile t = 0 where its mask, DEST tile t + away, is 0. An assignment and not a product: the exp of a score that no query may see can
// overflow, and inf * 0 is NaN. Vectors: ckernel_sfpu_row_sum.h (4 rows of a face are two of them).
#pragma once
#include "api/compute/common.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"
namespace ckernel::sfpu {
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int VECTORS>
inline void calculate_apply_mask(const std::uint32_t away) {
#pragma GCC unroll 8
    for (int v = 0; v < VECTORS; ++v) {
        const sfpi::vFloat mask = sfpi::dst_reg[32 * away + v];
        v_if(mask == 0.0f) { sfpi::dst_reg[v] = 0.0f; }
        v_endif;
    }
}
}  // namespace ckernel::sfpu
#endif
ALWI void apply_mask_init() { MATH(SFPU_UNARY_INIT(unused)); }
ALWI void apply_mask(uint32_t t, uint32_t away) { MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_apply_mask, (false, DST_ACCUM_MODE, d::T / 2), t, VectorMode::R, away))); }

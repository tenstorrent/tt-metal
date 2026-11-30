// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/common_globals.h"
#include "sanitizer/api.h"
#ifdef TRISC_MATH
#include "ckernel_sfpu_row_sum.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif

namespace ckernel {

// clang-format off
/**
 * Sums every row of one 4-row band of the tile in idst over its 32 columns: rows 4 * band .. 4 * band + 3 each get
 * their sum in column 0. The band's other elements are left unspecified (they hold partial sums), and every other row
 * keeps its bits. Bands 0..3 are the tile's upper half (faces 0 and 1), bands 4..7 the lower half (faces 2 and 3), so
 * a 16x32 tile has bands 0..3. This is the band form of sfpu_reduce<PoolType::SUM, format, ReduceDim::REDUCE_ROW>,
 * which sums all 32 rows. The sum is fp32 throughout, in a fixed order: per row, the even and odd columns of each face
 * pairwise ((c, c + 1) + (c + 16, c + 17) for c = 0, 2, .., 14), then those eight partial sums by rotations of 1, 2
 * and 4.
 *
 * The DST register buffer must be in acquired state via *tile_regs_acquire* call, and *sfpu_row_sum_init* must have
 * run before. This call is blocking and is only available on the compute engine. Not supported on Quasar: a kernel
 * that calls it fails to build.
 *
 * Return value: None
 *
 * | Argument | Description                                                        | Type     | Valid Range                                           | Required |
 * |----------|--------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst     | The index of the tile in DST register buffer                       | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | band     | The 4-row band summed: rows 4 * band .. + 3                        | uint32_t | 0 to 7                                                | True     |
 */
// clang-format on
ALWI void sfpu_row_sum_band(uint32_t idst, uint32_t band) {
    MATH(SAN_HOOK(unsupported()));
    MATH(LLK_ASSERT(band < 8, "sfpu_row_sum_band: a band index is 0..7"));
    MATH((SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_row_sum_band,
        (false /*APPROXIMATE*/, DST_ACCUM_MODE),
        idst,
        VectorMode::None,
        band)));
}

/**
 * Please refer to documentation for any_init.
 */
ALWI void sfpu_row_sum_init() { MATH(SFPU_UNARY_INIT(unused)); }

}  // namespace ckernel

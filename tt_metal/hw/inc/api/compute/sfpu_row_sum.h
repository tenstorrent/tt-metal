// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/common_globals.h"
#include "sanitizer/api.h"
#if defined(TRISC_MATH) && !defined(ARCH_QUASAR)
#include "ckernel_sfpu_row_sum.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif

namespace ckernel {

#ifdef ARCH_QUASAR
// Quasar has no band row sum. The wrappers are templates so the static_assert fires only when called.
template <uint32_t BAND, bool quasar_unsupported = false>
ALWI void sfpu_row_sum_band([[maybe_unused]] uint32_t idst) {
    static_assert(quasar_unsupported, "sfpu_row_sum_band is not supported on Quasar");
}

template <uint32_t BAND_A, uint32_t BAND_B, bool quasar_unsupported = false>
ALWI void sfpu_row_sum_band_pair([[maybe_unused]] uint32_t idst) {
    static_assert(quasar_unsupported, "sfpu_row_sum_band_pair is not supported on Quasar");
}

template <bool quasar_unsupported = false>
ALWI void sfpu_row_sum_init() {
    static_assert(quasar_unsupported, "sfpu_row_sum_init is not supported on Quasar");
}
#else
// clang-format off
/**
 * Sums every row of one 4-row band of the tile in idst over its 32 columns: rows 4 * BAND .. 4 * BAND + 3 each get
 * their sum in column 0. The band's other elements are left unspecified (they hold partial sums), and every other row
 * keeps its bits. Bands 0..3 are the tile's upper half (faces 0 and 1), bands 4..7 the lower half (faces 2 and 3), so
 * a 16x32 tile has bands 0..3. This is the band form of sfpu_reduce<PoolType::SUM, format, ReduceDim::REDUCE_ROW>,
 * which sums all 32 rows. The sum is fp32 throughout, in a fixed order: per row, the even and odd columns of each face
 * pairwise ((c, c + 1) + (c + 16, c + 17) for c = 0, 2, .., 14), then those eight partial sums by rotations of 1, 2
 * and 4.
 *
 * The band is a template argument, so the SFPU loads and the store are encoded at compile time.
 *
 * The DST register buffer must be in acquired state via *tile_regs_acquire* call, and *sfpu_row_sum_init* must have
 * run before. This call is blocking and is only available on the compute engine. Not supported on Quasar: a kernel
 * that calls it fails to build on a static_assert.
 *
 * Return value: None
 *
 * | Template argument | Description                                 | Type     | Valid Range | Required |
 * |-------------------|---------------------------------------------|----------|-------------|----------|
 * | BAND              | The 4-row band summed: rows 4 * BAND .. + 3 | uint32_t | 0 to 7      | True     |
 *
 * | Argument | Description                                  | Type     | Valid Range                                           | Required |
 * |----------|----------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst     | The index of the tile in DST register buffer | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
template <uint32_t BAND>
ALWI void sfpu_row_sum_band(uint32_t idst) {
    static_assert(BAND < 8, "sfpu_row_sum_band: a band index is 0..7");
    MATH(SAN_HOOK(unsupported()));
    MATH_WORK((SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_row_sum_band,
        (false /*APPROXIMATE*/, DST_ACCUM_MODE, BAND),
        idst,
        VectorMode::None)));
}

// clang-format off
/**
 * Sums the rows of two 4-row bands of the tile in idst, as two calls of *sfpu_row_sum_band* would: each band's rows
 * get the same bits. The two sums are interleaved on the SFPU, so the pair takes fewer cycles than two single calls.
 * Use it when a tile has two or more bands to sum.
 *
 * The DST register buffer must be in acquired state via *tile_regs_acquire* call, and *sfpu_row_sum_init* must have
 * run before. This call is blocking and is only available on the compute engine. Not supported on Quasar: a kernel
 * that calls it fails to build on a static_assert.
 *
 * Return value: None
 *
 * | Template argument | Description                                         | Type     | Valid Range            | Required |
 * |-------------------|-----------------------------------------------------|----------|------------------------|----------|
 * | BAND_A            | The first band summed: rows 4 * BAND_A .. + 3       | uint32_t | 0 to 7                 | True     |
 * | BAND_B            | The second band summed: rows 4 * BAND_B .. + 3      | uint32_t | 0 to 7, not BAND_A     | True     |
 *
 * | Argument | Description                                  | Type     | Valid Range                                           | Required |
 * |----------|----------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst     | The index of the tile in DST register buffer | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
template <uint32_t BAND_A, uint32_t BAND_B>
ALWI void sfpu_row_sum_band_pair(uint32_t idst) {
    static_assert(BAND_A < 8 && BAND_B < 8, "sfpu_row_sum_band_pair: a band index is 0..7");
    static_assert(BAND_A != BAND_B, "sfpu_row_sum_band_pair: the two bands must differ");
    MATH(SAN_HOOK(unsupported()));
    MATH_WORK((SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_row_sum_band_pair,
        (false /*APPROXIMATE*/, DST_ACCUM_MODE, BAND_A, BAND_B),
        idst,
        VectorMode::None)));
}

/**
 * Please refer to documentation for any_init.
 */
ALWI void sfpu_row_sum_init() { MATH_WORK(SFPU_UNARY_INIT(unused)); }
#endif  // ARCH_QUASAR

}  // namespace ckernel

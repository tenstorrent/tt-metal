// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "api/compute/common_globals.h"
#ifdef TRISC_MATH
#include "ckernel_sfpu_hypot.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"
#endif

namespace ckernel {

// clang-format off
/**
 * Performs an elementwise hypot on two inputs: y = sqrt(x0**2 + x1**2), with both operands first scaled by a power of
 * two so that the larger operand's square neither underflows nor overflows (the smaller one's may flush to zero when
 * it is below the larger one's ulp). Subnormal operands are treated as zero. A result within rounding of the overflow
 * threshold may come out inf where the exact one rounds to the largest finite value, or the other way round. Output
 * overwrites odst in DST.
 *
 * The DST register buffer must be in acquired state via *acquire_dst* call. This call is blocking and is only available
 * on the compute engine.
 *
 * Return value: None
 *
 * | Argument       | Description                                                           | Type     | Valid Range                                           | Required |
 * |----------------|-----------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst0          | The index of the tile in DST register buffer to use as first operand  | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | idst1          | The index of the tile in DST register buffer to use as second operand | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | odst           | The index of the tile in DST register buffer to use as output         | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void hypot_binary_tile(std::uint32_t idst0, std::uint32_t idst1, std::uint32_t odst) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_sfpu_hypot,
        (APPROX, is_fp32_dest_acc_en, 8 /*ITERATIONS*/),
        idst0,
        idst1,
        odst,
        VectorMode::RC)));
}

/**
 * Please refer to documentation for any_init.
 */
ALWI void hypot_binary_tile_init() {
    // No SfpuType::hypot exists; `unused` selects no per-op init state.
    MATH((SFPU_BINARY_INIT_FN_NO_ARGS(unused, sfpu::calculate_sfpu_hypot_init)));
}

}  // namespace ckernel

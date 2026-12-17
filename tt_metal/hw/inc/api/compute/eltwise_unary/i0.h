// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/common_globals.h"
#ifdef TRISC_MATH
#include "ckernel_sfpu_i0.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif

namespace ckernel {
// clang-format off
/**
 * Performs element-wise computation of the zeroth order modified Bessel function of the first kind on each element of a
 * tile in DST register at index tile_index. The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 *
 * Return value: None
 *
 * | Argument       | Description                                                                | Type     | Valid Range                                           | Required |
 * |----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | tile_index     | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 *
 * | Template Parameter | Description                                                                                                                         | Type       | Valid Range                                         | Default |
 * |--------------------|-------------------------------------------------------------------------------------------------------------------------------------|------------|-----------------------------------------------------|---------|
 * | DEST_16BIT_FORMAT  | Format a 16-bit DST holds; BF16 results are rounded to nearest-even. Invalid reads it at runtime from the math thread's SrcB format | DataFormat | Invalid, Float16_b, Float16, Bfp8_b, Bfp4_b, Bfp2_b | Invalid |
 */
// clang-format on
template <DataFormat DEST_16BIT_FORMAT = DataFormat::Invalid>
ALWI void i0_tile(uint32_t idst) {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_i0, (APPROX), idst, VectorMode::RC));
#else
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_i0,
        (APPROX, 8 /* ITERATIONS */, DST_ACCUM_MODE, DEST_16BIT_FORMAT),
        idst,
        VectorMode::RC));
#endif
}

/**
 * Please refer to documentation for any_init.
 *
 * On Wormhole, i0_tile reads series coefficients from the programmable constant registers
 * (vConstFloatPrgm0-2), loaded here; other SFPU inits may overwrite them, so call
 * i0_tile_init again before i0_tile after them. The dest stride comes from the ADDR_MOD_6
 * invariant: calculate_i0 sets the slot at entry and restores the invariant at exit.
 */
ALWI void i0_tile_init() { MATH(SFPU_UNARY_INIT(i0)); }
}  // namespace ckernel

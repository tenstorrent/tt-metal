// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/common_globals.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#ifdef TRISC_MATH
#include "ckernel_sfpu_digamma.h"
#endif

namespace ckernel {

// clang-format off
/**
 * Performs element-wise computation of the digamma function on each element of a tile
 * in DST register at index tile_index. The DST register buffer must be in
 * acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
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
ALWI void digamma_tile(uint32_t idst) {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_digamma, (APPROX), idst, VectorMode::RC));
#else
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_digamma,
        (APPROX, 8 /* ITERATIONS */, DST_ACCUM_MODE, DEST_16BIT_FORMAT),
        idst,
        VectorMode::RC));
#endif
}

ALWI void digamma_tile_init() { MATH(SFPU_UNARY_INIT_FN(unused, sfpu::digamma_init, (APPROX))); }

}  // namespace ckernel

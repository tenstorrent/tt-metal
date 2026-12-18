// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/common_globals.h"
#ifdef TRISC_MATH
#include "ckernel_sfpu_erf.h"
#include "ckernel_sfpu_erfc.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif

namespace ckernel {
/************** ERF *****************/
/**
 * Please refer to documentation for any_init.
 */
template <bool fast_and_approx = true>
ALWI void erf_tile_init() {
    MATH(SFPU_UNARY_INIT_FN(erf, sfpu::erf_init, (fast_and_approx)));
}

// clang-format off
/**
 * Performs element-wise computation of error function on each element of a tile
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
template <bool fast_and_approx = true, DataFormat DEST_16BIT_FORMAT = DataFormat::Invalid>
ALWI void erf_tile(uint32_t idst) {
#ifdef ARCH_QUASAR
    MATH(if constexpr (ckernel::sfpu::erf_bf16_whole_tile && !DST_ACCUM_MODE) {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_erf,
            (fast_and_approx, 32 /*ITERATIONS*/, DST_ACCUM_MODE),
            idst,
            VectorMode::None);
        return;
    });
#else
    MATH(if constexpr (ckernel::sfpu::erf_bf16_whole_tile && !DST_ACCUM_MODE) {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_erf,
            (fast_and_approx, 32 /*ITERATIONS*/, DST_ACCUM_MODE, DEST_16BIT_FORMAT),
            idst,
            VectorMode::None);
        return;
    });
#endif
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_erf, (fast_and_approx, 8, DST_ACCUM_MODE), idst, VectorMode::RC));
#else
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_erf,
        (fast_and_approx, 8, DST_ACCUM_MODE, DEST_16BIT_FORMAT),
        idst,
        VectorMode::RC));
#endif
}

/************** ERFC *****************/

/**
 * Please refer to documentation for any_init.
 */
ALWI void erfc_tile_init() { MATH(SFPU_UNARY_INIT_FN(erfc, sfpu::erfc_init, (true /*APPROXIMATION_MODE*/))); }

// clang-format off
/**
 * Performs element-wise computation of complimentary error function on each element of a tile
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
ALWI void erfc_tile(uint32_t idst) {
#ifdef ARCH_QUASAR
    MATH(if constexpr (ckernel::sfpu::erfc_bf16_whole_tile && !DST_ACCUM_MODE) {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_erfc, (32 /*ITERATIONS*/, DST_ACCUM_MODE), idst, VectorMode::None);
        return;
    });
#else
    MATH(if constexpr (ckernel::sfpu::erfc_bf16_whole_tile && !DST_ACCUM_MODE) {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_erfc,
            (32 /*ITERATIONS*/, DST_ACCUM_MODE, DEST_16BIT_FORMAT),
            idst,
            VectorMode::None);
        return;
    });
#endif
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_erfc, (8, DST_ACCUM_MODE), idst, VectorMode::RC));
#else
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_erfc,
        (8, DST_ACCUM_MODE, DEST_16BIT_FORMAT),
        idst,
        VectorMode::RC));
#endif
}

}  // namespace ckernel

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/common_globals.h"
#ifdef TRISC_MATH
#include "ckernel_sfpu_addcmul.h"
#include "llk_math_eltwise_ternary_sfpu_macros.h"
#endif

namespace ckernel {

// clang-format off
/**
 * Performs elementwise addcmul (add with constant multiply) operation.
 *
 * Mathematical formula: odst = idst0 + (value * idst1 * idst2)
 *
 * This operation computes the elementwise result by:
 *   1. Multiplying the scalar value with each element of idst1
 *   2. Multiplying that result with the corresponding element of idst2
 *   3. Adding the result to the corresponding element of idst0
 *
 * Output overwrites odst in DST.
 *
 * The DST register buffer must be in acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * | Argument | Description                                                   | Type     | Valid Range                                           | Required |
 * |----------|---------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst0    | Index of the tile in DST register buffer (first input)        | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | idst1    | Index of the tile in DST register buffer (second input)       | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | idst2    | Index of the tile in DST register buffer (third input)        | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | value    | Scalar constant multiplier                                    | uint32_t | Any valid value                                       | True     |
 * | odst     | Index of the tile in DST register buffer (output)             | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
template <DataFormat data_format, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void addcmul_tile(uint32_t idst0, uint32_t idst1, uint32_t idst2, uint32_t odst, uint32_t value) {
#ifdef ARCH_BLACKHOLE
    MATH_WORK((SFPU_TERNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_addcmul,
        (APPROX, is_fp32_dest_acc_en, data_format, 32 /* ITERATIONS */),
        idst0,
        idst1,
        idst2,
        odst,
        VectorMode::None,
        value)));
#else
    MATH_WORK((SFPU_TERNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_addcmul,
        (APPROX, is_fp32_dest_acc_en, data_format, 8 /* ITERATIONS */),
        idst0,
        idst1,
        idst2,
        odst,
        VectorMode::RC,
        value)));
#endif
}

// clang-format off
/**
 * addcmul_tile with the extent of the tile it touches: out = in0 + value * in1 * in2 on the elements ITERATIONS and
 * vector_mode select, as for add_binary_tile (eltwise_binary_sfpu.h); the other elements of odst keep their contents.
 * The product and the sum are one multiply-add, so with value 1.0 the result is in0 + in1 * in2 rounded once.
 *
 * | Argument       | Description                                                           | Type       | Valid Range                                           | Required |
 * |----------------|-----------------------------------------------------------------------|------------|-------------------------------------------------------|----------|
 * | ITERATIONS     | Template: 4-row groups per visited face, an even count (the body works on column-parity pairs): 8 is the whole face, 2 under VectorMode::R is rows 0..3 of all 32 columns. Fixed at 8 on Quasar. | int | 2, 4, 6 or 8 | False (8) |
 * | vector_mode    | The faces to visit: RC all four, R faces 0 and 1 (rows 0..15), C faces 0 and 2 (columns 0..15) | VectorMode | RC, R, C | True |
 */
// clang-format on
template <DataFormat data_format, bool is_fp32_dest_acc_en = DST_ACCUM_MODE, int ITERATIONS = 8>
ALWI void addcmul_tile(
    uint32_t idst0, uint32_t idst1, uint32_t idst2, uint32_t odst, uint32_t value, VectorMode vector_mode) {
#ifdef ARCH_QUASAR
    static_assert(ITERATIONS == 8, "addcmul_tile: ITERATIONS is fixed at 8 on Quasar");
#endif
    static_assert(ITERATIONS > 0 && ITERATIONS <= 8 && ITERATIONS % 2 == 0, "addcmul_tile: ITERATIONS is 2, 4, 6 or 8");
    MATH_WORK((SFPU_TERNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_addcmul,
        (APPROX, is_fp32_dest_acc_en, data_format, ITERATIONS),
        idst0,
        idst1,
        idst2,
        odst,
        vector_mode,
        value)));
}

/**
 * Please refer to documentation for any_init.
 */
ALWI void addcmul_tile_init() { MATH_WORK((SFPU_TERNARY_INIT(addcmul))); }

}  // namespace ckernel

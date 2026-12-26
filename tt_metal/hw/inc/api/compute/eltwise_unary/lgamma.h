// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/common_globals.h"
#ifdef TRISC_MATH
#include "ckernel_sfpu_lgamma.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"
#include "llk_math_eltwise_ternary_sfpu_macros.h"
#ifdef ARCH_BLACKHOLE
#include "sfpu/macro/lgamma.h"
#endif
#endif

namespace ckernel {

// clang-format off
/**
 * Performs elementwise natural logarithm of the gamma function (suitable for bfloat16 inputs): out = lgamma(x). lgamma is computed using Stirling approximation.
 * For x < 0.5, the reflection formula (1 - x) is used before Stirling approximation.
 * The final reflection formula correction for (inputs < 0.5) is not part of this kernel.
 * Note: This API will be deprecated soon in favor of a single fused kernel
 *
 * lgamma_stirling_tile(idst); // computes lgamma(x) for x >= 0.5 and lgamma(1-x) for x < 0.5 using Stirling approximation.
 *
 * | Argument | Description                                                | Type     | Valid Range                                           | Required |
 * |----------|------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst     | Destination index                                          | uint32_t | 0 to (num_dests-1)                                    | Yes      |
 */

// clang-format on
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void lgamma_stirling_tile(uint32_t idst) {
#ifdef ARCH_BLACKHOLE
    MATH((llk::sfpu::Lgamma::execute_stirling<
          APPROX,
          is_fp32_dest_acc_en ? DataFormat::Float32 : DataFormat::Float16_b,
          DST_SYNC_MODE,
          DEFAULT_TENSOR_SHAPE>(idst)));
#else
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, is_fp32_dest_acc_en, calculate_lgamma_stirling, (APPROX, is_fp32_dest_acc_en), idst, VectorMode::RC));
#endif
}

/**
 * Please refer to documentation for any_init.
 */
ALWI void lgamma_stirling_tile_init() {
#ifdef ARCH_BLACKHOLE
    MATH((llk::sfpu::Lgamma::init<APPROX>()));
#else
    MATH(SFPU_UNARY_INIT_FN(lgamma, sfpu::lgamma_stirling_init, (APPROX)));
#endif
}

// clang-format off
/**
 * Performs elementwise natural logarithm of the gamma function (suitable for float32 inputs): out = lgamma(x). lgamma is computed using Stirling approximation.
 * For x < 0.5, the reflection formula (1 - x) is used before Stirling approximation.
 * The final reflection formula correction for (inputs < 0.5) is not part of this kernel.
 * Note: This API will be deprecated soon in favor of a single fused kernel
 *
 * lgamma_stirling_float_tile(idst0, idst1, idst2); // computes lgamma(x) for x >= 0.5 and lgamma(1-x) for x < 0.5 using Stirling approximation.
 *
 * idst0: input x
 * idst1: log(z) where z = (x < 0.5) ? 1-x : x
 * idst2: output lgamma(x) for x >= 0.5 and lgamma(1-x) for x < 0.5 using Stirling approximation.
 *
 * | Argument | Description                                                | Type     | Valid Range                                           | Required |
 * |----------|------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst0    | Index of the tile in DST register buffer (input)           | uint32_t | 0 to (num_dests-1)                                    | Yes      |
 * | idst1    | Index of the tile in DST register buffer (log(z))        | uint32_t | 0 to (num_dests-1)                                    | Yes      |
 * | idst2    | Index of the tile in DST register buffer (output)          | uint32_t | 0 to (num_dests-1)                                    | Yes      |
 */

// clang-format on
ALWI void lgamma_stirling_float_tile(uint32_t idst0, uint32_t idst1, uint32_t idst2) {
#ifdef ARCH_BLACKHOLE
    MATH((llk::sfpu::Lgamma::execute_stirling_float<APPROX, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(idst0, idst1, idst2)));
#else
    MATH(SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_lgamma_stirling_fp32,
        (APPROX),
        idst0,
        idst1,
        idst2,
        VectorMode::RC));
#endif
}

/**
 * Please refer to documentation for any_init.
 */
ALWI void lgamma_stirling_float_tile_init() {
#ifdef ARCH_BLACKHOLE
    MATH((llk::sfpu::Lgamma::init<APPROX>()));
#else
    MATH(SFPU_BINARY_INIT_FN(lgamma, sfpu::lgamma_stirling_init, (APPROX)));
#endif
}

// clang-format off
/**
 * Combines the Stirling-based lgamma approximation with the reflection formula correction for inputs x < 0.5.
 * Uses (1 - x) via the reflection formula and writes the adjusted lgamma result to the output tile.
 * Note: This API will be deprecated soon in favor of a single fused kernel
 *
 * lgamma_adjusted_tile(idst0, idst1, idst2, idst3);  // returns final result of lgamma(x) for -inf < x < inf
 *
 * idst0: output from lgamma_stirling_tile
 * idst1: log|sin(pi* frac(x))| with integer adjustments
 * idst2: input x
 * idst3: output lgamma(x) for -inf < x < inf
 *
 * | Argument | Description                                                | Type     | Valid Range | Required |
 * |----------|------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst0    | Index of the tile in DST register buffer (lgamma stirling) | uint32_t | 0 to (num_dests-1) | Yes      |
 * | idst1    | Index of the tile in DST register buffer (log|sin(pi*x)|)  | uint32_t | 0 to (num_dests-1) | Yes      |
 * | idst2    | Index of the tile in DST register buffer (input)           | uint32_t | 0 to (num_dests-1) | Yes      |
 * | idst3    | Index of the tile in DST register buffer (output)          | uint32_t | 0 to (num_dests-1) | Yes      |
 */

// clang-format on
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void lgamma_adjusted_tile(uint32_t idst0, uint32_t idst1, uint32_t idst2, uint32_t idst3) {
#ifdef ARCH_BLACKHOLE
    MATH((llk::sfpu::Lgamma::execute_adjusted<
          APPROX,
          is_fp32_dest_acc_en ? DataFormat::Float32 : DataFormat::Float16_b,
          DST_SYNC_MODE,
          DEFAULT_TENSOR_SHAPE>(idst0, idst1, idst2, idst3)));
#else
    MATH(SFPU_TERNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_lgamma_adjusted,
        (APPROX, is_fp32_dest_acc_en),
        idst0,
        idst1,
        idst2,
        idst3,
        VectorMode::RC));
#endif
}

/**
 * Please refer to documentation for any_init.
 */
ALWI void lgamma_adjusted_tile_init() { MATH(SFPU_TERNARY_INIT(lgamma)); }

}  // namespace ckernel

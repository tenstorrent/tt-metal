// SPDX-FileCopyrightText: © 2025 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/common_globals.h"
#ifdef TRISC_MATH
#include "ckernel_sfpu_rsqrt.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif

namespace ckernel {

// Do not reinterpret a removed legacy_compat Boolean argument as a fast-mode or DEST override.
enum class RsqrtMode { Default, Fast };

/**
 * Please refer to documentation for any_init.
 */
ALWI void rsqrt_tile_init() { MATH(SFPU_UNARY_INIT_FN(rsqrt, sfpu::rsqrt_init, (APPROX))); }

// clang-format off
/**
 * Performs element-wise computation of reciprocal sqrt on each element of a
 * tile in DST register at index idst. The DST register buffer must be in
 * acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 * On Wormhole and Blackhole, RsqrtMode::Default returns NaN for negative inputs.
 * RsqrtMode::Fast skips that negative-input check, leaving results for negative inputs
 * unspecified. It does not change approximation precision for nonnegative inputs:
 * both modes use the kernel's APPROX setting to select the approximation.
 * RsqrtMode::Fast is not supported on Quasar and is rejected at compile time.
 * Legacy Boolean template arguments are not accepted.
 *
 * Return value: None
 *
 * | Argument       | Description                                                                | Type     | Valid Range                                           | Required |
 * |----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst           | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | vector_mode    | The faces to compute (default: VectorMode::RC, the whole tile)              | VectorMode | Subject to specific hardware/kernel limits          | False    |
 * | ITERATIONS     | Template: 4-row groups per visited face, as for add_binary_tile: 8 is the whole face, 2 under VectorMode::R is rows 0..3 of all 32 columns, 1 under VectorMode::None is rows 0..3 of the even columns of face 0 (column 0 included). Fixed at 8 on Quasar. | int | 1 to 8 | False (8) |
 */
// clang-format on
template <RsqrtMode mode = RsqrtMode::Default, bool is_fp32_dest_acc_en = DST_ACCUM_MODE, int ITERATIONS = 8>
ALWI void rsqrt_tile(uint32_t idst, VectorMode vector_mode = VectorMode::RC) {
#ifdef ARCH_QUASAR
    static_assert(ITERATIONS == 8, "rsqrt_tile: ITERATIONS is fixed at 8 on Quasar");
#endif
    [[maybe_unused]] constexpr bool FAST_APPROX = mode == RsqrtMode::Fast;
    MATH(if constexpr (
        ckernel::sfpu::rsqrt_bf16_whole_tile && !is_fp32_dest_acc_en && mode == RsqrtMode::Default && !APPROX &&
        !FAST_APPROX) {
        if (vector_mode == VectorMode::RC) {
            SFPU_UNARY_CALL(
                DST_SYNC_MODE,
                is_fp32_dest_acc_en,
                calculate_rsqrt,
                (APPROX, 32 /*ITERATIONS*/, is_fp32_dest_acc_en, FAST_APPROX),
                idst,
                VectorMode::None);
            return;
        }
    });
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_rsqrt,
        (APPROX, ITERATIONS, is_fp32_dest_acc_en, FAST_APPROX),
        idst,
        vector_mode));
}

}  // namespace ckernel

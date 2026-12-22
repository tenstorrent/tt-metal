// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/common_globals.h"
#ifdef TRISC_MATH
#include "ckernel_sfpu_recip.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif

namespace ckernel {

// Strongly typed so removed legacy_compat Boolean arguments cannot silently select DEST precision.
enum class ReciprocalDestAcc { BF16, FP32 };
enum class ReciprocalApproxMode { Default, Precise, Approximate };

/**
 * Please refer to documentation for any_init.
 * DEST precision defaults to DST_ACCUM_MODE. Explicit overrides must use ReciprocalDestAcc,
 * e.g. recip_tile_init<ReciprocalDestAcc::FP32>(); use the same mode for recip_tile.
 * approximation defaults to the kernel's APPROX setting; override it for callers that need a more
 * accurate reciprocal without changing the approximation of other operations in the kernel.
 * On Wormhole with FP32 DEST, Approximate runs the same two-Newton-step reciprocal as Precise
 * (same accuracy and cost as Precise); on Blackhole, Approximate is the 7-bit SFPARECIP estimate.
 * On Wormhole, precise BF16 reciprocal is correctly rounded only with the seed loaded here;
 * other SFPU inits may overwrite it, so call recip_tile_init again before recip_tile after them.
 * The former legacy_compat Boolean template argument is no longer accepted.
 */
template <
    ReciprocalDestAcc dest_acc = DST_ACCUM_MODE ? ReciprocalDestAcc::FP32 : ReciprocalDestAcc::BF16,
    ReciprocalApproxMode approximation = ReciprocalApproxMode::Default>
ALWI void recip_tile_init() {
    [[maybe_unused]] constexpr bool is_fp32_dest_acc_en = dest_acc == ReciprocalDestAcc::FP32;
    MATH(constexpr bool approximate = approximation == ReciprocalApproxMode::Default
                                          ? APPROX
                                          : approximation == ReciprocalApproxMode::Approximate;)
#ifdef ARCH_WORMHOLE
    // Match the explicit BF16 rounding in calculate_reciprocal. Other users
    // of the shared reciprocal helper retain its default minimax constants.
    MATH(SFPU_UNARY_INIT_FN(
        reciprocal, sfpu::recip_init, (approximate, is_fp32_dest_acc_en, !approximate && !is_fp32_dest_acc_en)));
#else
    MATH(SFPU_UNARY_INIT_FN(reciprocal, sfpu::recip_init, (approximate, is_fp32_dest_acc_en)));
#endif
}
// clang-format off
/**
 * Performs element-wise computation of the reciprocal on each element of a tile
 * in DST register at index tile_index. The DST register buffer must be in
 * acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 * Only works for Float32, Float16_b, Bfp8_b data formats for full accuracy.
 * DEST precision defaults to DST_ACCUM_MODE and approximation defaults to APPROX.
 * Explicit destination and approximation overrides must match recip_tile_init.
 * Legacy Boolean template arguments are no longer accepted.
 *
 * Return value: None
 *
 * | Argument       | Description                                                                | Type     | Valid Range                                           | Required |
 * |----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst           | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | vector_mode | Specifies the vector mode for computation (e.g., Row, Column). (default: VectorMode::RC) | VectorMode | Subject to specific hardware/kernel limits          | False    |
 */
// clang-format on
template <
    ReciprocalDestAcc dest_acc = DST_ACCUM_MODE ? ReciprocalDestAcc::FP32 : ReciprocalDestAcc::BF16,
    ReciprocalApproxMode approximation = ReciprocalApproxMode::Default>
ALWI void recip_tile(uint32_t idst, VectorMode vector_mode = VectorMode::RC) {
    [[maybe_unused]] constexpr bool is_fp32_dest_acc_en = dest_acc == ReciprocalDestAcc::FP32;
#ifdef ARCH_BLACKHOLE
    // The Blackhole reciprocal kernels walk Dest themselves: every row advances it by ADDR_MOD_6, and the
    // four faces of a tile follow each other in Dest. One call over all 32 rows therefore reads and writes
    // the same rows as four calls over 8 rows, and the instructions that start and drain the SFPLOADMACRO
    // pipeline are issued once per tile instead of once per face.
    if (vector_mode == VectorMode::RC) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_reciprocal,
            (approximation == ReciprocalApproxMode::Default ? APPROX
                                                            : approximation == ReciprocalApproxMode::Approximate,
             is_fp32_dest_acc_en,
             32 /*ITERATIONS*/),
            idst,
            VectorMode::RC_custom));
        return;
    }
#endif
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_reciprocal,
        (approximation == ReciprocalApproxMode::Default ? APPROX : approximation == ReciprocalApproxMode::Approximate,
         is_fp32_dest_acc_en,
         8 /*ITERATIONS*/),
        idst,
        vector_mode));
}
}  // namespace ckernel

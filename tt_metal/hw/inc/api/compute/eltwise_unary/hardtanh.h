// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/common_globals.h"
#ifdef ARCH_QUASAR
#if defined(TRISC_MATH) || defined(TRISC_PACK)
#include "ckernel_sfpu_hardtanh.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif
#else
// Every TRISC: the out-of-place hardtanh_tile signature names PaddingAgnostic and TensorShape.
#include "sfpu/padding.h"
#include "tensor_shape.h"
#if defined(TRISC_MATH) || defined(TRISC_PACK)
#include "sfpu/macro/hardtanh.h"
#endif
#endif

namespace ckernel {

// clang-format off
 /**
 * Performs element-wise hardtanh operation. The DST
 * register buffer must be in acquired state via *acquire_dst* call. This call is blocking and is only available on the
 * compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | param0          | The minimum value of the linear region range                               | uint32_t |                                                       | True     |
 * | param1          | The maximum value of the linear region range                               | uint32_t |                                                       | True     |

 */
// clang-format on
ALWI void hardtanh_tile(uint32_t idst, uint32_t param0, uint32_t param1) {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_hardtanh,
        (APPROX, 8 /* ITERATIONS */),
        idst,
        VectorMode::RC,
        param0,
        param1));
#else
    MATH((llk::sfpu::Hardtanh::execute<DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(idst, idst, param0, param1)));
#endif
}

#ifndef ARCH_QUASAR
// clang-format off
/**
 * Performs element-wise computation of output = min(max(input, min), max) on the region *shape* of the tiles in
 * DST register. Out of place; pass the same index for output and input to operate in place.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 * Only available on Wormhole and Blackhole.
 *
 * Call hardtanh_tile_init() before this function, and again after an op that changes the SFPU config or the DST
 * counters.
 *
 * Return value: None
 *
 * | Param Type | Name    | Description                                               | Type            | Valid Range                                    | Required |
 * |------------|---------|-----------------------------------------------------------|-----------------|------------------------------------------------|----------|
 * | Template   | shape   | Region of the tiles to process                            | TensorShape     | At most 2x2 faces of at most 16x16             | True     |
 * | Template   | padding | Whether the call may compute on lanes outside *shape*     | PaddingAgnostic | Yes (default) or No                            | False    |
 * | Function   | output  | The index of the tile in DST REG the result is written to | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | input   | The index of the tile in DST REG that is read             | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | min     | fp32 bits of the lower bound                              | uint32_t        | At most the upper bound                        | True     |
 * | Function   | max     | fp32 bits of the upper bound                              | uint32_t        | At least the lower bound                       | True     |
 */
// clang-format on
template <TensorShape shape, llk::sfpu::PaddingAgnostic padding = llk::sfpu::PaddingAgnostic::Yes>
ALWI void hardtanh_tile(uint32_t output, uint32_t input, uint32_t min, uint32_t max) {
    MATH((llk::sfpu::Hardtanh::execute<DST_SYNC_MODE, shape, padding>(output, input, min, max)));
}
#endif

/**
 * Please refer to documentation for any_init.
 */
ALWI void hardtanh_tile_init() {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_INIT(hardtanh));
#else
    MATH((llk::sfpu::Hardtanh::init()));
#endif
}

#ifndef ARCH_QUASAR
// Pack-thread variants: Quasar has no pack-thread SFPU, so these are gated off there.
ALWI void hardtanh_tile_pack(uint32_t idst, uint32_t param0, uint32_t param1) {
    PACK((llk::sfpu::Hardtanh::execute<DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(idst, idst, param0, param1)));
}

ALWI void hardtanh_tile_init_pack() { PACK((llk::sfpu::Hardtanh::init())); }
#endif  // !ARCH_QUASAR

}  // namespace ckernel

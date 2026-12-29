// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/common_globals.h"
#ifdef ARCH_QUASAR
#ifdef TRISC_MATH
#include "ckernel_sfpu_prelu.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif
#else
// Every TRISC: the out-of-place prelu_tile signature names PaddingAgnostic and TensorShape.
#include "sfpu/padding.h"
#include "tensor_shape.h"
#ifdef TRISC_MATH
#include "sfpu/macro/prelu.h"
#endif
#endif

namespace ckernel {
// clang-format off
/**
 * Performs element-wise prelu operation. The value to be prelued in the tile is provided as const param0. The DST
 * register buffer must be in acquired state via *acquire_dst* call. This call is blocking and is only available on the
 * compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | param0          | Constant value that is being multiplied if the input is lesser than 0      | uint32_t |                                                       | True     |
 */
// clang-format on
ALWI void prelu_tile(uint32_t idst, uint32_t param0) {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_prelu, (APPROX), idst, VectorMode::RC, param0));
#else
    MATH((llk::sfpu::Prelu::execute<DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(idst, idst, param0)));
#endif
}

#ifndef ARCH_QUASAR
// clang-format off
/**
 * Performs element-wise computation of output = input < 0 ? input * slope : input on the region *shape* of the tiles in
 * DST register. Out of place; pass the same index for output and input to operate in place.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 *
 * Return value: None
 *
 * | Param Type | Name    | Description                                               | Type            | Valid Range                                    | Required |
 * |------------|---------|-----------------------------------------------------------|-----------------|------------------------------------------------|----------|
 * | Template   | shape   | Region of the tiles to process                            | TensorShape     | At most 2x2 faces of at most 16x16             | True     |
 * | Template   | padding | Whether the call may compute on lanes outside *shape*     | PaddingAgnostic | Yes (default) or No                            | False    |
 * | Function   | output  | The index of the tile in DST REG the result is written to | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | input   | The index of the tile in DST REG that is read             | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | slope   | fp32 bits of the factor applied to negative inputs        | uint32_t        | Any                                            | True     |
 */
// clang-format on
template <TensorShape shape, llk::sfpu::PaddingAgnostic padding = llk::sfpu::PaddingAgnostic::Yes>
ALWI void prelu_tile(uint32_t output, uint32_t input, uint32_t slope) {
    MATH((llk::sfpu::Prelu::execute<DST_SYNC_MODE, shape, padding>(output, input, slope)));
}
#endif

/**
 * Please refer to documentation for any_init.
 */
ALWI void prelu_tile_init() {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_INIT(prelu));
#else
    MATH((llk::sfpu::Prelu::init()));
#endif
}

}  // namespace ckernel

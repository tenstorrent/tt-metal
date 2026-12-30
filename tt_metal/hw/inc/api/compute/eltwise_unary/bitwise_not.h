// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/common_globals.h"
#ifdef ARCH_QUASAR
#ifdef TRISC_MATH
#include "ckernel_sfpu_bitwise_not.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif
#else
// Every TRISC: the out-of-place bitwise_not_tile signature names PaddingAgnostic and TensorShape.
#include "sfpu/padding.h"
#include "tensor_shape.h"
#ifdef TRISC_MATH
#include "sfpu/macro/bitwise_not.h"
#endif
#endif

namespace ckernel {

// clang-format off
/**
 * Performs element-wise bitwise_not computation on input x , where x is each element of a tile
 * in DST register at index tile_index. The DST register buffer must be in
 * acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to modify the computation of  | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void bitwise_not_tile(uint32_t idst) {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_bitwise_not, (APPROX), idst, VectorMode::RC));
#else
    MATH((llk::sfpu::BitwiseNot::execute<DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(idst, idst)));
#endif
}

#ifndef ARCH_QUASAR
// clang-format off
/**
 * Performs element-wise bitwise_not computation on the region *shape* of the tiles in DST register: output = ~input on
 * the raw 32-bit words of Int32 and UInt32. Out of place; pass the same index for output and input to operate in place.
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
 */
// clang-format on
template <TensorShape shape, llk::sfpu::PaddingAgnostic padding = llk::sfpu::PaddingAgnostic::Yes>
ALWI void bitwise_not_tile(uint32_t output, uint32_t input) {
    MATH((llk::sfpu::BitwiseNot::execute<DST_SYNC_MODE, shape, padding>(output, input)));
}
#endif

/**
 * Please refer to documentation for any_init.
 */
ALWI void bitwise_not_tile_init() {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_INIT(bitwise_not));
#else
    MATH((llk::sfpu::BitwiseNot::init()));
#endif
}

}  // namespace ckernel

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/common_globals.h"
#ifdef ARCH_QUASAR
#ifdef TRISC_MATH
#include "ckernel_sfpu_bitwise.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif
#else
// Every TRISC: the out-of-place bitwise_*_tile signatures name PaddingAgnostic and TensorShape.
#include "sfpu/padding.h"
#include "tensor_shape.h"
#ifdef TRISC_MATH
#include "sfpu/macro/unary_bitwise.h"
#endif
#endif

namespace ckernel {

// clang-format off
/**
 * Performs an element-wise bitwise AND between each element of a tile in the DST register at index idst and an
 * immediate scalar param0: y = x & param0. The input must be of integer data type: Int32, UInt32, or UInt16. Output
 * overwrites the input tile in DST. The DST register buffer must be in acquired state via *acquire_dst* call. This
 * call is blocking and is only available on the compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | param0          | The scalar second operand of the bitwise operation                         | uint32_t |                                                       | True     |
 */
// clang-format on
template <DataFormat data_format>
ALWI void bitwise_and_tile(uint32_t idst, uint32_t param0) {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sfpu_unary_bitwise,
        (APPROX, sfpu::UnaryBitwiseOp::AND, data_format),
        idst,
        VectorMode::RC,
        param0));
#else
    MATH((llk::sfpu::UnaryBitwise::
              execute<llk::sfpu::UnaryBitwiseMode::And, data_format, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
                  idst, idst, param0)));
#endif
}

#ifndef ARCH_QUASAR
// clang-format off
/**
 * Performs an element-wise bitwise AND between each element of the region *shape* of the tile in the DST register at
 * index input and a scalar, and writes the result to the same region of the tile at index output: output = input &
 * scalar. The input must be of integer data type: Int32, UInt32, or UInt16. Out of place; pass the same index for
 * output and input to operate in place. The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 *
 * Return value: None
 *
 * | Param Type | Name        | Description                                               | Type            | Valid Range                                    | Required |
 * |------------|-------------|-----------------------------------------------------------|-----------------|------------------------------------------------|----------|
 * | Template   | shape       | Region of the tiles to process                            | TensorShape     | At most 2x2 faces of at most 16x16             | True     |
 * | Template   | data_format | The format DST holds                                      | DataFormat      | Int32, UInt32 or UInt16                        | True     |
 * | Template   | padding     | Whether the call may compute on lanes outside *shape*     | PaddingAgnostic | Yes (default) or No                            | False    |
 * | Function   | output      | The index of the tile in DST REG the result is written to | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | input       | The index of the tile in DST REG that is read             | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | scalar      | The scalar second operand of the bitwise operation        | uint32_t        | Any                                            | True     |
 */
// clang-format on
template <
    TensorShape shape,
    DataFormat data_format,
    llk::sfpu::PaddingAgnostic padding = llk::sfpu::PaddingAgnostic::Yes>
ALWI void bitwise_and_tile(uint32_t output, uint32_t input, uint32_t scalar) {
    MATH(
        (llk::sfpu::UnaryBitwise::execute<llk::sfpu::UnaryBitwiseMode::And, data_format, DST_SYNC_MODE, shape, padding>(
            output, input, scalar)));
}
#endif

// clang-format off
/**
 * Performs an element-wise bitwise OR between each element of a tile in the DST register at index idst and an
 * immediate scalar param0: y = x | param0. The input must be of integer data type: Int32, UInt32, or UInt16. Output
 * overwrites the input tile in DST. The DST register buffer must be in acquired state via *acquire_dst* call. This
 * call is blocking and is only available on the compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | param0          | The scalar second operand of the bitwise operation                         | uint32_t |                                                       | True     |
 */
// clang-format on
template <DataFormat data_format>
ALWI void bitwise_or_tile(uint32_t idst, uint32_t param0) {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sfpu_unary_bitwise,
        (APPROX, sfpu::UnaryBitwiseOp::OR, data_format),
        idst,
        VectorMode::RC,
        param0));
#else
    MATH((llk::sfpu::UnaryBitwise::
              execute<llk::sfpu::UnaryBitwiseMode::Or, data_format, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
                  idst, idst, param0)));
#endif
}

#ifndef ARCH_QUASAR
// clang-format off
/**
 * Performs an element-wise bitwise OR between each element of the region *shape* of the tile in the DST register at
 * index input and a scalar, and writes the result to the same region of the tile at index output: output = input |
 * scalar. The input must be of integer data type: Int32, UInt32, or UInt16. Out of place; pass the same index for
 * output and input to operate in place. The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 *
 * Return value: None
 *
 * | Param Type | Name        | Description                                               | Type            | Valid Range                                    | Required |
 * |------------|-------------|-----------------------------------------------------------|-----------------|------------------------------------------------|----------|
 * | Template   | shape       | Region of the tiles to process                            | TensorShape     | At most 2x2 faces of at most 16x16             | True     |
 * | Template   | data_format | The format DST holds                                      | DataFormat      | Int32, UInt32 or UInt16                        | True     |
 * | Template   | padding     | Whether the call may compute on lanes outside *shape*     | PaddingAgnostic | Yes (default) or No                            | False    |
 * | Function   | output      | The index of the tile in DST REG the result is written to | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | input       | The index of the tile in DST REG that is read             | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | scalar      | The scalar second operand of the bitwise operation        | uint32_t        | Any                                            | True     |
 */
// clang-format on
template <
    TensorShape shape,
    DataFormat data_format,
    llk::sfpu::PaddingAgnostic padding = llk::sfpu::PaddingAgnostic::Yes>
ALWI void bitwise_or_tile(uint32_t output, uint32_t input, uint32_t scalar) {
    MATH((llk::sfpu::UnaryBitwise::execute<llk::sfpu::UnaryBitwiseMode::Or, data_format, DST_SYNC_MODE, shape, padding>(
        output, input, scalar)));
}
#endif

// clang-format off
/**
 * Performs an element-wise bitwise XOR between each element of a tile in the DST register at index idst and an
 * immediate scalar param0: y = x ^ param0. The input must be of integer data type: Int32, UInt32, or UInt16. Output
 * overwrites the input tile in DST. The DST register buffer must be in acquired state via *acquire_dst* call. This
 * call is blocking and is only available on the compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | param0          | The scalar second operand of the bitwise operation                         | uint32_t |                                                       | True     |
 */
// clang-format on
template <DataFormat data_format>
ALWI void bitwise_xor_tile(uint32_t idst, uint32_t param0) {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sfpu_unary_bitwise,
        (APPROX, sfpu::UnaryBitwiseOp::XOR, data_format),
        idst,
        VectorMode::RC,
        param0));
#else
    MATH((llk::sfpu::UnaryBitwise::
              execute<llk::sfpu::UnaryBitwiseMode::Xor, data_format, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
                  idst, idst, param0)));
#endif
}

#ifndef ARCH_QUASAR
// clang-format off
/**
 * Performs an element-wise bitwise XOR between each element of the region *shape* of the tile in the DST register at
 * index input and a scalar, and writes the result to the same region of the tile at index output: output = input ^
 * scalar. The input must be of integer data type: Int32, UInt32, or UInt16. Out of place; pass the same index for
 * output and input to operate in place. The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 *
 * Return value: None
 *
 * | Param Type | Name        | Description                                               | Type            | Valid Range                                    | Required |
 * |------------|-------------|-----------------------------------------------------------|-----------------|------------------------------------------------|----------|
 * | Template   | shape       | Region of the tiles to process                            | TensorShape     | At most 2x2 faces of at most 16x16             | True     |
 * | Template   | data_format | The format DST holds                                      | DataFormat      | Int32, UInt32 or UInt16                        | True     |
 * | Template   | padding     | Whether the call may compute on lanes outside *shape*     | PaddingAgnostic | Yes (default) or No                            | False    |
 * | Function   | output      | The index of the tile in DST REG the result is written to | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | input       | The index of the tile in DST REG that is read             | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | scalar      | The scalar second operand of the bitwise operation        | uint32_t        | Any                                            | True     |
 */
// clang-format on
template <
    TensorShape shape,
    DataFormat data_format,
    llk::sfpu::PaddingAgnostic padding = llk::sfpu::PaddingAgnostic::Yes>
ALWI void bitwise_xor_tile(uint32_t output, uint32_t input, uint32_t scalar) {
    MATH(
        (llk::sfpu::UnaryBitwise::execute<llk::sfpu::UnaryBitwiseMode::Xor, data_format, DST_SYNC_MODE, shape, padding>(
            output, input, scalar)));
}
#endif

/**
 * Please refer to documentation for any_init.
 */
ALWI void bitwise_and_tile_init() {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_INIT(bitwise_and));
#else
    MATH((llk::sfpu::UnaryBitwise::init()));
#endif
}

/**
 * Please refer to documentation for any_init.
 */
ALWI void bitwise_or_tile_init() {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_INIT(bitwise_or));
#else
    MATH((llk::sfpu::UnaryBitwise::init()));
#endif
}

/**
 * Please refer to documentation for any_init.
 */
ALWI void bitwise_xor_tile_init() {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_INIT(bitwise_xor));
#else
    MATH((llk::sfpu::UnaryBitwise::init()));
#endif
}

}  // namespace ckernel

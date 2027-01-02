// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/common_globals.h"
#ifdef TRISC_MATH
#include "ckernel_sfpu_comp.h"
#include "ckernel_sfpu_unary_comp.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif
#ifndef ARCH_QUASAR
// Every TRISC: the out-of-place *z_tile signatures name PaddingAgnostic and TensorShape.
#include "sfpu/padding.h"
#include "tensor_shape.h"
#ifdef TRISC_MATH
#include "sfpu/macro/compare_zero.h"
#endif
#endif

namespace ckernel {

// unary ne : if x != value --> 1.0, else 0.0
// clang-format off
/**
 * Performs element-wise computation of:  result = 1.0 if x!=value , where x is each element of a tile
 * in DST register at index tile_index. The value is provided as const param0 The DST register buffer must be in
 * acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | param0          | The value to be compared with the input tensor                             | uint32_t |                                                       | True     |
 */
// clang-format on
ALWI void unary_ne_tile(uint32_t idst, uint32_t param0) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_unary_ne, (APPROX, 8 /*ITERATIONS*/), idst, VectorMode::RC, param0));
}

/**
 * Please refer to documentation for any_init.
 */
ALWI void unary_ne_tile_init() { MATH(SFPU_UNARY_INIT(unary_ne)); }

// unary ne : if x != value --> 1, else 0
// clang-format off
/**
 * Performs element-wise computation of:  result = 1 if x!=value , where x is each element of a tile
 * in DST register at index tile_index. The value is provided as const param0 The DST register buffer must be in
 * acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | param0          | The value to be compared with the input tensor                             | uint32_t |                                                       | True     |
 */
// clang-format on
ALWI void unary_ne_tile_int32(uint32_t idst, uint32_t param0) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_comp_unary_int,
        (APPROX, SfpuType::unary_ne, 8 /*ITERATIONS*/),
        idst,
        VectorMode::RC,
        param0));
}

// unary eq : if x == value --> 1.0, else 0.0
// clang-format off
/**
 * Performs element-wise computation of:  result = 1.0 if x==value , where x is each element of a tile
 * in DST register at index tile_index. The value is provided as const param0 The DST register buffer must be in
 * acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | param0          | The value to be compared with the input tensor                             | uint32_t |                                                       | True     |
 */
// clang-format on
ALWI void unary_eq_tile(uint32_t idst, uint32_t param0) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_unary_eq, (APPROX, 8 /*ITERATIONS*/), idst, VectorMode::RC, param0));
}

/**
 * Please refer to documentation for any_init.
 */
ALWI void unary_eq_tile_init() { MATH(SFPU_UNARY_INIT(unary_eq)); }

// unary eq : if x == value --> 1, else 0
// clang-format off
/**
 * Performs element-wise computation of:  result = 1 if x==value , where x is each element of a tile
 * in DST register at index tile_index. The value is provided as const param0 The DST register buffer must be in
 * acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | param0          | The value to be compared with the input tensor                             | uint32_t |                                                       | True     |
 */
// clang-format on
ALWI void unary_eq_tile_int32(uint32_t idst, uint32_t param0) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_comp_unary_int,
        (APPROX, SfpuType::unary_eq, 8 /*ITERATIONS*/),
        idst,
        VectorMode::RC,
        param0));
}

// unary gt : if x > value --> 1.0, else 0.0
// clang-format off
/**
 * Performs element-wise computation of:  result = 1 if x > value , where x is each element of a tile
 * in DST register at index tile_index. The value is provided as const param0 The DST register buffer must be in
 * acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | param0          | The value to be compared with the input tensor                             | uint32_t |                                                       | True     |
 */
// clang-format on
ALWI void unary_gt_tile(uint32_t idst, uint32_t param0) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_unary_gt, (APPROX, 8 /*ITERATIONS*/), idst, VectorMode::RC, param0));
}

/**
 * Please refer to documentation for any_init.
 */
ALWI void unary_gt_tile_init() { MATH(SFPU_UNARY_INIT(unary_gt)); }

// unary gt : if x > value --> 1, else 0
// clang-format off
/**
 * Performs element-wise computation of:  result = 1 if x>value , where x is each element of a tile
 * in DST register at index tile_index. The value is provided as const param0 The DST register buffer must be in
 * acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | param0          | The value to be compared with the input tensor                             | uint32_t |                                                       | True     |
 */
// clang-format on
ALWI void unary_gt_tile_int32(uint32_t idst, uint32_t param0) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        _calculate_comp_unary_int_,
        (APPROX, SfpuType::unary_gt, 8 /*ITERATIONS*/),
        idst,
        VectorMode::RC,
        param0));
}

// unary ge : if x >= value --> 1.0, else 0.0
// clang-format off
/**
 * Performs element-wise computation of:  result = 1 if x >= value , where x is each element of a tile
 * in DST register at index tile_index. The value is provided as const param0 The DST register buffer must be in
 * acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | param0          | The value to be compared with the input tensor                             | uint32_t |                                                       | True     |
 */
// clang-format on
ALWI void unary_ge_tile(uint32_t idst, uint32_t param0) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_unary_ge, (APPROX, 8 /*ITERATIONS*/), idst, VectorMode::RC, param0));
}

/**
 * Please refer to documentation for any_init.
 */
ALWI void unary_ge_tile_init() { MATH(SFPU_UNARY_INIT(unary_ge)); }

// unary ge : if x >= value --> 1, else 0
// clang-format off
/**
 * Performs element-wise computation of:  result = 1 if x>value , where x is each element of a tile
 * in DST register at index tile_index. The value is provided as const param0 The DST register buffer must be in
 * acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | param0          | The value to be compared with the input tensor                             | uint32_t |                                                       | True     |
 */
// clang-format on
ALWI void unary_ge_tile_int32(uint32_t idst, uint32_t param0) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        _calculate_comp_unary_int_,
        (APPROX, SfpuType::unary_ge, 8 /*ITERATIONS*/),
        idst,
        VectorMode::RC,
        param0));
}

// unary lt : if x < value --> 1.0, else 0.0
// clang-format off
/**
 * Performs element-wise computation of:  result = 1 if x < value , where x is each element of a tile
 * in DST register at index tile_index. The value is provided as const param0 The DST register buffer must be in
 * acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | param0          | The value to be compared with the input tensor                             | uint32_t |                                                       | True     |
 */
// clang-format on
ALWI void unary_lt_tile(uint32_t idst, uint32_t param0) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_unary_lt, (APPROX, 8 /*ITERATIONS*/), idst, VectorMode::RC, param0));
}

// unary lt : if x < value --> 1, else 0
// clang-format off
/**
 * Performs element-wise computation of:  result = 1 if x<value , where x is each element of a tile
 * in DST register at index tile_index. The value is provided as const param0 The DST register buffer must be in
 * acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | param0          | The value to be compared with the input tensor                             | uint32_t |                                                       | True     |
 */
// clang-format on
ALWI void unary_lt_tile_int32(uint32_t idst, uint32_t param0) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        _calculate_comp_unary_int_,
        (APPROX, SfpuType::unary_lt, 8 /*ITERATIONS*/),
        idst,
        VectorMode::RC,
        param0));
}

/**
 * Please refer to documentation for any_init.
 */
ALWI void unary_lt_tile_init() { MATH(SFPU_UNARY_INIT(unary_lt)); }

// unary le : if x <= value --> 1.0, else 0.0
// clang-format off
/**
 * Performs element-wise computation of:  result = 1 if x <= value , where x is each element of a tile
 * in DST register at index tile_index. The value is provided as const param0 The DST register buffer must be in
 * acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | param0          | The value to be compared with the input tensor                             | uint32_t |                                                       | True     |
 */
// clang-format on
ALWI void unary_le_tile(uint32_t idst, uint32_t param0) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_unary_le, (APPROX, 8 /*ITERATIONS*/), idst, VectorMode::RC, param0));
}

// unary le : if x <= value --> 1, else 0
// clang-format off
/**
 * Performs element-wise computation of:  result = 1 if x<value , where x is each element of a tile
 * in DST register at index tile_index. The value is provided as const param0 The DST register buffer must be in
 * acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | param0          | The value to be compared with the input tensor                             | uint32_t |                                                       | True     |
 */
// clang-format on
ALWI void unary_le_tile_int32(uint32_t idst, uint32_t param0) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        _calculate_comp_unary_int_,
        (APPROX, SfpuType::unary_le, 8 /*ITERATIONS*/),
        idst,
        VectorMode::RC,
        param0));
}

/**
 * Please refer to documentation for any_init.
 */
ALWI void unary_le_tile_init() { MATH(SFPU_UNARY_INIT(unary_le)); }

#ifndef ARCH_QUASAR
namespace detail {
// The float format Dest holds for the *z_tile entries that take no format.
constexpr DataFormat zero_comp_float_format = DST_ACCUM_MODE ? DataFormat::Float32 : DataFormat::Float16_b;
}  // namespace detail
#endif

// clang-format off
/**
 * Will store in the output of the compute core True if each element is greater than zero.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument       | Description                                                                | Type     | Valid Range                                           | Required |
 * |----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst           | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void gtz_tile(uint32_t idst) {
#ifndef ARCH_QUASAR
    MATH((llk::sfpu::CompareZero::execute<
          llk::sfpu::CompareZeroMode::Gt,
          detail::zero_comp_float_format,
          DST_SYNC_MODE,
          DEFAULT_TENSOR_SHAPE>(idst, idst)));
#else
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_zero_comp,
        (APPROX, DataFormat::Float32, SfpuType::greater_than_zero, SFPU_ITERATIONS),
        idst,
        VectorMode::RC));
#endif
}

#ifndef ARCH_QUASAR
// clang-format off
/**
 * Performs element-wise computation of output = input > 0 ? 1 : 0 on the region *shape* of the tiles in DST register.
 * Out of place; pass the same index for output and input to operate in place.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 *
 * Return value: None
 *
 * | Param Type | Name    | Description                                                         | Type            | Valid Range                                                    | Required |
 * |------------|---------|---------------------------------------------------------------------|-----------------|----------------------------------------------------------------|----------|
 * | Template   | shape   | Region of the tiles to process                                      | TensorShape     | At most 2x2 faces of at most 16x16                             | True     |
 * | Template   | format  | Data format of the tiles; float formats are read from DST as floats | DataFormat      | Float32, Float16_b, Bfp8_b, Bfp4_b or Int32                    | True     |
 * | Template   | padding | Whether the call may compute on lanes outside *shape*               | PaddingAgnostic | Yes (default) or No                                            | False    |
 * | Function   | output  | The index of the tile in DST REG the result is written to           | uint32_t        | Must be less than the acquired size of DST REG                 | True     |
 * | Function   | input   | The index of the tile in DST REG that is read                       | uint32_t        | Must be less than the acquired size of DST REG                 | True     |
 */
// clang-format on
template <TensorShape shape, DataFormat format, llk::sfpu::PaddingAgnostic padding = llk::sfpu::PaddingAgnostic::Yes>
ALWI void gtz_tile(uint32_t output, uint32_t input) {
    MATH((llk::sfpu::CompareZero::execute<llk::sfpu::CompareZeroMode::Gt, format, DST_SYNC_MODE, shape, padding>(
        output, input)));
}
#endif

/**
 * Please refer to documentation for any_init.
 */
ALWI void gtz_tile_init() {
#ifndef ARCH_QUASAR
    MATH((llk::sfpu::CompareZero::init()));
#else
    MATH(SFPU_UNARY_INIT(greater_than_zero, sfpu::init_zero_comp));
#endif
}

// clang-format off
/**
 * Will store in the output of the compute core True if each element is not equal to zero.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument       | Description                                                                | Type     | Valid Range                                           | Required |
 * |----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst           | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void nez_tile(uint32_t idst) {
#ifndef ARCH_QUASAR
    MATH((llk::sfpu::CompareZero::execute<
          llk::sfpu::CompareZeroMode::Ne,
          detail::zero_comp_float_format,
          DST_SYNC_MODE,
          DEFAULT_TENSOR_SHAPE>(idst, idst)));
#else
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_zero_comp,
        (APPROX, DataFormat::Float32, SfpuType::not_equal_zero, SFPU_ITERATIONS),
        idst,
        VectorMode::RC));
#endif
}

#ifndef ARCH_QUASAR
// clang-format off
/**
 * Performs element-wise computation of output = input != 0 ? 1 : 0 on the region *shape* of the tiles in DST register.
 * Out of place; pass the same index for output and input to operate in place.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 *
 * Return value: None
 *
 * | Param Type | Name    | Description                                                         | Type            | Valid Range                                                    | Required |
 * |------------|---------|---------------------------------------------------------------------|-----------------|----------------------------------------------------------------|----------|
 * | Template   | shape   | Region of the tiles to process                                      | TensorShape     | At most 2x2 faces of at most 16x16                             | True     |
 * | Template   | format  | Data format of the tiles; float formats are read from DST as floats | DataFormat      | Float32, Float16_b, Bfp8_b, Bfp4_b, Int32, UInt32 or UInt16    | True     |
 * | Template   | padding | Whether the call may compute on lanes outside *shape*               | PaddingAgnostic | Yes (default) or No                                            | False    |
 * | Function   | output  | The index of the tile in DST REG the result is written to           | uint32_t        | Must be less than the acquired size of DST REG                 | True     |
 * | Function   | input   | The index of the tile in DST REG that is read                       | uint32_t        | Must be less than the acquired size of DST REG                 | True     |
 */
// clang-format on
template <TensorShape shape, DataFormat format, llk::sfpu::PaddingAgnostic padding = llk::sfpu::PaddingAgnostic::Yes>
ALWI void nez_tile(uint32_t output, uint32_t input) {
    MATH((llk::sfpu::CompareZero::execute<llk::sfpu::CompareZeroMode::Ne, format, DST_SYNC_MODE, shape, padding>(
        output, input)));
}
#endif

/**
 * Please refer to documentation for any_init.
 */
ALWI void nez_tile_init() {
#ifndef ARCH_QUASAR
    MATH((llk::sfpu::CompareZero::init()));
#else
    MATH(SFPU_UNARY_INIT(not_equal_zero, sfpu::init_zero_comp));
#endif
}

// clang-format off
/**
 * Will store in the output of the compute core True if each element is greater than or equal to zero.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument       | Description                                                                | Type     | Valid Range                                           | Required |
 * |----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst           | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void gez_tile(uint32_t idst) {
#ifndef ARCH_QUASAR
    MATH((llk::sfpu::CompareZero::execute<
          llk::sfpu::CompareZeroMode::Ge,
          detail::zero_comp_float_format,
          DST_SYNC_MODE,
          DEFAULT_TENSOR_SHAPE>(idst, idst)));
#else
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_zero_comp,
        (APPROX, DataFormat::Float32, SfpuType::greater_than_equal_zero, SFPU_ITERATIONS),
        idst,
        VectorMode::RC));
#endif
}

#ifndef ARCH_QUASAR
// clang-format off
/**
 * Performs element-wise computation of output = input >= 0 ? 1 : 0 on the region *shape* of the tiles in DST register.
 * Out of place; pass the same index for output and input to operate in place.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 *
 * Return value: None
 *
 * | Param Type | Name    | Description                                                         | Type            | Valid Range                                                    | Required |
 * |------------|---------|---------------------------------------------------------------------|-----------------|----------------------------------------------------------------|----------|
 * | Template   | shape   | Region of the tiles to process                                      | TensorShape     | At most 2x2 faces of at most 16x16                             | True     |
 * | Template   | format  | Data format of the tiles; float formats are read from DST as floats | DataFormat      | Float32, Float16_b, Bfp8_b, Bfp4_b or Int32                    | True     |
 * | Template   | padding | Whether the call may compute on lanes outside *shape*               | PaddingAgnostic | Yes (default) or No                                            | False    |
 * | Function   | output  | The index of the tile in DST REG the result is written to           | uint32_t        | Must be less than the acquired size of DST REG                 | True     |
 * | Function   | input   | The index of the tile in DST REG that is read                       | uint32_t        | Must be less than the acquired size of DST REG                 | True     |
 */
// clang-format on
template <TensorShape shape, DataFormat format, llk::sfpu::PaddingAgnostic padding = llk::sfpu::PaddingAgnostic::Yes>
ALWI void gez_tile(uint32_t output, uint32_t input) {
    MATH((llk::sfpu::CompareZero::execute<llk::sfpu::CompareZeroMode::Ge, format, DST_SYNC_MODE, shape, padding>(
        output, input)));
}
#endif

/**
 * Please refer to documentation for any_init.
 */
ALWI void gez_tile_init() {
#ifndef ARCH_QUASAR
    MATH((llk::sfpu::CompareZero::init()));
#else
    MATH(SFPU_UNARY_INIT(greater_than_equal_zero, sfpu::init_zero_comp));
#endif
}

// clang-format off
/**
 * Will store in the output of the compute core True if each element of a tile is less than zero.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument       | Description                                                                | Type     | Valid Range                                           | Required |
 * |----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst           | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void ltz_tile(uint32_t idst) {
#ifndef ARCH_QUASAR
    MATH((llk::sfpu::CompareZero::execute<
          llk::sfpu::CompareZeroMode::Lt,
          detail::zero_comp_float_format,
          DST_SYNC_MODE,
          DEFAULT_TENSOR_SHAPE>(idst, idst)));
#else
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_zero_comp,
        (APPROX, DataFormat::Float32, SfpuType::less_than_zero, SFPU_ITERATIONS),
        idst,
        VectorMode::RC));
#endif
}

#ifndef ARCH_QUASAR
// clang-format off
/**
 * Performs element-wise computation of output = input < 0 ? 1 : 0 on the region *shape* of the tiles in DST register.
 * Out of place; pass the same index for output and input to operate in place.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 *
 * Return value: None
 *
 * | Param Type | Name    | Description                                                         | Type            | Valid Range                                                    | Required |
 * |------------|---------|---------------------------------------------------------------------|-----------------|----------------------------------------------------------------|----------|
 * | Template   | shape   | Region of the tiles to process                                      | TensorShape     | At most 2x2 faces of at most 16x16                             | True     |
 * | Template   | format  | Data format of the tiles; float formats are read from DST as floats | DataFormat      | Float32, Float16_b, Bfp8_b, Bfp4_b or Int32                    | True     |
 * | Template   | padding | Whether the call may compute on lanes outside *shape*               | PaddingAgnostic | Yes (default) or No                                            | False    |
 * | Function   | output  | The index of the tile in DST REG the result is written to           | uint32_t        | Must be less than the acquired size of DST REG                 | True     |
 * | Function   | input   | The index of the tile in DST REG that is read                       | uint32_t        | Must be less than the acquired size of DST REG                 | True     |
 */
// clang-format on
template <TensorShape shape, DataFormat format, llk::sfpu::PaddingAgnostic padding = llk::sfpu::PaddingAgnostic::Yes>
ALWI void ltz_tile(uint32_t output, uint32_t input) {
    MATH((llk::sfpu::CompareZero::execute<llk::sfpu::CompareZeroMode::Lt, format, DST_SYNC_MODE, shape, padding>(
        output, input)));
}
#endif

/**
 * Please refer to documentation for any_init.
 */
ALWI void ltz_tile_init() {
#ifndef ARCH_QUASAR
    MATH((llk::sfpu::CompareZero::init()));
#else
    MATH(SFPU_UNARY_INIT(less_than_zero, sfpu::init_zero_comp));
#endif
}

// clang-format off
/**
 * Will store in the output of the compute core True if each element of a tile is equal to zero.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument       | Description                                                                | Type     | Valid Range                                           | Required |
 * |----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst           | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void eqz_tile(uint32_t idst) {
#ifndef ARCH_QUASAR
    MATH((llk::sfpu::CompareZero::execute<
          llk::sfpu::CompareZeroMode::Eq,
          detail::zero_comp_float_format,
          DST_SYNC_MODE,
          DEFAULT_TENSOR_SHAPE>(idst, idst)));
#else
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_zero_comp,
        (APPROX, DataFormat::Float32, SfpuType::equal_zero, SFPU_ITERATIONS),
        idst,
        VectorMode::RC));
#endif
}

#ifndef ARCH_QUASAR
// clang-format off
/**
 * Performs element-wise computation of output = input == 0 ? 1 : 0 on the region *shape* of the tiles in DST register.
 * Out of place; pass the same index for output and input to operate in place.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 *
 * Return value: None
 *
 * | Param Type | Name    | Description                                                         | Type            | Valid Range                                                    | Required |
 * |------------|---------|---------------------------------------------------------------------|-----------------|----------------------------------------------------------------|----------|
 * | Template   | shape   | Region of the tiles to process                                      | TensorShape     | At most 2x2 faces of at most 16x16                             | True     |
 * | Template   | format  | Data format of the tiles; float formats are read from DST as floats | DataFormat      | Float32, Float16_b, Bfp8_b, Bfp4_b, Int32, UInt32 or UInt16    | True     |
 * | Template   | padding | Whether the call may compute on lanes outside *shape*               | PaddingAgnostic | Yes (default) or No                                            | False    |
 * | Function   | output  | The index of the tile in DST REG the result is written to           | uint32_t        | Must be less than the acquired size of DST REG                 | True     |
 * | Function   | input   | The index of the tile in DST REG that is read                       | uint32_t        | Must be less than the acquired size of DST REG                 | True     |
 */
// clang-format on
template <TensorShape shape, DataFormat format, llk::sfpu::PaddingAgnostic padding = llk::sfpu::PaddingAgnostic::Yes>
ALWI void eqz_tile(uint32_t output, uint32_t input) {
    MATH((llk::sfpu::CompareZero::execute<llk::sfpu::CompareZeroMode::Eq, format, DST_SYNC_MODE, shape, padding>(
        output, input)));
}
#endif

/**
 * Please refer to documentation for any_init.
 */
ALWI void eqz_tile_init() {
#ifndef ARCH_QUASAR
    MATH((llk::sfpu::CompareZero::init()));
#else
    MATH(SFPU_UNARY_INIT(equal_zero, sfpu::init_zero_comp));
#endif
}

// clang-format off
/**
 * Will store in the output of the compute core True if each element is less than or equal to zero.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument       | Description                                                                | Type     | Valid Range                                           | Required |
 * |----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst           | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void lez_tile(uint32_t idst) {
#ifndef ARCH_QUASAR
    MATH((llk::sfpu::CompareZero::execute<
          llk::sfpu::CompareZeroMode::Le,
          detail::zero_comp_float_format,
          DST_SYNC_MODE,
          DEFAULT_TENSOR_SHAPE>(idst, idst)));
#else
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_zero_comp,
        (APPROX, DataFormat::Float32, SfpuType::less_than_equal_zero, SFPU_ITERATIONS),
        idst,
        VectorMode::RC));
#endif
}

#ifndef ARCH_QUASAR
// clang-format off
/**
 * Performs element-wise computation of output = input <= 0 ? 1 : 0 on the region *shape* of the tiles in DST register.
 * Out of place; pass the same index for output and input to operate in place.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 *
 * Return value: None
 *
 * | Param Type | Name    | Description                                                         | Type            | Valid Range                                                    | Required |
 * |------------|---------|---------------------------------------------------------------------|-----------------|----------------------------------------------------------------|----------|
 * | Template   | shape   | Region of the tiles to process                                      | TensorShape     | At most 2x2 faces of at most 16x16                             | True     |
 * | Template   | format  | Data format of the tiles; float formats are read from DST as floats | DataFormat      | Float32, Float16_b, Bfp8_b, Bfp4_b or Int32                    | True     |
 * | Template   | padding | Whether the call may compute on lanes outside *shape*               | PaddingAgnostic | Yes (default) or No                                            | False    |
 * | Function   | output  | The index of the tile in DST REG the result is written to           | uint32_t        | Must be less than the acquired size of DST REG                 | True     |
 * | Function   | input   | The index of the tile in DST REG that is read                       | uint32_t        | Must be less than the acquired size of DST REG                 | True     |
 */
// clang-format on
template <TensorShape shape, DataFormat format, llk::sfpu::PaddingAgnostic padding = llk::sfpu::PaddingAgnostic::Yes>
ALWI void lez_tile(uint32_t output, uint32_t input) {
    MATH((llk::sfpu::CompareZero::execute<llk::sfpu::CompareZeroMode::Le, format, DST_SYNC_MODE, shape, padding>(
        output, input)));
}
#endif

/**
 * Please refer to documentation for any_init.
 */
ALWI void lez_tile_init() {
#ifndef ARCH_QUASAR
    MATH((llk::sfpu::CompareZero::init()));
#else
    MATH(SFPU_UNARY_INIT(less_than_equal_zero, sfpu::init_zero_comp));
#endif
}

// clang-format off
/**
 * Performs element-wise computation of:  result = 1 if x == value, else 0, where x is each UInt32 element of a tile
 * in DST register at index tile_index. Both x and value are compared as unsigned 32-bit integers. The value is
 * provided as const param0. The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | param0          | The unsigned value to be compared with the input tensor                    | uint32_t |                                                       | True     |
 */
// clang-format on
ALWI void unary_eq_tile_uint32(uint32_t idst, uint32_t param0) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_comp_unary_uint32,
        (APPROX, SfpuType::unary_eq, 8 /*ITERATIONS*/),
        idst,
        VectorMode::RC,
        param0));
}

// clang-format off
/**
 * Performs element-wise computation of:  result = 1 if x != value, else 0, where x is each UInt32 element of a tile
 * in DST register at index tile_index. Both x and value are compared as unsigned 32-bit integers. The value is
 * provided as const param0. The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | param0          | The unsigned value to be compared with the input tensor                    | uint32_t |                                                       | True     |
 */
// clang-format on
ALWI void unary_ne_tile_uint32(uint32_t idst, uint32_t param0) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_comp_unary_uint32,
        (APPROX, SfpuType::unary_ne, 8 /*ITERATIONS*/),
        idst,
        VectorMode::RC,
        param0));
}

// clang-format off
/**
 * Performs element-wise computation of:  result = 1 if x > value, else 0, where x is each UInt32 element of a tile
 * in DST register at index tile_index. Both x and value are compared as unsigned 32-bit integers. The value is
 * provided as const param0. The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | param0          | The unsigned value to be compared with the input tensor                    | uint32_t |                                                       | True     |
 */
// clang-format on
ALWI void unary_gt_tile_uint32(uint32_t idst, uint32_t param0) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_comp_unary_uint32,
        (APPROX, SfpuType::unary_gt, 8 /*ITERATIONS*/),
        idst,
        VectorMode::RC,
        param0));
}

// clang-format off
/**
 * Performs element-wise computation of:  result = 1 if x >= value, else 0, where x is each UInt32 element of a tile
 * in DST register at index tile_index. Both x and value are compared as unsigned 32-bit integers. The value is
 * provided as const param0. The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | param0          | The unsigned value to be compared with the input tensor                    | uint32_t |                                                       | True     |
 */
// clang-format on
ALWI void unary_ge_tile_uint32(uint32_t idst, uint32_t param0) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_comp_unary_uint32,
        (APPROX, SfpuType::unary_ge, 8 /*ITERATIONS*/),
        idst,
        VectorMode::RC,
        param0));
}

// clang-format off
/**
 * Performs element-wise computation of:  result = 1 if x < value, else 0, where x is each UInt32 element of a tile
 * in DST register at index tile_index. Both x and value are compared as unsigned 32-bit integers. The value is
 * provided as const param0. The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | param0          | The unsigned value to be compared with the input tensor                    | uint32_t |                                                       | True     |
 */
// clang-format on
ALWI void unary_lt_tile_uint32(uint32_t idst, uint32_t param0) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_comp_unary_uint32,
        (APPROX, SfpuType::unary_lt, 8 /*ITERATIONS*/),
        idst,
        VectorMode::RC,
        param0));
}

// clang-format off
/**
 * Performs element-wise computation of:  result = 1 if x <= value, else 0, where x is each UInt32 element of a tile
 * in DST register at index tile_index. Both x and value are compared as unsigned 32-bit integers. The value is
 * provided as const param0. The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | param0          | The unsigned value to be compared with the input tensor                    | uint32_t |                                                       | True     |
 */
// clang-format on
ALWI void unary_le_tile_uint32(uint32_t idst, uint32_t param0) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_comp_unary_uint32,
        (APPROX, SfpuType::unary_le, 8 /*ITERATIONS*/),
        idst,
        VectorMode::RC,
        param0));
}

// Integer comparison-to-zero variants. On Quasar only the Int32 ones exist (native Int32 reaches a 32-bit
// Dest through unpack-to-dest as two's complement); the UInt16 / UInt32 ones stay gated off there.
// clang-format off
/**
 * Will store in the output of the compute core True if each element is greater than zero.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument       | Description                                                                | Type     | Valid Range                                           | Required |
 * |----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst           | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void gtz_tile_int32(uint32_t idst) {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_comp_int,
        (APPROX, SfpuType::greater_than_zero),
        idst,
        VectorMode::RC));
#else
    MATH((llk::sfpu::CompareZero::
              execute<llk::sfpu::CompareZeroMode::Gt, DataFormat::Int32, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
                  idst, idst)));
#endif
}

// clang-format off
/**
 * Will store in the output of the compute core True if each element is not equal to zero.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument       | Description                                                                | Type     | Valid Range                                           | Required |
 * |----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst           | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void nez_tile_int32(uint32_t idst) {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_comp_int, (APPROX, SfpuType::not_equal_zero), idst, VectorMode::RC));
#else
    MATH((llk::sfpu::CompareZero::
              execute<llk::sfpu::CompareZeroMode::Ne, DataFormat::Int32, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
                  idst, idst)));
#endif
}

// clang-format off
/**
 * Will store in the output of the compute core True if each element is greater than or equal to zero.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument       | Description                                                                | Type     | Valid Range                                           | Required |
 * |----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst           | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void gez_tile_int32(uint32_t idst) {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_comp_int,
        (APPROX, SfpuType::greater_than_equal_zero),
        idst,
        VectorMode::RC));
#else
    MATH((llk::sfpu::CompareZero::
              execute<llk::sfpu::CompareZeroMode::Ge, DataFormat::Int32, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
                  idst, idst)));
#endif
}

// clang-format off
/**
 * Will store in the output of the compute core True if each element of a tile is less than zero.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument       | Description                                                                | Type     | Valid Range                                           | Required |
 * |----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst           | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void ltz_tile_int32(uint32_t idst) {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_comp_int, (APPROX, SfpuType::less_than_zero), idst, VectorMode::RC));
#else
    MATH((llk::sfpu::CompareZero::
              execute<llk::sfpu::CompareZeroMode::Lt, DataFormat::Int32, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
                  idst, idst)));
#endif
}

// clang-format off
/**
 * Will store in the output of the compute core True if each element of a tile is equal to zero.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument       | Description                                                                | Type     | Valid Range                                           | Required |
 * |----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst           | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void eqz_tile_int32(uint32_t idst) {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_comp_int, (APPROX, SfpuType::equal_zero), idst, VectorMode::RC));
#else
    MATH((llk::sfpu::CompareZero::
              execute<llk::sfpu::CompareZeroMode::Eq, DataFormat::Int32, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
                  idst, idst)));
#endif
}

#ifndef ARCH_QUASAR
// clang-format off
/**
 * Will store in the output of the compute core True if each element of a tile is equal to zero.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument       | Description                                                                | Type     | Valid Range                                           | Required |
 * |----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst           | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void eqz_tile_uint16(uint32_t idst) {
    MATH((llk::sfpu::CompareZero::
              execute<llk::sfpu::CompareZeroMode::Eq, DataFormat::UInt16, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
                  idst, idst)));
}

// clang-format off
/**
 * Will store in the output of the compute core True if each element of a tile is equal to zero.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument       | Description                                                                | Type     | Valid Range                                           | Required |
 * |----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst           | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void eqz_tile_uint32(uint32_t idst) {
    MATH((llk::sfpu::CompareZero::
              execute<llk::sfpu::CompareZeroMode::Eq, DataFormat::UInt32, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
                  idst, idst)));
}
#endif  // !ARCH_QUASAR

// clang-format off
/**
 * Will store in the output of the compute core True if each element is less than or equal to zero.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument       | Description                                                                | Type     | Valid Range                                           | Required |
 * |----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst           | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void lez_tile_int32(uint32_t idst) {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_comp_int,
        (APPROX, SfpuType::less_than_equal_zero),
        idst,
        VectorMode::RC));
#else
    MATH((llk::sfpu::CompareZero::
              execute<llk::sfpu::CompareZeroMode::Le, DataFormat::Int32, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
                  idst, idst)));
#endif
}

#ifndef ARCH_QUASAR
// clang-format off
/**
 * Will store in the output of the compute core True if each element is not equal to zero.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument       | Description                                                                | Type     | Valid Range                                           | Required |
 * |----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst           | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void nez_tile_uint16(uint32_t idst) {
    MATH((llk::sfpu::CompareZero::
              execute<llk::sfpu::CompareZeroMode::Ne, DataFormat::UInt16, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
                  idst, idst)));
}

// clang-format off
/**
 * Will store in the output of the compute core True if each element is not equal to zero.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument       | Description                                                                | Type     | Valid Range                                           | Required |
 * |----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst           | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void nez_tile_uint32(uint32_t idst) {
    MATH((llk::sfpu::CompareZero::
              execute<llk::sfpu::CompareZeroMode::Ne, DataFormat::UInt32, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
                  idst, idst)));
}
#endif  // !ARCH_QUASAR

}  // namespace ckernel

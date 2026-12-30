// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/common_globals.h"
#if defined(TRISC_MATH) || defined(TRISC_PACK)
#include "ckernel_sfpu_relu.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif
#ifndef ARCH_QUASAR
// Every TRISC: the out-of-place leaky_relu_tile signature names PaddingAgnostic and TensorShape.
#include "sfpu/padding.h"
#include "tensor_shape.h"
#ifdef TRISC_MATH
#include "sfpu/macro/prelu.h"
#endif
#endif

namespace ckernel {

ALWI void relu_tile_init() { MATH(SFPU_UNARY_INIT(relu_min)); }

// clang-format off
/**
 * Performs element-wise computation of relu(x) = (0 if x is negative else x) on each element of a tile
 * in DST register at index tile_index. The DST register buffer must be in
 * acquired state via *tile_regs_acquire* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument       | Description                                                                | Type     | Valid Range                                           | Required |
 * |----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | tile_index     | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void relu_tile(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        _relu_min_,
        (sfpi::vFloat /*VectorType*/, APPROX /*APPROXIMATION_MODE*/, 8 /*ITERATIONS*/, uint32_t /*T*/),
        idst,
        VectorMode::RC,
        0 /*threshold*/));
}

// clang-format off
/**
 * Performs element-wise computation of relu min (relu(min(x, lower_limit))) on each element of a tile
 * in DST register at index tile_index. The DST register buffer must be in
 * acquired state via *tile_regs_acquire* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument       | Description                                                                | Type     | Valid Range                                           | Required |
 * |----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | tile_index     | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | tile_index     | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | lower_limit    | Upper limit of relu_min                                                    | uint32_t | Greater than 0                                        | True     |
 */
// clang-format on
ALWI void relu_min_tile(uint32_t idst, uint32_t param0) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        _relu_min_,
        (sfpi::vFloat /*VectorType*/, APPROX /*APPROXIMATION_MODE*/, 8 /*ITERATIONS*/, uint32_t /*T*/),
        idst,
        VectorMode::RC,
        param0 /*threshold*/));
}

ALWI void relu_min_tile_init() { MATH(SFPU_UNARY_INIT(relu_min)); }

// clang-format off
/**
 * Performs element-wise computation of relu max (relu(max(x, upper_limit))) on each element of a tile
 * in DST register at index tile_index. The DST register buffer must be in
 * acquired state via *tile_regs_acquire* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument       | Description                                                                | Type     | Valid Range                                           | Required |
 * |----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | tile_index     | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | tile_index     | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | upper_limit    | Upper limit of relu_min                                                    | uint32_t | Greater than 0                                        | True     |
 */
// clang-format on
ALWI void relu_max_tile(uint32_t idst, uint32_t param0) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        _relu_max_,
        (sfpi::vFloat /*VectorType*/, APPROX /*APPROXIMATION_MODE*/, 8 /*ITERATIONS*/, uint32_t /*T*/),
        idst,
        VectorMode::RC,
        param0 /*threshold*/));
}

ALWI void relu_max_tile_init() { MATH(SFPU_UNARY_INIT(relu_max)); }

// clang-format off
/**
 * Performs element-wise computation of relu max (relu(min(x, param0))) on each element of an int32 tile
 * in DST register at index idst. The DST register buffer must be in
 * acquired state via *tile_regs_acquire* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument       | Description                                                                | Type     | Valid Range                                           | Required |
 * |----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst           | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | param0         | int32 bits of the upper limit                                              | uint32_t | Any                                                   | True     |
 */
// clang-format on
ALWI void relu_max_tile_int32(uint32_t idst, uint32_t param0) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        relu_clamp_int,
        (APPROX /*APPROXIMATION_MODE*/, false /*IS_LOWER_BOUND*/, 8 /*ITERATIONS*/),
        idst,
        VectorMode::RC,
        param0 /*threshold*/));
}

// clang-format off
/**
 * Performs element-wise computation of relu min (max(x, param0)) on each element of an int32 tile
 * in DST register at index idst. The DST register buffer must be in
 * acquired state via *tile_regs_acquire* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument       | Description                                                                | Type     | Valid Range                                           | Required |
 * |----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst           | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | param0         | int32 bits of the lower limit                                              | uint32_t | Any                                                   | True     |
 */
// clang-format on
ALWI void relu_min_tile_int32(uint32_t idst, uint32_t param0) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        relu_clamp_int,
        (APPROX /*APPROXIMATION_MODE*/, true /*IS_LOWER_BOUND*/, 8 /*ITERATIONS*/),
        idst,
        VectorMode::RC,
        param0 /*threshold*/));
}

// clang-format off
/**
 * Performs element-wise computation of relu(x) = (0 if x is negative else x) on each element of an int32 tile
 * in DST register at index idst. The DST register buffer must be in
 * acquired state via *tile_regs_acquire* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument       | Description                                                                | Type     | Valid Range                                           | Required |
 * |----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst           | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void relu_tile_int32(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        _relu_min_,
        (sfpi::vInt /*VectorType*/, APPROX /*APPROXIMATION_MODE*/, 8 /*ITERATIONS*/, uint32_t /*T*/),
        idst,
        VectorMode::RC,
        0 /*threshold*/));
}

// clang-format off
/**
 * Performs element-wise computation of leaky relu (relu(x) + slope*-relu(-x)) on each element of a tile
 * in DST register at index tile_index. The DST register buffer must be in
 * acquired state via *tile_regs_acquire* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument       | Description                                                                | Type     | Valid Range                                           | Required |
 * |----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | tile_index     | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | tile_index     | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | slope          | slope used in leaky relu - will reinterpret unsigned int to float          | uint32_t | Greater than 0                                        | True     |
 */
// clang-format on
ALWI void leaky_relu_tile(uint32_t idst, uint32_t slope = 0) {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_lrelu, (APPROX), idst, VectorMode::RC, slope));
#else
    MATH((llk::sfpu::Prelu::execute<DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(idst, idst, slope)));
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
ALWI void leaky_relu_tile(uint32_t output, uint32_t input, uint32_t slope) {
    MATH((llk::sfpu::Prelu::execute<DST_SYNC_MODE, shape, padding>(output, input, slope)));
}
#endif

ALWI void leaky_relu_tile_init() {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_INIT(lrelu));
#else
    MATH((llk::sfpu::Prelu::init()));
#endif
}

// Quasar has no pack-thread SFPU and no UInt32/UInt16 formats.
#ifndef ARCH_QUASAR
ALWI void relu_max_tile_pack(uint32_t idst, uint32_t param0) {
    PACK(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        _relu_max_,
        (sfpi::vFloat /*VectorType*/, APPROX /*APPROXIMATION_MODE*/, 8 /*ITERATIONS*/, uint32_t /*T*/),
        idst,
        VectorMode::RC,
        param0 /*threshold*/));
}

ALWI void relu_max_tile_uint32(uint32_t idst, uint32_t param0) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        relu_clamp_uint,
        (APPROX /*APPROXIMATION_MODE*/, false /*IS_LOWER_BOUND*/, DataFormat::UInt32, 8 /*ITERATIONS*/),
        idst,
        VectorMode::RC,
        param0 /*threshold*/));
}

ALWI void relu_max_tile_uint16(uint32_t idst, uint32_t param0) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        relu_clamp_uint,
        (APPROX /*APPROXIMATION_MODE*/, false /*IS_LOWER_BOUND*/, DataFormat::UInt16, 8 /*ITERATIONS*/),
        idst,
        VectorMode::RC,
        param0 /*threshold*/));
}

ALWI void relu_max_tile_init_pack() { PACK(SFPU_UNARY_INIT(relu_max)); }

ALWI void relu_min_tile_uint32(uint32_t idst, uint32_t param0) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        relu_clamp_uint,
        (APPROX /*APPROXIMATION_MODE*/, true /*IS_LOWER_BOUND*/, DataFormat::UInt32, 8 /*ITERATIONS*/),
        idst,
        VectorMode::RC,
        param0 /*threshold*/));
}

ALWI void relu_min_tile_uint16(uint32_t idst, uint32_t param0) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        relu_clamp_uint,
        (APPROX /*APPROXIMATION_MODE*/, true /*IS_LOWER_BOUND*/, DataFormat::UInt16, 8 /*ITERATIONS*/),
        idst,
        VectorMode::RC,
        param0 /*threshold*/));
}
#endif  // !ARCH_QUASAR
}  // namespace ckernel

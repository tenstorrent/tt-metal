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
// Every TRISC: the out-of-place signatures name PaddingAgnostic and TensorShape.
#include "sfpu/padding.h"
#include "tensor_shape.h"
#ifdef TRISC_MATH
#include "sfpu/macro/prelu.h"
#endif
#if defined(TRISC_MATH) || defined(TRISC_PACK)
#include "sfpu/macro/relu.h"
#endif
#endif

namespace ckernel {

ALWI void relu_tile_init() {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_INIT(relu_min));
#else
    MATH((llk::sfpu::Relu::init()));
#endif
}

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
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        _relu_min_,
        (sfpi::vFloat /*VectorType*/, APPROX /*APPROXIMATION_MODE*/, 8 /*ITERATIONS*/, uint32_t /*T*/),
        idst,
        VectorMode::RC,
        0 /*threshold*/));
#else
    MATH((llk::sfpu::Relu::execute<llk::sfpu::ReluMode::Min, DataFormat::Float32, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
        idst, idst, 0 /*threshold*/)));
#endif
}

#ifndef ARCH_QUASAR
// clang-format off
/**
 * Performs element-wise computation of output = max(input, 0) on the region *shape* of the tiles in DST register.
 * Out of place; pass the same index for output and input to operate in place.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 * Only available on Wormhole and Blackhole.
 *
 * Call relu_tile_init() before this function, and again after an op that changes the SFPU config or the DST counters.
 *
 * Return value: None
 *
 * | Param Type | Name      | Description                                               | Type            | Valid Range                                    | Required |
 * |------------|-----------|-----------------------------------------------------------|-----------------|------------------------------------------------|----------|
 * | Template   | shape     | Region of the tiles to process                            | TensorShape     | At most 2x2 faces of at most 16x16             | True     |
 * | Template   | padding   | Whether the call may compute on lanes outside *shape*     | PaddingAgnostic | Yes (default) or No                            | False    |
 * | Function   | output    | The index of the tile in DST REG the result is written to | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | input     | The index of the tile in DST REG that is read             | uint32_t        | Must be less than the acquired size of DST REG | True     |
 */
// clang-format on
template <TensorShape shape, llk::sfpu::PaddingAgnostic padding = llk::sfpu::PaddingAgnostic::Yes>
ALWI void relu_tile(uint32_t output, uint32_t input) {
    MATH((llk::sfpu::Relu::execute<llk::sfpu::ReluMode::Min, DataFormat::Float32, DST_SYNC_MODE, shape, padding>(
        output, input, 0 /*threshold*/)));
}
#endif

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
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        _relu_min_,
        (sfpi::vFloat /*VectorType*/, APPROX /*APPROXIMATION_MODE*/, 8 /*ITERATIONS*/, uint32_t /*T*/),
        idst,
        VectorMode::RC,
        param0 /*threshold*/));
#else
    MATH((llk::sfpu::Relu::execute<llk::sfpu::ReluMode::Min, DataFormat::Float32, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
        idst, idst, param0)));
#endif
}

#ifndef ARCH_QUASAR
// clang-format off
/**
 * Performs element-wise computation of output = max(input, threshold) on the region *shape* of the tiles in DST register.
 * Out of place; pass the same index for output and input to operate in place.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 * Only available on Wormhole and Blackhole.
 *
 * Call relu_min_tile_init() before this function, and again after an op that changes the SFPU config or the DST counters.
 *
 * Return value: None
 *
 * | Param Type | Name      | Description                                               | Type            | Valid Range                                    | Required |
 * |------------|-----------|-----------------------------------------------------------|-----------------|------------------------------------------------|----------|
 * | Template   | shape     | Region of the tiles to process                            | TensorShape     | At most 2x2 faces of at most 16x16             | True     |
 * | Template   | padding   | Whether the call may compute on lanes outside *shape*     | PaddingAgnostic | Yes (default) or No                            | False    |
 * | Function   | output    | The index of the tile in DST REG the result is written to | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | input     | The index of the tile in DST REG that is read             | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | threshold | fp32 bits of the lower bound                              | uint32_t        | Any                                            | True     |
 */
// clang-format on
template <TensorShape shape, llk::sfpu::PaddingAgnostic padding = llk::sfpu::PaddingAgnostic::Yes>
ALWI void relu_min_tile(uint32_t output, uint32_t input, uint32_t threshold) {
    MATH((llk::sfpu::Relu::execute<llk::sfpu::ReluMode::Min, DataFormat::Float32, DST_SYNC_MODE, shape, padding>(
        output, input, threshold)));
}
#endif

ALWI void relu_min_tile_init() {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_INIT(relu_min));
#else
    MATH((llk::sfpu::Relu::init()));
#endif
}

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
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        _relu_max_,
        (sfpi::vFloat /*VectorType*/, APPROX /*APPROXIMATION_MODE*/, 8 /*ITERATIONS*/, uint32_t /*T*/),
        idst,
        VectorMode::RC,
        param0 /*threshold*/));
#else
    MATH((llk::sfpu::Relu::execute<llk::sfpu::ReluMode::Max, DataFormat::Float32, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
        idst, idst, param0)));
#endif
}

#ifndef ARCH_QUASAR
// clang-format off
/**
 * Performs element-wise computation of output = max(min(input, threshold), 0) on the region *shape* of the tiles in DST register.
 * Out of place; pass the same index for output and input to operate in place.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 * Only available on Wormhole and Blackhole.
 *
 * Call relu_max_tile_init() before this function, and again after an op that changes the SFPU config or the DST counters.
 *
 * Return value: None
 *
 * | Param Type | Name      | Description                                               | Type            | Valid Range                                    | Required |
 * |------------|-----------|-----------------------------------------------------------|-----------------|------------------------------------------------|----------|
 * | Template   | shape     | Region of the tiles to process                            | TensorShape     | At most 2x2 faces of at most 16x16             | True     |
 * | Template   | padding   | Whether the call may compute on lanes outside *shape*     | PaddingAgnostic | Yes (default) or No                            | False    |
 * | Function   | output    | The index of the tile in DST REG the result is written to | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | input     | The index of the tile in DST REG that is read             | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | threshold | fp32 bits of the upper bound                              | uint32_t        | Any                                            | True     |
 */
// clang-format on
template <TensorShape shape, llk::sfpu::PaddingAgnostic padding = llk::sfpu::PaddingAgnostic::Yes>
ALWI void relu_max_tile(uint32_t output, uint32_t input, uint32_t threshold) {
    MATH((llk::sfpu::Relu::execute<llk::sfpu::ReluMode::Max, DataFormat::Float32, DST_SYNC_MODE, shape, padding>(
        output, input, threshold)));
}
#endif

ALWI void relu_max_tile_init() {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_INIT(relu_max));
#else
    MATH((llk::sfpu::Relu::init()));
#endif
}

ALWI void relu_max_tile_int32(uint32_t idst, uint32_t param0) {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        relu_clamp_int,
        (APPROX /*APPROXIMATION_MODE*/, false /*IS_LOWER_BOUND*/, 8 /*ITERATIONS*/),
        idst,
        VectorMode::RC,
        param0 /*threshold*/));
#else
    MATH((llk::sfpu::Relu::execute<llk::sfpu::ReluMode::Max, DataFormat::Int32, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
        idst, idst, param0)));
#endif
}

#ifndef ARCH_QUASAR
// clang-format off
/**
 * Performs element-wise computation of output = max(min(input, threshold), 0) on the region *shape* of the Int32 tiles in DST register.
 * Out of place; pass the same index for output and input to operate in place.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 * Only available on Wormhole and Blackhole.
 *
 * Call relu_max_tile_init() before this function, and again after an op that changes the SFPU config or the DST counters.
 *
 * Return value: None
 *
 * | Param Type | Name      | Description                                               | Type            | Valid Range                                    | Required |
 * |------------|-----------|-----------------------------------------------------------|-----------------|------------------------------------------------|----------|
 * | Template   | shape     | Region of the tiles to process                            | TensorShape     | At most 2x2 faces of at most 16x16             | True     |
 * | Template   | padding   | Whether the call may compute on lanes outside *shape*     | PaddingAgnostic | Yes (default) or No                            | False    |
 * | Function   | output    | The index of the tile in DST REG the result is written to | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | input     | The index of the tile in DST REG that is read             | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | threshold | Upper bound, as two's complement bits                     | uint32_t        | Any                                            | True     |
 */
// clang-format on
template <TensorShape shape, llk::sfpu::PaddingAgnostic padding = llk::sfpu::PaddingAgnostic::Yes>
ALWI void relu_max_tile_int32(uint32_t output, uint32_t input, uint32_t threshold) {
    MATH((llk::sfpu::Relu::execute<llk::sfpu::ReluMode::Max, DataFormat::Int32, DST_SYNC_MODE, shape, padding>(
        output, input, threshold)));
}
#endif

ALWI void relu_min_tile_int32(uint32_t idst, uint32_t param0) {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        relu_clamp_int,
        (APPROX /*APPROXIMATION_MODE*/, true /*IS_LOWER_BOUND*/, 8 /*ITERATIONS*/),
        idst,
        VectorMode::RC,
        param0 /*threshold*/));
#else
    MATH((llk::sfpu::Relu::execute<llk::sfpu::ReluMode::Min, DataFormat::Int32, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
        idst, idst, param0)));
#endif
}

#ifndef ARCH_QUASAR
// clang-format off
/**
 * Performs element-wise computation of output = max(input, threshold) on the region *shape* of the Int32 tiles in DST register.
 * Out of place; pass the same index for output and input to operate in place.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 * Only available on Wormhole and Blackhole.
 *
 * Call relu_min_tile_init() before this function, and again after an op that changes the SFPU config or the DST counters.
 *
 * Return value: None
 *
 * | Param Type | Name      | Description                                               | Type            | Valid Range                                    | Required |
 * |------------|-----------|-----------------------------------------------------------|-----------------|------------------------------------------------|----------|
 * | Template   | shape     | Region of the tiles to process                            | TensorShape     | At most 2x2 faces of at most 16x16             | True     |
 * | Template   | padding   | Whether the call may compute on lanes outside *shape*     | PaddingAgnostic | Yes (default) or No                            | False    |
 * | Function   | output    | The index of the tile in DST REG the result is written to | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | input     | The index of the tile in DST REG that is read             | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | threshold | Lower bound, as two's complement bits                     | uint32_t        | Any                                            | True     |
 */
// clang-format on
template <TensorShape shape, llk::sfpu::PaddingAgnostic padding = llk::sfpu::PaddingAgnostic::Yes>
ALWI void relu_min_tile_int32(uint32_t output, uint32_t input, uint32_t threshold) {
    MATH((llk::sfpu::Relu::execute<llk::sfpu::ReluMode::Min, DataFormat::Int32, DST_SYNC_MODE, shape, padding>(
        output, input, threshold)));
}
#endif

ALWI void relu_tile_int32(uint32_t idst) {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        _relu_min_,
        (sfpi::vInt /*VectorType*/, APPROX /*APPROXIMATION_MODE*/, 8 /*ITERATIONS*/, uint32_t /*T*/),
        idst,
        VectorMode::RC,
        0 /*threshold*/));
#else
    MATH((llk::sfpu::Relu::execute<llk::sfpu::ReluMode::Min, DataFormat::Int32, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
        idst, idst, 0 /*threshold*/)));
#endif
}

#ifndef ARCH_QUASAR
// clang-format off
/**
 * Performs element-wise computation of output = max(input, 0) on the region *shape* of the Int32 tiles in DST register.
 * Out of place; pass the same index for output and input to operate in place.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 * Only available on Wormhole and Blackhole.
 *
 * Call relu_tile_init() before this function, and again after an op that changes the SFPU config or the DST counters.
 *
 * Return value: None
 *
 * | Param Type | Name      | Description                                               | Type            | Valid Range                                    | Required |
 * |------------|-----------|-----------------------------------------------------------|-----------------|------------------------------------------------|----------|
 * | Template   | shape     | Region of the tiles to process                            | TensorShape     | At most 2x2 faces of at most 16x16             | True     |
 * | Template   | padding   | Whether the call may compute on lanes outside *shape*     | PaddingAgnostic | Yes (default) or No                            | False    |
 * | Function   | output    | The index of the tile in DST REG the result is written to | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | input     | The index of the tile in DST REG that is read             | uint32_t        | Must be less than the acquired size of DST REG | True     |
 */
// clang-format on
template <TensorShape shape, llk::sfpu::PaddingAgnostic padding = llk::sfpu::PaddingAgnostic::Yes>
ALWI void relu_tile_int32(uint32_t output, uint32_t input) {
    MATH((llk::sfpu::Relu::execute<llk::sfpu::ReluMode::Min, DataFormat::Int32, DST_SYNC_MODE, shape, padding>(
        output, input, 0 /*threshold*/)));
}
#endif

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
    PACK((llk::sfpu::Relu::execute<llk::sfpu::ReluMode::Max, DataFormat::Float32, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
        idst, idst, param0)));
}

ALWI void relu_max_tile_uint32(uint32_t idst, uint32_t param0) {
    MATH((llk::sfpu::Relu::execute<llk::sfpu::ReluMode::Max, DataFormat::UInt32, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
        idst, idst, param0)));
}

// clang-format off
/**
 * Performs element-wise computation of output = min(input, threshold) on the region *shape* of the UInt32 tiles in DST register.
 * Out of place; pass the same index for output and input to operate in place.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 * Only available on Wormhole and Blackhole.
 *
 * Call relu_max_tile_init() before this function, and again after an op that changes the SFPU config or the DST counters.
 *
 * Return value: None
 *
 * | Param Type | Name      | Description                                               | Type            | Valid Range                                    | Required |
 * |------------|-----------|-----------------------------------------------------------|-----------------|------------------------------------------------|----------|
 * | Template   | shape     | Region of the tiles to process                            | TensorShape     | At most 2x2 faces of at most 16x16             | True     |
 * | Template   | padding   | Whether the call may compute on lanes outside *shape*     | PaddingAgnostic | Yes (default) or No                            | False    |
 * | Function   | output    | The index of the tile in DST REG the result is written to | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | input     | The index of the tile in DST REG that is read             | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | threshold | Upper bound                                               | uint32_t        | Any                                            | True     |
 */
// clang-format on
template <TensorShape shape, llk::sfpu::PaddingAgnostic padding = llk::sfpu::PaddingAgnostic::Yes>
ALWI void relu_max_tile_uint32(uint32_t output, uint32_t input, uint32_t threshold) {
    MATH((llk::sfpu::Relu::execute<llk::sfpu::ReluMode::Max, DataFormat::UInt32, DST_SYNC_MODE, shape, padding>(
        output, input, threshold)));
}

ALWI void relu_max_tile_uint16(uint32_t idst, uint32_t param0) {
    MATH((llk::sfpu::Relu::execute<llk::sfpu::ReluMode::Max, DataFormat::UInt16, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
        idst, idst, param0)));
}

// clang-format off
/**
 * Performs element-wise computation of output = min(input, threshold) on the region *shape* of the UInt16 tiles in DST register.
 * Out of place; pass the same index for output and input to operate in place.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 * Only available on Wormhole and Blackhole.
 *
 * Call relu_max_tile_init() before this function, and again after an op that changes the SFPU config or the DST counters.
 *
 * Return value: None
 *
 * | Param Type | Name      | Description                                               | Type            | Valid Range                                    | Required |
 * |------------|-----------|-----------------------------------------------------------|-----------------|------------------------------------------------|----------|
 * | Template   | shape     | Region of the tiles to process                            | TensorShape     | At most 2x2 faces of at most 16x16             | True     |
 * | Template   | padding   | Whether the call may compute on lanes outside *shape*     | PaddingAgnostic | Yes (default) or No                            | False    |
 * | Function   | output    | The index of the tile in DST REG the result is written to | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | input     | The index of the tile in DST REG that is read             | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | threshold | Upper bound                                               | uint32_t        | 0 to 65535                                     | True     |
 */
// clang-format on
template <TensorShape shape, llk::sfpu::PaddingAgnostic padding = llk::sfpu::PaddingAgnostic::Yes>
ALWI void relu_max_tile_uint16(uint32_t output, uint32_t input, uint32_t threshold) {
    MATH((llk::sfpu::Relu::execute<llk::sfpu::ReluMode::Max, DataFormat::UInt16, DST_SYNC_MODE, shape, padding>(
        output, input, threshold)));
}

ALWI void relu_max_tile_init_pack() { PACK((llk::sfpu::Relu::init())); }

ALWI void relu_min_tile_uint32(uint32_t idst, uint32_t param0) {
    MATH((llk::sfpu::Relu::execute<llk::sfpu::ReluMode::Min, DataFormat::UInt32, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
        idst, idst, param0)));
}

// clang-format off
/**
 * Performs element-wise computation of output = max(input, threshold) on the region *shape* of the UInt32 tiles in DST register.
 * Out of place; pass the same index for output and input to operate in place.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 * Only available on Wormhole and Blackhole.
 *
 * Call relu_min_tile_init() before this function, and again after an op that changes the SFPU config or the DST counters.
 *
 * Return value: None
 *
 * | Param Type | Name      | Description                                               | Type            | Valid Range                                    | Required |
 * |------------|-----------|-----------------------------------------------------------|-----------------|------------------------------------------------|----------|
 * | Template   | shape     | Region of the tiles to process                            | TensorShape     | At most 2x2 faces of at most 16x16             | True     |
 * | Template   | padding   | Whether the call may compute on lanes outside *shape*     | PaddingAgnostic | Yes (default) or No                            | False    |
 * | Function   | output    | The index of the tile in DST REG the result is written to | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | input     | The index of the tile in DST REG that is read             | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | threshold | Lower bound                                               | uint32_t        | Any                                            | True     |
 */
// clang-format on
template <TensorShape shape, llk::sfpu::PaddingAgnostic padding = llk::sfpu::PaddingAgnostic::Yes>
ALWI void relu_min_tile_uint32(uint32_t output, uint32_t input, uint32_t threshold) {
    MATH((llk::sfpu::Relu::execute<llk::sfpu::ReluMode::Min, DataFormat::UInt32, DST_SYNC_MODE, shape, padding>(
        output, input, threshold)));
}

ALWI void relu_min_tile_uint16(uint32_t idst, uint32_t param0) {
    MATH((llk::sfpu::Relu::execute<llk::sfpu::ReluMode::Min, DataFormat::UInt16, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
        idst, idst, param0)));
}

// clang-format off
/**
 * Performs element-wise computation of output = max(input, threshold) on the region *shape* of the UInt16 tiles in DST register.
 * Out of place; pass the same index for output and input to operate in place.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 * Only available on Wormhole and Blackhole.
 *
 * Call relu_min_tile_init() before this function, and again after an op that changes the SFPU config or the DST counters.
 *
 * Return value: None
 *
 * | Param Type | Name      | Description                                               | Type            | Valid Range                                    | Required |
 * |------------|-----------|-----------------------------------------------------------|-----------------|------------------------------------------------|----------|
 * | Template   | shape     | Region of the tiles to process                            | TensorShape     | At most 2x2 faces of at most 16x16             | True     |
 * | Template   | padding   | Whether the call may compute on lanes outside *shape*     | PaddingAgnostic | Yes (default) or No                            | False    |
 * | Function   | output    | The index of the tile in DST REG the result is written to | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | input     | The index of the tile in DST REG that is read             | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | threshold | Lower bound                                               | uint32_t        | 0 to 65535                                     | True     |
 */
// clang-format on
template <TensorShape shape, llk::sfpu::PaddingAgnostic padding = llk::sfpu::PaddingAgnostic::Yes>
ALWI void relu_min_tile_uint16(uint32_t output, uint32_t input, uint32_t threshold) {
    MATH((llk::sfpu::Relu::execute<llk::sfpu::ReluMode::Min, DataFormat::UInt16, DST_SYNC_MODE, shape, padding>(
        output, input, threshold)));
}
#endif  // !ARCH_QUASAR
}  // namespace ckernel

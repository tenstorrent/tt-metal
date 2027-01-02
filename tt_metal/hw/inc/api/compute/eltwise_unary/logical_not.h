// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/common_globals.h"
#ifdef ARCH_QUASAR
#ifdef TRISC_MATH
#include "ckernel_sfpu_logical_not.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif
#else
// Every TRISC: the out-of-place logical_not_tile signature names PaddingAgnostic and TensorShape.
#include "sfpu/padding.h"
#include "tensor_shape.h"
#ifdef TRISC_MATH
#include "sfpu/macro/logical_not.h"
#endif
#endif

namespace ckernel {
// clang-format off
/**
 * Performs element-wise computation of the logical not operation on each element of a tile
 * in DST register at index tile_index. The DST register buffer must be in
 * acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * @tparam data_format Template argument specifying the data type.
 * Supported data formats are: DataFormat::Int32, DataFormat::UInt32, DataFormat::UInt16, DataFormat::Float32, DataFormat::Float16_b, DataFormat::Bfp8_b, DataFormat::Bfp4_b.
 *
 * Return value: None
 *
 * | Argument       | Description                                                                | Type     | Valid Range                                           | Required |
 * |----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | tile_index     | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
template <DataFormat DATA_FORMAT>
ALWI void logical_not_tile(uint32_t idst) {
#ifdef ARCH_QUASAR
    static_assert(
        DATA_FORMAT == DataFormat::Float32 || DATA_FORMAT == DataFormat::Float16_b ||
            DATA_FORMAT == DataFormat::Int32 || is_uint32_format(DATA_FORMAT) || DATA_FORMAT == DataFormat::UInt16 ||
            is_bfp8_b_format(DATA_FORMAT) || is_bfp4_b_format(DATA_FORMAT),
        "Unsupported data format for logical_not_tile. Supported data formats are: Float32, Float16_b, Int32, UInt32, "
        "UInt16, Bfp8_b, Bfp4_b.");
    constexpr InstrModLoadStore INSTRUCTION_MODE =
        (DATA_FORMAT == DataFormat::Float32 || DATA_FORMAT == DataFormat::Float16_b || is_bfp8_b_format(DATA_FORMAT) ||
         is_bfp4_b_format(DATA_FORMAT))
            ? InstrModLoadStore::DEFAULT
        : (DATA_FORMAT == DataFormat::UInt16)                                 ? InstrModLoadStore::UINT16
        : (DATA_FORMAT == DataFormat::Int32 || is_uint32_format(DATA_FORMAT)) ? InstrModLoadStore::INT32
                                                                              : InstrModLoadStore::DEFAULT;
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_logical_not,
        (APPROX, INSTRUCTION_MODE, 8 /*ITERATIONS*/),
        idst,
        VectorMode::RC));
#else
    MATH((llk::sfpu::LogicalNot::execute<DATA_FORMAT, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(idst, idst)));
#endif
}

#ifndef ARCH_QUASAR
// clang-format off
/**
 * Performs element-wise computation of output = input == 0 ? 1 : 0 on the region *shape* of the tiles in DST
 * register. Out of place; pass the same index for output and input to operate in place.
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
ALWI void logical_not_tile(uint32_t output, uint32_t input) {
    MATH((llk::sfpu::LogicalNot::execute<format, DST_SYNC_MODE, shape, padding>(output, input)));
}
#endif

/**
 * Please refer to documentation for any_init.
 */
ALWI void logical_not_tile_init() {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_INIT(logical_not_unary));
#else
    MATH((llk::sfpu::LogicalNot::init()));
#endif
}

}  // namespace ckernel

// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/common_globals.h"
#ifdef ARCH_QUASAR
#ifdef TRISC_MATH
#include "llk_math_eltwise_ternary_sfpu_where.h"
#endif
#else
// Every TRISC: the where_tile overload that takes a shape names PaddingAgnostic and TensorShape.
#include "sfpu/padding.h"
#include "tensor_shape.h"
#ifdef TRISC_MATH
#include "sfpu/macro/where.h"
#endif
#endif

namespace ckernel {

// clang-format off
/**
 * Performs an elementwise where operation with the three inputs: y = where(x0,x1,x2)
 * Output overwrites odst in DST.
 *
 * The DST register buffer must be in acquired state via *acquire_dst* call. This call is blocking and is only available
 * on the compute engine.
 *
 * @tparam data_format Template argument specifying the data type.
 * Supported data formats are: DataFormat::Float32, DataFormat::Float16_b, DataFormat::Int32, DataFormat::UInt32
 * On Quasar the supported data formats are the float and MX formats (Float16, Float16_b, Float32, Tf32, MxFp8R,
 * MxFp8P) and DataFormat::Int32; other formats fail a static_assert. Quasar has no UInt32 data format.
 *
 * | Argument              | Description                                                              | Type     | Valid Range                                           | Required |
 * |-----------------------|--------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst0                 | The index of the tile in DST register buffer to use as condition operand | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | idst1                 | The index of the tile in DST register buffer to use as first operand     | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | idst2                 | The index of the tile in DST register buffer to use as second operand    | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | odst                  | The index of the tile in DST register buffer to use as output            | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
template <DataFormat data_format>
ALWI void where_tile(uint32_t idst0, uint32_t idst1, uint32_t idst2, uint32_t odst) {
#ifdef ARCH_QUASAR
    MATH((llk_math_eltwise_ternary_sfpu_where<APPROX, data_format>(idst0, idst1, idst2, odst)));
#else
    MATH((llk::sfpu::Where::execute<data_format, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(odst, idst0, idst1, idst2)));
#endif
}

#ifndef ARCH_QUASAR
// clang-format off
/**
 * Performs element-wise selection on the region *shape* of the tiles in DST register: output is true_value where the
 * condition's bits are not all zero and false_value where they are. Out of place; any of the four tiles may be the same
 * tile as another.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 *
 * Return value: None
 *
 * | Param Type | Name        | Description                                                                       | Type            | Valid Range                                    | Required |
 * |------------|-------------|-----------------------------------------------------------------------------------|-----------------|------------------------------------------------|----------|
 * | Template   | shape       | Region of the tiles to process                                                    | TensorShape     | At most 2x2 faces of at most 16x16             | True     |
 * | Template   | data_format | Data format of the tiles in DST REG                                               | DataFormat      | Float32, Float16_b, Int32, UInt32              | True     |
 * | Template   | padding     | Whether the call may compute on lanes outside *shape*                             | PaddingAgnostic | Yes (default) or No                            | False    |
 * | Function   | output      | The index of the tile in DST REG the result is written to                         | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | condition   | The index of the tile in DST REG holding the condition                            | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | true_value  | The index of the tile in DST REG read where the condition's bits are not all zero | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | false_value | The index of the tile in DST REG read where the condition's bits are all zero     | uint32_t        | Must be less than the acquired size of DST REG | True     |
 */
// clang-format on
template <
    TensorShape shape,
    DataFormat data_format,
    llk::sfpu::PaddingAgnostic padding = llk::sfpu::PaddingAgnostic::Yes>
ALWI void where_tile(
    std::uint32_t output, std::uint32_t condition, std::uint32_t true_value, std::uint32_t false_value) {
    MATH((llk::sfpu::Where::execute<data_format, DST_SYNC_MODE, shape, padding>(
        output, condition, true_value, false_value)));
}
#endif

/**
 * Please refer to documentation for any_init.
 */
ALWI void where_tile_init() {
#ifdef ARCH_QUASAR
    MATH((llk_math_eltwise_ternary_sfpu_where_init<APPROX>()));
#else
    MATH((llk::sfpu::Where::init()));
#endif
}

}  // namespace ckernel

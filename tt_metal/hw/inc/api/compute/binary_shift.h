// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/common_globals.h"
#ifdef ARCH_QUASAR
#ifdef TRISC_MATH
#include "ckernel_sfpu_shift.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"
#endif
#else
// Every TRISC: the out-of-place binary shift signatures name PaddingAgnostic and TensorShape.
#include "sfpu/padding.h"
#include "tensor_shape.h"
#ifdef TRISC_MATH
#include "sfpu/macro/binary_shift.h"
#endif
#endif

namespace ckernel {

// clang-format off
/**
 * Performs an elementwise shift operation to the left on the input at idst0, by input at idst1: y = x0 << x1
 * Both inputs must be of same data type only. Output overwrites odst in DST.
 *
 * A shift amount < 0 or >= 32 produces 0.
 *
 * The DST register buffer must be in acquired state via *acquire_dst* call. This call is blocking and is only available
 * on the compute engine.
 * A maximum of 4 tiles from each operand can be loaded into DST at once, for a total of 8 tiles,
 * when using 16 bit formats. This gets reduced to 2 tiles from each operand for 32 bit formats.
 *
 * @tparam data_format Template argument specifying the data type.
 * Supported data formats are: DataFormat::Int32, DataFormat::UInt32, DataFormat::UInt16
 *
 * Return value: None
 *
 * | Argument       | Description                                                           | Type     | Valid Range                                           | Required |
 * |----------------|-----------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst0          | The index of the tile in DST register buffer to use as first operand  | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | idst1          | The index of the tile in DST register buffer to use as second operand | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | odst           | The index of the tile in DST register buffer to use as output         | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
template <DataFormat data_format>
ALWI void binary_left_shift_tile(uint32_t idst0, uint32_t idst1, uint32_t odst) {
#ifdef ARCH_QUASAR
    static_assert(
        data_format == DataFormat::Int32 || is_uint32_format(data_format) || data_format == DataFormat::UInt16,
        "Unsupported data format for left shift. Supported data formats are: Int32, UInt32, UInt16");
    constexpr InstrModLoadStore INSTRUCTION_MODE =
        (data_format == DataFormat::UInt16) ? InstrModLoadStore::UINT16 : InstrModLoadStore::INT32;
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_binary_left_shift,
        (APPROX, 8 /* ITERATIONS */, INSTRUCTION_MODE, false /* SIGN_MAGNITUDE_FORMAT */),
        idst0,
        idst1,
        odst,
        VectorMode::RC)));
#else
    MATH((llk::sfpu::BinaryShift::
              execute<llk::sfpu::BinaryShiftMode::Left, data_format, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
                  odst, idst0, idst1)));
#endif
}

// clang-format off
/**
 * Performs an elementwise shift operation to the right on the input at idst0, by input at idst1: y = x0 >> x1
 * Both inputs must be of same data type only. Output overwrites odst in DST.
 *
 * Int32 uses an arithmetic shift. UInt32 uses a logical shift. UInt16 uses the Int32 path.
 *
 * For UInt32 a shift amount >= 32 saturates to 31, matching scalar `right_shift_tile`. For Int32 and UInt16 a shift
 * amount < 0 or >= 32 produces 0.
 *
 * The DST register buffer must be in acquired state via *acquire_dst* call. This call is blocking and is only available
 * on the compute engine.
 * A maximum of 4 tiles from each operand can be loaded into DST at once, for a total of 8 tiles,
 * when using 16 bit formats. This gets reduced to 2 tiles from each operand for 32 bit formats.
 *
 * @tparam data_format Template argument specifying the data type.
 * Supported data formats are: DataFormat::Int32, DataFormat::UInt32, DataFormat::UInt16
 *
 * Return value: None
 *
 * | Argument       | Description                                                           | Type     | Valid Range                                           | Required |
 * |----------------|-----------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst0          | The index of the tile in DST register buffer to use as first operand  | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | idst1          | The index of the tile in DST register buffer to use as second operand | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | odst           | The index of the tile in DST register buffer to use as output         | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
template <DataFormat data_format>
ALWI void binary_right_shift_tile(uint32_t idst0, uint32_t idst1, uint32_t odst) {
#ifdef ARCH_QUASAR
    static_assert(
        data_format == DataFormat::Int32 || is_uint32_format(data_format) || data_format == DataFormat::UInt16,
        "Unsupported data format for right shift. Supported data formats are: Int32, UInt32, UInt16");
    constexpr InstrModLoadStore INSTRUCTION_MODE =
        (data_format == DataFormat::UInt16) ? InstrModLoadStore::UINT16 : InstrModLoadStore::INT32;
    // UInt32 uses a logical shift and clamps counts >= 32 to 31, matching the
    // scalar right-shift contract. UInt16 and Int32 retain their existing paths.
    if constexpr (is_uint32_format(data_format)) {
        MATH((SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_clamped_logical_right_shift,
            (APPROX, 8 /* ITERATIONS */, INSTRUCTION_MODE, false /* SIGN_MAGNITUDE_FORMAT */),
            idst0,
            idst1,
            odst,
            VectorMode::RC)));
    } else {
        MATH((SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_binary_right_shift,
            (APPROX, 8 /* ITERATIONS */, INSTRUCTION_MODE, false /* SIGN_MAGNITUDE_FORMAT */),
            idst0,
            idst1,
            odst,
            VectorMode::RC)));
    }
#else
    MATH((llk::sfpu::BinaryShift::
              execute<llk::sfpu::BinaryShiftMode::Right, data_format, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
                  odst, idst0, idst1)));
#endif
}

// clang-format off
/**
 * Performs an elementwise logical shift operation to the right on the input at idst0, by input at idst1: y = x0 >> x1
 * Both inputs must be same data type only. Vacated high bits are filled with zeros. Output overwrites odst in DST.
 *
 * A shift amount < 0 or >= 32 produces 0. Unlike `binary_right_shift_tile` on UInt32, out-of-range counts are not
 * saturated to 31.
 *
 * The DST register buffer must be in acquired state via *acquire_dst* call. This call is blocking and is only available
 * on the compute engine.
 * A maximum of 4 tiles from each operand can be loaded into DST at once, for a total of 8 tiles,
 * when using 16 bit formats. This gets reduced to 2 tiles from each operand for 32 bit formats.
 *
 * @tparam data_format Template argument specifying the data type.
 * Supported data formats are: DataFormat::Int32, DataFormat::UInt32, DataFormat::UInt16
 *
 * Return value: None
 *
 * | Argument       | Description                                                           | Type     | Valid Range                                           | Required |
 * |----------------|-----------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst0          | The index of the tile in DST register buffer to use as first operand  | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | idst1          | The index of the tile in DST register buffer to use as second operand | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | odst           | The index of the tile in DST register buffer to use as output         | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
template <DataFormat data_format>
ALWI void binary_logical_right_shift_tile(uint32_t idst0, uint32_t idst1, uint32_t odst) {
#ifdef ARCH_QUASAR
    static_assert(
        data_format == DataFormat::Int32 || is_uint32_format(data_format) || data_format == DataFormat::UInt16,
        "Unsupported data format for logical right shift. Supported data formats are: Int32, UInt32, UInt16");
    constexpr InstrModLoadStore INSTRUCTION_MODE =
        (data_format == DataFormat::UInt16) ? InstrModLoadStore::UINT16 : InstrModLoadStore::INT32;
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_logical_right_shift,
        (APPROX, 8 /* ITERATIONS */, INSTRUCTION_MODE, false /* SIGN_MAGNITUDE_FORMAT */),
        idst0,
        idst1,
        odst,
        VectorMode::RC)));
#else
    MATH((llk::sfpu::BinaryShift::
              execute<llk::sfpu::BinaryShiftMode::LogicalRight, data_format, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
                  odst, idst0, idst1)));
#endif
}

#ifndef ARCH_QUASAR
// The overloads below spell their parameters std::uint32_t. Each one takes three 32-bit integers, as the legacy call
// of the same name does, and the docs build (Breathe) tells two overloads apart only by how their parameter types are
// written.
// clang-format off
/**
 * Performs element-wise computation of output = left << right on the region *shape* of the tiles in DST register.
 * A shift amount < 0 or >= 32 produces 0. Out of place; any of the three indices may be the same tile.
 * The output index comes first, unlike binary_left_shift_tile<format>(idst0, idst1, odst), which takes it last.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 *
 * Return value: None
 *
 * | Param Type | Name    | Description                                               | Type            | Valid Range                                    | Required |
 * |------------|---------|-----------------------------------------------------------|-----------------|------------------------------------------------|----------|
 * | Template   | shape   | Region of the tiles to process                            | TensorShape     | At most 2x2 faces of at most 16x16             | True     |
 * | Template   | format  | The format DST holds                                      | DataFormat      | Int32, UInt32 or UInt16                        | True     |
 * | Template   | padding | Whether the call may compute on lanes outside *shape*     | PaddingAgnostic | Yes (default) or No                            | False    |
 * | Function   | output  | The index of the tile in DST REG the result is written to | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | left    | The index of the tile in DST REG of the values to shift   | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | right   | The index of the tile in DST REG of the shift amounts     | uint32_t        | Must be less than the acquired size of DST REG | True     |
 */
// clang-format on
template <TensorShape shape, DataFormat format, llk::sfpu::PaddingAgnostic padding = llk::sfpu::PaddingAgnostic::Yes>
ALWI void binary_left_shift_tile(std::uint32_t output, std::uint32_t left, std::uint32_t right) {
    MATH((llk::sfpu::BinaryShift::execute<llk::sfpu::BinaryShiftMode::Left, format, DST_SYNC_MODE, shape, padding>(
        output, left, right)));
}

// clang-format off
/**
 * Performs element-wise computation of output = left >> right on the region *shape* of the tiles in DST register.
 * Int32 uses an arithmetic shift, UInt32 and UInt16 a logical one. For UInt32 a shift amount < 0 or >= 32 shifts by
 * 31; for Int32 and UInt16 it produces 0. Out of place; any of the three indices may be the same tile.
 * The output index comes first, unlike binary_right_shift_tile<format>(idst0, idst1, odst), which takes it last.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 *
 * Return value: None
 *
 * | Param Type | Name    | Description                                               | Type            | Valid Range                                    | Required |
 * |------------|---------|-----------------------------------------------------------|-----------------|------------------------------------------------|----------|
 * | Template   | shape   | Region of the tiles to process                            | TensorShape     | At most 2x2 faces of at most 16x16             | True     |
 * | Template   | format  | The format DST holds                                      | DataFormat      | Int32, UInt32 or UInt16                        | True     |
 * | Template   | padding | Whether the call may compute on lanes outside *shape*     | PaddingAgnostic | Yes (default) or No                            | False    |
 * | Function   | output  | The index of the tile in DST REG the result is written to | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | left    | The index of the tile in DST REG of the values to shift   | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | right   | The index of the tile in DST REG of the shift amounts     | uint32_t        | Must be less than the acquired size of DST REG | True     |
 */
// clang-format on
template <TensorShape shape, DataFormat format, llk::sfpu::PaddingAgnostic padding = llk::sfpu::PaddingAgnostic::Yes>
ALWI void binary_right_shift_tile(std::uint32_t output, std::uint32_t left, std::uint32_t right) {
    MATH((llk::sfpu::BinaryShift::execute<llk::sfpu::BinaryShiftMode::Right, format, DST_SYNC_MODE, shape, padding>(
        output, left, right)));
}

// clang-format off
/**
 * Performs element-wise computation of output = left >> right, logical, on the region *shape* of the tiles in DST
 * register: vacated high bits are filled with zeros. A shift amount < 0 or >= 32 produces 0. Out of place; any of the
 * three indices may be the same tile.
 * The output index comes first, unlike binary_logical_right_shift_tile<format>(idst0, idst1, odst), which takes it
 * last.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 *
 * Return value: None
 *
 * | Param Type | Name    | Description                                               | Type            | Valid Range                                    | Required |
 * |------------|---------|-----------------------------------------------------------|-----------------|------------------------------------------------|----------|
 * | Template   | shape   | Region of the tiles to process                            | TensorShape     | At most 2x2 faces of at most 16x16             | True     |
 * | Template   | format  | The format DST holds                                      | DataFormat      | Int32, UInt32 or UInt16                        | True     |
 * | Template   | padding | Whether the call may compute on lanes outside *shape*     | PaddingAgnostic | Yes (default) or No                            | False    |
 * | Function   | output  | The index of the tile in DST REG the result is written to | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | left    | The index of the tile in DST REG of the values to shift   | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | right   | The index of the tile in DST REG of the shift amounts     | uint32_t        | Must be less than the acquired size of DST REG | True     |
 */
// clang-format on
template <TensorShape shape, DataFormat format, llk::sfpu::PaddingAgnostic padding = llk::sfpu::PaddingAgnostic::Yes>
ALWI void binary_logical_right_shift_tile(std::uint32_t output, std::uint32_t left, std::uint32_t right) {
    MATH((llk::sfpu::BinaryShift::
              execute<llk::sfpu::BinaryShiftMode::LogicalRight, format, DST_SYNC_MODE, shape, padding>(
                  output, left, right)));
}
#endif

/**
 * Please refer to documentation for any_init.
 */
ALWI void binary_shift_tile_init() {
#ifdef ARCH_QUASAR
    MATH((SFPU_BINARY_INIT(unused)));
#else
    MATH((llk::sfpu::BinaryShift::init()));
#endif
}

}  // namespace ckernel

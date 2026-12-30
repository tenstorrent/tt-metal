// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/common_globals.h"
#ifdef ARCH_QUASAR
#ifdef TRISC_MATH
#include "ckernel_sfpu_binary_bitwise.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"
#endif
#else
// Every TRISC: the out-of-place bitwise_*_binary_tile signatures name PaddingAgnostic and TensorShape.
#include "sfpu/padding.h"
#include "tensor_shape.h"
#ifdef TRISC_MATH
#include "sfpu/macro/binary_bitwise.h"
#endif
#endif

namespace ckernel {

// clang-format off
/**
 * Performs an elementwise binary bitwise operation with the two inputs: y = bitwise(x0,x1)
 * Output overwrites odst in DST.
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

#ifdef ARCH_QUASAR
namespace detail {
template <DataFormat data_format>
constexpr InstrModLoadStore bitwise_instr_mode() {
    static_assert(
        data_format == DataFormat::Int32 || is_uint32_format(data_format) || data_format == DataFormat::UInt16,
        "Unsupported data format for bitwise operation. Supported data formats are: Int32, UInt32, UInt16");
    return data_format == DataFormat::UInt16 ? InstrModLoadStore::UINT16 : InstrModLoadStore::INT32;
}
}  // namespace detail
#endif

template <DataFormat data_format>
ALWI void bitwise_and_binary_tile(uint32_t idst0, uint32_t idst1, uint32_t odst) {
#ifdef ARCH_QUASAR
    constexpr InstrModLoadStore INSTRUCTION_MODE = detail::bitwise_instr_mode<data_format>();
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sfpu_binary_bitwise,
        (APPROX, sfpu::BinaryBitwiseOp::AND, INSTRUCTION_MODE),
        idst0,
        idst1,
        odst,
        VectorMode::RC)));
#else
    MATH((llk::sfpu::BinaryBitwise::
              execute<llk::sfpu::BinaryBitwiseMode::And, data_format, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
                  odst, idst0, idst1)));
#endif
}

template <DataFormat data_format>
ALWI void bitwise_or_binary_tile(uint32_t idst0, uint32_t idst1, uint32_t odst) {
#ifdef ARCH_QUASAR
    constexpr InstrModLoadStore INSTRUCTION_MODE = detail::bitwise_instr_mode<data_format>();
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sfpu_binary_bitwise,
        (APPROX, sfpu::BinaryBitwiseOp::OR, INSTRUCTION_MODE),
        idst0,
        idst1,
        odst,
        VectorMode::RC)));
#else
    MATH((llk::sfpu::BinaryBitwise::
              execute<llk::sfpu::BinaryBitwiseMode::Or, data_format, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
                  odst, idst0, idst1)));
#endif
}

template <DataFormat data_format>
ALWI void bitwise_xor_binary_tile(uint32_t idst0, uint32_t idst1, uint32_t odst) {
#ifdef ARCH_QUASAR
    constexpr InstrModLoadStore INSTRUCTION_MODE = detail::bitwise_instr_mode<data_format>();
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sfpu_binary_bitwise,
        (APPROX, sfpu::BinaryBitwiseOp::XOR, INSTRUCTION_MODE),
        idst0,
        idst1,
        odst,
        VectorMode::RC)));
#else
    MATH((llk::sfpu::BinaryBitwise::
              execute<llk::sfpu::BinaryBitwiseMode::Xor, data_format, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
                  odst, idst0, idst1)));
#endif
}

#ifndef ARCH_QUASAR
// The overloads below spell their parameters std::uint32_t. Each one takes three 32-bit integers, as the
// legacy call of the same name does. The docs build (Breathe) tells two overloads apart only by how their
// parameter types are written.
// clang-format off
/**
 * Performs element-wise computation of output = left & right, bit by bit, on the region *shape* of the tiles in
 * DST register. Out of place; any of the three indices may be the same tile.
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
 * | Function   | left    | The index of the tile in DST REG of the first input       | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | right   | The index of the tile in DST REG of the second input      | uint32_t        | Must be less than the acquired size of DST REG | True     |
 */
// clang-format on
template <TensorShape shape, DataFormat format, llk::sfpu::PaddingAgnostic padding = llk::sfpu::PaddingAgnostic::Yes>
ALWI void bitwise_and_binary_tile(std::uint32_t output, std::uint32_t left, std::uint32_t right) {
    MATH((llk::sfpu::BinaryBitwise::execute<llk::sfpu::BinaryBitwiseMode::And, format, DST_SYNC_MODE, shape, padding>(
        output, left, right)));
}

// clang-format off
/**
 * Performs element-wise computation of output = left | right, bit by bit, on the region *shape* of the tiles in
 * DST register. Out of place; any of the three indices may be the same tile.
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
 * | Function   | left    | The index of the tile in DST REG of the first input       | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | right   | The index of the tile in DST REG of the second input      | uint32_t        | Must be less than the acquired size of DST REG | True     |
 */
// clang-format on
template <TensorShape shape, DataFormat format, llk::sfpu::PaddingAgnostic padding = llk::sfpu::PaddingAgnostic::Yes>
ALWI void bitwise_or_binary_tile(std::uint32_t output, std::uint32_t left, std::uint32_t right) {
    MATH((llk::sfpu::BinaryBitwise::execute<llk::sfpu::BinaryBitwiseMode::Or, format, DST_SYNC_MODE, shape, padding>(
        output, left, right)));
}

// clang-format off
/**
 * Performs element-wise computation of output = left ^ right, bit by bit, on the region *shape* of the tiles in
 * DST register. Out of place; any of the three indices may be the same tile.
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
 * | Function   | left    | The index of the tile in DST REG of the first input       | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | right   | The index of the tile in DST REG of the second input      | uint32_t        | Must be less than the acquired size of DST REG | True     |
 */
// clang-format on
template <TensorShape shape, DataFormat format, llk::sfpu::PaddingAgnostic padding = llk::sfpu::PaddingAgnostic::Yes>
ALWI void bitwise_xor_binary_tile(std::uint32_t output, std::uint32_t left, std::uint32_t right) {
    MATH((llk::sfpu::BinaryBitwise::execute<llk::sfpu::BinaryBitwiseMode::Xor, format, DST_SYNC_MODE, shape, padding>(
        output, left, right)));
}
#endif

/**
 * Please refer to documentation for any_init.
 */
#ifdef ARCH_QUASAR
// One init serves and / or / xor: the Quasar kernel's store walks Dest through the ADDR_MOD_6 that
// binary_bitwise_init programs.
ALWI void binary_bitwise_tile_init() { MATH((SFPU_BINARY_INIT_FN_NO_ARGS(bitwise_and, sfpu::binary_bitwise_init))); }
#else
ALWI void binary_bitwise_tile_init() { MATH((llk::sfpu::BinaryBitwise::init())); }
#endif

}  // namespace ckernel

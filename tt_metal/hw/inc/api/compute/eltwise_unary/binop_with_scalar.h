// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/common_globals.h"
#ifdef TRISC_MATH
// Outside Quasar, only for the kernels that call calculate_binop_with_scalar themselves.
#include "ckernel_sfpu_binop_with_unary.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif
#ifndef ARCH_QUASAR
// Every TRISC: the binop_with_scalar_tile signature names BinopScalarMode, PaddingAgnostic and TensorShape.
#include "sfpu/macro/binop_scalar_mode.h"
#include "sfpu/padding.h"
#include "tensor_shape.h"
#ifdef TRISC_MATH
#include "sfpu/macro/binop_scalar.h"
#endif
#endif

namespace ckernel {

// clang-format off
/**
 * Performs a simple elementwise binop with scalar operation on the input: y = binop(x,scalar)
 *
 * Return value: None
 *
 * | Argument       | Description                                                                | Type     | Valid Range                                                 | Required |
 * |----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------------|----------|
 * | tile_index     | The index of the tile in DST register buffer to perform requested operation| uint32_t | Must be less than the size of the DST register buffer       | True     |
 * | mode           | 0, 1, 2, 3, and 4                                                          | uint32_t | 0, 1, 2, 3, 4 corresponding to add, sub, mul, div, and rsub | True     |
 * | param1         | fp32 value scalar encoded as uint32                                        | uint32_t | Must be less than the size of the DST register buffer       | True     |
 * | vector_mode    | The faces to compute (default: VectorMode::RC)                             | VectorMode | Subject to specific hardware/kernel limits                  | False    |
 * | ITERATIONS     | Template: 4-row groups per visited face, as for add_binary_tile: 8 is the whole face, 2 under VectorMode::R is rows 0..3 of all 32 columns, 1 under VectorMode::None is rows 0..3 of the even columns of face 0 (column 0 included). Fixed at 8 on Quasar. | int | 1 to 8 | False (8) |
 */
// clang-format on
enum { ADD_UNARY = 0, SUB_UNARY = 1, MUL_UNARY = 2, DIV_UNARY = 3, RSUB_UNARY = 4 };
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE, int ITERATIONS = 8>
ALWI void add_unary_tile(uint32_t idst, uint32_t param1, VectorMode vector_mode = VectorMode::RC) {
#ifdef ARCH_QUASAR
    static_assert(ITERATIONS == 8, "add_unary_tile: ITERATIONS is fixed at 8 on Quasar");
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_binop_with_scalar,
        (APPROX, ADD_UNARY, ITERATIONS, is_fp32_dest_acc_en),
        idst,
        vector_mode,
        param1));
#else
    MATH((llk::sfpu::detail::with_legacy_shape<ITERATIONS>(vector_mode, [&](auto shape) __attribute__((always_inline)) {
        llk::sfpu::BinopScalar::execute<
            llk::sfpu::BinopScalarMode::Add,
            is_fp32_dest_acc_en ? DataFormat::Float32 : DataFormat::Float16_b,
            DST_SYNC_MODE,
            decltype(shape)::value>(idst, idst, param1);
    })));
#endif
}

template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE, int ITERATIONS = 8>
ALWI void sub_unary_tile(uint32_t idst, uint32_t param1, VectorMode vector_mode = VectorMode::RC) {
#ifdef ARCH_QUASAR
    static_assert(ITERATIONS == 8, "sub_unary_tile: ITERATIONS is fixed at 8 on Quasar");
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_binop_with_scalar,
        (APPROX, SUB_UNARY, ITERATIONS, is_fp32_dest_acc_en),
        idst,
        vector_mode,
        param1));
#else
    MATH((llk::sfpu::detail::with_legacy_shape<ITERATIONS>(vector_mode, [&](auto shape) __attribute__((always_inline)) {
        llk::sfpu::BinopScalar::execute<
            llk::sfpu::BinopScalarMode::Sub,
            is_fp32_dest_acc_en ? DataFormat::Float32 : DataFormat::Float16_b,
            DST_SYNC_MODE,
            decltype(shape)::value>(idst, idst, param1);
    })));
#endif
}

template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE, int ITERATIONS = 8>
ALWI void mul_unary_tile(uint32_t idst, uint32_t param1, VectorMode vector_mode = VectorMode::RC) {
#ifdef ARCH_QUASAR
    static_assert(ITERATIONS == 8, "mul_unary_tile: ITERATIONS is fixed at 8 on Quasar");
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_binop_with_scalar,
        (APPROX, MUL_UNARY, ITERATIONS, is_fp32_dest_acc_en),
        idst,
        vector_mode,
        param1));
#else
    MATH((llk::sfpu::detail::with_legacy_shape<ITERATIONS>(vector_mode, [&](auto shape) __attribute__((always_inline)) {
        llk::sfpu::BinopScalar::execute<
            llk::sfpu::BinopScalarMode::Mul,
            is_fp32_dest_acc_en ? DataFormat::Float32 : DataFormat::Float16_b,
            DST_SYNC_MODE,
            decltype(shape)::value>(idst, idst, param1);
    })));
#endif
}

template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE, int ITERATIONS = 8>
ALWI void div_unary_tile(uint32_t idst, uint32_t param1, VectorMode vector_mode = VectorMode::RC) {
#ifdef ARCH_QUASAR
    static_assert(ITERATIONS == 8, "div_unary_tile: ITERATIONS is fixed at 8 on Quasar");
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_binop_with_scalar,
        (APPROX, DIV_UNARY, ITERATIONS, is_fp32_dest_acc_en),
        idst,
        vector_mode,
        param1));
#else
    MATH((llk::sfpu::detail::with_legacy_shape<ITERATIONS>(vector_mode, [&](auto shape) __attribute__((always_inline)) {
        llk::sfpu::BinopScalar::execute<
            llk::sfpu::BinopScalarMode::Div,
            is_fp32_dest_acc_en ? DataFormat::Float32 : DataFormat::Float16_b,
            DST_SYNC_MODE,
            decltype(shape)::value>(idst, idst, param1);
    })));
#endif
}

template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE, int ITERATIONS = 8>
ALWI void rsub_unary_tile(uint32_t idst, uint32_t param1, VectorMode vector_mode = VectorMode::RC) {
#ifdef ARCH_QUASAR
    static_assert(ITERATIONS == 8, "rsub_unary_tile: ITERATIONS is fixed at 8 on Quasar");
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_binop_with_scalar,
        (APPROX, RSUB_UNARY, ITERATIONS, is_fp32_dest_acc_en),
        idst,
        vector_mode,
        param1));
#else
    MATH((llk::sfpu::detail::with_legacy_shape<ITERATIONS>(vector_mode, [&](auto shape) __attribute__((always_inline)) {
        llk::sfpu::BinopScalar::execute<
            llk::sfpu::BinopScalarMode::Rsub,
            is_fp32_dest_acc_en ? DataFormat::Float32 : DataFormat::Float16_b,
            DST_SYNC_MODE,
            decltype(shape)::value>(idst, idst, param1);
    })));
#endif
}

// clang-format off
/**
* Performs element-wise add operation with int32 scalar. The DST
* register buffer must be in acquired state via *acquire_dst* call. This call is blocking and is only available on the
* compute engine.
*
* Return value: None
*
* | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
* |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
* | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
* | param1          | int32 value scalar encoded as uint32                                       | uint32_t | Must be less than the size of the DST register buffer | True     |
*/
// clang-format on

ALWI void add_unary_tile_int32(uint32_t idst, uint32_t param1) {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_add_int32,
        (APPROX, 8 /* ITERATIONS */),
        idst,
        VectorMode::RC,
        param1));
#else
    MATH((llk::sfpu::BinopScalar::
              execute<llk::sfpu::BinopScalarMode::Add, DataFormat::Int32, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
                  idst, idst, param1)));
#endif
}

// clang-format off
/**
* Performs element-wise sub operation with int32 scalar. The DST
* register buffer must be in acquired state via *acquire_dst* call. This call is blocking and is only available on the
* compute engine.
*
* Return value: None
*
* | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
* |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
* | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
* | param1          | int32 value scalar encoded as uint32                                       | uint32_t | Must be less than the size of the DST register buffer | True     |
*/
// clang-format on

ALWI void sub_unary_tile_int32(uint32_t idst, uint32_t param1) {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sub_int32,
        (APPROX, 8 /* ITERATIONS */),
        idst,
        VectorMode::RC,
        param1));
#else
    MATH((llk::sfpu::BinopScalar::
              execute<llk::sfpu::BinopScalarMode::Sub, DataFormat::Int32, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
                  idst, idst, param1)));
#endif
}

// Quasar has no UInt32 data format and no integer multiply by a scalar.
#ifndef ARCH_QUASAR
// clang-format off
/**
* Performs element-wise add operation with uint32 scalar, wrapping modulo 2^32. The DST
* register buffer must be in acquired state via *acquire_dst* call. This call is blocking and is only available on the
* compute engine.
*
* Return value: None
*
* | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
* |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
* | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
* | param1          | uint32 value scalar                                                        | uint32_t |                                                       | True     |
*/
// clang-format on

ALWI void add_unary_tile_uint32(uint32_t idst, uint32_t param1) {
    MATH((llk::sfpu::BinopScalar::
              execute<llk::sfpu::BinopScalarMode::Add, DataFormat::UInt32, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
                  idst, idst, param1)));
}

// clang-format off
/**
* Performs element-wise sub operation with uint32 scalar, wrapping modulo 2^32. The DST
* register buffer must be in acquired state via *acquire_dst* call. This call is blocking and is only available on the
* compute engine.
*
* Return value: None
*
* | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
* |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
* | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
* | param1          | uint32 value scalar                                                        | uint32_t |                                                       | True     |
*/
// clang-format on

ALWI void sub_unary_tile_uint32(uint32_t idst, uint32_t param1) {
    MATH((llk::sfpu::BinopScalar::
              execute<llk::sfpu::BinopScalarMode::Sub, DataFormat::UInt32, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
                  idst, idst, param1)));
}

// clang-format off
/**
* Performs element-wise mul operation with int32 scalar, wrapping modulo 2^32. The DST
* register buffer must be in acquired state via *acquire_dst* call. This call is blocking and is only available on the
* compute engine. Requires mul_unary_int32_tile_init. Not supported on Quasar.
*
* Return value: None
*
* | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
* |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
* | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
* | param1          | int32 value scalar encoded as uint32                                       | uint32_t |                                                       | True     |
*/
// clang-format on

ALWI void mul_unary_tile_int32(uint32_t idst, uint32_t param1) {
    MATH((llk::sfpu::BinopScalar::
              execute<llk::sfpu::BinopScalarMode::Mul, DataFormat::Int32, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
                  idst, idst, param1)));
}

// clang-format off
/**
* Performs element-wise mul operation with uint32 scalar, wrapping modulo 2^32. The DST
* register buffer must be in acquired state via *acquire_dst* call. This call is blocking and is only available on the
* compute engine. Requires mul_unary_int32_tile_init. Not supported on Quasar.
*
* Return value: None
*
* | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
* |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
* | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
* | param1          | uint32 value scalar                                                        | uint32_t |                                                       | True     |
*/
// clang-format on

ALWI void mul_unary_tile_uint32(uint32_t idst, uint32_t param1) {
    MATH((llk::sfpu::BinopScalar::
              execute<llk::sfpu::BinopScalarMode::Mul, DataFormat::UInt32, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
                  idst, idst, param1)));
}

/**
 * Please refer to documentation for mul_unary_tile_int32 and mul_unary_tile_uint32.
 */
ALWI void mul_unary_int32_tile_init() {
    MATH((llk::sfpu::BinopScalar::init<llk::sfpu::BinopScalarMode::Mul, DataFormat::Int32>()));
}

// clang-format off
/**
 * Performs the element-wise operation *mode* of input and scalar on the region *shape* of the tiles in DST register.
 * Out of place; pass the same index for output and input to operate in place.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine. Wormhole and Blackhole only.
 * Requires binop_with_scalar_tile_init with the same mode and format. Call it again after an op that changes the SFPU
 * config, the Dest counters or the programmable constants.
 * Each face is processed in whole groups of 4 rows and 16 columns; one column wide skips the last group's odd columns.
 * PaddingAgnostic::No therefore needs faces 16 columns wide and a multiple of 4 rows high.
 *
 * Return value: None
 *
 * | Param Type | Name    | Description                                                          | Type            | Valid Range                                                        | Required |
 * |------------|---------|----------------------------------------------------------------------|-----------------|--------------------------------------------------------------------|----------|
 * | Template   | shape   | Region of the tiles to process                                       | TensorShape     | At most 2x2 faces of at most 16x16                                 | True     |
 * | Template   | mode    | Operation between each element and the scalar                        | BinopScalarMode | Add, Sub, Mul, Rsub; Div on Float32 and Float16_b only             | True     |
 * | Template   | format  | Format of the tiles in DST REG                                       | DataFormat      | Float32, Float16_b, Int32, UInt32 (default: the float DST_ACCUM_MODE selects) | False    |
 * | Template   | padding | Whether the call may compute on lanes outside *shape*                | PaddingAgnostic | Yes (default) or No                                                | False    |
 * | Function   | output  | The index of the tile in DST REG the result is written to            | uint32_t        | Must be less than the acquired size of DST REG                     | True     |
 * | Function   | input   | The index of the tile in DST REG that is read                        | uint32_t        | Must be less than the acquired size of DST REG                     | True     |
 * | Function   | scalar  | fp32 bits of the scalar (of 1 / scalar for Div), or the integer itself | uint32_t        | Any                                                                | True     |
 */
// clang-format on
template <
    TensorShape shape,
    llk::sfpu::BinopScalarMode mode,
    DataFormat format = DST_ACCUM_MODE ? DataFormat::Float32 : DataFormat::Float16_b,
    llk::sfpu::PaddingAgnostic padding = llk::sfpu::PaddingAgnostic::Yes>
ALWI void binop_with_scalar_tile(uint32_t output, uint32_t input, uint32_t scalar) {
    MATH((llk::sfpu::BinopScalar::execute<mode, format, DST_SYNC_MODE, shape, padding>(output, input, scalar)));
}
#endif  // !ARCH_QUASAR

/**
 * Please refer to documentation for any_init. Outside Quasar it takes the mode and format binop_with_scalar_tile is
 * called with. The defaults cover every mode and format except Mul on Int32 or UInt32, which reads constants on
 * Wormhole.
 */
#ifdef ARCH_QUASAR
ALWI void binop_with_scalar_tile_init() { MATH(SFPU_UNARY_INIT(unused)); }
#else
template <
    llk::sfpu::BinopScalarMode mode = llk::sfpu::BinopScalarMode::Add,
    DataFormat format = DST_ACCUM_MODE ? DataFormat::Float32 : DataFormat::Float16_b>
ALWI void binop_with_scalar_tile_init() {
    MATH((llk::sfpu::BinopScalar::init<mode, format>()));
}
#endif

}  // namespace ckernel

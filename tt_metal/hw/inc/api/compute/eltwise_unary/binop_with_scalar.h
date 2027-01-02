// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/common_globals.h"
#ifdef TRISC_MATH
#include "ckernel_sfpu_binop_with_unary.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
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
 * | mode           | 0, 1, 2, 3, and 4                                                          | uint32_t | 0, 1, 2, 3, 4 corresponding to add, mul, sub, div, and rsub | True     |
 * | param1         | fp32 value scalar encoded as uint32                                        | uint32_t | Must be less than the size of the DST register buffer       | True     |
 * | vector_mode    | The faces to compute (default: VectorMode::RC)                             | VectorMode | Subject to specific hardware/kernel limits                  | False    |
 * | ITERATIONS     | Template: 4-row groups per visited face, as for add_binary_tile: 8 is the whole face, 2 under VectorMode::R is rows 0..3 of all 32 columns, 1 under VectorMode::None is rows 0..3 of the even columns of face 0 (column 0 included). Fixed at 8 on Quasar. | int | 1 to 8 | False (8) |
 *
 * On Blackhole these calls run as an SFPLOADMACRO program when ITERATIONS is 3 or more (rsub_unary_tile only on an
 * fp32 DEST). Each call writes the program itself: macro 0, Misc and instruction template 0. So the call needs no
 * init of its own and binop_with_scalar_tile_init programs none of it, but the call overwrites the program of any
 * other SFPLOADMACRO kernel (recip_tile, approximate exp_tile, where_tile, typecast_tile, the max/min kernels, ...):
 * call that kernel's init again before its next tile call.
 */
// clang-format on
enum { ADD_UNARY = 0, SUB_UNARY = 1, MUL_UNARY = 2, DIV_UNARY = 3, RSUB_UNARY = 4 };
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE, int ITERATIONS = 8>
ALWI void add_unary_tile(uint32_t idst, uint32_t param1, VectorMode vector_mode = VectorMode::RC) {
#ifdef ARCH_QUASAR
    static_assert(ITERATIONS == 8, "add_unary_tile: ITERATIONS is fixed at 8 on Quasar");
#endif
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_binop_with_scalar,
        (APPROX, ADD_UNARY, ITERATIONS, is_fp32_dest_acc_en),
        idst,
        vector_mode,
        param1));
}

template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE, int ITERATIONS = 8>
ALWI void sub_unary_tile(uint32_t idst, uint32_t param1, VectorMode vector_mode = VectorMode::RC) {
#ifdef ARCH_QUASAR
    static_assert(ITERATIONS == 8, "sub_unary_tile: ITERATIONS is fixed at 8 on Quasar");
#endif
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_binop_with_scalar,
        (APPROX, SUB_UNARY, ITERATIONS, is_fp32_dest_acc_en),
        idst,
        vector_mode,
        param1));
}

template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE, int ITERATIONS = 8>
ALWI void mul_unary_tile(uint32_t idst, uint32_t param1, VectorMode vector_mode = VectorMode::RC) {
#ifdef ARCH_QUASAR
    static_assert(ITERATIONS == 8, "mul_unary_tile: ITERATIONS is fixed at 8 on Quasar");
#endif
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_binop_with_scalar,
        (APPROX, MUL_UNARY, ITERATIONS, is_fp32_dest_acc_en),
        idst,
        vector_mode,
        param1));
}

template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE, int ITERATIONS = 8>
ALWI void div_unary_tile(uint32_t idst, uint32_t param1, VectorMode vector_mode = VectorMode::RC) {
#ifdef ARCH_QUASAR
    static_assert(ITERATIONS == 8, "div_unary_tile: ITERATIONS is fixed at 8 on Quasar");
#endif
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_binop_with_scalar,
        (APPROX, DIV_UNARY, ITERATIONS, is_fp32_dest_acc_en),
        idst,
        vector_mode,
        param1));
}

template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE, int ITERATIONS = 8>
ALWI void rsub_unary_tile(uint32_t idst, uint32_t param1, VectorMode vector_mode = VectorMode::RC) {
#ifdef ARCH_QUASAR
    static_assert(ITERATIONS == 8, "rsub_unary_tile: ITERATIONS is fixed at 8 on Quasar");
#endif
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_binop_with_scalar,
        (APPROX, RSUB_UNARY, ITERATIONS, is_fp32_dest_acc_en),
        idst,
        vector_mode,
        param1));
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
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_add_int32,
        (APPROX, 8 /* ITERATIONS */),
        idst,
        VectorMode::RC,
        param1));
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
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sub_int32,
        (APPROX, 8 /* ITERATIONS */),
        idst,
        VectorMode::RC,
        param1));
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
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_add_uint32,
        (APPROX, 8 /* ITERATIONS */),
        idst,
        VectorMode::RC,
        param1));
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
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sub_uint32,
        (APPROX, 8 /* ITERATIONS */),
        idst,
        VectorMode::RC,
        param1));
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
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_mul_int32,
        (APPROX, 8 /* ITERATIONS */),
        idst,
        VectorMode::RC,
        param1));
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
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_mul_uint32,
        (APPROX, 8 /* ITERATIONS */),
        idst,
        VectorMode::RC,
        param1));
}

/**
 * Please refer to documentation for mul_unary_tile_int32 and mul_unary_tile_uint32.
 */
ALWI void mul_unary_int32_tile_init() { MATH(SFPU_UNARY_INIT_FN(unused, sfpu::mul_int32_unary_init, (APPROX))); }
#endif  // !ARCH_QUASAR

/**
 * Please refer to documentation for any_init.
 */
ALWI void binop_with_scalar_tile_init() { MATH(SFPU_UNARY_INIT(unused)); }

}  // namespace ckernel

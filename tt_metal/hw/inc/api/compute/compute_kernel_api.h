// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "ckernel.h"
#ifndef ARCH_QUASAR
#include "ckernel_globals.h"
#include "ckernel_debug.h"
#endif
#include "ckernel_include.h"
#include "hostdevcommon/kernel_structs.h"
#include "internal/risc_attribs.h"

#define ALWI inline __attribute__((always_inline))

#ifdef TRISC_MATH
#include "llk_math_common_api.h"
#if defined(ARCH_BLACKHOLE) || defined(ARCH_WORMHOLE)
#include "llk_math_debug.h"
#endif
#include "llk_math_matmul_api.h"
#include "llk_math_unary_datacopy_api.h"
#ifndef ARCH_QUASAR
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"
#include "ckernel_sfpu_add_top_row.h"
#include "ckernel_sfpu_max_pool_indices.h"
#include "llk_math_binary_api.h"
#include "llk_math_reduce_api.h"
// SFPU op kernels invoked directly via the unary macros below. The macros
// themselves come from llk_math_eltwise_unary_sfpu_macros.h. The Quasar
// branch below includes the subset Quasar implements (Quasar has no pack-thread
// SFPU).
#include "ckernel_sfpu_sigmoid.h"
#include "ckernel_sfpu_silu.h"
#include "ckernel_sfpu_log.h"
#include "ckernel_sfpu_tanh.h"
#include "ckernel_sfpu_signbit.h"
#include "ckernel_sfpu_abs.h"
#include "ckernel_sfpu_sign.h"
#include "ckernel_sfpu_square.h"
#include "ckernel_sfpu_tiled_prod.h"
#include "ckernel_sfpu_unary_power.h"
#include "ckernel_sfpu_exp2.h"
#include "ckernel_sfpu_heaviside.h"
#include "ckernel_sfpu_expm1.h"
#include "ckernel_sfpu_unary_max_min.h"
#include "ckernel_sfpu_reduce.h"
#include "ckernel_sfpu_alt_complex_rotate90.h"
#else
#include "ckernel_sfpu_sigmoid.h"
#include "ckernel_sfpu_silu.h"
#include "ckernel_sfpu_tanh.h"
#include "ckernel_sfpu_square.h"
// Ported SFPI kernels behind the log, abs, sign, tiled_prod, power, exp2, heaviside, expm1,
// add_top_row and alt_complex_rotate90 entry points below.
// Codegen SFPU kernels behind the signbit (SFPLOADMACRO, SFPI fallback) and unary max/min entry points.
#include "ckernel_sfpu_log.h"
#include "ckernel_sfpu_signbit.h"
#include "ckernel_sfpu_abs.h"
#include "ckernel_sfpu_sign.h"
#include "ckernel_sfpu_tiled_prod.h"
#include "ckernel_sfpu_unary_power.h"
#include "ckernel_sfpu_exp2.h"
#include "ckernel_sfpu_heaviside.h"
#include "ckernel_sfpu_expm1.h"
#include "ckernel_sfpu_add_top_row.h"
#include "ckernel_sfpu_alt_complex_rotate90.h"
#include "llk_math_unary_max_min_sfpu_entry.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "ckernel_sfpu_binary.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"
#include "llk_math_eltwise_binary_sfpu_add_int.h"
#include "llk_math_eltwise_binary_sfpu_mul_int.h"
#include "llk_math_eltwise_binary_sfpu_binary_comp.h"
#include "ckernel_sfpu_copy_dest_values.h"
#include "ckernel_sfpu_reduce.h"
#include "ckernel_sfpu_max_pool_indices.h"
#endif
#define MATH(...) __VA_ARGS__
#else
#define MATH(...)
#endif

#ifdef TRISC_PACK
#include "llk_io_pack.h"
#ifndef ARCH_QUASAR
// Pack-thread SFPU op kernels invoked via the unary macros (silu/tanh/sigmoid
// *_tile_pack helpers below). Quasar is out of scope for the unary macro
// refactor, so these are BH/WH only.
#include "ckernel_sfpu_silu.h"
#include "ckernel_sfpu_tanh.h"
#include "ckernel_sfpu_sigmoid.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif
#define PACK(...) __VA_ARGS__
#else
#define PACK(...)
#endif

// Quasar SFPU thread (TRISC3). Expands to nothing on the other three threads.
#if defined(ARCH_QUASAR) && defined(TRISC_ISOLATE_SFPU)
#define SFPU(...) __VA_ARGS__
#else
#define SFPU(...)
#endif

#ifdef TRISC_UNPACK
#include "llk_unpack_common_api.h"
#include "llk_unpack_AB_matmul_api.h"
#include "llk_unpack_A_api.h"
#ifndef ARCH_QUASAR
#include "llk_unpack_AB_api.h"
#include "llk_unpack_tilize_api.h"
#endif
#include "llk_io_unpack.h"
#define UNPACK(...) __VA_ARGS__
#else
#define UNPACK(...)
#endif

namespace ckernel {

/**
 * Please refer to documentation for any_init.
 */
// clang-format on
template <bool fast_and_approx = false>
ALWI void sigmoid_tile_init() {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_INIT(sigmoid));
#else
    MATH(SFPU_UNARY_INIT_FN(sigmoid, sfpu::sigmoid_init, (fast_and_approx)));
#endif
}

// clang-format off
/**
 * Performs element-wise computation of sigmoid on each element of a tile
 * in DST register at index tile_index. The DST register buffer must be in
 * acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Call sigmoid_tile_init immediately before: another SFPU op's init in between overwrites the programmable
 * constants (vConstFloatPrgm0..2) this op reads. On Quasar the op reads no programmable constants; the init
 * programs SFPLOADMACRO sequence 0, macro templates 4 and 5 and MACRO_CTRL, which the signbit and exp inits
 * overwrite.
 *
 * Return value: None
 *
 * | Template Parameter  | Description                                                    | Type       | Valid Range      | Default |
 * |---------------------|----------------------------------------------------------------|------------|------------------|---------|
 * | vec_mode            | The faces to compute                                           | VectorMode | R, C, RC         | RC      |
 * | fast_and_approx     | Enable approximate mode                                        | bool       | true, false      | false   |
 * | is_fp32_dest_acc_en | Whether DST holds 32-bit data                                  | bool       | true, false      | DST_ACCUM_MODE |
 * | iterations          | Number of iterations over 32-SFPU lanes to run (8 = whole face)| int        | Positive integer | 8       |
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
template <
    VectorMode vec_mode = VectorMode::RC,
    bool fast_and_approx = false,
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE,
    int iterations = 8>
ALWI void sigmoid_tile(uint32_t idst) {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, is_fp32_dest_acc_en, calculate_sigmoid, (iterations), idst, vec_mode));
#else
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_sigmoid,
        (fast_and_approx, is_fp32_dest_acc_en, iterations),
        idst,
        vec_mode));
#endif
}

// clang-format off
/**
 * Performs SILU (same as Swish) operation on each element of a tile
 * in DST register at index tile_index. Uses the following implementation:
 * Silu[x] = x*Sigmoid[x]
 *
 * Ref: https://pytorch.org/docs/stable/generated/torch.nn.SiLU.html?highlight=silu#torch.nn.SiLU
 *
 * Call silu_tile_init immediately before. On Quasar the init programs SFPLOADMACRO sequence 0, macro templates 4 and
 * 5 and MACRO_CTRL, which another SFPU op's init (signbit, exp) in between overwrites.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void silu_tile(uint32_t idst) {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, is_fp32_dest_acc_en, calculate_silu, (8 /*ITERATIONS*/), idst, ::ckernel::VectorMode::RC));
#else
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_silu,
        (is_fp32_dest_acc_en, 8 /* ITERATIONS */),
        idst,
        VectorMode::RC));
#endif
}

ALWI void silu_tile_init() {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_INIT(silu));
#else
    MATH(SFPU_UNARY_INIT_FN(silu, sfpu::silu_init, (APPROX)));
#endif
}

// TODO: Move to trigonometry.h (https://github.com/tenstorrent/tt-metal/issues/47942)
/**
 * Please refer to documentation for any_init.
 *
 * If using fast and approximate implementation of tanh_tile(), then tanh_tile_init() should be also be called with
 * fast_and_approx = true.
 */
template <bool fast_and_approx = false, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void tanh_tile_init() {
    MATH(SFPU_UNARY_INIT_FN(tanh, sfpu::tanh_init, (fast_and_approx, is_fp32_dest_acc_en)));
}

// TODO: Move to trigonometry.h (https://github.com/tenstorrent/tt-metal/issues/47942)
// clang-format off
/**
 * Performs element-wise computation of tanh on each element of a tile
 * in DST register at index tile_index. The DST register buffer must be in
 * acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * If using fast and approximate mode, then tanh_tile_init() should be also be called with fast_and_approx = true beforehand.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | fast_and_approx | Whether to use fast and approximate mode                                   | bool     | True or False                                         | False    |
 */
// clang-format on
template <bool fast_and_approx = false, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void tanh_tile(uint32_t idst) {
#ifndef ARCH_QUASAR
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_tanh,
        (fast_and_approx, is_fp32_dest_acc_en, 8 /* ITERATIONS */),
        idst,
        VectorMode::RC));
#else
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, is_fp32_dest_acc_en, calculate_tanh, (8 /* ITERATIONS */), idst, ::ckernel::VectorMode::RC));
#endif
}

// clang-format off
/**
 * Performs element-wise computation of square value on each element of a tile
 * in DST register at index tile_index. The DST register buffer must be in
 * acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Template Parameter  | Description                                                    | Type       | Valid Range                  | Default |
 * |---------------------|----------------------------------------------------------------|------------|------------------------------|---------|
 * | is_fp32_dest_acc_en | Whether DST holds 32-bit data                                  | bool       | true, false                  | DST_ACCUM_MODE |
 * | vec_mode            | The faces to compute (Quasar: RC only)                         | VectorMode | R, C, RC                     | RC      |
 * | iterations          | Number of iterations over 32-SFPU lanes to run (8 = whole face)| int        | Even positive integer (Quasar: 8) | 8 |
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE, VectorMode vec_mode = VectorMode::RC, int iterations = 8>
ALWI void square_tile(uint32_t idst) {
#ifndef ARCH_QUASAR
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_square,
        (APPROX, is_fp32_dest_acc_en, iterations),
        idst,
        vec_mode));
#else
    static_assert(vec_mode == VectorMode::RC && iterations == 8, "Quasar square_tile computes whole tiles only");
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_square, (SFPU_ITERATIONS), idst, VectorMode::RC));
#endif
}

/**
 * Please refer to documentation for any_init.
 */
ALWI void square_tile_init() {
#ifndef ARCH_QUASAR
    MATH(SFPU_UNARY_INIT(square));
#else
    MATH(SFPU_UNARY_INIT(square, sfpu::init_square));
#endif
}

#ifndef ARCH_QUASAR

template <bool fast_and_approx = false>
ALWI void sigmoid_tile_init_pack() {
    PACK(SFPU_UNARY_INIT_FN(sigmoid, sfpu::sigmoid_init, (fast_and_approx)));
}

template <VectorMode vec_mode = VectorMode::RC, bool fast_and_approx = false, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void sigmoid_tile_pack(uint32_t idst) {
    PACK(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_sigmoid,
        (fast_and_approx, is_fp32_dest_acc_en, 8 /* ITERATIONS */),
        idst,
        vec_mode));
}

#endif  // !ARCH_QUASAR

/**
 * Please refer to documentation for any_init.
 */
template <bool fast_and_approx = false, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void log_tile_init() {
    // TODO(AP): move out init
    MATH(SFPU_UNARY_INIT_FN(log, sfpu::log_init, (APPROX, fast_and_approx, is_fp32_dest_acc_en)));
}

// clang-format off
/**
 * Performs element-wise computation of logarithm on each element of a tile
 * in DST register at index tile_index. The DST register buffer must be in
 * acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Note: The base scale is the bit representation of the inverse of the log base.
 * e.g. 1/ln(2) for log2(x) is 0x3fb8aa3b.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
template <bool fast_and_approx = false, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void log_tile(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_log,
        (APPROX, fast_and_approx, false /* HAS_BASE_SCALING */, is_fp32_dest_acc_en),
        idst,
        VectorMode::RC,
        0));
}

/**
 * Please refer to documentation for any_init.
 */
template <bool fast_and_approx = false, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void log_with_base_tile_init() {
    // TODO(AP): move out init
    MATH(SFPU_UNARY_INIT_FN(log_with_base, sfpu::log_init, (APPROX, fast_and_approx, is_fp32_dest_acc_en)));
}

// clang-format off
/**
 * Performs element-wise computation of logarithm with a specified base on each element of a tile
 * in DST register at index tile_index. The DST register buffer must be in
 * acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | base_scale      | Bit representation of Inverse of log base e.g. 1/ln(2) to compute log2(x)  | uint32_t | Positive integers                                     | True     |
 */
// clang-format on
template <bool fast_and_approx = false, bool base_is_two = false, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void log_with_base_tile(uint32_t idst, uint32_t base_scale) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_log,
        (APPROX, fast_and_approx, true /* HAS_BASE_SCALING */, is_fp32_dest_acc_en, 8 /* ITERATIONS */, base_is_two),
        idst,
        VectorMode::RC,
        base_scale));
}

#ifndef ARCH_QUASAR  // pack-thread SFPU is BH/WH only
template <bool fast_and_approx = false, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void tanh_tile_init_pack() {
    PACK(SFPU_UNARY_INIT_FN(tanh, sfpu::tanh_init, (fast_and_approx, is_fp32_dest_acc_en)));
}

template <bool fast_and_approx = false, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void tanh_tile_pack(uint32_t idst) {
    PACK(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_tanh,
        (fast_and_approx, is_fp32_dest_acc_en, 8 /* ITERATIONS */),
        idst,
        VectorMode::RC));
}

#endif  // !ARCH_QUASAR

/**
 * Please refer to documentation for any_init.
 */
ALWI void signbit_tile_init() {
    MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::signbit>(ckernel::sfpu::signbit_init));
}

// clang-format off
/**
 * Sets the sign bit of each element of a tile
 * in DST register at index tile_index. The DST register buffer must be in
 * acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to modify the sign bit of     | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void signbit_tile(uint32_t idst) {
    // Where the architecture's kernel supports it (ckernel::sfpu::signbit_whole_tile), one kernel call covers the
    // whole tile: the Dest step of each row's SFPLOADMACRO carries across the faces, and the SFPNOPs behind the
    // last row are issued once per tile.
    MATH(if constexpr (ckernel::sfpu::signbit_whole_tile) {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_signbit,
            (APPROX, 32 /* ITERATIONS */),
            idst,
            VectorMode::RC_custom);
        return;
    });
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_signbit, (APPROX, 8 /* ITERATIONS */), idst, VectorMode::RC));
}

/**
 * Please refer to documentation for any_init.
 */
ALWI void signbit_tile_int32_init() {
    MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::signbit>(ckernel::sfpu::signbit_int32_init));
}

// clang-format off
/**
 * Sets the sign bit of each element of a tile (int32 datatype)
 * in DST register at index tile_index. The DST register buffer must be in
 * acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to modify the sign bit of     | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void signbit_tile_int32(uint32_t idst) {
    // One kernel call for the whole tile where the kernel supports it, as in signbit_tile.
    MATH(if constexpr (ckernel::sfpu::signbit_whole_tile) {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_signbit_int32,
            (APPROX, 32 /* ITERATIONS */),
            idst,
            VectorMode::RC_custom);
        return;
    });
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_signbit_int32, (APPROX, 8 /* ITERATIONS */), idst, VectorMode::RC));
}

// clang-format off
/**
 * Performs element-wise computation of absolute value on each element of a tile
 * in DST register at index tile_index. The DST register buffer must be in
 * acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void abs_tile(uint32_t idst) {
    MATH(if constexpr (ckernel::sfpu::abs_bf16_whole_tile && !DST_ACCUM_MODE) {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_abs,
            (APPROX, 32 /*ITERATIONS*/, DST_ACCUM_MODE),
            idst,
            VectorMode::None);
        return;
    });
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_abs, (APPROX, 8, DST_ACCUM_MODE), idst, VectorMode::RC));
}

/**
 * Please refer to documentation for any_init.
 */
ALWI void abs_tile_init() { MATH(SFPU_UNARY_INIT(abs)); }

// clang-format off
/**
 * Performs element-wise computation of absolute value on each element of a tile
 * in DST register at index tile_index. The DST register buffer must be in
 * acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Note: This version of the function is for int32 datatype
 *
 * On Wormhole, this operation records replay slots 0-2 and relies on the
 * ADDR_MOD_6 programmed by *abs_tile_init*. Callers sharing the replay buffer
 * with other SFPU operations must reinitialize it as needed.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void abs_tile_int32(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_abs_int32, (APPROX), idst, VectorMode::RC));
}

// clang-format off
/**
 * Will store in the output of the compute core the signum of the tile.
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
ALWI void sign_tile(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sign, (APPROX), idst, VectorMode::RC, 1 /* exponent_size_8 */));
}

/**
 * Please refer to documentation for any_init.
 */
ALWI void sign_tile_init() { MATH(SFPU_UNARY_INIT(sign)); }

// clang-format off
/**
 * Performs element-wise multiplication on each row of a tile.
 * The DST register buffer must be in
 * acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void tiled_prod_tile(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_tiled_prod, (APPROX), idst, VectorMode::RC_custom));
}

/**
 * Please refer to documentation for any_init.
 */
ALWI void tiled_prod_tile_init() { MATH(SFPU_UNARY_INIT(tiled_prod)); }

// POWER : y = x^(const param0)
// clang-format off
/**
 * Performs element-wise computation of power operation (x ^(const param0)) value on each element of a tile
 * in DST register at index tile_index. The DST register buffer must be in
 * acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | param0          | The exponent as IEEE 754 float bits                                        | uint32_t |                                                       | True     |
 */
// clang-format on
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void power_tile(uint32_t idst, uint32_t param0) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_unary_power,
        (APPROX, is_fp32_dest_acc_en, 8 /* ITERATIONS */),
        idst,
        VectorMode::RC,
        param0));
}

/**
 * Please refer to documentation for any_init.
 */
ALWI void power_tile_init() {
    MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::power>(ckernel::sfpu::sfpu_unary_pow_init));
}

// POWER_ITERATIVE : y = x^(const param0)
// clang-format off
/**
 * Performs element-wise computation of power operation (x ^(const param0)) value on each element of a tile
 * in DST register at index tile_index. The DST register buffer must be in
 * acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Note: Unlike power_tile, power_iterative_tile() only supports positive integer scalars. It uses an iterative multiplication loop to compute values, and is faster than power_tile for small exponents (e.g. 1, 2, 3)
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | param0          | The integer exponent value                                                 | uint32_t | Must be a non-negative integer exponent               | True     |
 */
// clang-format on
ALWI void power_iterative_tile(uint32_t idst, uint32_t param0) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_unary_power_iterative,
        (APPROX, 8 /* ITERATIONS */),
        idst,
        VectorMode::RC,
        param0));
}

/**
 * Please refer to documentation for any_init.
 */
ALWI void power_iterative_tile_init() { MATH(SFPU_UNARY_INIT(power)); }

// clang-format off
// exp2 : y = 2 ^ x  ==> [y = exp(x * log(2))]
/**
 * Performs element-wise computation of 2^x value where x is each element of a tile
 * in DST register at index tile_index. The DST register buffer must be in
 * acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void exp2_tile(uint32_t idst) {
    MATH(if constexpr (ckernel::sfpu::exp2_bf16_whole_tile && !is_fp32_dest_acc_en) {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_exp2,
            (true /* APPROXIMATE */, is_fp32_dest_acc_en, 32 /*ITERATIONS*/),
            idst,
            VectorMode::None);
        return;
    });
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_exp2,
        (true /* APPROXIMATE */, is_fp32_dest_acc_en),
        idst,
        VectorMode::RC));
}

/**
 * Please refer to documentation for any_init.
 */
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void exp2_tile_init() {
    MATH(SFPU_UNARY_INIT_FN(exp2, sfpu::exp2_init, (true /*APPROXIMATE*/, is_fp32_dest_acc_en)));
}

// heaviside : y = 0 if x < 0 , 1 if x > 0 , else value
// clang-format off
/**
 * Performs element-wise computation of:  y = 0 if x < 0 , 1 if x > 0 , y= value  where x is each element of a tile
 * in DST register at index tile_index. The value is provided as const param0 The DST register buffer must be in
 * acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | param0          | The value the output is if the input is greater than 0                     | uint32_t |                                                       | True     |
 */
// clang-format on
ALWI void heaviside_tile(uint32_t idst, uint32_t param0) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_heaviside, (APPROX), idst, VectorMode::RC, param0));
}

/**
 * Please refer to documentation for any_init.
 */
ALWI void heaviside_tile_init() { MATH(SFPU_UNARY_INIT(heaviside)); }

// expm1 : (exp(x) - 1)
// clang-format off
/**
 * Performs element-wise computation of exp(x) - 1, v where x is each element of a tile
 * in DST register at index tile_index. The DST register buffer must be in
 * acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Template Parameter  | Description                                    | Type | Valid Range      | Default        |
 * |---------------------|------------------------------------------------|------|------------------|----------------|
 * | approx              | Enable approximate mode.                       | bool | true, false      | false          |
 * | is_fp32_dest_acc_en | DST holds FP32 values.                         | bool | true, false      | DST_ACCUM_MODE |
 * | iterations          | Number of iterations over 32-SFPU lanes to run | int  | Positive integer | 8              |
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | vector_mode     | Specifies the vector mode for computation (default: VectorMode::RC)        | VectorMode | Subject to specific hardware/kernel limits          | False    |
 */
// clang-format on
template <bool approx = false, bool is_fp32_dest_acc_en = DST_ACCUM_MODE, int iterations = 8>
ALWI void expm1_tile(uint32_t idst, VectorMode vector_mode = VectorMode::RC) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_expm1,
        (approx, is_fp32_dest_acc_en, iterations),
        idst,
        vector_mode));
}

/**
 * Please refer to documentation for any_init.
 */
template <bool approx = false, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void expm1_tile_init() {
    MATH(SFPU_UNARY_INIT_FN(expm1, sfpu::expm1_init, (approx, is_fp32_dest_acc_en)));
}

#ifndef ARCH_QUASAR  // Quasar has no pack-thread SFPU
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void silu_tile_pack(uint32_t idst) {
    PACK(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_silu,
        (is_fp32_dest_acc_en, 8 /* ITERATIONS */),
        idst,
        VectorMode::RC));
}
ALWI void silu_tile_init_pack() { PACK(SFPU_UNARY_INIT_FN(silu, sfpu::silu_init, (APPROX))); }

#endif  // !ARCH_QUASAR

// Formats the SFPU reduce kernel implements on this arch, overall and for PROD. Mirrors the format checks in the
// arch's ckernel_sfpu_reduce.h, which is only included on the MATH TRISC and so cannot be used here.
#ifdef ARCH_QUASAR
#define SFPU_REDUCE_SUPPORTED_FORMATS "Float32, Float16_b, Float16, Int32"
constexpr bool sfpu_reduce_format_supported(DataFormat format) {
    return format == DataFormat::Float32 || format == DataFormat::Float16_b || format == DataFormat::Float16 ||
           format == DataFormat::Int32;
}
#define SFPU_REDUCE_PROD_SUPPORTED_FORMATS "Float32, Float16_b, Float16"
constexpr bool sfpu_reduce_prod_format_supported(DataFormat format) {
    return format == DataFormat::Float32 || format == DataFormat::Float16_b || format == DataFormat::Float16;
}
#else
#define SFPU_REDUCE_SUPPORTED_FORMATS "Float32, Int32, UInt32, UInt16, Float16_b"
constexpr bool sfpu_reduce_format_supported(DataFormat format) {
    return format == DataFormat::Float32 || format == DataFormat::Int32 || format == DataFormat::UInt32 ||
           format == DataFormat::UInt16 || format == DataFormat::Float16_b;
}
#define SFPU_REDUCE_PROD_SUPPORTED_FORMATS "Float32, Float16_b"
constexpr bool sfpu_reduce_prod_format_supported(DataFormat format) {
    return format == DataFormat::Float32 || format == DataFormat::Float16_b;
}
#endif

// clang-format off
/**
 * Performs reduce operation (sum, average, max, min, product) on a 32x32 tile for column and scalar reduction and multiple tiles for row reduction, placing output values into the first row (column), first column (row) or element [0][0] (scalar).
 * The DST register buffer must be in acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Only 32x32 tile dimensions are supported
 *  - This kernel is optimized for 32x32 tile dimensions and uses VectorMode::RC_custom for customized reduction
 *  - Column reduction (REDUCE_COL) is supported for SUM, AVG, MAX and MIN; row reduction (REDUCE_ROW) is supported for SUM, MAX and MIN only.
 *  - Scalar reduction (REDUCE_SCALAR) is supported for PROD only, on float formats, and multiplies all 1024 values of the tile.
 *  - REDUCE_COL and REDUCE_SCALAR operate on a single tile only (ct_dim = 1, rt_dim = 1).
 *  - REDUCE_ROW supports multiple tiles: ct_dim and rt_dim specify the tile block dimensions to reduce over.
 *  - Int32 SUM and AVG accumulate modulo 2^32: a sum that leaves the Int32 range wraps silently.
 *
 * | Argument        | Description                                                                     | Type      | Valid Range
 * |-----------------|---------------------------------------------------------------------------------|-----------|-------------------------------------------------------
 * | pool_type       | The type of reduction operation                                                 | PoolType  | SUM, AVG, MAX, MIN, PROD
 * | format          | The data format for the reduction operation                                     | DataFormat| WH/BH: Float32, Int32, UInt32, UInt16, Float16_b. Quasar: Float32, Float16_b, Float16, Int32. PROD: float formats only
 * | reduce_dim      | The reduction dimension                                                         | ReduceDim | REDUCE_COL, REDUCE_ROW (SUM, MAX and MIN only) or REDUCE_SCALAR (PROD only)
 * | idst            | The index of the tile in DST register containing the data to be reduced         | uint32_t  | Must be less than the size of the DST register buffer
 * | ct_dim          | Tile dimension along columns (runtime); must be 1 unless reduce_dim is REDUCE_ROW | uint32_t  | >= 1; default 1
 * | rt_dim          | Tile dimension along rows (runtime); must be 1 unless reduce_dim is REDUCE_ROW    | uint32_t  | >= 1; default 1
 */
// clang-format on
template <
    PoolType pool_type,
    DataFormat format,
    ReduceDim reduce_dim = ReduceDim::REDUCE_COL,
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void sfpu_reduce(uint32_t idst, uint32_t ct_dim = 1, uint32_t rt_dim = 1) {
    static_assert(
        (pool_type == PoolType::PROD) == (reduce_dim == ReduceDim::REDUCE_SCALAR),
        "PROD reduces the whole tile (REDUCE_SCALAR only), and REDUCE_SCALAR is supported for PROD only");
    static_assert(
        reduce_dim != ReduceDim::REDUCE_ROW ||
            (pool_type == PoolType::SUM || pool_type == PoolType::MAX || pool_type == PoolType::MIN),
        "Row reduction (REDUCE_ROW) is only supported for SUM, MAX and MIN");
    static_assert(
        sfpu_reduce_format_supported(format),
        "Unsupported data format. Supported formats: " SFPU_REDUCE_SUPPORTED_FORMATS);
    static_assert(
        pool_type == PoolType::SUM || pool_type == PoolType::AVG || pool_type == PoolType::MAX ||
            pool_type == PoolType::MIN || pool_type == PoolType::PROD,
        "Unsupported pool type. Supported pool types: SUM, AVG, MAX, MIN, PROD");
    static_assert(
        pool_type != PoolType::PROD || sfpu_reduce_prod_format_supported(format),
        "Unsupported data format for PROD. Supported formats: " SFPU_REDUCE_PROD_SUPPORTED_FORMATS);

    // This kernel is optimized for 32x32 tiles and uses RC_custom vector mode for custom reduction
#ifdef ARCH_QUASAR
    // Quasar's calculate_reduce takes the Dest sync mode as its fifth template parameter, so the
    // kernel sizes its Dest section to match the program. On WH/BH that slot is the output format.
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_reduce,
        (pool_type, reduce_dim, format, is_fp32_dest_acc_en, DST_SYNC_MODE),
        idst,
        VectorMode::RC_custom,
        ct_dim,
        rt_dim));
#else
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_reduce,
        (pool_type, reduce_dim, format, is_fp32_dest_acc_en),
        idst,
        VectorMode::RC_custom,
        ct_dim,
        rt_dim));
#endif
}

/**
 * @brief Initialization for SFPU reduce kernel.
 *        Must be called before sfpu_reduce() to set up the necessary configurations for reduction operations.
 *        The same init is used for every reduce_dim; it does not take tile dimensions.
 * @tparam pool_type The reduction operation, currently supported: (SUM, AVG, MAX, MIN, PROD)
 * @tparam format The data format. WH/BH: Float32, Int32, UInt32, UInt16, Float16_b.
 *                Quasar: Float32, Float16_b, Float16, Int32. PROD: float formats only.
 */
template <PoolType pool_type, DataFormat format, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void sfpu_reduce_init() {
    static_assert(
        pool_type == PoolType::SUM || pool_type == PoolType::AVG || pool_type == PoolType::MAX ||
            pool_type == PoolType::MIN || pool_type == PoolType::PROD,
        "Unsupported pool type. Supported pool types: SUM, AVG, MAX, MIN, PROD");
    static_assert(
        sfpu_reduce_format_supported(format),
        "Unsupported data format. Supported formats: " SFPU_REDUCE_SUPPORTED_FORMATS);
    static_assert(
        pool_type != PoolType::PROD || sfpu_reduce_prod_format_supported(format),
        "Unsupported data format for PROD. Supported formats: " SFPU_REDUCE_PROD_SUPPORTED_FORMATS);

    MATH(SFPU_UNARY_INIT_FN_ARGS(
        reduce, sfpu::init_reduce, (pool_type, format, is_fp32_dest_acc_en), 1 /* block_ct_dim */));
}

// clang-format off
/**
 * Performs MaxPool with indices algorithm on the data tile and index tile
 * that are pre-loaded in DST register. The DST register buffer must be in
 * acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * | Argument        | Description                                                                 | Type       | Valid Range                                           | Required |
 * |-----------------|-----------------------------------------------------------------------------|------------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register containing the data to be reduced     | uint32_t   | Must be less than the size of the DST register buffer | True     |
 * | idst_idx        | The index of the tile in DST register containing the indices of the data    | uint32_t   | Must be less than the size of the DST register buffer | True     |
 * | chunk           | The index of the intra-kernel "chunk" of data for large kernel accumulation | uint32_t   | 0 to UINT_MAX                                         | False    |
 * | num_rows        | The number of rows to use for the MaxPool operation                         | uint32_t   | <= 32, but note either 9 or 32 rows will be reduced   | False    |
 * | layout          | The data layout of the data in DST                                          | DataLayout | TILE or ROW_MAJOR                                     | False    |
 * | accumulate      | Whether to accumulate results for large kernels                             | bool       | true, false                                           | False    |
 * | ITERATIONS      | The number of iterations to perform (unused)                                | int        | 1 to 8                                                | False    |
 */
// clang-format on
template <
    int num_rows = 9,
    ckernel::DataLayout layout = ckernel::DataLayout::TILE,
    bool accumulate = false,
    int ITERATIONS = 8,
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void max_reduce_with_indices(uint32_t idst, uint32_t idst_idx, uint32_t chunk = 0) {
    static_assert(num_rows <= 32, "num_rows must be <= 32");
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_max_pool_with_indices,
        (true /* APPROXIMATE */, is_fp32_dest_acc_en, num_rows, ITERATIONS, layout, accumulate),
        idst,
        idst_idx,
        0 /* DST out unused, but required for _llk_math_eltwise_binary_sfpu_params_ */,
        VectorMode::None,
        chunk)));
}

/**
 * Please refer to documentation for any_init.
 */
template <ckernel::DataLayout layout = ckernel::DataLayout::TILE>
ALWI void max_reduce_with_indices_init() {
    MATH((SFPU_BINARY_INIT_FN(
        max_pool_with_indices, sfpu::init_max_pool_with_indices, (true /* APPROXIMATE */, layout))));
}

// clang-format off
/**
 * Performs element-wise add_top_row operation between the top rows of two tiles in DST register.
 * Adds the top four rows of the tile at dst_tile_0 (rows 0-3 of faces 0 and 1) to the top four rows
 * of the tile at dst_tile_1, storing the result in the top four rows of the tile at dst_tile_out.
 * The remaining rows of dst_tile_out are left unchanged.
 * The DST register buffer must be in acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Only 32x32 tile dimensions are supported.
 * All tile indices must reference valid tiles within the DST register.
 * Int32 assumes a native Int32 tile brought into DST by unpack-to-dest (a two's-complement word). A
 * sign-magnitude DST, as produced by promoting an Int8 tile through the FPU with a 32-bit DST, is only
 * correct for non-negative values.
 *
 * | Argument        | Description                                                              | Type      | Valid Range                                           | Required |
 * |-----------------|--------------------------------------------------------------------------|-----------|-------------------------------------------------------|----------|
 * | dst_tile_0      | The index of the first tile in DST register                              | uint32_t  | Must be less than the size of the DST register buffer | True     |
 * | dst_tile_1      | The index of the second tile in DST register                             | uint32_t  | Must be less than the size of the DST register buffer | True     |
 * | dst_tile_out    | The index of the output tile in DST register                             | uint32_t  | Must be less than the size of the DST register buffer | True     |
 * | format          | The data format for the add_top_row operation                            | DataFormat| Float32, Int32, UInt32 (where the arch has UInt32)    | True     |
 */
// clang-format on
template <DataFormat format>
ALWI void sfpu_add_top_row(uint32_t dst_tile_0, uint32_t dst_tile_1, uint32_t dst_tile_out) {
    static_assert(
        format == DataFormat::Float32 || format == DataFormat::Int32 || is_uint32_format(format),
        "Unsupported data format. Supported formats: Float32, Int32, UInt32");

    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_add_top_row,
        (format),
        dst_tile_0,
        dst_tile_1,
        dst_tile_out,
        VectorMode::RC_custom)));
}

/**
 * Please refer to documentation for any_init.
 */
ALWI void sfpu_add_top_row_init() { MATH((SFPU_BINARY_INIT_FN_NO_ARGS(add_top_row, sfpu::init_add_top_row))); }

#ifndef ARCH_QUASAR  // debug halt and Dest readback are BH/WH only
/**
 * Pauses the cores so that the debug interface can be used to inspect the value of the registers.
 *
 * Return value: None
 */
ALWI void dbg_halt() {
    PACK(dbg_thread_halt<ThreadId::PackThreadId>());
    UNPACK(dbg_thread_halt<ThreadId::UnpackThreadId>());
    MATH(dbg_thread_halt<ThreadId::MathThreadId>());
}

/**
 * Resumes the execution of the cores after a debug halt.
 *
 * Return value: None
 */
ALWI void dbg_unhalt() {
    PACK(dbg_thread_unhalt<ThreadId::PackThreadId>());
    UNPACK(dbg_thread_unhalt<ThreadId::UnpackThreadId>());
    MATH(dbg_thread_unhalt<ThreadId::MathThreadId>());
}

// clang-format off
/**
 * Reads the contents of the specified row of the destination register. It reads 8 dwords at a time.
 *
 * | Argument        | Description                                             | Type      | Valid Range  | Required |
 * |-----------------|---------------------------------------------------------|-----------|--------------|----------|
 * | row_addr        | The row address in the destination register to read     | int       |              | True     |
 * | rd_data         | The array of 8 dwords to store the data                 | uint32_t* |              | True     |
 *
 * Return value: None
 */
// clang-format on
ALWI void dbg_read_dest_acc_row(int row_addr, uint32_t* rd_data) {
    MATH((dbg_get_array_row(dbg_array_id::DEST, row_addr, rd_data)));
}

#endif  // !ARCH_QUASAR

// unary_max : if x > value --> x, else value
// clang-format off
/**
 * Performs element-wise computation of:  result = x if x > value , where x is each element of a tile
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
ALWI void unary_max_int32_tile(uint32_t idst, uint32_t param0) {
    // Where the architecture's kernel supports it (ckernel::sfpu::unary_max_min_whole_tile), one kernel call covers
    // the whole tile: the Dest step of each row's SFPLOADMACRO carries across the faces, and the SFPNOPs behind the
    // last row are issued once per tile.
    MATH(if constexpr (ckernel::sfpu::unary_max_min_whole_tile) {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_unary_max_min_int32,
            (true /* IS_MAX */, false /* IS_UINT */, APPROX, 32 /* ITERATIONS */),
            idst,
            VectorMode::RC_custom,
            param0);
        return;
    });
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_unary_max_min_int32,
        (true /* IS_MAX */, false /* IS_UINT */, APPROX),
        idst,
        VectorMode::RC,
        param0));
}

/**
 * Please refer to documentation for any_init.
 */
ALWI void unary_max_int32_tile_init() {
    MATH(SFPU_UNARY_INIT_FN(unary_max_int32, sfpu::unary_max_min_int32_init, (true /* IS_MAX */, false /* IS_UINT */)));
}

#ifdef ARCH_QUASAR
// Quasar has no UInt32 data format. The wrappers are templates so the static_assert fires only when called.
template <bool quasar_unsupported = false>
ALWI void unary_max_uint32_tile([[maybe_unused]] uint32_t idst, [[maybe_unused]] uint32_t param0) {
    static_assert(quasar_unsupported, "unary_max_uint32_tile is not supported on Quasar");
}

template <bool quasar_unsupported = false>
ALWI void unary_max_uint32_tile_init() {
    static_assert(quasar_unsupported, "unary_max_uint32_tile_init is not supported on Quasar");
}
#else
// unary_max : if x > value --> x, else value
// clang-format off
/**
 * Performs element-wise computation of:  result = x if x > value , where x is each element of a tile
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
ALWI void unary_max_uint32_tile(uint32_t idst, uint32_t param0) {
    // One kernel call for the whole tile where the kernel supports it, as in unary_max_int32_tile.
    MATH(if constexpr (ckernel::sfpu::unary_max_min_whole_tile) {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_unary_max_min_int32,
            (true /* IS_MAX */, true /* IS_UINT */, APPROX, 32 /* ITERATIONS */),
            idst,
            VectorMode::RC_custom,
            param0);
        return;
    });
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_unary_max_min_int32,
        (true /* IS_MAX */, true /* IS_UINT */, APPROX),
        idst,
        VectorMode::RC,
        param0));
}

/**
 * Please refer to documentation for any_init.
 */
ALWI void unary_max_uint32_tile_init() {
    MATH(SFPU_UNARY_INIT_FN(unary_max_uint32, sfpu::unary_max_min_int32_init, (true /* IS_MAX */, true /* IS_UINT */)));
}
#endif  // !ARCH_QUASAR

// unary_max : if x > value --> x, else value
// clang-format off
/**
 * Performs element-wise computation of:  result = x if x > value , where x is each element of a tile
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
ALWI void unary_max_tile(uint32_t idst, uint32_t param0) {
    // One kernel call for the whole tile where the kernel supports it, as in unary_max_int32_tile.
    MATH(if constexpr (ckernel::sfpu::unary_max_min_whole_tile) {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_unary_max_min,
            (true /* IS_MAX */, APPROX, 32 /* ITERATIONS */),
            idst,
            VectorMode::RC_custom,
            param0);
        return;
    });
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_unary_max_min,
        (true /* IS_MAX */, APPROX),
        idst,
        VectorMode::RC,
        param0));
}

/**
 * Please refer to documentation for any_init.
 */
ALWI void unary_max_tile_init() { MATH(SFPU_UNARY_INIT_FN(unary_max, sfpu::unary_max_min_init, (true /* IS_MAX */))); }

// clang-format off
/**
 * Treats pairs of numbers as complex numbers and rotates them 90 degrees
 * in the complex plane. The operation is performed on a tile
 * in DST register at index tile_index. The DST register buffer must be in
 * acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                | Type     | Valid Range                                           | Required |
 * |-----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void alt_complex_rotate90_tile(uint32_t idst) {
    MATH(
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_alt_complex_rotate90, (APPROX), idst, VectorMode::RC));
}

/**
 * Please refer to documentation for any_init.
 */
ALWI void alt_complex_rotate90_tile_init() { MATH(SFPU_UNARY_INIT(alt_complex_rotate90)); }

// unary_min : if x < value --> x, else value
// clang-format off
/**
 * Performs element-wise computation of:  result = x if x < value , where x is each element of a tile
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
ALWI void unary_min_int32_tile(uint32_t idst, uint32_t param0) {
    // One kernel call for the whole tile where the kernel supports it, as in unary_max_int32_tile.
    MATH(if constexpr (ckernel::sfpu::unary_max_min_whole_tile) {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_unary_max_min_int32,
            (false /* IS_MAX */, false /* IS_UINT */, APPROX, 32 /* ITERATIONS */),
            idst,
            VectorMode::RC_custom,
            param0);
        return;
    });
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_unary_max_min_int32,
        (false /* IS_MAX */, false /* IS_UINT */, APPROX),
        idst,
        VectorMode::RC,
        param0));
}

/**
 * Please refer to documentation for any_init.
 */
ALWI void unary_min_int32_tile_init() {
    MATH(
        SFPU_UNARY_INIT_FN(unary_min_int32, sfpu::unary_max_min_int32_init, (false /* IS_MAX */, false /* IS_UINT */)));
}

#ifdef ARCH_QUASAR
// Quasar has no UInt32 data format. The wrappers are templates so the static_assert fires only when called.
template <bool quasar_unsupported = false>
ALWI void unary_min_uint32_tile([[maybe_unused]] uint32_t idst, [[maybe_unused]] uint32_t param0) {
    static_assert(quasar_unsupported, "unary_min_uint32_tile is not supported on Quasar");
}

template <bool quasar_unsupported = false>
ALWI void unary_min_uint32_tile_init() {
    static_assert(quasar_unsupported, "unary_min_uint32_tile_init is not supported on Quasar");
}
#else
// unary_min : if x < value --> x, else value
// clang-format off
/**
 * Performs element-wise computation of:  result = x if x < value , where x is each element of a tile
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
ALWI void unary_min_uint32_tile(uint32_t idst, uint32_t param0) {
    // One kernel call for the whole tile where the kernel supports it, as in unary_max_int32_tile.
    MATH(if constexpr (ckernel::sfpu::unary_max_min_whole_tile) {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_unary_max_min_int32,
            (false /* IS_MAX */, true /* IS_UINT */, APPROX, 32 /* ITERATIONS */),
            idst,
            VectorMode::RC_custom,
            param0);
        return;
    });
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_unary_max_min_int32,
        (false /* IS_MAX */, true /* IS_UINT */, APPROX),
        idst,
        VectorMode::RC,
        param0));
}

/**
 * Please refer to documentation for any_init.
 */
ALWI void unary_min_uint32_tile_init() {
    MATH(
        SFPU_UNARY_INIT_FN(unary_min_uint32, sfpu::unary_max_min_int32_init, (false /* IS_MAX */, true /* IS_UINT */)));
}
#endif  // !ARCH_QUASAR

// unary_min : if x < value --> x, else value
// clang-format off
/**
 * Performs element-wise computation of:  result = x if x < value , where x is each element of a tile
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
ALWI void unary_min_tile(uint32_t idst, uint32_t param0) {
    // One kernel call for the whole tile where the kernel supports it, as in unary_max_int32_tile.
    MATH(if constexpr (ckernel::sfpu::unary_max_min_whole_tile) {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_unary_max_min,
            (false /* IS_MAX */, APPROX, 32 /* ITERATIONS */),
            idst,
            VectorMode::RC_custom,
            param0);
        return;
    });
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_unary_max_min,
        (false /* IS_MAX */, APPROX),
        idst,
        VectorMode::RC,
        param0));
}

/**
 * Please refer to documentation for any_init.
 */
ALWI void unary_min_tile_init() { MATH(SFPU_UNARY_INIT_FN(unary_min, sfpu::unary_max_min_init, (false /* IS_MAX */))); }

#if defined(ARCH_BLACKHOLE) || defined(ARCH_WORMHOLE)
ALWI uint32_t get_compute_special_value_flags() {
    uint32_t ret_val = 0;
    MATH((ret_val = llk_math_get_compute_special_value_flags()));
    return ret_val;
}

ALWI uint32_t get_compute_special_value_flags_fpu(uint32_t special_value_flags_reg) {
    uint32_t ret_val = 0;
    MATH((ret_val = llk_math_extract_compute_special_value_flags<true /* isFpu */>(special_value_flags_reg)));
    return ret_val;
}

ALWI uint32_t get_compute_special_value_flags_sfpu(uint32_t special_value_flags_reg) {
    uint32_t ret_val = 0;
    MATH((ret_val = llk_math_extract_compute_special_value_flags<false /* isFpu */>(special_value_flags_reg)));
    return ret_val;
}

ALWI void clear_compute_special_value_flags() { MATH((llk_math_clear_compute_special_value_flags())); }
#endif

}  // namespace ckernel

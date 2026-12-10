// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/common_globals.h"
#if defined(TRISC_MATH) || defined(TRISC_PACK)
#include "ckernel_sfpu_exp.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif

namespace ckernel {
/**
 * Controls whether the fast approximate exponential clamps very negative inputs.
 *
 * ClampToNegative (default): Inputs below ~-88.5 are clamped to -88.5. Safer but slightly slower.
 * None: No input clamping. Faster, but inputs below ~-88.5 will produce incorrect outputs. They
 *     will be guaranteed to be negative, so consider enabling packer ReLU when using this mode.
 */
enum class InputClamping : uint8_t {
    ClampToNegative = 1,
    None = 0,
};

/**
 * Please refer to documentation for any_init.
 *
 * Template scale parameter is used when approx is true and exp_tile is called with scale_en set to
 * true.
 *
 * Also programs the SFPU state that exp_tile's body reads: the shared programmable constants
 * (vConstFloatPrgm0..2, LREG12..14) and, in approx mode, the load macros. Which of them each path
 * reads is in the note on exp_tile.
 */
template <
    bool approx = false,
    uint32_t scale = p_sfpu::kCONST_1_FP32,
    InputClamping input_clamping = InputClamping::ClampToNegative,
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void exp_tile_init() {
    MATH(SFPU_UNARY_INIT_FN(
        exponential,
        sfpu::exp_init,
        (approx, scale, (input_clamping == InputClamping::ClampToNegative), is_fp32_dest_acc_en)));
}

// clang-format off
/**
 * Performs element-wise computation of exponential on each element of a tile
 * in the DST register. The DST register buffer must be in an
 * acquired state via an *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * The body reads SFPU state that exp_tile_init programs and that other SFPU ops' inits
 * (recip_tile_init among them) overwrite. What it reads depends on the mode, the DEST format and
 * the architecture:
 * - approx: LREG12..14 (vConstFloatPrgm0..2) and, unless DISABLE_SFPLOADMACRO, the load macros, on
 *   Wormhole and Blackhole;
 * - accurate on a bf16 DEST: LREG12..13 (vConstFloatPrgm0..1), on Wormhole and Blackhole;
 * - accurate on an fp32 DEST: LREG12..14 (vConstFloatPrgm0..2), on Wormhole and Blackhole.
 * So call exp_tile_init again after any other SFPU init before the next exp_tile. Interleaving ops
 * without their inits silently returns wrong values; there is no assert.
 *
 * Return value: None
 *
 * | Template Parameter      | Description                                                    | Type     | Valid Range      | Default |
 * |-------------------------|----------------------------------------------------------------|----------|------------------|---------|
 * | approx                  | Enable approximate mode.                                       | bool     | true, false      | false   |
 * | scale_en                | Enable input scaling by a constant factor in approximate or non-approximate mode | bool     | true, false      | false   |
 * | input_clamping          | If approx, controls whether very negative inputs are clamped to prevent incorrect outputs | InputClamping | ClampToNegative, None | ClampToNegative |
 * | iterations              | Number of iterations over 32-SFPU lanes to run                 | int      | Positive integer | 8       |
 *
 * | Argument    | Description                                                                | Type     | Valid Range                                           | Required |
 * |-------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst        | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | vector_mode | Specifies the vector mode for computation (default: VectorMode::RC)        | VectorMode | Subject to specific hardware/kernel limits            | False    |
 * | scale       | Scale factor to apply in approximate or non-approximate mode if scale_en is true (default: 0x3F80, 1.0f in FP16b) | uint16_t | Valid FP16b representation                            | False    |
 *
 * The scale is a bfloat16, usually a float32 with its low 16 bits dropped (`scale_fp32 >> 16`, which rounds
 * towards zero). The input is multiplied by the scale before the exponential, so that rounding error is
 * magnified in the result. exp_scaled_tile takes the float32 scale instead.
 */
// clang-format on
template <
    bool approx = false,
    bool scale_en = false,
    InputClamping input_clamping = InputClamping::ClampToNegative,
    int iterations = 8, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void exp_tile(uint32_t idst, VectorMode vector_mode = VectorMode::RC, uint16_t scale = p_sfpu::kCONST_1_FP16B) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_exponential,
        (approx, is_fp32_dest_acc_en, scale_en, iterations, (input_clamping == InputClamping::ClampToNegative)),
        idst,
        vector_mode,
        static_cast<uint32_t>(scale) << 16));
}

/**
 * Init for exp_scaled_tile. Same as exp_tile_init: the template scale is the float32 scale the approximate
 * path bakes into its programmable constants (exp_scaled_tile's runtime scale does not reach that path).
 */
template <
    bool approx = false,
    uint32_t scale = p_sfpu::kCONST_1_FP32,
    InputClamping input_clamping = InputClamping::ClampToNegative,
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void exp_scaled_tile_init() {
    exp_tile_init<approx, scale, input_clamping, is_fp32_dest_acc_en>();
}

// clang-format off
/**
 * Computes exp(scale * x) on each element of a tile in the DST register, with a float32 scale. This is
 * exp_tile<approx, true> (scale_en set) with the scale in float32 rather than bfloat16; everything else,
 * including the SFPU state it reads and its init (exp_scaled_tile_init or exp_tile_init), is as for exp_tile.
 *
 * The accurate paths (approx = false) multiply the input by the full float32 scale before the exponential.
 * The approximate path ignores this argument and takes its scale from the init's template argument, as
 * exp_tile's does.
 *
 * Not available on Quasar: its exp LLK does not support scaling yet.
 *
 * Return value: None
 *
 * | Template Parameter      | Description                                                    | Type     | Valid Range      | Default |
 * |-------------------------|----------------------------------------------------------------|----------|------------------|---------|
 * | approx                  | Enable approximate mode.                                       | bool     | true, false      | false   |
 * | input_clamping          | If approx, controls whether very negative inputs are clamped to prevent incorrect outputs | InputClamping | ClampToNegative, None | ClampToNegative |
 * | iterations              | Number of iterations over 32-SFPU lanes to run                 | int      | Positive integer | 8       |
 *
 * | Argument    | Description                                                                | Type     | Valid Range                                           | Required |
 * |-------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst        | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | scale       | Scale factor the input is multiplied by (e.g. 0x3F800000 for 1.0f)        | uint32_t | Valid FP32 bit pattern (ignored when approx is true)  | True     |
 * | vector_mode | Specifies the vector mode for computation (default: VectorMode::RC)        | VectorMode | Subject to specific hardware/kernel limits            | False    |
 */
// clang-format on
template <
    bool approx = false,
    InputClamping input_clamping = InputClamping::ClampToNegative,
    int iterations = 8,
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void exp_scaled_tile(uint32_t idst, uint32_t scale, VectorMode vector_mode = VectorMode::RC) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_exponential,
        (approx,
         is_fp32_dest_acc_en,
         true /* SCALE_EN */,
         iterations,
         (input_clamping == InputClamping::ClampToNegative)),
        idst,
        vector_mode,
        scale));
}

#ifndef ARCH_QUASAR

/**
 * Pack-thread variant of exp_tile_init. Runs the init on the pack thread
 * to enable FPU/SFPU overlap with math-thread matmul operations.
 * The programmable registers it loads are shared with the math thread's SFPU ops; see exp_tile_init.
 */
template <
    bool approx = false,
    uint32_t scale = 0x3F800000,
    InputClamping input_clamping = InputClamping::ClampToNegative, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void exp_packthread_tile_init() {
    PACK(llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>(
        sfpu::exp_init<approx, scale, (input_clamping == InputClamping::ClampToNegative), is_fp32_dest_acc_en>));
}

/**
 * Pack-thread variant of exp_tile. Runs the exp computation on the pack thread
 * to enable FPU/SFPU overlap with math-thread matmul operations.
 */
template <
    bool approx = false,
    bool scale_en = false,
    InputClamping input_clamping = InputClamping::ClampToNegative,
    int iterations = 8, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void exp_packthread_tile(
    uint32_t idst, VectorMode vector_mode = VectorMode::RC, uint16_t scale = p_sfpu::kCONST_1_FP16B) {
    PACK(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_exponential,
        (approx, is_fp32_dest_acc_en, scale_en, iterations, (input_clamping == InputClamping::ClampToNegative)),
        idst,
        vector_mode,
        static_cast<uint32_t>(scale) << 16));
}

/**
 * Pack-thread variant of exp_scaled_tile_init; see exp_packthread_tile_init.
 */
template <
    bool approx = false,
    uint32_t scale = p_sfpu::kCONST_1_FP32,
    InputClamping input_clamping = InputClamping::ClampToNegative,
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void exp_scaled_packthread_tile_init() {
    exp_packthread_tile_init<approx, scale, input_clamping, is_fp32_dest_acc_en>();
}

/**
 * Pack-thread variant of exp_scaled_tile: exp_packthread_tile with a float32 scale.
 */
template <
    bool approx = false,
    InputClamping input_clamping = InputClamping::ClampToNegative,
    int iterations = 8,
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void exp_scaled_packthread_tile(uint32_t idst, uint32_t scale, VectorMode vector_mode = VectorMode::RC) {
    PACK(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_exponential,
        (approx,
         is_fp32_dest_acc_en,
         true /* SCALE_EN */,
         iterations,
         (input_clamping == InputClamping::ClampToNegative)),
        idst,
        vector_mode,
        scale));
}
#endif
}  // namespace ckernel

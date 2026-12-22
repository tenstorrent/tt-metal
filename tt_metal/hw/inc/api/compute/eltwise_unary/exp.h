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
 * Encoding of exp_tile's runtime scale argument.
 *
 * Bf16 (default): a bfloat16 bit pattern in the low 16 bits (e.g. 0x3F80 for 1.0f). A float32 scale
 *     passed this way has usually been truncated (`scale_fp32 >> 16`), and the exponential magnifies
 *     that rounding error.
 * Fp32: a float32 bit pattern (e.g. 0x3F800000 for 1.0f), used as is.
 */
enum class ScaleDType : uint8_t {
    Bf16 = 0,
    Fp32 = 1,
};

// 1.0f in the given ScaleDType encoding: exp_tile's default scale.
template <ScaleDType scale_dtype>
inline constexpr uint32_t exp_scale_one =
    scale_dtype == ScaleDType::Fp32 ? p_sfpu::kCONST_1_FP32 : p_sfpu::kCONST_1_FP16B;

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
 * | is_fp32_dest_acc_en     | Whether DEST holds float32 values                              | bool     | true, false      | DST_ACCUM_MODE |
 * | scale_dtype             | Encoding of the scale argument (see ScaleDType)                | ScaleDType | Bf16, Fp32     | Bf16    |
 *
 * | Argument    | Description                                                                | Type     | Valid Range                                           | Required |
 * |-------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst        | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | vector_mode | Specifies the vector mode for computation (default: VectorMode::RC)        | VectorMode | Subject to specific hardware/kernel limits            | False    |
 * | scale       | Scale factor the input is multiplied by if scale_en is true, in the scale_dtype encoding (default: 1.0f) | uint32_t | Bf16: bfloat16 bits in the low 16 bits; Fp32: float32 bits, not subnormal | False    |
 *
 * The input is multiplied by the scale before the exponential, so any rounding error in the scale is magnified
 * in the result. With ScaleDType::Bf16 the scale is a bfloat16, usually a float32 with its low 16 bits dropped
 * (`scale_fp32 >> 16`, which rounds towards zero); ScaleDType::Fp32 takes the float32 scale itself.
 *
 * In approximate mode the runtime scale is not read: the scale is exp_tile_init's template argument, which is
 * already float32.
 *
 * Not available with scale_en on Quasar: its exp LLK does not support scaling yet.
 */
// clang-format on
template <
    bool approx = false,
    bool scale_en = false,
    InputClamping input_clamping = InputClamping::ClampToNegative,
    int iterations = 8,
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE,
    ScaleDType scale_dtype = ScaleDType::Bf16>
ALWI void exp_tile(
    uint32_t idst, VectorMode vector_mode = VectorMode::RC, uint32_t scale = exp_scale_one<scale_dtype>) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_exponential,
        (approx,
         is_fp32_dest_acc_en,
         scale_en,
         iterations,
         (input_clamping == InputClamping::ClampToNegative),
         (scale_dtype == ScaleDType::Fp32)),
        idst,
        vector_mode,
        scale));
}

/**
 * Init for exp_nonpositive_tile: exp_tile_init<false>, and on Quasar with an fp32 DEST also the constants
 * exp_nonpositive_tile reads there.
 */
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void exp_nonpositive_tile_init() {
    MATH(SFPU_UNARY_INIT_FN(exponential, sfpu::exp_nonpositive_init, (is_fp32_dest_acc_en)));
}

// clang-format off
/**
 * exp_tile<false> for inputs that are <= 0, -inf or NaN, such as x - max(x) in softmax: for those inputs the result
 * equals exp_tile<false>'s. Positive inputs are not supported and their result is undefined: on Wormhole with an fp32
 * DEST the overflow fix-up is left out, so an input that overflows returns 0, not +inf.
 *
 * Call exp_nonpositive_tile_init<is_fp32_dest_acc_en>() first, with the same is_fp32_dest_acc_en, and again after
 * any other SFPU init. With an fp32 DEST:
 * - Wormhole: the polynomial coefficients are loaded once per call instead of on every row; it reads the same
 *   programmable constants as exp_tile.
 * - Quasar: log2(e), -ln2 and one coefficient come from vConstFloatPrgm0..3, which exp_nonpositive_tile_init
 *   programs, and the other coefficients are loaded once per call.
 * Otherwise (Blackhole, or a bf16 DEST) it is exp_tile<false>.
 *
 * Return value: None
 *
 * | Template Parameter  | Description                                                    | Type | Valid Range      | Default        |
 * |---------------------|----------------------------------------------------------------|------|------------------|----------------|
 * | iterations          | Number of iterations over 32-SFPU lanes to run                 | int  | Positive integer | 8              |
 * | is_fp32_dest_acc_en | Whether DEST is fp32; must match the init call                 | bool | true, false      | DST_ACCUM_MODE |
 *
 * | Argument    | Description                                                                | Type     | Valid Range                                           | Required |
 * |-------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst        | The index of the tile in DST register buffer to perform the computation on | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | vector_mode | Specifies the vector mode for computation (default: VectorMode::RC)        | VectorMode | Subject to specific hardware/kernel limits            | False    |
 */
// clang-format on
template <int iterations = 8, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void exp_nonpositive_tile(uint32_t idst, VectorMode vector_mode = VectorMode::RC) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_exponential_nonpositive,
        (is_fp32_dest_acc_en, iterations),
        idst,
        vector_mode));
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
 * to enable FPU/SFPU overlap with math-thread matmul operations. The scale is as for exp_tile.
 */
template <
    bool approx = false,
    bool scale_en = false,
    InputClamping input_clamping = InputClamping::ClampToNegative,
    int iterations = 8,
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE,
    ScaleDType scale_dtype = ScaleDType::Bf16>
ALWI void exp_packthread_tile(
    uint32_t idst, VectorMode vector_mode = VectorMode::RC, uint32_t scale = exp_scale_one<scale_dtype>) {
    PACK(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_exponential,
        (approx,
         is_fp32_dest_acc_en,
         scale_en,
         iterations,
         (input_clamping == InputClamping::ClampToNegative),
         (scale_dtype == ScaleDType::Fp32)),
        idst,
        vector_mode,
        scale));
}

#endif
}  // namespace ckernel

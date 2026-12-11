// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/common_globals.h"

// Blackhole and Quasar only: ckernel_sfpu_moe_gate_sqrt_softplus.h is placed under their ckernel trees.
#if defined(ARCH_BLACKHOLE) || defined(ARCH_QUASAR)

#ifdef TRISC_MATH
#include "ckernel_sfpu_moe_gate_sqrt_softplus.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif

namespace ckernel {

// clang-format off
/**
 * Performs the MoE gate's (DeepSeek-V4) router activation fused with the expert-bias add over the
 * tiles at idst_x (logits) and idst_bias (bias), in place:
 *
 *   idst_x    = sqrt(softplus(x))          (beta = 1, threshold = 20, as torch.nn.functional.softplus)
 *   idst_bias = sqrt(softplus(x)) + bias
 *
 * softplus is fp32-accurate (~5e-6 relative error over all inputs, see the LLK header), unlike the
 * stock softplus_tile, whose bf16 polynomial has ~1.6e-3 relative error and drops the tail for |x| > 5.
 * Requires fp32 DEST (fp32_dest_acc_en): there is no bf16 rounding step.
 *
 * Both operands stay in DST. The DST register buffer must be in acquired state via *acquire_dst*
 * call. This call is blocking and is only available on the compute engine.
 *
 * Return value: None
 *
 * | Argument       | Description                                                              | Type     | Valid Range                                           | Required |
 * |----------------|--------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst_x         | The index of the tile in DST holding the logits; receives the score      | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | idst_bias      | The index of the tile in DST holding the bias; receives score + bias     | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void moe_gate_sqrt_softplus_add_bias_tile(uint32_t idst_x, uint32_t idst_bias) {
    MATH_WORK((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_moe_gate_sqrt_softplus_add_bias,
        (8 /* ITERATIONS */, is_fp32_dest_acc_en),
        idst_x,
        idst_bias,
        idst_bias,
        VectorMode::RC)));
}

/**
 * Please refer to documentation for any_init.
 */
ALWI void moe_gate_sqrt_softplus_add_bias_tile_init() {
    MATH_WORK((SFPU_BINARY_INIT_FN_NO_ARGS(unused, sfpu::moe_gate_sqrt_softplus_init)));
}

// clang-format off
/**
 * Performs sqrt(softplus(x)) in place on the tile at idst, with torch.nn.functional.softplus
 * beta/threshold semantics:
 *
 *   t = beta * x;  idst = sqrt(t > threshold ? x : softplus(t) / beta)
 *
 * Same fp32-accurate softplus and 23-bit sqrt as moe_gate_sqrt_softplus_add_bias_tile. With a 16-bit
 * DEST the result is rounded to bf16 with round-to-nearest-even before the store.
 *
 * The DST register buffer must be in acquired state via *acquire_dst* call. This call is blocking
 * and is only available on the compute engine.
 *
 * Return value: None
 *
 * | Argument        | Description                                                      | Type     | Valid Range                                           | Required |
 * |-----------------|------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst            | The index of the tile in DST to operate on                       | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | beta            | Softplus beta, as fp32 bits                                      | uint32_t | Greater than 0                                        | True     |
 * | beta_reciprocal | 1 / beta, as fp32 bits                                           | uint32_t | Greater than 0                                        | True     |
 * | threshold       | Softplus threshold on beta * x, as fp32 bits                     | uint32_t | Greater than 0                                        | True     |
 */
// clang-format on
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void sqrt_softplus_tile(uint32_t idst, uint32_t beta, uint32_t beta_reciprocal, uint32_t threshold) {
    MATH_WORK((SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_sqrt_softplus,
        (8 /* ITERATIONS */, is_fp32_dest_acc_en),
        idst,
        VectorMode::RC,
        beta,
        beta_reciprocal,
        threshold)));
}

/**
 * Please refer to documentation for any_init.
 */
ALWI void sqrt_softplus_tile_init() {
    MATH((::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::unused>(sfpu::sqrt_softplus_init)));
}

}  // namespace ckernel

#endif  // ARCH_BLACKHOLE || ARCH_QUASAR

// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <api/compute/reg_api.h>
#include <api/debug/dprint.h>

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/negative.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose_dest.h"
#include "tt-train/sources/ttml/metal/common/compute_utils.hpp"
#include "tt-train/sources/ttml/metal/common/sdpa_compute_utils_common.hpp"

// now we have to multiply result by scaler factor and then apply mask
// we need to transform the attention mask for use in softmax:
// The input `attn_mask` contains 1.0 for valid (keep) positions and 0.0 for masked (drop) positions.
// To convert this into a format compatible with softmax masking:
//   - Subtract 1.0 from the mask, so values become 0.0 (keep) and -1.0 (mask).
//   - Multiply by infinity, resulting in 0.0 for valid entries and -inf for
//   masked ones.
// This way, after applying softmax, masked positions will effectively become zero,
// and only the unmasked positions will retain meaningful attention weights
//
// Note: Does NOT pop the mask tile - caller must pop explicitly when done with the tile.
// This allows reusing the same mask tile for causal masks.
void apply_mask_on_reg(
    const uint32_t register_idx,
    const uint32_t cb_attn_mask,
    const uint32_t scaler_bits,
    const uint32_t minus_one_bits,
    const uint32_t custom_inf_bits) {
    /* The DST register buffer must be in acquired state via *acquire_dst* call.*/

    const uint32_t mask_register = register_idx + 1U;  // mask register should be next to data register
    cb_wait_front(cb_attn_mask, onetile);
    copy_init(cb_attn_mask);
    copy_tile(
        cb_attn_mask,
        /* tile_idx */ 0,
        /* register idx */ mask_register);

    // Apply the attention mask to Q @ K^T scores:
    // masked positions receive 0.0, unmasked positions remain unchanged
    mask_tile_init();
    mask_tile(register_idx, mask_register);

    binop_with_scalar_tile_init();
    mul_unary_tile(register_idx, scaler_bits);       // multiply by scaler factor
    add_unary_tile(mask_register, minus_one_bits);   // subtract 1.0 from mask, so it becomes 0.0 and -1.0
    mul_unary_tile(mask_register, custom_inf_bits);  // multiply by inf to transform mask to 0.0 and -inf

    // Add mask to scaled matmul result:
    // masked positions receive large negative values (will be 0.0 after softmax),
    // unmasked positions remain unchanged
    add_binary_tile_init();
    add_binary_tile(register_idx, mask_register, register_idx);
}

// Recomputes attention weights from pre-softmax scores using stored logsumexp.
// Given raw attention scores S and intermediates[0] = lse (logsumexp),
// computes: P = exp(S - lse)
void apply_statistics_inplace(const uint32_t cb_attention_weights, const uint32_t cb_intermediates) {
    cb_wait_front(cb_attention_weights, onetile);
    cb_wait_front(cb_intermediates, onetile);

    const uint32_t working_reg = 0;

    compute_kernel_hw_startup(cb_attention_weights, cb_intermediates, cb_attention_weights);
    bcast_init<EltwiseBinaryType::ELWSUB, BroadcastType::COL>(cb_attention_weights, cb_intermediates);

    reconfig_data_format(cb_attention_weights, cb_intermediates);
    tile_regs_acquire();
    sub_bcast_cols_init(cb_attention_weights, cb_intermediates);
    sub_tiles_bcast_cols(cb_attention_weights, cb_intermediates, /* tile_idx */ 0, /* tile_idx */ 0, working_reg);

    sdpa_exp_tile_init();
    sdpa_exp_tile(working_reg);
    tile_regs_commit();

    tile_regs_wait();
    cb_pop_front(cb_attention_weights, onetile);
    cb_reserve_back(cb_attention_weights, onetile);
    pack_reconfig_data_format(cb_attention_weights);
    pack_tile(working_reg, cb_attention_weights);
    tile_regs_release();
    cb_push_back(cb_attention_weights, onetile);
}

// Applies softmax statistics (exp(S - lse)) directly on DST registers.
// Scores must already be in DST[scores_reg] from the matmul + mask/scale.
// Default: lse is column-broadcast from cb_intermediates (through SrcB, at TF32) and the fast exp is used.
// SDPA_HIGH_PRECISION: the forward packs lse into every column of its tile (compute_and_pack_lse), and
// cb_intermediates is UnpackToDestFp32, so copy_tile loads it at full FP32: a column broadcast would pass it through
// SrcB at TF32 precision, which for lse ~4e3 is off by up to ~2 and scales the row's P by up to e^2. The accurate exp
// matches the forward's. Leaves SrcA configured for cb_intermediates; the callers reconfigure before their next FPU op.
// Must be called inside a tile_regs_acquire/commit block, after matmul + mask.
void apply_softmax_statistics_on_dst(const uint32_t scores_reg, const uint32_t cb_intermediates) {
#ifdef SDPA_HIGH_PRECISION
    const uint32_t lse_reg = scores_reg + 1U;

    reconfig_data_format_srca(cb_intermediates);
    copy_init(cb_intermediates);
    copy_tile(cb_intermediates, /* tile_idx */ 0, lse_reg);

    sub_binary_tile_init();
    sub_binary_tile(scores_reg, lse_reg, scores_reg);

    // The accurate FP32 exp, as the forward uses (apply_exp_inplace_and_find_exp_sum), so P here matches the forward's.
    exp_tile_init</* approx */ false>();
    exp_tile</* approx */ false>(scores_reg);
#else
    const uint32_t lse_reg = scores_reg + 1U;

    // Reconfigure only SrcB for the B2D broadcast (Float32 intermediates).
    // SrcA is left as-is from the preceding matmul to preserve its format.
    reconfig_data_format_srcb(cb_intermediates);

    // Lightweight MOP reinit for unary_bcast<COL> with B2D path.
    // Only reprograms UNPACK and MATH MOPs — does NOT reset MATH-PACK sync or PACK dest,
    // so it is safe inside an acquire block (unlike the full unary_bcast_init).
    UNPACK((llk_unpack_A_init<BroadcastType::COL, false, EltwiseBinaryReuseDestType::NONE, false>(
        false, false, cb_intermediates)));
    MATH((llk_math_eltwise_unary_datacopy_init<ckernel::DataCopyType::B2D, DST_ACCUM_MODE, BroadcastType::COL>(
        cb_intermediates)));

    unary_bcast<BroadcastType::COL>(cb_intermediates, /* tile_idx */ 0, lse_reg);

    sub_binary_tile_init();
    sub_binary_tile(scores_reg, lse_reg, scores_reg);

    sdpa_exp_tile_init();
    sdpa_exp_tile(scores_reg);
#endif
}

// Computes the per-row scalar u = sum(dO * O) needed for softmax backward.
// This is part of the softmax gradient: dS = P * (dP - u), where u = sum(P * dP) per row.
// Since O = P @ V, we have dP = dO @ V^T, and u = sum(dO * O) row-wise.
// The reduction is done via matmul with a column of ones (cb_mat_mul_reduction).
// Computes u_scalar = rowsum(dO * O). cb_u_scalar_row is always used as scratch for the reduction.
// PackLocal: leave the result in cb_u_scalar_row for the caller's dS (the caller pops it).
// PackOutput: also pack a copy to cb_u_scaler_output (for DRAM flush to the KV kernel).
// Both packs happen directly from DST at full FP32 precision, avoiding a separate copy-pack cycle.
// SDPA_HIGH_PRECISION: the row sum is formed exactly (hi + lo) and u goes to cb_u_exact in every column, for
// compute_grad_scores; finalize_grad_query_row sends the corrected u to cb_u_scaler_output at the end of the row, so
// the K/V loop must run (PackLocal).
template <bool PackLocal, bool PackOutput>
void compute_u_scalar_row(
    const uint32_t cb_grad_output,
    const uint32_t cb_attn_output,
    /*output result*/ const uint32_t cb_u_scalar_row,
    /*mutmul reduction*/ const uint32_t cb_mat_mul_reduction,
    const uint32_t tiles_per_row,
    const uint32_t scaler_bits,
    const uint32_t cb_u_scaler_output,
    /* FP32 copy of the partial sums, UnpackToDestFp32 */ const uint32_t cb_u_exact,
    /* their TF32 remainder */ const uint32_t cb_u_lo) {
    static_assert(PackLocal || PackOutput, "compute_u_scalar_row: the result must be packed somewhere");
#ifdef SDPA_HIGH_PRECISION
    static_assert(PackLocal, "compute_u_scalar_row: high_precision corrects u in the grad_Q K/V loop");
    const uint32_t accum_register = 0;
    const uint32_t hi_register = 1U;
    // 1. Per-column partial sums of dO * O over the feature tiles, in FP32 DST.
#ifdef ATTN_OUTPUT_FP32
    // O is FP32 (the forward ran with high_precision) and cb_attn_output UnpackToDestFp32: form the products on the
    // SFPU from exact copies of dO (bf16) and O. With bf16 O, u = rowsum(dO * O) is off by O's rounding, and where the
    // softmax is peaked and the scores large, dS = P (dP - u) no longer sums to zero per row; through the scores that
    // skews the gradient along the attention temperature (the context norm's direction) by several percent.
    const uint32_t do_register = 1U;
    const uint32_t o_register = 2U;
    tile_regs_acquire();
    for (uint32_t tile_idx = 0; tile_idx < tiles_per_row; ++tile_idx) {
        const uint32_t prod_register = tile_idx == 0U ? accum_register : do_register;
        reconfig_data_format_srca(cb_grad_output);
        copy_init(cb_grad_output);
        copy_tile(cb_grad_output, tile_idx, prod_register);
        reconfig_data_format_srca(cb_grad_output, cb_attn_output);
        copy_init(cb_attn_output);
        copy_tile(cb_attn_output, tile_idx, o_register);
        mul_binary_tile_init();
        mul_binary_tile(prod_register, o_register, prod_register);
        if (tile_idx > 0U) {
            add_binary_tile_init();
            add_binary_tile(accum_register, do_register, accum_register);
        }
    }
    tile_regs_commit();
#else
    // using binary_tiles_init function instead of specific mul_init() because specific one doesn't support
    // accumulation to dest regs
    reconfig_data_format(cb_grad_output, cb_attn_output);
    binary_tiles_init<true, EltwiseBinaryType::ELWMUL>(cb_grad_output, cb_attn_output, /*acc_to_dest*/ true);
    tile_regs_acquire();
    for (uint32_t tile_idx = 0; tile_idx < tiles_per_row; ++tile_idx) {
        mul_tiles(
            cb_grad_output,
            cb_attn_output,
            /* tile_idx */ tile_idx,
            /* tile_idx */ tile_idx,
            /* dst_reg_idx*/ accum_register);
    }
    tile_regs_commit();
#endif

    cb_reserve_back(cb_u_scalar_row, onetile);
    cb_reserve_back(cb_u_exact, onetile);
    tile_regs_wait();
    pack_reconfig_data_format(cb_u_scalar_row);
    pack_tile(accum_register, cb_u_scalar_row);
    pack_reconfig_data_format(cb_u_scalar_row, cb_u_exact);
    pack_tile(accum_register, cb_u_exact);
    tile_regs_release();
    cb_push_back(cb_u_scalar_row, onetile);
    cb_push_back(cb_u_exact, onetile);

    // 2. The row sum runs as an FPU matmul against the reduction tile, which reads its operand at TF32: summing the
    // 32 partials that way truncates each one, unlike dP, and in rows where dS = P (dP - u) nearly cancels (peaked
    // softmax, large keys) that inconsistency dominates dQ. So split each partial into hi = its TF32 value (what the
    // unpacker reads: copy_tile through SrcA) and lo = partial - hi (exact, on the SFPU), and sum both: u = rowsum(hi)
    // + rowsum(lo), with hi read exactly and lo small enough that its TF32 rounding is negligible.
    cb_wait_front(cb_u_scalar_row, onetile);
    cb_wait_front(cb_u_exact, onetile);
    cb_reserve_back(cb_u_lo, onetile);
    tile_regs_acquire();
    reconfig_data_format_srca(cb_u_exact);
    copy_init(cb_u_exact);
    copy_tile(cb_u_exact, /* tile_idx */ 0, accum_register);  // FP32 partials
    reconfig_data_format_srca(cb_u_exact, cb_u_scalar_row);
    copy_init(cb_u_scalar_row);
    copy_tile(cb_u_scalar_row, /* tile_idx */ 0, hi_register);  // through SrcA: their TF32 values
    sub_binary_tile_init();
    sub_binary_tile(accum_register, hi_register, accum_register);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_u_exact, cb_u_lo);
    pack_tile(accum_register, cb_u_lo);
    tile_regs_release();
    cb_push_back(cb_u_lo, onetile);
    cb_pop_front(cb_u_exact, onetile);

    // 3. u = rowsum(hi) + rowsum(lo), both matmuls accumulating into one DST register.
    cb_wait_front(cb_u_lo, onetile);
    tile_regs_acquire();
    reconfig_data_format(cb_u_scalar_row, cb_mat_mul_reduction);

    // This call is required to set up the matmul correctly
    matmul_init(cb_u_scalar_row, cb_mat_mul_reduction, /* transpose */ 0);
    matmul_tiles(
        cb_u_scalar_row,
        cb_mat_mul_reduction,
        /* tile_idx */ 0,
        /* tile_idx */ 0,
        /* dst_reg_idx*/ accum_register);
    reconfig_data_format_srca(cb_u_scalar_row, cb_u_lo);
    matmul_tiles(
        cb_u_lo,
        cb_mat_mul_reduction,
        /* tile_idx */ 0,
        /* tile_idx */ 0,
        /* dst_reg_idx*/ accum_register);
    tile_regs_commit();

    tile_regs_wait();
    cb_pop_front(cb_u_scalar_row, onetile);
    cb_pop_front(cb_u_lo, onetile);
    cb_reserve_back(cb_u_scalar_row, onetile);
    pack_reconfig_data_format(cb_u_scalar_row);
    pack_tile(accum_register, cb_u_scalar_row);

    // u (in every column: the reduction tile is all ones) for compute_grad_scores, read back at full FP32. The u the
    // KV kernel uses goes out at the end of the row, corrected (finalize_grad_query_row).
    cb_reserve_back(cb_u_exact, onetile);
    pack_reconfig_data_format(cb_u_scalar_row, cb_u_exact);
    pack_tile(accum_register, cb_u_exact);
    cb_push_back(cb_u_exact, onetile);

    tile_regs_release();
    cb_push_back(cb_u_scalar_row, onetile);
#else
    (void)cb_u_exact;  // high-precision mode only
    (void)cb_u_lo;
    const uint32_t accum_register = 0;
    // using binary_tiles_init function instead of specific mul_init() because specific one doesn't support
    // accumulation to dest regs
    reconfig_data_format(cb_grad_output, cb_attn_output);
    binary_tiles_init<true, EltwiseBinaryType::ELWMUL>(cb_grad_output, cb_attn_output, /*acc_to_dest*/ true);
    tile_regs_acquire();
    for (uint32_t tile_idx = 0; tile_idx < tiles_per_row; ++tile_idx) {
        mul_tiles(
            cb_grad_output,
            cb_attn_output,
            /* tile_idx */ tile_idx,
            /* tile_idx */ tile_idx,
            /* dst_reg_idx*/ accum_register);
    }
    tile_regs_commit();

    pack_reconfig_data_format(cb_u_scalar_row);
    cb_reserve_back(cb_u_scalar_row, onetile);
    tile_regs_wait();
    pack_tile(accum_register, cb_u_scalar_row);
    tile_regs_release();
    cb_push_back(cb_u_scalar_row, onetile);

    cb_wait_front(cb_u_scalar_row, onetile);
    tile_regs_acquire();
    reconfig_data_format(cb_u_scalar_row, cb_mat_mul_reduction);

    // This call is required to set up the matmul correctly
    matmul_init(cb_u_scalar_row, cb_mat_mul_reduction, /* transpose */ 0);
    matmul_tiles(
        cb_u_scalar_row,
        cb_mat_mul_reduction,
        /* tile_idx */ 0,
        /* tile_idx */ 0,
        /* dst_reg_idx*/ accum_register);
    tile_regs_commit();

    tile_regs_wait();
    cb_pop_front(cb_u_scalar_row, onetile);
    if constexpr (PackLocal) {
        cb_reserve_back(cb_u_scalar_row, onetile);
        pack_reconfig_data_format(cb_u_scalar_row);
        pack_tile(accum_register, cb_u_scalar_row);
    }

    if constexpr (PackOutput) {
        cb_reserve_back(cb_u_scaler_output, onetile);
        // The last configured PACK target is cb_u_scalar_row either way (the scratch pack above).
        pack_reconfig_data_format(cb_u_scalar_row, cb_u_scaler_output);
        pack_tile(accum_register, cb_u_scaler_output);
        cb_push_back(cb_u_scaler_output, onetile);
    }

    tile_regs_release();
    if constexpr (PackLocal) {
        cb_push_back(cb_u_scalar_row, onetile);
    }
#endif
}

// Gated-attention backward epilogue inputs (forward: Y = O * sigmoid(G), where O = P @ V).
// Given upstream dY, the gated forward output Y and the gate G, produces per tile:
//   s  = sigmoid(G)
//   dO = dY * s                      -> cb_gated_grad_output_local (operand for dP = dO @ V^T)
//                                    -> cb_gated_grad_output       (DRAM handoff to the KV kernel)
//   dG = dY * Y * (1 - s)            -> cb_grad_gate
// dG uses the identity dY*O*s*(1-s) == dY*Y*(1-s), so the ungated O is never needed.
// The (1 - s) factor is formed as dY - dY*s to avoid a constant-one tile.
// u = rowsum(dO * O) == rowsum(dY * Y), so the caller keeps computing u from raw dY and Y.
//
// All three outputs are BF16 so the Q kernel's own dP matmul and the KV kernel (reading the
// DRAM copy) consume bit-identical dO. The same DST register is packed twice (local + DRAM
// copy) because a CB has a single consumer and compute and writer both need dO.
//
// Each output is packed only when requested: PackLocal (the Q kernel's own dP, i.e. grad_Q), PackOutput (the KV
// kernel's dO) and PackGradGate (grad_gate). Unrequested output CBs are not touched and need not exist.
//
// Does NOT pop cb_grad_output / cb_attn_output / cb_gate — the caller owns them.
// Leaves the PACK format configured for BF16; callers whose next pack is FP32 must reconfigure.
template <bool PackLocal, bool PackOutput, bool PackGradGate>
void compute_gated_grad_output_and_grad_gate(
    const uint32_t cb_grad_output,
    const uint32_t cb_attn_output,
    const uint32_t cb_gate,
    /* output dO (compute-local) */ const uint32_t cb_gated_grad_output_local,
    /* output dO (to writer) */ const uint32_t cb_gated_grad_output,
    /* output dG (to writer) */ const uint32_t cb_grad_gate,
    const uint32_t tiles_per_row) {
    static_assert(
        PackLocal || PackOutput || PackGradGate, "compute_gated_grad_output_and_grad_gate: nothing to produce");
    cb_wait_front(cb_gate, tiles_per_row);

    if constexpr (PackLocal) {
        cb_reserve_back(cb_gated_grad_output_local, tiles_per_row);
    }
    if constexpr (PackOutput) {
        cb_reserve_back(cb_gated_grad_output, tiles_per_row);
    }
    if constexpr (PackGradGate) {
        cb_reserve_back(cb_grad_gate, tiles_per_row);
    }

    constexpr uint32_t sig_reg = 0;         // sigmoid(G)
    constexpr uint32_t gated_reg = 1U;      // dY, then dY * s
    constexpr uint32_t grad_gate_reg = 2U;  // Y, then Y * dY * (1 - s)
    constexpr uint32_t tmp_reg = 3U;        // dY, then dY * (1 - s)

    // The previous PACK target may be the FP32 u_scaler; all three outputs here are BF16, so reconfigure
    // unconditionally to one that exists.
    constexpr bool kFirstPackIsLocal = PackLocal;
    constexpr bool kFirstPackIsOutput = !PackLocal && PackOutput;
    pack_reconfig_data_format(
        kFirstPackIsLocal ? cb_gated_grad_output_local : (kFirstPackIsOutput ? cb_gated_grad_output : cb_grad_gate));

    // G, dY and Y share format and tile shape, so one unpack config serves all three copies.
    reconfig_data_format(cb_gate, cb_gate);
    copy_init(cb_gate);
    sigmoid_tile_init();
    mul_binary_tile_init();
    sub_binary_tile_init();

    for (uint32_t tile_idx = 0; tile_idx < tiles_per_row; ++tile_idx) {
        tile_regs_acquire();

        copy_tile(cb_gate, tile_idx, sig_reg);
        sigmoid_tile(sig_reg);

        copy_tile(cb_grad_output, tile_idx, gated_reg);  // dY in gated_reg
        if constexpr (PackGradGate) {
            copy_tile(cb_grad_output, tile_idx, tmp_reg);        // dY in tmp_reg
            copy_tile(cb_attn_output, tile_idx, grad_gate_reg);  // Y in grad_gate_reg
        }

        mul_binary_tile(gated_reg, sig_reg, gated_reg);  // dO = dY * s
        if constexpr (PackGradGate) {
            sub_binary_tile(tmp_reg, gated_reg, tmp_reg);            // dY * (1 - s) = dY - dO
            mul_binary_tile(grad_gate_reg, tmp_reg, grad_gate_reg);  // dG = Y * dY * (1 - s) = Y * (dY - dO)
        }

        tile_regs_commit();

        tile_regs_wait();
        if constexpr (PackLocal) {
            pack_tile(gated_reg, cb_gated_grad_output_local);
        }
        if constexpr (PackOutput) {
            pack_tile(gated_reg, cb_gated_grad_output);
        }
        if constexpr (PackGradGate) {
            pack_tile(grad_gate_reg, cb_grad_gate);
        }
        tile_regs_release();
    }

    if constexpr (PackLocal) {
        cb_push_back(cb_gated_grad_output_local, tiles_per_row);
    }
    if constexpr (PackOutput) {
        cb_push_back(cb_gated_grad_output, tiles_per_row);
    }
    if constexpr (PackGradGate) {
        cb_push_back(cb_grad_gate, tiles_per_row);
    }
}

// Computes gradient w.r.t. attention weights: dP = dO @ V^T
// This is the first step in the backward chain from output gradient to score gradient.
// Input: dO (grad_output) and V (value), Output: dP (grad_attn_weights)
void compute_grad_attn_weights(
    const uint32_t cb_grad_output,
    const uint32_t cb_value,
    const uint32_t tiles_per_row,
    const uint32_t cb_grad_attn_weights,
    const uint32_t cb_prev_pack,
    const uint32_t scaler_bits) {
    reconfig_data_format(cb_grad_output, cb_value);
    // This call is required to set up the matmul correctly
    matmul_init(cb_grad_output, cb_value, /* transpose */ 1);
    tile_regs_acquire();
    for (uint32_t tile_idx = 0; tile_idx < tiles_per_row; ++tile_idx) {
        matmul_tiles(
            cb_grad_output,
            cb_value,
            /* tile_idx */ tile_idx,
            /* tile_idx */ tile_idx,
            /* dst_reg_idx*/ 0);
    }
    tile_regs_commit();

    tile_regs_wait();
    cb_reserve_back(cb_grad_attn_weights, onetile);
    // 2-arg pack_reconfig: skip reprogram if new PACK format matches the previously-configured one.
    pack_reconfig_data_format(cb_prev_pack, cb_grad_attn_weights);
    pack_tile(0, cb_grad_attn_weights);
    tile_regs_release();

    cb_push_back(cb_grad_attn_weights, onetile);
}

#ifdef SDPA_HIGH_PRECISION
// DST[grad_reg] = dP - u in FP32. dP (cb_grad_attn_weights) and u (cb_u, u in every column) are UnpackToDestFp32 CBs,
// copied straight to DST and subtracted on the SFPU: an FPU sub_tiles_bcast_cols reads both at TF32, and where the
// softmax is peaked dP - u nearly cancels, so that rounding dominated dS (and, through large keys, dQ).
// Leaves SrcA configured for cb_u and SrcB for cb_srcb (the dS output CB, default unpack mode, FP32): the dS / P^T
// matmuls that follow read their in0 through SrcB without reconfiguring it, as the FPU bcast subtract this replaces
// left it on an FP32 CB. scratch_reg must differ from grad_reg.
void load_dp_minus_u_fp32(
    const uint32_t cb_grad_attn_weights,
    const uint32_t cb_u,
    const uint32_t grad_reg,
    const uint32_t scratch_reg,
    const uint32_t cb_srcb) {
    reconfig_data_format_srca(cb_grad_attn_weights);
    copy_init(cb_grad_attn_weights);
    copy_tile(cb_grad_attn_weights, /* tile_idx */ 0, grad_reg);
    reconfig_data_format_srca(cb_grad_attn_weights, cb_u);
    copy_init(cb_u);
    copy_tile(cb_u, /* tile_idx */ 0, scratch_reg);
    sub_binary_tile_init();
    sub_binary_tile(grad_reg, scratch_reg, grad_reg);
    reconfig_data_format_srcb(cb_srcb);
}
#endif

// Computes gradient w.r.t. pre-softmax scores (softmax backward pass).
// Formula: dS = P * (dP - u) * scale, where:
//   - P = attention_weights (softmax output)
//   - dP = grad_attn_weights (gradient from dO @ V^T)
//   - u = u_scalar_row (per-row sum: sum(dO * O))
//   - scale = 1/sqrt(d_k) applied here for numerical stability in subsequent matmuls
// SDPA_HIGH_PRECISION: dP - u is formed in FP32 on the SFPU (load_dp_minus_u_fp32), and dS is also accumulated over
// the row's key tiles into cb_ds_sum for finalize_grad_query_row.
void compute_grad_scores(
    const uint32_t cb_grad_attn_weights,
    const uint32_t cb_attention_weights,
    const uint32_t cb_u_scalar_row,
    const uint32_t scaler_bits,
    /* output */ const uint32_t cb_grad_scores,
    /* running sum of dS over the row's key tiles (L1 accumulate) */ const uint32_t cb_ds_sum,
    const bool ds_sum_first) {
#ifdef SDPA_HIGH_PRECISION
    cb_wait_front(cb_grad_attn_weights, onetile);
    cb_wait_front(cb_u_scalar_row, onetile);

    const uint32_t grad_reg = 0;
    const uint32_t attn_weights_reg = 1U;

    tile_regs_acquire();
    load_dp_minus_u_fp32(cb_grad_attn_weights, cb_u_scalar_row, grad_reg, attn_weights_reg + 1U, cb_grad_scores);

    reconfig_data_format_srca(cb_u_scalar_row, cb_attention_weights);
    copy_init(cb_attention_weights, /*transpose=*/0);
    copy_tile(cb_attention_weights, /* tile_idx */ 0, /* register idx */ attn_weights_reg);

    mul_binary_tile_init();
    mul_binary_tile(grad_reg, attn_weights_reg, grad_reg);

    binop_with_scalar_tile_init();
    mul_unary_tile(grad_reg, scaler_bits);

    tile_regs_commit();

    tile_regs_wait();
    cb_reserve_back(cb_grad_scores, onetile);
    // 2-arg pack_reconfig: skip reprogram if new PACK format matches the previously-configured one.
    pack_reconfig_data_format(cb_grad_attn_weights, cb_grad_scores);
    pack_tile(grad_reg, cb_grad_scores);
    // dS summed over the row's key tiles, elementwise; finalize_grad_query_row reduces it to the row sums.
    if (ds_sum_first) {
        cb_reserve_back(cb_ds_sum, onetile);
        pack_tile(grad_reg, cb_ds_sum);
    } else {
        pack_reconfig_l1_acc(true);
        pack_tile(grad_reg, cb_ds_sum);
        pack_reconfig_l1_acc(false);
        cb_pop_front(cb_ds_sum, onetile);
        cb_reserve_back(cb_ds_sum, onetile);
    }
    tile_regs_release();
    cb_push_back(cb_grad_scores, onetile);
    cb_push_back(cb_ds_sum, onetile);
#else
    (void)cb_ds_sum;  // high-precision mode only
    (void)ds_sum_first;
    cb_wait_front(cb_grad_attn_weights, onetile);
    cb_wait_front(cb_u_scalar_row, onetile);

    const uint32_t grad_reg = 0;
    const uint32_t attn_weights_reg = 1U;

    tile_regs_acquire();
    reconfig_data_format(cb_grad_attn_weights, cb_u_scalar_row);
    sub_bcast_cols_init(cb_grad_attn_weights, cb_u_scalar_row);
    sub_tiles_bcast_cols(
        cb_grad_attn_weights,
        cb_u_scalar_row,
        /* tile_idx */ 0,
        /* tile_idx */ 0,
        grad_reg);

    reconfig_data_format_srca(cb_grad_attn_weights, cb_attention_weights);
    copy_init(cb_attention_weights, /*transpose=*/0);
    copy_tile(cb_attention_weights, /* tile_idx */ 0, /* register idx */ attn_weights_reg);

    mul_binary_tile_init();
    mul_binary_tile(grad_reg, attn_weights_reg, grad_reg);

    binop_with_scalar_tile_init();
    mul_unary_tile(grad_reg, scaler_bits);

    tile_regs_commit();

    tile_regs_wait();
    cb_reserve_back(cb_grad_scores, onetile);
    // 2-arg pack_reconfig: skip reprogram if new PACK format matches the previously-configured one.
    pack_reconfig_data_format(cb_grad_attn_weights, cb_grad_scores);
    pack_tile(grad_reg, cb_grad_scores);
    tile_regs_release();
    cb_push_back(cb_grad_scores, onetile);
#endif
}

// KV-kernel variant of the softmax backward: computes dS and, from the same DST acquire
// region, produces both transposed matmul operands:
//   dS   = P * (dP - u) * scale         (same op order as compute_grad_scores — bit-identical)
//   dS^T -> cb_grad_scores_transposed   (for dK = dS^T @ Q)
//   P^T  -> cb_attn_weights_transposed  (for dV = P^T @ dO)
// P is already resident in DST for the dS multiply (full-FP32 copy_tile from
// cb_attention_weights, which mul_binary_tile leaves intact), and dS is produced in DST —
// so both are transposed in place with the 32-bit transpose_dest and packed directly.
// This removes the former pack->CB->unpack roundtrip per transpose (transpose_tile_fpu)
// from the inner loop. The transposes are lossless permutations of FP32 DST values, so
// results are bit-identical to the UnpackToDestFp32 roundtrip path this replaces — that
// path was already exact; the precision gain over the original TF32-SrcA transposes came
// from the earlier UnpackToDestFp32 change, not from this restructuring.
//
// transpose_dest_init records math replay-buffer slots [16,32) and reprograms the math
// MOP/addr-mods. That is safe here: every MOP-driven op of this region (bcast sub,
// copy_tile) has already executed by then, and downstream consumers re-init their own
// state per call (matmul_init per phase, sub_bcast_cols_init per iteration).
//
// PackAttnWeightsTransposed: also produce P^T (only grad_V needs it). Without it the last PACK target is
// cb_grad_scores_transposed instead of cb_attn_weights_transposed.
template <bool PackAttnWeightsTransposed>
void compute_grad_scores_and_transposes(
    const uint32_t cb_grad_attn_weights,
    const uint32_t cb_attention_weights,
    const uint32_t cb_u_scalar_row,
    const uint32_t scaler_bits,
    /* output dS^T */ const uint32_t cb_grad_scores_transposed,
    /* output P^T */ const uint32_t cb_attn_weights_transposed) {
#ifdef SDPA_HIGH_PRECISION
    cb_wait_front(cb_grad_attn_weights, onetile);
    cb_wait_front(cb_attention_weights, onetile);
    cb_wait_front(cb_u_scalar_row, onetile);

    const uint32_t grad_reg = 0;
    const uint32_t attn_weights_reg = 1U;

    tile_regs_acquire();
    load_dp_minus_u_fp32(
        cb_grad_attn_weights, cb_u_scalar_row, grad_reg, attn_weights_reg + 1U, cb_grad_scores_transposed);

    reconfig_data_format_srca(cb_u_scalar_row, cb_attention_weights);
    copy_init(cb_attention_weights);
    copy_tile(cb_attention_weights, /* tile_idx */ 0, /* register idx */ attn_weights_reg);

    mul_binary_tile_init();
    mul_binary_tile(grad_reg, attn_weights_reg, grad_reg);

    binop_with_scalar_tile_init();
    mul_unary_tile(grad_reg, scaler_bits);

    // In-place 32-bit tile transposes (DST holds FP32; one init serves both calls).
    transpose_dest_init</* is_32bit */ true>(cb_attention_weights);
    transpose_dest</* is_32bit */ true>(grad_reg);  // dS -> dS^T
    if constexpr (PackAttnWeightsTransposed) {
        transpose_dest</* is_32bit */ true>(attn_weights_reg);  // P  -> P^T
    }

    tile_regs_commit();

    tile_regs_wait();
    cb_reserve_back(cb_grad_scores_transposed, onetile);
    if constexpr (PackAttnWeightsTransposed) {
        cb_reserve_back(cb_attn_weights_transposed, onetile);
    }
    // 2-arg pack_reconfig: skip reprogram if new PACK format matches the previously-configured one.
    pack_reconfig_data_format(cb_grad_attn_weights, cb_grad_scores_transposed);
    pack_tile(grad_reg, cb_grad_scores_transposed);
    if constexpr (PackAttnWeightsTransposed) {
        pack_reconfig_data_format(cb_grad_scores_transposed, cb_attn_weights_transposed);
        pack_tile(attn_weights_reg, cb_attn_weights_transposed);
    }
    tile_regs_release();
    cb_push_back(cb_grad_scores_transposed, onetile);
    if constexpr (PackAttnWeightsTransposed) {
        cb_push_back(cb_attn_weights_transposed, onetile);
    }
#else
    cb_wait_front(cb_grad_attn_weights, onetile);
    cb_wait_front(cb_attention_weights, onetile);
    cb_wait_front(cb_u_scalar_row, onetile);

    const uint32_t grad_reg = 0;
    const uint32_t attn_weights_reg = 1U;

    tile_regs_acquire();
    reconfig_data_format(cb_grad_attn_weights, cb_u_scalar_row);
    sub_bcast_cols_init(cb_grad_attn_weights, cb_u_scalar_row);
    sub_tiles_bcast_cols(
        cb_grad_attn_weights,
        cb_u_scalar_row,
        /* tile_idx */ 0,
        /* tile_idx */ 0,
        grad_reg);

    reconfig_data_format_srca(cb_grad_attn_weights, cb_attention_weights);
    copy_init(cb_attention_weights);
    copy_tile(cb_attention_weights, /* tile_idx */ 0, /* register idx */ attn_weights_reg);

    mul_binary_tile_init();
    mul_binary_tile(grad_reg, attn_weights_reg, grad_reg);

    binop_with_scalar_tile_init();
    mul_unary_tile(grad_reg, scaler_bits);

    // In-place 32-bit tile transposes (DST holds FP32; one init serves both calls).
    transpose_dest_init</* is_32bit */ true>(cb_attention_weights);
    transpose_dest</* is_32bit */ true>(grad_reg);  // dS -> dS^T
    if constexpr (PackAttnWeightsTransposed) {
        transpose_dest</* is_32bit */ true>(attn_weights_reg);  // P  -> P^T
    }

    tile_regs_commit();

    tile_regs_wait();
    cb_reserve_back(cb_grad_scores_transposed, onetile);
    if constexpr (PackAttnWeightsTransposed) {
        cb_reserve_back(cb_attn_weights_transposed, onetile);
    }
    // 2-arg pack_reconfig: skip reprogram if new PACK format matches the previously-configured one.
    pack_reconfig_data_format(cb_grad_attn_weights, cb_grad_scores_transposed);
    pack_tile(grad_reg, cb_grad_scores_transposed);
    if constexpr (PackAttnWeightsTransposed) {
        pack_reconfig_data_format(cb_grad_scores_transposed, cb_attn_weights_transposed);
        pack_tile(attn_weights_reg, cb_attn_weights_transposed);
    }
    tile_regs_release();
    cb_push_back(cb_grad_scores_transposed, onetile);
    if constexpr (PackAttnWeightsTransposed) {
        cb_push_back(cb_attn_weights_transposed, onetile);
    }
#endif
}

// grad_V-only counterpart of compute_grad_scores_and_transposes: P^T for dV = P^T @ dO, without dP, u or dS.
// P is copied to DST at full FP32 (cb_attention_weights is unpack-to-dest FP32), transposed in place with the
// 32-bit transpose_dest and packed to cb_attn_weights_transposed, the same path as P^T above — bit-identical.
// The caller's previous unpack operands are not known here, so both sources are reconfigured unconditionally:
// SrcA for the P copy, and SrcB for the P^T operand of the caller's update_grad_value matmul (matmul_init only
// asserts the unpack formats, it does not program them; the full variant sets SrcB through its u_scaler bcast).
// Leaves cb_attn_weights_transposed as the last PACK target, like the full variant. Does NOT pop P.
void compute_attn_weights_transposed(
    const uint32_t cb_attention_weights, /* output P^T */ const uint32_t cb_attn_weights_transposed) {
    cb_wait_front(cb_attention_weights, onetile);

    const uint32_t attn_weights_reg = 0;

    tile_regs_acquire();
    reconfig_data_format(cb_attention_weights, cb_attn_weights_transposed);
    copy_init(cb_attention_weights);
    copy_tile(cb_attention_weights, /* tile_idx */ 0, /* register idx */ attn_weights_reg);

    transpose_dest_init</* is_32bit */ true>(cb_attention_weights);
    transpose_dest</* is_32bit */ true>(attn_weights_reg);  // P -> P^T

    tile_regs_commit();

    tile_regs_wait();
    cb_reserve_back(cb_attn_weights_transposed, onetile);
    // 2-arg pack_reconfig: the previous PACK target is P itself (cb_attention_weights).
    pack_reconfig_data_format(cb_attention_weights, cb_attn_weights_transposed);
    pack_tile(attn_weights_reg, cb_attn_weights_transposed);
    tile_regs_release();
    cb_push_back(cb_attn_weights_transposed, onetile);
}

// Computes gradient w.r.t. Query tensor: dQ = dS @ K
// where dS = scaled gradient w.r.t. scores (already includes 1/sqrt(d_k) scaling).
// Uses L1 accumulation to accumulate across sequence blocks (do_accumulate=true).
void update_grad_query(
    const uint32_t cb_grad_scores,
    const uint32_t cb_key,
    const uint32_t cb_grad_query_accum,
    const uint32_t tiles_per_row,
    const uint32_t block_size,
    const bool do_accumulate = false) {
    cb_wait_front(cb_grad_scores, onetile);

    // 2-arg pack_reconfig: skip reprogram if new PACK format matches the previously-configured one.
    pack_reconfig_data_format(cb_grad_scores, cb_grad_query_accum);
    // First iteration: reserve space for result
    // Subsequent iterations: enable L1 accumulation to add to existing values
    if (!do_accumulate) {
        cb_reserve_back(cb_grad_query_accum, tiles_per_row);
    } else {
        // This function would ideally be called after other initialization functions that initialize the packer for a
        // specific operation.
        pack_reconfig_l1_acc(true);
    }

    for (uint32_t tile_idx = 0; tile_idx < tiles_per_row; tile_idx += block_size) {
        tile_regs_acquire();
        reconfig_data_format_srca(cb_grad_query_accum, cb_key);
        matmul_init(cb_grad_scores, cb_key, /*transpose*/ 0);
        for (uint32_t block_idx = 0; block_idx < block_size; ++block_idx) {
            matmul_tiles(
                cb_grad_scores,
                cb_key,
                /* tile_idx */ 0,
                /* tile_idx */ tile_idx + block_idx,
                /* dst_reg_idx*/ block_idx);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t block_idx = 0; block_idx < block_size; ++block_idx) {
            pack_tile(/*dst_reg_idx*/ block_idx, cb_grad_query_accum);
        }
        tile_regs_release();
    }

    if (do_accumulate) {
        pack_reconfig_l1_acc(false);
        cb_pop_front(cb_grad_query_accum, tiles_per_row);
        cb_reserve_back(cb_grad_query_accum, tiles_per_row);
    }

    cb_push_back(cb_grad_query_accum, tiles_per_row);
    cb_pop_front(cb_grad_scores, onetile);
}

// Computes gradient w.r.t. Value tensor: dV = P^T @ dO
// P^T is produced in DST and packed to cb_attn_weights_transposed by
// compute_grad_scores_and_transposes, or by compute_attn_weights_transposed without grad_K —
// no transpose roundtrip here.
// Uses L1 accumulation to accumulate across sequence blocks and query heads (do_accumulate=true).
void update_grad_value(
    const uint32_t cb_attn_weights_transposed,
    const uint32_t cb_grad_output,
    const uint32_t cb_grad_value_accum,
    const uint32_t tiles_per_row,
    const uint32_t block_size,
    const bool do_accumulate = false) {
    // grad_V = Attention^T @ grad_output
    cb_wait_front(cb_attn_weights_transposed, onetile);

    // 2-arg pack_reconfig: skip reprogram if new PACK format matches the previously-configured one.
    // The previous PACK target is cb_attn_weights_transposed (packed last by
    // compute_grad_scores_and_transposes or compute_attn_weights_transposed).
    pack_reconfig_data_format(cb_attn_weights_transposed, cb_grad_value_accum);
    // First iteration: reserve space for result
    // Subsequent iterations: enable L1 accumulation to add to existing values
    if (!do_accumulate) {
        cb_reserve_back(cb_grad_value_accum, tiles_per_row);
    } else {
        pack_reconfig_l1_acc(true);
    }

    for (uint32_t tile_idx = 0; tile_idx < tiles_per_row; tile_idx += block_size) {
        tile_regs_acquire();
        reconfig_data_format_srca(cb_grad_value_accum, cb_grad_output);
        matmul_init(cb_attn_weights_transposed, cb_grad_output, /*transpose*/ 0);
        for (uint32_t block_idx = 0; block_idx < block_size; ++block_idx) {
            matmul_tiles(
                cb_attn_weights_transposed,
                cb_grad_output,
                /* tile_idx */ 0,
                /* tile_idx */ tile_idx + block_idx,
                /* dst_reg_idx*/ block_idx);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t block_idx = 0; block_idx < block_size; ++block_idx) {
            pack_tile(/*dst_reg_idx*/ block_idx, cb_grad_value_accum);
        }
        tile_regs_release();
    }

    if (do_accumulate) {
        pack_reconfig_l1_acc(false);
        cb_pop_front(cb_grad_value_accum, tiles_per_row);
        cb_reserve_back(cb_grad_value_accum, tiles_per_row);
    }

    cb_push_back(cb_grad_value_accum, tiles_per_row);
    cb_pop_front(cb_attn_weights_transposed, onetile);
}

// Computes gradient w.r.t. Key tensor: dK = dS^T @ Q
// dS^T is produced in DST and packed to cb_grad_scores_transposed by
// compute_grad_scores_and_transposes — no transpose roundtrip here.
// cb_prev_pack / cb_prev_srca are the actual previous PACK target and UNPACK-A operand
// (cb_grad_value_accum / cb_grad_output when called after update_grad_value), so the
// conditional reconfigs skip when formats match.
// Uses L1 accumulation to accumulate across sequence blocks and query heads (do_accumulate=true).
void update_grad_key(
    const uint32_t cb_grad_scores_transposed,
    const uint32_t cb_query,
    const uint32_t cb_grad_key_accum,
    const uint32_t tiles_per_row,
    const uint32_t block_size,
    const uint32_t cb_prev_pack,
    const uint32_t cb_prev_srca,
    const bool do_accumulate = false) {
    cb_wait_front(cb_grad_scores_transposed, onetile);

    // 2-arg pack_reconfig: skip reprogram if new PACK format matches the previously-configured one.
    pack_reconfig_data_format(cb_prev_pack, cb_grad_key_accum);
    if (!do_accumulate) {
        cb_reserve_back(cb_grad_key_accum, tiles_per_row);
    } else {
        pack_reconfig_l1_acc(true);
    }

    for (uint32_t tile_idx = 0; tile_idx < tiles_per_row; tile_idx += block_size) {
        tile_regs_acquire();
        reconfig_data_format_srca(cb_prev_srca, cb_query);
        matmul_init(cb_grad_scores_transposed, cb_query, /*transpose*/ 0);
        for (uint32_t block_idx = 0; block_idx < block_size; ++block_idx) {
            matmul_tiles(
                cb_grad_scores_transposed,
                cb_query,
                /* tile_idx */ 0,
                /* tile_idx */ tile_idx + block_idx,
                /* dst_reg_idx*/ block_idx);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t block_idx = 0; block_idx < block_size; ++block_idx) {
            pack_tile(/*dst_reg_idx*/ block_idx, cb_grad_key_accum);
        }
        tile_regs_release();
    }

    if (do_accumulate) {
        pack_reconfig_l1_acc(false);
        cb_pop_front(cb_grad_key_accum, tiles_per_row);
        cb_reserve_back(cb_grad_key_accum, tiles_per_row);
    }

    cb_push_back(cb_grad_key_accum, tiles_per_row);
    cb_pop_front(cb_grad_scores_transposed, onetile);
}

#ifdef SDPA_HIGH_PRECISION
// End of a query row: make each row of dS sum to zero, as the exact softmax backward does.
// dS = scale * P (dP - u) with u = rowsum(dO * O) sums to zero per row only if O came from the same P; the forward's
// P @ V reads P at TF32, so it does not exactly, and in dQ = sum_j dS_j K_j the leftover row sum r multiplies the keys
// (large in peaked rows). With u' = sum_j P_j dP_j = u + r / scale (sum_j P_j = 1):
//   dQ' = dQ - r * sum_j P_j K_j        (written to cb_grad_query)
//   u'  = u + r / scale                 (sent to the KV kernel, so its dS sums to zero too)
// r is reduced exactly (hi + lo, as in compute_u_scalar_row) into every column. PackU: send u' (only when the KV
// kernel asked for u).
template <uint32_t inv_scaler_bits, bool PackU>
void finalize_grad_query_row(
    const uint32_t cb_ds_sum,            // UnpackToDestFp32: running dS sum
    const uint32_t cb_ds_default,        // scratch, default unpack mode
    const uint32_t cb_lo,                // scratch
    const uint32_t cb_ones,              // all-ones reduction tile
    const uint32_t cb_r,                 // UnpackToDestFp32: r in every column
    const uint32_t cb_u_exact,           // UnpackToDestFp32: u in every column
    const uint32_t cb_u_scaler_output,   // to the KV kernel
    const uint32_t cb_grad_query_accum,  // UnpackToDestFp32: dQ
    const uint32_t cb_pk_accum,          // UnpackToDestFp32: sum_j P_j K_j
    const uint32_t cb_grad_query,        // output dQ
    const uint32_t tiles) {
    // 1. A default-mode copy of the dS sum (its TF32 value is what the FPU reads).
    cb_wait_front(cb_ds_sum, onetile);
    cb_reserve_back(cb_ds_default, onetile);
    tile_regs_acquire();
    reconfig_data_format_srca(cb_ds_sum);
    copy_init(cb_ds_sum);
    copy_tile(cb_ds_sum, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_ds_default);
    pack_tile(0, cb_ds_default);
    tile_regs_release();
    cb_push_back(cb_ds_default, onetile);

    // 2. lo = exact - TF32 value.
    cb_wait_front(cb_ds_default, onetile);
    cb_reserve_back(cb_lo, onetile);
    tile_regs_acquire();
    reconfig_data_format_srca(cb_ds_sum);
    copy_init(cb_ds_sum);
    copy_tile(cb_ds_sum, 0, 0);
    reconfig_data_format_srca(cb_ds_sum, cb_ds_default);
    copy_init(cb_ds_default);
    copy_tile(cb_ds_default, 0, 1);
    sub_binary_tile_init();
    sub_binary_tile(0, 1, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_ds_default, cb_lo);
    pack_tile(0, cb_lo);
    tile_regs_release();
    cb_push_back(cb_lo, onetile);
    cb_pop_front(cb_ds_sum, onetile);

    // 3. r = rowsum(hi) + rowsum(lo), in every column.
    cb_wait_front(cb_lo, onetile);
    cb_reserve_back(cb_r, onetile);
    tile_regs_acquire();
    reconfig_data_format(cb_ds_default, cb_ones);
    matmul_init(cb_ds_default, cb_ones, /* transpose */ 0);
    matmul_tiles(cb_ds_default, cb_ones, 0, 0, 0);
    reconfig_data_format_srca(cb_ds_default, cb_lo);
    matmul_tiles(cb_lo, cb_ones, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_r);
    pack_tile(0, cb_r);
    tile_regs_release();
    cb_push_back(cb_r, onetile);
    cb_pop_front(cb_ds_default, onetile);
    cb_pop_front(cb_lo, onetile);

    // 4. u' = u + r / scale for the KV kernel.
    cb_wait_front(cb_r, onetile);
    if constexpr (PackU) {
        cb_reserve_back(cb_u_scaler_output, onetile);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_u_exact);
        copy_init(cb_u_exact);
        copy_tile(cb_u_exact, 0, 0);
        reconfig_data_format_srca(cb_u_exact, cb_r);
        copy_init(cb_r);
        copy_tile(cb_r, 0, 1);
        binop_with_scalar_tile_init();
        mul_unary_tile(1, inv_scaler_bits);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_u_scaler_output);
        pack_tile(0, cb_u_scaler_output);
        tile_regs_release();
        cb_push_back(cb_u_scaler_output, onetile);
    }

    // 5. dQ' = dQ - r * (P K).
    cb_wait_front(cb_grad_query_accum, tiles);
    cb_wait_front(cb_pk_accum, tiles);
    cb_reserve_back(cb_grad_query, tiles);
    pack_reconfig_data_format(cb_grad_query);
    for (uint32_t t = 0; t < tiles; ++t) {
        tile_regs_acquire();
        reconfig_data_format_srca(cb_grad_query_accum);
        copy_init(cb_grad_query_accum);
        copy_tile(cb_grad_query_accum, t, 0);
        reconfig_data_format_srca(cb_grad_query_accum, cb_pk_accum);
        copy_init(cb_pk_accum);
        copy_tile(cb_pk_accum, t, 1);
        reconfig_data_format_srca(cb_pk_accum, cb_r);
        copy_init(cb_r);
        copy_tile(cb_r, 0, 2);
        mul_binary_tile_init();
        mul_binary_tile(1, 2, 1);
        sub_binary_tile_init();
        sub_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_grad_query);
        tile_regs_release();
    }
    cb_push_back(cb_grad_query, tiles);
    cb_pop_front(cb_grad_query_accum, tiles);
    cb_pop_front(cb_pk_accum, tiles);
    cb_pop_front(cb_r, onetile);
}
#endif  // SDPA_HIGH_PRECISION

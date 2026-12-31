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

// Loads the row's lse tile into DST[lse_reg] at full fp32. The forward writes lse to every column of its tile and
// cb_intermediates is UnpackToDestFp32, so copy_tile unpacks it straight into DST with no broadcast. Through SrcB,
// lse would be truncated to Tf32, and an lse of 8-16 can lose up to 2^-7, which scales its whole row of P by up to
// 0.8%.
// The 32-bit copy reads the tile with unpacker A, so unpacker A is set to the lse format for it and set back to
// cb_matmul_srca (the preceding matmul's SrcA operand) after it: left in the matmul's format, it reads the fp32
// words as 16-bit values and every gradient becomes inf/NaN.
// lse_tile_idx: the row's lse tile in cb_intermediates (a dQ work item keeps one per head fronted).
void load_lse_on_dst(
    const uint32_t lse_reg,
    const uint32_t cb_intermediates,
    const uint32_t cb_matmul_srca,
    const uint32_t lse_tile_idx) {
    reconfig_data_format_srca(cb_matmul_srca, cb_intermediates);
    copy_init(cb_intermediates);
    copy_tile(cb_intermediates, lse_tile_idx, lse_reg);
    reconfig_data_format_srca(cb_intermediates, cb_matmul_srca);
}

// P = exp(S - lse) on DST, for scores already truncated, scaled and masked (apply_mask_on_reg).
// Must be called inside a tile_regs_acquire/commit block.
void apply_softmax_statistics_on_dst(
    const uint32_t scores_reg,
    const uint32_t cb_intermediates,
    const uint32_t cb_matmul_srca,
    const uint32_t lse_tile_idx = 0U) {
    const uint32_t lse_reg = scores_reg + 1U;
    load_lse_on_dst(lse_reg, cb_intermediates, cb_matmul_srca, lse_tile_idx);

    sub_binary_tile_init();
    sub_binary_tile(scores_reg, lse_reg, scores_reg);

    sdpa_exp_tile_init();
    sdpa_exp_tile(scores_reg);
}

// P = exp(trunc_tf32(S) * scale - lse) on DST, for unmasked raw scores straight from the QK^T matmul. The forward
// reads S from an fp32 CB through SrcA, as Tf32, before its exp; truncating the recomputed S the same way builds P
// from the same scores. Truncation, scale and subtraction run as one SFPU pass.
// Must be called inside a tile_regs_acquire/commit block.
template <uint32_t scaler_bits>
void apply_softmax_statistics_on_raw_scores(
    const uint32_t scores_reg,
    const uint32_t cb_intermediates,
    const uint32_t cb_matmul_srca,
    const uint32_t lse_tile_idx = 0U) {
    load_lse_on_dst(scores_reg + 1U, cb_intermediates, cb_matmul_srca, lse_tile_idx);
    sdpa_truncate_scale_sub_next_tile<scaler_bits>(scores_reg);

    sdpa_exp_tile_init();
    sdpa_exp_tile(scores_reg);
}

// Computes the per-row scalar u = sum(dO * O) needed for softmax backward.
// This is part of the softmax gradient: dS = P * (dP - u), where u = sum(P * dP) per row.
// Since O = P @ V, we have dP = dO @ V^T, and u = sum(dO * O) row-wise.
// The reduction is done via matmul with a column of ones (cb_mat_mul_reduction).
// Computes u_scalar = rowsum(dO * O), with dO at grad_output_tile_base of cb_grad_output and O at the front of
// cb_attn_output. The unreduced product goes through cb_scratch (one fp32 tile): cb_u_scalar_row itself when it
// holds one row's u, another free fp32 CB when it keeps earlier heads' u fronted.
// PackLocal: push the result to the back of cb_u_scalar_row for the caller's dS (the caller pops it).
// PackOutput: also pack a copy to cb_u_scaler_output (for DRAM flush to the KV kernel).
// Both packs happen directly from DST at full FP32 precision, avoiding a separate copy-pack cycle.
template <bool PackLocal, bool PackOutput>
void compute_u_scalar_row(
    const uint32_t cb_grad_output,
    const uint32_t cb_attn_output,
    /*output result*/ const uint32_t cb_u_scalar_row,
    /*mutmul reduction*/ const uint32_t cb_mat_mul_reduction,
    const uint32_t tiles_per_row,
    const uint32_t scaler_bits,
    const uint32_t cb_u_scaler_output,
    const uint32_t grad_output_tile_base,
    const uint32_t cb_scratch) {
    static_assert(PackLocal || PackOutput, "compute_u_scalar_row: the result must be packed somewhere");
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
            /* tile_idx */ grad_output_tile_base + tile_idx,
            /* tile_idx */ tile_idx,
            /* dst_reg_idx*/ accum_register);
    }
    tile_regs_commit();

    pack_reconfig_data_format(cb_scratch);
    cb_reserve_back(cb_scratch, onetile);
    tile_regs_wait();
    pack_tile(accum_register, cb_scratch);
    tile_regs_release();
    cb_push_back(cb_scratch, onetile);

    cb_wait_front(cb_scratch, onetile);
    tile_regs_acquire();
    reconfig_data_format(cb_scratch, cb_mat_mul_reduction);

    // This call is required to set up the matmul correctly
    matmul_init(cb_scratch, cb_mat_mul_reduction, /* transpose */ 0);
    matmul_tiles(
        cb_scratch,
        cb_mat_mul_reduction,
        /* tile_idx */ 0,
        /* tile_idx */ 0,
        /* dst_reg_idx*/ accum_register);
    tile_regs_commit();

    tile_regs_wait();
    cb_pop_front(cb_scratch, onetile);
    if constexpr (PackLocal) {
        cb_reserve_back(cb_u_scalar_row, onetile);
        pack_reconfig_data_format(cb_u_scalar_row);
        pack_tile(accum_register, cb_u_scalar_row);
    }

    if constexpr (PackOutput) {
        cb_reserve_back(cb_u_scaler_output, onetile);
        // The last configured PACK target is cb_u_scalar_row or the scratch pack above, both fp32.
        pack_reconfig_data_format(PackLocal ? cb_u_scalar_row : cb_scratch, cb_u_scaler_output);
        pack_tile(accum_register, cb_u_scaler_output);
        cb_push_back(cb_u_scaler_output, onetile);
    }

    tile_regs_release();
    if constexpr (PackLocal) {
        cb_push_back(cb_u_scalar_row, onetile);
    }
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
// The dO and V rows start at their tile bases (a work item keeps several heads' dO or several K/V rows fronted).
void compute_grad_attn_weights(
    const uint32_t cb_grad_output,
    const uint32_t cb_value,
    const uint32_t tiles_per_row,
    const uint32_t cb_grad_attn_weights,
    const uint32_t cb_prev_pack,
    const uint32_t scaler_bits,
    const uint32_t grad_output_tile_base = 0U,
    const uint32_t value_tile_base = 0U) {
    reconfig_data_format(cb_grad_output, cb_value);
    // This call is required to set up the matmul correctly
    matmul_init(cb_grad_output, cb_value, /* transpose */ 1);
    tile_regs_acquire();
    for (uint32_t tile_idx = 0; tile_idx < tiles_per_row; ++tile_idx) {
        matmul_tiles(
            cb_grad_output,
            cb_value,
            /* tile_idx */ grad_output_tile_base + tile_idx,
            /* tile_idx */ value_tile_base + tile_idx,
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

// Computes gradient w.r.t. pre-softmax scores (softmax backward pass).
// Formula: dS = P * (dP - u) * scale, where:
//   - P = attention_weights (softmax output)
//   - dP = grad_attn_weights (gradient from dO @ V^T)
//   - u = u_scalar_row (per-row sum: sum(dO * O))
//   - scale = 1/sqrt(d_k) applied here for numerical stability in subsequent matmuls
// u_tile_idx: the row's u tile in cb_u_scalar_row (a dQ work item keeps one per head fronted).
void compute_grad_scores(
    const uint32_t cb_grad_attn_weights,
    const uint32_t cb_attention_weights,
    const uint32_t cb_u_scalar_row,
    const uint32_t scaler_bits,
    /* output */ const uint32_t cb_grad_scores,
    const uint32_t u_tile_idx = 0U) {
    cb_wait_front(cb_grad_attn_weights, onetile);
    cb_wait_front(cb_u_scalar_row, u_tile_idx + 1U);

    const uint32_t grad_reg = 0;
    const uint32_t attn_weights_reg = 1U;

    tile_regs_acquire();
    reconfig_data_format(cb_grad_attn_weights, cb_u_scalar_row);
    sub_bcast_cols_init(cb_grad_attn_weights, cb_u_scalar_row);
    sub_tiles_bcast_cols(
        cb_grad_attn_weights,
        cb_u_scalar_row,
        /* tile_idx */ 0,
        /* tile_idx */ u_tile_idx,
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

// One row of a gradient accumulator: accum[accum_tile_base + t] (+)= A @ B[t] for t in [0, tiles_per_row), with A
// the fronted tile of cb_a, which this pops. Used for dQ += dS @ K, dV += P^T @ dO and dK += dS^T @ Q. The caller
// reserves cb_accum once per work item (a row per head or per K/V row) and pushes it after the last update, so the
// row is packed out of order at its tile index: plainly on its first update, with the packer's L1 accumulation
// afterwards. cb_prev_srca and cb_prev_pack are the actual previous UNPACK-A operand and PACK target, so the
// conditional reconfigs skip when the formats match; the pack format and the L1-accumulate flag are set once for the
// whole row.
void update_grad_row(
    const uint32_t cb_a,
    const uint32_t cb_b,
    const uint32_t cb_accum,
    const uint32_t tiles_per_row,
    const uint32_t block_size,
    const uint32_t accum_tile_base,
    const uint32_t cb_prev_srca,
    const uint32_t cb_prev_pack,
    const bool do_accumulate) {
    cb_wait_front(cb_a, onetile);

    pack_reconfig_data_format(cb_prev_pack, cb_accum);
    if (do_accumulate) {
        pack_reconfig_l1_acc(1U);
    }
    // Nothing in the block loop touches the unpack or math state, so the matmul is set up once for the row.
    reconfig_data_format_srca(cb_prev_srca, cb_b);
    // matmul in0 is SrcB: program its format too, rather than rely on what the previous op left there.
    reconfig_data_format_srcb(cb_a);
    matmul_init(cb_a, cb_b, /*transpose*/ 0);
    for (uint32_t tile_idx = 0; tile_idx < tiles_per_row; tile_idx += block_size) {
        tile_regs_acquire();
        for (uint32_t block_idx = 0; block_idx < block_size; ++block_idx) {
            matmul_tiles(cb_a, cb_b, /* tile_idx */ 0, /* tile_idx */ tile_idx + block_idx, /* dst_reg_idx*/ block_idx);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t block_idx = 0; block_idx < block_size; ++block_idx) {
            pack_tile</* out_of_order_output = */ true>(block_idx, cb_accum, accum_tile_base + tile_idx + block_idx);
        }
        tile_regs_release();
    }
    if (do_accumulate) {
        pack_reconfig_l1_acc(0U);
    }
    cb_pop_front(cb_a, onetile);
}

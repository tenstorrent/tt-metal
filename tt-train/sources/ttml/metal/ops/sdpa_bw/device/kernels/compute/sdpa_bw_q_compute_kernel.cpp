// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <api/compute/cb_api.h>
#include <api/compute/pack.h>
#include <api/compute/reconfig_data_format.h>
#include <api/compute/reg_api.h>
#include <hostdevcommon/kernel_structs.h>
#include <tensix.h>

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/mask.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"
#include "sdpa_bw_compute_utils.hpp"

// ----------------------------------------------------------------------
// SDPA Backward Compute Kernel for Query Gradient (dQ)
// ----------------------------------------------------------------------
//
// Forward pass (for reference):
//   P = softmax(Q @ K^T / sqrt(d) + mask)    // attention weights [B, H, S, S]
//   O = P @ V                                 // attention output [B, H, S, D]
//   Y = O ⊙ σ(G)                              // [HAS_GATE] gated output; otherwise Y = O
//
// Backward pass computes dQ given dY (upstream gradient of the forward's output):
//   dO = dY ⊙ σ(G)                            // [HAS_GATE] otherwise dO = dY
//   dG = dY ⊙ Y ⊙ (1 − σ(G))                  // [HAS_GATE] gradient w.r.t. the gate
//   dP = dO @ V^T                             // gradient w.r.t. attention weights
//   u  = rowsum(dO ⊙ O) = rowsum(dY ⊙ Y)      // per-row scalar for softmax backward
//   dS = P ⊙ (dP - u)                         // softmax backward (element-wise)
//   dQ = (1/sqrt(d)) * dS @ K                 // gradient w.r.t. query
//
// Note: We apply the scale factor inside dS computation for numerical stability.
//
// With HAS_GATE the kernel receives dY as grad_output and Y as attn_output (the ungated O is
// never materialized). dO is packed twice: into a compute-local CB used as the dP operand, and
// into a second CB that the writer kernel stores to DRAM for the KV kernel. u is computed
// directly from dY and Y using the identity above.
//
// Processing order (each step only when one of the requested outputs needs it):
//   for each query row q:
//     compute u_scalar = rowsum(dY[q] ⊙ Y[q])            // grad_Q, u_scaler output
//     [HAS_GATE] compute dO[q] = dY[q] ⊙ σ(G[q])         // grad_Q, gated dO output
//     [HAS_GATE] compute dG[q] = dY[q] ⊙ Y[q] ⊙ (1 − σ(G[q]))  // grad_gate output
//     for each K/V row k:                                // grad_Q only
//       P[q,k] = softmax(Q[q] @ K[k]^T / sqrt(d) + mask[q,k])  // recomputed
//       dP[q,k] = dO[q] @ V[k]^T
//       dS[q,k] = P[q,k] * (dP[q,k] - u_scalar) * scale
//       dQ[q] += dS[q,k] @ K[k]                                 // accumulate
// ----------------------------------------------------------------------

// For standard mode: num_rows_per_core = rows to process
// For balanced mode: num_rows_per_core = num_pairs (each pair = 2 rows)
constexpr uint32_t num_rows_per_core = get_compile_time_arg_val(0);
constexpr uint32_t qWt = get_compile_time_arg_val(1);              // Q/K inner dim in tiles
constexpr uint32_t vWt = get_compile_time_arg_val(2);              // V/dO/O inner dim in tiles
constexpr uint32_t Ht = get_compile_time_arg_val(3);               // num_seq_len / TILE_H
constexpr uint32_t scaler_bits = get_compile_time_arg_val(4);      // sqrt(Et) - sdpa scaler factor
constexpr uint32_t minus_one_bits = get_compile_time_arg_val(5);   // used to transform mask from 1/0 to 0/-1
constexpr uint32_t custom_inf_bits = get_compile_time_arg_val(6);  // used to transform mask from 0/-1 to 0/-inf
constexpr uint32_t block_size = get_compile_time_arg_val(7);       // block size for update_grad_query (divides qWt)
constexpr uint32_t Kt = get_compile_time_arg_val(8);               // key/value seq len in tiles; equals Ht for causal

// Which outputs to produce. The K/V loop runs for grad_Q and, in high-precision mode, for u_scaler too (it corrects u
// from the row sums of dS; RUN_KV_LOOP). Without it Q, K, V, the mask, the intermediates and the dP/dS CBs do not
// exist, and u_scaler and the gate outputs only need dY, Y and G. Without grad_Q there are no dQ CBs.
#ifdef COMPUTE_GRAD_QUERY
constexpr bool compute_grad_query = true;
#else
constexpr bool compute_grad_query = false;
#endif

#ifdef RUN_KV_LOOP
constexpr bool run_kv_loop = true;
#else
constexpr bool run_kv_loop = false;
#endif

#ifdef COMPUTE_U_SCALER
constexpr bool compute_u_scaler = true;
#else
constexpr bool compute_u_scaler = false;
#endif

#ifdef COMPUTE_GRAD_GATE
constexpr bool compute_grad_gate = true;
#else
constexpr bool compute_grad_gate = false;
#endif

#ifdef COMPUTE_GATED_GRAD_OUTPUT
constexpr bool compute_gated_grad_output = true;
#else
constexpr bool compute_gated_grad_output = false;
#endif

// The program factory derives from the flags above whether this kernel computes u = rowsum(dY * Y) (COMPUTE_U) and
// reads Y (READ_ATTN_OUTPUT) and G (READ_GATE). u and the gate helper are preprocessor conditions rather than
// `if constexpr`: outside a template a discarded branch is still instantiated, and the helpers static_assert that
// they have something to produce.
#ifdef READ_ATTN_OUTPUT
constexpr bool read_attn_output = true;
#else
constexpr bool read_attn_output = false;
#endif

constexpr uint32_t cb_grad_output = tt::CBIndex::c_0;  // Gradient w.r.t. output
constexpr uint32_t cb_attn_output = tt::CBIndex::c_1;  // (Gated) attention output from forward pass
constexpr uint32_t cb_query = tt::CBIndex::c_2;        // Original query
constexpr uint32_t cb_key = tt::CBIndex::c_3;          // Original key
constexpr uint32_t cb_value = tt::CBIndex::c_4;        // Original value
#if defined(CAUSAL_MASK) || defined(USE_ATTN_MASK)
constexpr uint32_t cb_attn_mask = tt::CBIndex::c_5;  // Attention mask (causal or arbitrary)
#endif
constexpr uint32_t cb_intermediates = tt::CBIndex::c_6;       // Forward pass intermediates
constexpr uint32_t cb_mat_mul_reduction = tt::CBIndex::c_7;   // Temporary computations
constexpr uint32_t cb_grad_query_accum = tt::CBIndex::c_8;    // L1 accumulator for grad_query
constexpr uint32_t cb_attention_weights = tt::CBIndex::c_9;   // Recomputed attention weights = softmax(QK^T / sqrt(Et))
constexpr uint32_t cb_grad_attn_weights = tt::CBIndex::c_10;  // Gradient w.r.t. attention: dL/dP
constexpr uint32_t cb_grad_scores = tt::CBIndex::c_11;        // Gradient w.r.t. QK scores
constexpr uint32_t cb_u_scalar_row = tt::CBIndex::c_12;       // u_scalar per row
constexpr uint32_t cb_grad_query = tt::CBIndex::c_13;         // Output: grad_Q
constexpr uint32_t cb_u_scaler_output = tt::CBIndex::c_14;    // Output: u_scaler to DRAM for KV kernel
// SDPA_HIGH_PRECISION only (c_19, c_21 .. c_23):
constexpr uint32_t cb_u_exact = tt::CBIndex::c_19;   // u in every column (UnpackToDestFp32)
constexpr uint32_t cb_p_mm = tt::CBIndex::c_21;      // P, default unpack mode, for P @ K
constexpr uint32_t cb_pk_accum = tt::CBIndex::c_22;  // sum_j P_j K_j (UnpackToDestFp32)
constexpr uint32_t cb_r = tt::CBIndex::c_23;         // dS row sums in every column (UnpackToDestFp32)
#ifdef SDPA_HIGH_PRECISION
constexpr uint32_t inv_scaler_bits = INV_SCALER_BITS;  // 1 / scaler
// The u that dS = P (dP - u) reads: in every column at full FP32 in high-precision mode. There u goes to the KV
// kernel from finalize_grad_query_row, corrected, rather than from compute_u_scalar_row.
constexpr uint32_t cb_u_ds = cb_u_exact;
constexpr bool pack_u_with_row_sum = false;
static_assert(run_kv_loop || !compute_u_scaler, "high_precision sends u to the KV kernel from the K/V loop");
#else
constexpr uint32_t cb_u_ds = cb_u_scalar_row;
constexpr bool pack_u_with_row_sum = true;
#endif
#ifdef HAS_GATE
constexpr uint32_t cb_gate = tt::CBIndex::c_15;                     // Input: gate G
constexpr uint32_t cb_grad_gate = tt::CBIndex::c_16;                // Output: grad_gate
constexpr uint32_t cb_gated_grad_output = tt::CBIndex::c_17;        // Output: gated dO to DRAM for KV kernel
constexpr uint32_t cb_gated_grad_output_local = tt::CBIndex::c_18;  // Compute-local gated dO for dP matmul
// Operand for dP = dO @ V^T
constexpr uint32_t cb_dp_grad_output = cb_gated_grad_output_local;
#else
constexpr uint32_t cb_dp_grad_output = cb_grad_output;
#endif

const uint32_t qk_tiles = qWt;            // Q/K inner dim tiles
const uint32_t v_tiles = vWt;             // V/dO/O inner dim tiles
const uint32_t num_of_interm_tiles = 1U;  // single FP32 logsumexp tile per Q row

/**
 * The grad_Q part of one query row, the K/V loop:
 * - Recompute P = softmax(Q @ K^T / sqrt(d) + mask) using stored intermediates
 * - Compute dP = dO @ V^T
 * - Compute dS = P * (dP - u) * scale (softmax backward)
 * - Accumulate dQ += dS @ K, then pack dQ
 * Expects u_scalar in cb_u_ds and, with a gate, the gated dO in cb_gated_grad_output_local; pops both.
 *
 * @param global_row_idx The global row index (across all batches/heads/sequences)
 */
FORCE_INLINE void process_kv_loop(uint32_t global_row_idx) {
    cb_wait_front(cb_query, qk_tiles);

#ifdef HAS_GATE
    cb_wait_front(cb_gated_grad_output_local, v_tiles);
    // The gate helper leaves PACK in BF16; the loop below only reconfigures conditionally
    // from FP32, so restore FP32 here.
    pack_reconfig_data_format(cb_attention_weights);
#endif

    const uint32_t q_row_tile = global_row_idx % Ht;

#ifdef CAUSAL_MASK
    const uint32_t num_kv_tiles_to_process = q_row_tile + 1;
#else
    const uint32_t num_kv_tiles_to_process = Kt;
#endif

    cb_wait_front(cb_intermediates, num_of_interm_tiles);

    const uint32_t matmul_accum_reg = 0;
    for (uint32_t h = 0; h < num_kv_tiles_to_process; ++h) {
        cb_wait_front(cb_key, qk_tiles);
        cb_wait_front(cb_value, v_tiles);

        reconfig_data_format(cb_query, cb_key);
        matmul_init(cb_query, cb_key, /*transpose*/ 1);
        tile_regs_acquire();
        for (uint32_t tile_idx = 0; tile_idx < qk_tiles; ++tile_idx) {
            matmul_tiles(
                cb_query,
                cb_key,
                /* tile_idx */ tile_idx,
                /* tile_idx */ tile_idx,
                /* dst_reg_idx*/ matmul_accum_reg);
        }

#ifdef CAUSAL_MASK
        if (h == q_row_tile) {
            apply_mask_on_reg(matmul_accum_reg, cb_attn_mask, scaler_bits, minus_one_bits, custom_inf_bits);
        } else {
            binop_with_scalar_tile_init();
            mul_unary_tile(matmul_accum_reg, scaler_bits);
        }
#elif defined(USE_ATTN_MASK)
        apply_mask_on_reg(matmul_accum_reg, cb_attn_mask, scaler_bits, minus_one_bits, custom_inf_bits);
        cb_pop_front(cb_attn_mask, onetile);
#else
        binop_with_scalar_tile_init();
        mul_unary_tile(matmul_accum_reg, scaler_bits);
#endif

        // Fused softmax: scores are still in DST at full FP32 from the matmul.
        // Apply exp(S - lse) directly on DST — no CB roundtrip, no TF32 truncation.
        apply_softmax_statistics_on_dst(matmul_accum_reg, cb_intermediates);

        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_attention_weights, onetile);
        // 2-arg pack_reconfig: skip reprogram if new PACK format matches the previously-configured one.
        pack_reconfig_data_format(cb_grad_query_accum, cb_attention_weights);
        pack_tile(matmul_accum_reg, cb_attention_weights);
#ifdef SDPA_HIGH_PRECISION
        if constexpr (compute_grad_query) {
            cb_reserve_back(cb_p_mm, onetile);
            pack_reconfig_data_format(cb_attention_weights, cb_p_mm);
            pack_tile(matmul_accum_reg, cb_p_mm);
        }
#endif
        tile_regs_release();
        cb_push_back(cb_attention_weights, onetile);
#ifdef SDPA_HIGH_PRECISION
        if constexpr (compute_grad_query) {
            cb_push_back(cb_p_mm, onetile);
        }
#endif

        compute_grad_attn_weights(
            cb_dp_grad_output, cb_value, v_tiles, cb_grad_attn_weights, cb_attention_weights, scaler_bits);

        compute_grad_scores(cb_grad_attn_weights, cb_attention_weights, cb_u_ds, scaler_bits, cb_grad_scores);

#ifdef SDPA_HIGH_PRECISION
        // r = rowsum(dS) as dS @ K reads dS: dS @ ones (every column), accumulated over the row's K tiles, for
        // finalize_grad_query_row. Without grad_Q it is the only consumer of dS.
        update_grad_query</* PopScores */ !compute_grad_query>(
            cb_grad_scores, cb_mat_mul_reduction, cb_r, onetile, /* block_size */ 1U, /* do_accumulate */ (h > 0));
        cb_wait_front(cb_r, onetile);
#endif

        if constexpr (compute_grad_query) {
            update_grad_query(
                cb_grad_scores,
                cb_key,
                cb_grad_query_accum,
                qk_tiles,
                block_size,
                /* do_accumulate */ (h > 0));
            cb_wait_front(cb_grad_query_accum, qk_tiles);
#ifdef SDPA_HIGH_PRECISION
            // sum_j P_j K_j, for finalize_grad_query_row's row-sum correction.
            update_grad_query(cb_p_mm, cb_key, cb_pk_accum, qk_tiles, block_size, /* do_accumulate */ (h > 0));
            cb_wait_front(cb_pk_accum, qk_tiles);
#endif
        }

        cb_pop_front(cb_key, qk_tiles);
        cb_pop_front(cb_value, v_tiles);
        cb_pop_front(cb_attention_weights, onetile);
        cb_pop_front(cb_grad_attn_weights, onetile);
    }

#ifdef SDPA_HIGH_PRECISION
    finalize_grad_query_row<inv_scaler_bits, /* PackU */ compute_u_scaler, /* WriteGradQuery */ compute_grad_query>(
        cb_r, cb_u_exact, cb_u_scaler_output, cb_grad_query_accum, cb_pk_accum, cb_grad_query, qk_tiles);
#else
    pack_tiles_to_output(cb_grad_query_accum, cb_grad_query, qk_tiles);
#endif

#ifdef HAS_GATE
    cb_pop_front(cb_gated_grad_output_local, v_tiles);
#endif
    cb_pop_front(cb_u_ds, onetile);
    cb_pop_front(cb_intermediates, num_of_interm_tiles);
    cb_pop_front(cb_query, qk_tiles);
}

/**
 * Process a single row of the SDPA backward Q computation: u_scalar = rowsum(dY * Y), the gate outputs, and the
 * K/V loop for grad_Q, each only when requested.
 *
 * @param global_row_idx The global row index (across all batches/heads/sequences)
 */
FORCE_INLINE void process_single_row(uint32_t global_row_idx) {
    if constexpr (read_attn_output) {
        cb_wait_front(cb_attn_output, v_tiles);
    }
    cb_wait_front(cb_grad_output, v_tiles);

#ifdef COMPUTE_U
    compute_u_scalar_row</* PackLocal */ run_kv_loop, /* PackOutput */ compute_u_scaler && pack_u_with_row_sum>(
        cb_grad_output,
        cb_attn_output,
        cb_u_scalar_row,
        cb_mat_mul_reduction,
        v_tiles,
        scaler_bits,
        cb_u_scaler_output,
        cb_u_ds);
#endif

#ifdef READ_GATE
    compute_gated_grad_output_and_grad_gate<
        /* PackLocal */ run_kv_loop,
        /* PackOutput */ compute_gated_grad_output,
        /* PackGradGate */ compute_grad_gate>(
        cb_grad_output,
        cb_attn_output,
        cb_gate,
        cb_gated_grad_output_local,
        cb_gated_grad_output,
        cb_grad_gate,
        v_tiles);
#endif

    if constexpr (run_kv_loop) {
        process_kv_loop(global_row_idx);
    }

#ifdef READ_GATE
    cb_pop_front(cb_gate, v_tiles);
#endif
    if constexpr (read_attn_output) {
        cb_pop_front(cb_attn_output, v_tiles);
    }
    cb_pop_front(cb_grad_output, v_tiles);
}

void kernel_main() {
    // Runtime args
    // For standard mode: arg0 = start_row
    // For balanced mode: arg0 = start_pair_idx, arg1 = num_pairs
    const uint32_t start_idx = get_arg_val<uint32_t>(0);

#ifdef BALANCED_PARALLELISM
    const uint32_t num_pairs = get_arg_val<uint32_t>(1);
#endif

    if constexpr (run_kv_loop) {
        compute_kernel_hw_startup(cb_grad_output, cb_query, cb_key);
        copy_init(cb_query);
    } else {
        // cb_query and cb_key only exist for grad_Q, and Y not for the gated dO alone; dY always does. Every helper
        // reconfigures its own unpack/pack formats.
        compute_kernel_hw_startup(cb_grad_output, cb_grad_output, cb_grad_output);
    }

#ifdef COMPUTE_U
    cb_wait_front(cb_mat_mul_reduction, onetile);
#endif
    if constexpr (run_kv_loop) {
        // compute_kernel_hw_startup above does the one-time HW config; each matmul site below
        // re-establishes its state with reconfig_data_format + matmul_init.
        matmul_init(cb_query, cb_key);
    }

#ifdef CAUSAL_MASK
    // Wait for causal mask tile ONCE - it's generated by writer and will be reused for every diagonal
    cb_wait_front(cb_attn_mask, onetile);
#endif

#ifdef BALANCED_PARALLELISM
    static_assert(run_kv_loop, "Balanced pairing only balances the K/V loop");
    constexpr uint32_t pairs_per_seq = Ht / 2;

    for (uint32_t p = 0; p < num_pairs; ++p) {
        const uint32_t global_pair_idx = start_idx + p;

        const uint32_t seq_idx = global_pair_idx / pairs_per_seq;
        const uint32_t pair_in_seq = global_pair_idx % pairs_per_seq;

        const uint32_t light_row_in_seq = pair_in_seq;
        const uint32_t heavy_row_in_seq = Ht - 1 - pair_in_seq;

        const uint32_t light_global_row = seq_idx * Ht + light_row_in_seq;
        const uint32_t heavy_global_row = seq_idx * Ht + heavy_row_in_seq;

        process_single_row(heavy_global_row);
        process_single_row(light_global_row);
    }
#else
    for (uint32_t row = 0; row < num_rows_per_core; ++row) {
        const uint32_t global_row_idx = start_idx + row;
        process_single_row(global_row_idx);
    }
#endif

#ifdef CAUSAL_MASK
    // Pop the causal mask tile after all rows are processed (was reused for every diagonal)
    cb_pop_front(cb_attn_mask, onetile);
#endif
}

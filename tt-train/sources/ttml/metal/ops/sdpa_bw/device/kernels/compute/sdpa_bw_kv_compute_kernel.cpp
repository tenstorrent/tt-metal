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
#include "sdpa_bw_compute_utils.hpp"
#include "tt-train/sources/ttml/metal/common/sdpa_range_args.hpp"

// ----------------------------------------------------------------------
// SDPA Backward Compute Kernel for Key and Value Gradients (dK, dV)
// ----------------------------------------------------------------------
//
// Forward pass (for reference):
//   P = softmax(Q @ K^T / sqrt(d) + mask)    // attention weights [B, H, S, S]
//   O = P @ V                                 // output [B, H, S, D]
//
// Backward pass computes dK and dV given dO (upstream gradient):
//   dP = dO @ V^T                             // gradient w.r.t. attention weights
//   u  = rowsum(dO ⊙ O)                       // per-row scalar for softmax backward
//   dS = P ⊙ (dP - u)                         // softmax backward (element-wise)
//   dV = P^T @ dO                             // gradient w.r.t. value
//   dK = (1/sqrt(d)) * dS^T @ Q               // gradient w.r.t. key
//
// Note: We apply the scale factor inside dS computation for numerical stability.
//
// Grouped Query Attention (GQA):
//   Multiple query heads share the same K/V head. Gradients from all query heads
//   in a group are accumulated into their shared K/V head's gradient.
//
// A work item is kv_rows_per_item consecutive K/V rows (1 unless balanced): each Q-side row is read once for all
// of them. Processing order (dP, dS and dK only with grad_K; dV only with grad_V):
//   for each work item (K/V rows k0 .. k0 + kv_rows_per_item - 1):
//     for each query head h in group:
//       for each query row q (causal: from k0 on):
//         for each K/V row k of the item (causal: k <= q):
//           P[q,k] = softmax(Q[q] @ K[k]^T / sqrt(d) + mask[q,k])  // recomputed
//           dP[q,k] = dO[q] @ V[k]^T
//           dS[q,k] = P[q,k] * (dP[q,k] - u_scalar) * scale         // + P^T, dS^T in DST
//           dV[k] += P[q,k]^T @ dO[q]                               // accumulate
//           dK[k] += dS[q,k]^T @ Q[q]                               // accumulate
// Per K/V row the arithmetic and its order (head, then query row) are those of a one-row item, so grouping does not
// change the results.
//
// P^T and dS^T are produced by in-DST 32-bit transpose_dest right after the dS
// elementwise chain (P is already resident in DST for the dS multiply), so neither
// transpose needs a pack->CB->unpack roundtrip. With grad_V alone there is no dS
// chain, and P^T comes from compute_attn_weights_transposed. u_scalar = rowsum(dO ⊙ O)
// is precomputed by the Q kernel and only read with grad_K.
// ----------------------------------------------------------------------

constexpr uint32_t num_rows_per_core = get_compile_time_arg_val(0);
constexpr uint32_t block_size_q = get_compile_time_arg_val(1);       // block size for Q/K matmuls (divides qWt)
constexpr uint32_t block_size_v = get_compile_time_arg_val(2);       // block size for V/dO matmuls (divides vWt)
constexpr uint32_t qWt = get_compile_time_arg_val(3);                // Q/K inner dim in tiles
constexpr uint32_t vWt = get_compile_time_arg_val(4);                // V/dO/O inner dim in tiles
constexpr uint32_t Ht = get_compile_time_arg_val(5);                 // num_seq_len / TILE_H
constexpr uint32_t heads_per_group = get_compile_time_arg_val(6);    // number of heads per group
constexpr uint32_t scaler_bits = get_compile_time_arg_val(7);        // sqrt(Et) - sdpa scaler factor
constexpr uint32_t minus_one_bits = get_compile_time_arg_val(8);     // used to transform mask from 1/0 to 0/-1
constexpr uint32_t custom_inf_bits = get_compile_time_arg_val(9);    // used to transform mask from 0/-1 to 0/-inf
constexpr uint32_t kv_rows_per_item = get_compile_time_arg_val(10);  // consecutive K/V rows per work item

constexpr uint32_t cb_grad_output = tt::CBIndex::c_0;  // Gradient w.r.t. output
constexpr uint32_t cb_query = tt::CBIndex::c_2;        // Original query
constexpr uint32_t cb_key = tt::CBIndex::c_3;          // Original key
constexpr uint32_t cb_value = tt::CBIndex::c_4;        // Original value
#if defined(CAUSAL_MASK) || defined(USE_ATTN_MASK)
constexpr uint32_t cb_attn_mask = tt::CBIndex::c_5;  // Original mask
#endif
constexpr uint32_t cb_intermediates = tt::CBIndex::c_6;       // Forward pass intermediates
constexpr uint32_t cb_grad_value_accum = tt::CBIndex::c_8;    // L1 accumulator for grad_value
constexpr uint32_t cb_grad_key_accum = tt::CBIndex::c_9;      // L1 accumulator for grad_key
constexpr uint32_t cb_attention_weights = tt::CBIndex::c_10;  // Recomputed attention weights = softmax(QK^T / sqrt(Et))
constexpr uint32_t cb_grad_attn_weights = tt::CBIndex::c_11;  // Gradient w.r.t. attention: dL/dP
constexpr uint32_t cb_grad_scores_transposed = tt::CBIndex::c_12;   // dS^T, packed directly from DST
constexpr uint32_t cb_attn_weights_transposed = tt::CBIndex::c_13;  // P^T, packed directly from DST
constexpr uint32_t cb_u_scalar_row = tt::CBIndex::c_14;             // u_scalar per row (precomputed by Q kernel)
constexpr uint32_t cb_grad_key = tt::CBIndex::c_15;                 // Output: grad_K
constexpr uint32_t cb_grad_value = tt::CBIndex::c_16;               // Output: grad_V

const uint32_t qk_tiles = qWt;            // Q/K inner dim tiles
const uint32_t v_tiles = vWt;             // V/dO/O inner dim tiles
const uint32_t num_of_interm_tiles = 1U;  // single FP32 logsumexp tile per Q row

// Which outputs to produce. Both need P (recomputed from Q, K, mask and lse) and dO. grad_V = P^T @ dO needs
// nothing else; grad_K additionally needs V (dP = dO @ V^T), u_scaler and dS. CBs of a skipped chain do not exist.
#ifdef COMPUTE_GRAD_KEY
constexpr bool compute_grad_key = true;
#else
constexpr bool compute_grad_key = false;
#endif

#ifdef COMPUTE_GRAD_VALUE
constexpr bool compute_grad_value = true;
#else
constexpr bool compute_grad_value = false;
#endif

static_assert(compute_grad_key || compute_grad_value, "SDPA backward KV: nothing to produce");

// The conditional (2-arg) pack reconfigs name the previous PACK target, which depends on which chains run:
// the last output of a row, and the last accumulator update of an iteration.
constexpr uint32_t cb_last_output = compute_grad_key ? cb_grad_key : cb_grad_value;
constexpr uint32_t cb_last_accum = compute_grad_key ? cb_grad_key_accum : cb_grad_value_accum;

/**
 * Process one work item of the SDPA backward KV computation: kv_rows_per_item consecutive K/V rows. Streams the Q
 * and dO rows once and accumulates every row's dK and dV.
 *
 * @param k_row_tile The item's first K/V row within the sequence
 * @param range_q_tiles KV_RANGES: the query tiles in the item's ranges, which the reader streams
 * @param head_begin First query head of the group the item covers
 * @param head_end   End of the item's query heads
 */
FORCE_INLINE void process_item(
    uint32_t k_row_tile,
    [[maybe_unused]] uint32_t range_q_tiles = 0U,
    uint32_t head_begin = 0U,
    uint32_t head_end = heads_per_group) {
    constexpr uint32_t k_tiles_per_item = kv_rows_per_item * qk_tiles;
    constexpr uint32_t v_tiles_per_item = kv_rows_per_item * v_tiles;

    cb_wait_front(cb_key, k_tiles_per_item);
    if constexpr (compute_grad_key) {
        cb_wait_front(cb_value, v_tiles_per_item);
    }

    // The last PACK targets of the previous item are the BF16 outputs (copy_tiles_to_output),
    // while every PACK target inside the loop below is Float32. Reconfigure once per item here
    // so the 2-arg (conditional) pack_reconfig calls in the loop can skip the reprogram — the
    // 1-arg form would pay an unconditional reprogram (and implicit SFPU drain) every iteration.
    pack_reconfig_data_format(cb_last_output, cb_attention_weights);

#ifdef CAUSAL_MASK
    constexpr bool causal = true;
    const uint32_t q_start_tile = k_row_tile;
    const uint32_t num_q_tiles_to_process = Ht - k_row_tile;
#elif defined(KV_RANGES)
    // The reader sends only the unit's query tile ranges.
    constexpr bool causal = false;
    [[maybe_unused]] const uint32_t q_start_tile = 0;
    const uint32_t num_q_tiles_to_process = range_q_tiles;
#else
    constexpr bool causal = false;
    const uint32_t q_start_tile = 0;
    const uint32_t num_q_tiles_to_process = Ht;
#endif

    // One accumulator row per K/V row, reserved for the whole item and pushed once after it (update_grad_row).
    if constexpr (compute_grad_value) {
        cb_reserve_back(cb_grad_value_accum, v_tiles_per_item);
    }
    if constexpr (compute_grad_key) {
        cb_reserve_back(cb_grad_key_accum, k_tiles_per_item);
    }

    for (uint32_t head_idx = head_begin; head_idx < head_end; ++head_idx) {
        const uint32_t matmul_accum_reg = 0;

        for (uint32_t q_idx = 0; q_idx < num_q_tiles_to_process; ++q_idx) {
            const uint32_t h = q_start_tile + q_idx;

            cb_wait_front(cb_query, qk_tiles);
            cb_wait_front(cb_grad_output, v_tiles);
            cb_wait_front(cb_intermediates, num_of_interm_tiles);

            // Causal: the item's K/V rows k_row_tile + r with r <= q_idx are at or below the diagonal of this Q row.
            const uint32_t rows_active = (causal && q_idx + 1U < kv_rows_per_item) ? q_idx + 1U : kv_rows_per_item;
            for (uint32_t r = 0; r < rows_active; ++r) {
                reconfig_data_format(cb_query, cb_key);
                matmul_init(cb_query, cb_key, /* transpose */ 1);
                tile_regs_acquire();
                for (uint32_t tile_idx = 0; tile_idx < qk_tiles; ++tile_idx) {
                    matmul_tiles(
                        cb_query,
                        cb_key,
                        /* tile_idx */ tile_idx,
                        /* tile_idx */ r * qk_tiles + tile_idx,
                        /* dst_reg_idx*/ matmul_accum_reg);
                }

#ifdef CAUSAL_MASK
                if (h == k_row_tile + r) {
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
                // 2-arg pack_reconfig: skip reprogram if new PACK format matches the previously-configured
                // one. The previous PACK target is the accumulator of the previous step's last update
                // (grad_K's, or grad_V's without grad_K); on the first step of an item the actual format is
                // set by the item-start reconfig above, so the skip stays correct.
                pack_reconfig_data_format(cb_last_accum, cb_attention_weights);
                pack_tile(matmul_accum_reg, cb_attention_weights);
                tile_regs_release();
                cb_push_back(cb_attention_weights, onetile);

                // Row r is first updated at its diagonal (causal) or first Q row, by the item's first head.
                const bool do_accumulate = q_idx > r || head_idx > head_begin;

                if constexpr (compute_grad_key) {
                    // u_scaler is precomputed by Q kernel and loaded by reader into cb_u_scalar_row

                    compute_grad_attn_weights(
                        cb_grad_output,
                        cb_value,
                        v_tiles,
                        cb_grad_attn_weights,
                        cb_attention_weights,
                        scaler_bits,
                        /* grad_output_tile_base */ 0U,
                        /* value_tile_base */ r * v_tiles);

                    compute_grad_scores_and_transposes</* PackAttnWeightsTransposed */ compute_grad_value>(
                        cb_grad_attn_weights,
                        cb_attention_weights,
                        cb_u_scalar_row,
                        scaler_bits,
                        cb_grad_scores_transposed,
                        cb_attn_weights_transposed);
                } else {
                    compute_attn_weights_transposed(cb_attention_weights, cb_attn_weights_transposed);
                }

                if constexpr (compute_grad_value) {
                    update_grad_row(
                        cb_attn_weights_transposed,
                        cb_grad_output,
                        cb_grad_value_accum,
                        v_tiles,
                        block_size_v,
                        /* accum_tile_base */ r * v_tiles,
                        /* cb_prev_srca */ cb_grad_value_accum,
                        /* cb_prev_pack */ cb_attn_weights_transposed,
                        do_accumulate);
                }

                if constexpr (compute_grad_key) {
                    // The previous UNPACK-A operand: update_grad_row's when grad_V ran, otherwise
                    // compute_grad_scores_and_transposes' (it copies P through SrcA).
                    update_grad_row(
                        cb_grad_scores_transposed,
                        cb_query,
                        cb_grad_key_accum,
                        qk_tiles,
                        block_size_q,
                        /* accum_tile_base */ r * qk_tiles,
                        /* cb_prev_srca */ compute_grad_value ? cb_grad_output : cb_attention_weights,
                        // The previous PACK target: grad_V's accumulator, otherwise dS^T.
                        /* cb_prev_pack */ compute_grad_value ? cb_grad_value_accum : cb_grad_scores_transposed,
                        do_accumulate);
                    cb_pop_front(cb_grad_attn_weights, onetile);
                }
                cb_pop_front(cb_attention_weights, onetile);
            }

            if constexpr (compute_grad_key) {
                cb_pop_front(cb_u_scalar_row, onetile);
            }
            cb_pop_front(cb_intermediates, num_of_interm_tiles);

            cb_pop_front(cb_query, qk_tiles);
            cb_pop_front(cb_grad_output, v_tiles);
        }
    }

    if constexpr (compute_grad_value) {
        cb_push_back(cb_grad_value_accum, v_tiles_per_item);
        cb_wait_front(cb_grad_value_accum, v_tiles_per_item);
    }
    if constexpr (compute_grad_key) {
        cb_push_back(cb_grad_key_accum, k_tiles_per_item);
        cb_wait_front(cb_grad_key_accum, k_tiles_per_item);
    }
    // Row by row, grad_V then grad_K: the writer's order.
    for (uint32_t r = 0; r < kv_rows_per_item; ++r) {
        if constexpr (compute_grad_value) {
            copy_tiles_to_output(cb_grad_value_accum, cb_grad_value, r * v_tiles, v_tiles);
        }
        if constexpr (compute_grad_key) {
            copy_tiles_to_output(cb_grad_key_accum, cb_grad_key, r * qk_tiles, qk_tiles);
        }
    }
    if constexpr (compute_grad_value) {
        cb_pop_front(cb_grad_value_accum, v_tiles_per_item);
    }
    if constexpr (compute_grad_key) {
        cb_pop_front(cb_grad_key_accum, k_tiles_per_item);
    }

    cb_pop_front(cb_key, k_tiles_per_item);
    if constexpr (compute_grad_key) {
        cb_pop_front(cb_value, v_tiles_per_item);
    }
}

void kernel_main() {
    // Runtime args
    // For standard mode: arg0 = start_row
    // For balanced mode: arg0 = start_pair_idx, arg1 = num_pairs
    const uint32_t start_idx = get_arg_val<uint32_t>(0);

#ifdef BALANCED_PARALLELISM
    const uint32_t num_pairs = get_arg_val<uint32_t>(1);
#endif

    compute_kernel_hw_startup(cb_grad_output, cb_query, cb_key);
    // process_item's item-start pack reconfig assumes the previous PACK target was cb_last_output. Make that true
    // for the first item too: hw_startup leaves PACK on cb_key (BF16), and with several partial slots the outputs
    // are Float32 like every in-item target, so the conditional reconfig would skip and the first item would pack as
    // BF16.
    pack_reconfig_data_format(cb_last_output);
    copy_init(cb_query);

    // compute_kernel_hw_startup above does the one-time HW config; each matmul site below
    // re-establishes its state with reconfig_data_format + matmul_init.
    matmul_init(cb_query, cb_key);

#ifdef CAUSAL_MASK
    cb_wait_front(cb_attn_mask, onetile);
#endif

#ifdef BALANCED_PARALLELISM
    // The reader's pair order: a late item, then its early partner.
    constexpr uint32_t items_per_seq = Ht / kv_rows_per_item;
    constexpr uint32_t pairs_per_seq = items_per_seq / 2;

    for (uint32_t p = 0; p < num_pairs; ++p) {
        const uint32_t pair_in_seq = (start_idx + p) % pairs_per_seq;

        process_item((items_per_seq - 1 - pair_in_seq) * kv_rows_per_item);
        process_item(pair_in_seq * kv_rows_per_item);
    }
#elif defined(KV_RANGES)
    static_assert(kv_rows_per_item == 1U, "Several K/V rows per item only with balanced pairing");
    // Units: arg 0 holds their count, then (first query head, end query head, query tiles, key rows) per unit. The
    // reader and writer know each unit's key rows; this kernel only needs their count, query heads and query tiles.
    const uint32_t num_units = start_idx;
    for (uint32_t u = 0; u < num_units; ++u) {
        const uint32_t arg = sdpa_range_args::kKVComputeFixedArgs + sdpa_range_args::kKVComputeUnitArgs * u;
        const uint32_t head_begin = get_arg_val<uint32_t>(arg);
        const uint32_t head_end = get_arg_val<uint32_t>(arg + 1U);
        const uint32_t q_tiles = get_arg_val<uint32_t>(arg + 2U);
        const uint32_t rows = get_arg_val<uint32_t>(arg + 3U);
        for (uint32_t row = 0; row < rows; ++row) {
            process_item(0U, q_tiles, head_begin, head_end);
        }
    }
#else
    static_assert(kv_rows_per_item == 1U, "Several K/V rows per item only with balanced pairing");
    for (uint32_t row = 0; row < num_rows_per_core; ++row) {
        const uint32_t global_row_idx = start_idx + row;
        process_item(global_row_idx % Ht);
    }
#endif

#ifdef CAUSAL_MASK
    cb_pop_front(cb_attn_mask, onetile);
#endif
}

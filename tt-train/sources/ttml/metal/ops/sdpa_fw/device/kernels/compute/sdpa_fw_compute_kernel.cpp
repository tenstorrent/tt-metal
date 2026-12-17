// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <api/compute/cb_api.h>
#include <api/compute/pack.h>
#include <api/compute/reconfig_data_format.h>
#include <api/compute/reg_api.h>
#include <hostdevcommon/kernel_structs.h>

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
#include "api/compute/mask.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "sdpa_causal_mask_stamp.hpp"
#include "sdpa_compute_utils.hpp"
#include "tt-train/sources/ttml/metal/ops/sdpa_fw/device/kernels/sdpa_fw_work_list.hpp"

// Work item: one Q chunk of a head stack (see sdpa_fw_work_list.hpp), rows = Sq_chunk_t * heads_per_item
// tile-rows. The item walks K/V in steps of Sk_chunk_t tiles; per step it does QK^T, online softmax and
// P@V for all its rows.

constexpr uint32_t block_size =
    get_compile_time_arg_val(0);  // output tiles per DST pass, element-wise loops (rescale, finalize)
constexpr uint32_t qWt = get_compile_time_arg_val(1);               // num tile in inner dim in query/key (d_qk/TILE_W)
constexpr uint32_t vWt = get_compile_time_arg_val(2);               // num tile in inner dim in value (d_v/TILE_W)
constexpr uint32_t Ht = get_compile_time_arg_val(3);                // query seq len / TILE_H
constexpr uint32_t scaler_bits = get_compile_time_arg_val(4);       // 1/sqrt(d) softmax scale, fp32 bits
constexpr uint32_t scaler_bf16_bits = get_compile_time_arg_val(5);  // host-side RNE BF16 of it, WH fused scale+exp
constexpr uint32_t minus_one_bits = get_compile_time_arg_val(6);    // used to transform mask from 1/0 to 0/-1
constexpr uint32_t custom_inf_bits = get_compile_time_arg_val(7);   // used to transform mask from 0/-1 to 0/-1e9F
constexpr uint32_t Sq_chunk_t = get_compile_time_arg_val(8);        // query tile-rows per Q chunk
constexpr uint32_t Sk_chunk_t = get_compile_time_arg_val(9);        // K/V tiles per step
constexpr uint32_t qk_block_h = get_compile_time_arg_val(10);       // Q rows per QK^T matmul_block call
constexpr uint32_t qk_block_w = get_compile_time_arg_val(11);       // K tiles per QK^T matmul_block call
constexpr uint32_t pv_block_h = get_compile_time_arg_val(12);       // Q rows per PV matmul_block call
constexpr uint32_t pv_block_w = get_compile_time_arg_val(13);       // V feature tiles per PV matmul_block call
constexpr uint32_t sm_block_size = get_compile_time_arg_val(14);    // score tiles per DST pass, exp step
constexpr uint32_t heads_per_item = get_compile_time_arg_val(15);   // Q heads stacked in one item
constexpr uint32_t Kt = get_compile_time_arg_val(16);               // key/value seq len / TILE_H; Ht when causal

constexpr uint32_t q_num_chunks = Ht / Sq_chunk_t;
constexpr uint32_t rows = Sq_chunk_t * heads_per_item;    // tile-rows of one item, stacked head after head
constexpr uint32_t q_tiles = rows * qWt;                  // Q tiles of one item
constexpr uint32_t mask_tiles = Sq_chunk_t * Sk_chunk_t;  // arbitrary mask tiles of one step, shared by the heads
constexpr uint32_t score_tiles = rows * Sk_chunk_t;       // QK^T tiles of one K/V step
constexpr uint32_t out_tiles = rows * vWt;                // output / accumulator tiles of one item
constexpr uint32_t k_tiles = Sk_chunk_t * qWt;            // K tiles of one step
constexpr uint32_t v_tiles = Sk_chunk_t * vWt;            // V tiles of one step

// DST holds sm_block_size tiles per pass. The matmul blocks fill it; the element-wise blocks (the rescale
// of the accumulator, the finalize) leave one slot for the broadcast factor (alpha, 1/sum) they multiply
// by, or it would land on a live tile without any error.
static_assert(rows % qk_block_h == 0U && Sk_chunk_t % qk_block_w == 0U, "QK^T block must tile the scores");
static_assert(qk_block_h * qk_block_w <= sm_block_size, "QK^T block must fit DST");
static_assert(rows % pv_block_h == 0U && vWt % pv_block_w == 0U, "PV block must tile the output");
static_assert(pv_block_h * pv_block_w <= sm_block_size, "PV block must fit DST");
static_assert(
    vWt % block_size == 0U && block_size < sm_block_size, "element-wise block must leave the factor slot free");

// Per-row state passes (max, alpha, sums, finalize) batch up to a DST's worth of rows into one pass.
constexpr uint32_t kRowsPerPass = sm_block_size;
constexpr uint32_t rows_in_pass(uint32_t row0, uint32_t per_pass) {
    return (rows - row0 < per_pass) ? (rows - row0) : per_pass;
}

constexpr uint32_t cb_query = tt::CBIndex::c_0;
constexpr uint32_t cb_key = tt::CBIndex::c_1;
constexpr uint32_t cb_value = tt::CBIndex::c_2;
constexpr uint32_t cb_attn_mask = tt::CBIndex::c_3;
constexpr uint32_t cb_intermediates = tt::CBIndex::c_4;
constexpr uint32_t cb_reduction_scaler = tt::CBIndex::c_5;
constexpr uint32_t cb_matmul_reduce = tt::CBIndex::c_6;  // ones-column tile: row reduce of the sum
constexpr uint32_t cb_attention_weights = tt::CBIndex::c_7;

constexpr uint32_t cb_prev_max = tt::CBIndex::c_8;       // used to store previous max value
constexpr uint32_t cb_cur_max = tt::CBIndex::c_9;        // used to store current max value
constexpr uint32_t cb_exp_max_diff = tt::CBIndex::c_10;  // used for holding exp max diff during reduce
constexpr uint32_t cb_prev_sum_exp = tt::CBIndex::c_11;  // used for holding exp sum during reduce
constexpr uint32_t cb_cur_sum_exp = tt::CBIndex::c_12;   // used for holding exp sum during reduce
constexpr uint32_t cb_prev_mm_out = tt::CBIndex::c_13;   // used for holding previous matmul output
constexpr uint32_t cb_cur_mm_out = tt::CBIndex::c_14;    // used for holding current matmul output

constexpr uint32_t cb_output = tt::CBIndex::c_15;
constexpr uint32_t cb_gate = tt::CBIndex::c_16;
constexpr uint32_t cb_sum_reduce = tt::CBIndex::c_17;    // default-mode copy of the exp sums for their row reduce
constexpr uint32_t cb_exact_scores = tt::CBIndex::c_18;  // SDPA_HIGH_PRECISION: FP32 copy of one step's scores

// Finalize a chunk from its running state: out = (O / sum) [* sigmoid(gate)], and lse for the backward
// pass. Consumes (pops) the three state CBs and the gate.
FORCE_INLINE void finalize_chunk(uint32_t cb_mm_out, uint32_t cb_max, uint32_t cb_sum_exp) {
    cb_wait_front(cb_mm_out, out_tiles);
    cb_wait_front(cb_max, rows);
    cb_wait_front(cb_sum_exp, rows);
    cb_wait_front(cb_matmul_reduce, onetile);

    // The row sum so far is per 32-column tile column; reduce it to one value per row (in place).
    cb_pop_front(cb_sum_exp, rows);
    cb_reserve_back(cb_sum_exp, rows);
    for (uint32_t r0 = 0; r0 < rows; r0 += kRowsPerPass) {
        row_reduce_exp_sums_inplace<cb_matmul_reduce, cb_sum_reduce>(cb_sum_exp, r0, rows_in_pass(r0, kRowsPerPass));
    }
    cb_push_back(cb_sum_exp, rows);
    cb_wait_front(cb_sum_exp, rows);

#ifdef RETURN_INTERMEDIATES
    // lse = scale*max + log(sum_exp)
    cb_reserve_back(cb_intermediates, rows);
    for (uint32_t r = 0; r < rows; ++r) {
        compute_and_pack_lse(cb_sum_exp, cb_max, cb_intermediates, scaler_bits, r);
    }
    cb_push_back(cb_intermediates, rows);
#endif

    // 1/sum_exp for normalization
    cb_pop_front(cb_sum_exp, rows);
    cb_reserve_back(cb_sum_exp, rows);
    for (uint32_t r0 = 0; r0 < rows; r0 += kRowsPerPass) {
        recip_tiles_inplace(cb_sum_exp, r0, rows_in_pass(r0, kRowsPerPass));
    }
    cb_push_back(cb_sum_exp, rows);
    cb_wait_front(cb_sum_exp, rows);

    cb_reserve_back(cb_output, out_tiles);
#ifdef HAS_GATE
    cb_wait_front(cb_gate, out_tiles);
#endif
    pack_to(cb_output);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t tile_idx = 0; tile_idx < vWt; tile_idx += block_size) {
            tile_regs_acquire();

            // Load mm_out tiles via UnpackToDestFp32 (full FP32 in DST)
            reconfig_data_format(cb_mm_out, cb_mm_out);
            copy_init(cb_mm_out);
            for (uint32_t block_idx = 0; block_idx < block_size; ++block_idx) {
                copy_tile(cb_mm_out, r * vWt + tile_idx + block_idx, block_idx);
            }

            // Load this row's 1/sum_exp with column broadcast to DST[block_size]. The sum CBs are
            // UnpackToDestFp32, so unary_bcast reads them exactly (through DST, not SrcB); its own init matches
            // that path.
            reconfig_data_format(cb_sum_exp, cb_sum_exp);
            unary_bcast_init<BroadcastType::COL>(cb_sum_exp);
            unary_bcast<BroadcastType::COL>(cb_sum_exp, r, block_size);

            // SFPU multiply: DST[i] = mm_out[i] * (1/sum_exp)
            mul_binary_tile_init();
            for (uint32_t block_idx = 0; block_idx < block_size; ++block_idx) {
                mul_binary_tile(block_idx, block_size, block_idx);
            }

#ifdef HAS_GATE
            reconfig_data_format(cb_gate, cb_gate);
            copy_init(cb_gate);
            sigmoid_tile_init();
            mul_binary_tile_init();
            for (uint32_t block_idx = 0; block_idx < block_size; ++block_idx) {
                copy_tile(cb_gate, r * vWt + tile_idx + block_idx, block_size);
                sigmoid_tile(block_size);
                mul_binary_tile(block_idx, block_size, block_idx);
            }
#endif

            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t block_idx = 0; block_idx < block_size; ++block_idx) {
                pack_tile(block_idx, cb_output);
            }
            tile_regs_release();
        }
    }
    cb_push_back(cb_output, out_tiles);

    cb_pop_front(cb_max, rows);
    cb_pop_front(cb_sum_exp, rows);
    cb_pop_front(cb_mm_out, out_tiles);
#ifdef HAS_GATE
    cb_pop_front(cb_gate, out_tiles);
#endif
}

// Layouts used below. Score CB (cb_attention_weights): the rows x Sk_chunk_t score tiles of one
// step, row-major: row r, K tile n sits at r * Sk_chunk_t + n. Per-row state CBs (max, sum,
// exp_max_diff): row r sits in slot r. Output accumulators: row r starts at r * vWt.
// Runs the chunk's num_kv_steps K/V steps; the softmax state starts fresh at step 0.
FORCE_INLINE void process_q_chunk(uint32_t item, uint32_t num_kv_steps) {
    cb_wait_front(cb_query, q_tiles);

    const uint32_t first_row_tile = sdpa_items::first_row_tile_of(item, q_num_chunks, Sq_chunk_t);
#ifdef CAUSAL_MASK
    // Steps before first_masked_step lie entirely left of the diagonal and need no masking.
    const uint32_t first_masked_step = first_row_tile / Sk_chunk_t;
#endif

    // prev/cur state CBs swap roles after every step
    uint32_t alias_cb_prev_max = cb_prev_max;
    uint32_t alias_cb_cur_max = cb_cur_max;
    uint32_t alias_cb_prev_sum_exp = cb_prev_sum_exp;
    uint32_t alias_cb_cur_sum_exp = cb_cur_sum_exp;
    uint32_t alias_cb_prev_mm_out = cb_prev_mm_out;
    uint32_t alias_cb_cur_mm_out = cb_cur_mm_out;

    for (uint32_t k_step = 0; k_step < num_kv_steps; ++k_step) {
        const bool first_step = (k_step == 0U);
        cb_wait_front(cb_key, k_tiles);

        // matmul maps: in0(query)->SrcB, in1(key)->SrcA
        reconfig_data_format(cb_key, cb_query);
        pack_to(cb_attention_weights);

        // S = Q @ K^T, one qk_block_h x qk_block_w rectangle of score tiles per DST pass, packed to its
        // row-major slot. A mask is added afterwards by the packer (see below).
        matmul_block_init(
            cb_query,
            cb_key,
            /* transpose */ 1,
            /* ct_dim */ qk_block_w,
            /* rt_dim */ qk_block_h,
            /* kt_dim */ qWt);
        cb_reserve_back(cb_attention_weights, score_tiles);
#ifdef SDPA_HIGH_PRECISION
        cb_reserve_back(cb_exact_scores, score_tiles);
#endif
        for (uint32_t row0 = 0; row0 < rows; row0 += qk_block_h) {
            for (uint32_t col0 = 0; col0 < Sk_chunk_t; col0 += qk_block_w) {
                tile_regs_acquire();
                // Accumulate over the feature dim: Q is row-major (next feature tile = +1), K is stored
                // feature-major in cb_key (next feature tile = +Sk_chunk_t).
                uint32_t q_idx = row0 * qWt;
                uint32_t k_idx = col0;
                for (uint32_t feat = 0; feat < qWt; ++feat) {
                    matmul_block(
                        cb_query,
                        cb_key,
                        /* in0 (Q) tile_idx */ q_idx,
                        /* in1 (K) tile_idx */ k_idx,
                        /* dst_idx */ 0,
                        /* transpose */ 1,
                        /* ct_dim */ qk_block_w,
                        /* rt_dim */ qk_block_h,
                        /* kt_dim */ qWt);
                    q_idx += 1U;
                    k_idx += Sk_chunk_t;
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < qk_block_h; ++i) {
                    for (uint32_t j = 0; j < qk_block_w; ++j) {
                        pack_tile</* out_of_order */ true>(
                            i * qk_block_w + j, cb_attention_weights, /* offset */ (row0 + i) * Sk_chunk_t + col0 + j);
                    }
                }
#ifdef SDPA_HIGH_PRECISION
                // The same FP32 scores into their exact copy (both CBs are FP32, so the packer keeps its format).
                pack_to(cb_exact_scores);
                for (uint32_t i = 0; i < qk_block_h; ++i) {
                    for (uint32_t j = 0; j < qk_block_w; ++j) {
                        pack_tile</* out_of_order */ true>(
                            i * qk_block_w + j, cb_exact_scores, /* offset */ (row0 + i) * Sk_chunk_t + col0 + j);
                    }
                }
                pack_to(cb_attention_weights);
#endif
                tile_regs_release();
            }
        }
        cb_push_back(cb_attention_weights, score_tiles);
#ifdef SDPA_HIGH_PRECISION
        cb_push_back(cb_exact_scores, score_tiles);
#endif

#ifdef CAUSAL_MASK
        if (k_step >= first_masked_step) {
            // Add the causal mask onto the scores already in L1 with ttnn's SDPA helper: the CB holds
            // exactly one step, so pop + reserve lands on the same slots, and with L1-accumulate on the
            // packer adds the diagonal tile (mask[0]) and the all -1e9 tile (mask[1]) to the score tiles
            // already there. One call per stacked head: the heads share the diagonal, each in its own
            // band of Sq_chunk_t rows.
            cb_wait_front(cb_attention_weights, score_tiles);
            cb_pop_front(cb_attention_weights, score_tiles);
            cb_reserve_back(cb_attention_weights, score_tiles);
            for (uint32_t h = 0; h < heads_per_item; ++h) {
                ttml::sdpa_fw::apply_causal_mask_l1_acc<sm_block_size>(
                    cb_attn_mask,
                    /* neginf_idx */ 1U,
                    /* diag_idx */ 0U,
                    cb_attention_weights,
                    /* q_start_tile */ first_row_tile,
                    /* k_start_tile */ k_step * Sk_chunk_t,
                    /* num_rows */ Sq_chunk_t,
                    /* num_cols */ Sk_chunk_t,
                    /* row_base */ h * Sq_chunk_t);
            }
            packer_cb = cb_attention_weights;  // the helper set the packer itself
            cb_push_back(cb_attention_weights, score_tiles);
#ifdef SDPA_HIGH_PRECISION
            // The same stamps onto the exact copy, which the exp step reads in place of the scores.
            cb_wait_front(cb_exact_scores, score_tiles);
            cb_pop_front(cb_exact_scores, score_tiles);
            cb_reserve_back(cb_exact_scores, score_tiles);
            for (uint32_t h = 0; h < heads_per_item; ++h) {
                ttml::sdpa_fw::apply_causal_mask_l1_acc<sm_block_size>(
                    cb_attn_mask,
                    /* neginf_idx */ 1U,
                    /* diag_idx */ 0U,
                    cb_exact_scores,
                    /* q_start_tile */ first_row_tile,
                    /* k_start_tile */ k_step * Sk_chunk_t,
                    /* num_rows */ Sq_chunk_t,
                    /* num_cols */ Sk_chunk_t,
                    /* row_base */ h * Sq_chunk_t);
            }
            packer_cb = cb_exact_scores;
            cb_push_back(cb_exact_scores, score_tiles);
#endif
        }
#endif
#ifdef USE_ATTN_MASK
        // Arbitrary mask: the step's Sq_chunk_t x Sk_chunk_t mask tiles (1 keep / 0 drop) become 0 / -1e9 in
        // DST and are added onto the scores in L1 by the packer with L1-accumulate, like the causal stamp.
        // The stacked heads share the mask, so each DST tile is stamped onto every head's row.
        cb_wait_front(cb_attn_mask, mask_tiles);
        cb_wait_front(cb_attention_weights, score_tiles);
        cb_pop_front(cb_attention_weights, score_tiles);
        cb_reserve_back(cb_attention_weights, score_tiles);
#ifdef SDPA_HIGH_PRECISION
        cb_wait_front(cb_exact_scores, score_tiles);
        cb_pop_front(cb_exact_scores, score_tiles);
        cb_reserve_back(cb_exact_scores, score_tiles);
#endif
        // Only mask stamps run in this loop, so the SFPU init and the L1-accumulate toggle (a packer stall
        // each) bracket it, as apply_causal_mask_l1_acc does.
        copy_init(cb_attn_mask);
        binop_with_scalar_tile_init();
        pack_reconfig_l1_acc(1);
        for (uint32_t t0 = 0; t0 < mask_tiles; t0 += sm_block_size) {
            const uint32_t n = (mask_tiles - t0 < sm_block_size) ? (mask_tiles - t0) : sm_block_size;
            tile_regs_acquire();
            for (uint32_t i = 0; i < n; ++i) {
                copy_tile(cb_attn_mask, /* tile_idx */ t0 + i, /* dst */ i);
            }
            for (uint32_t i = 0; i < n; ++i) {
                add_unary_tile(i, minus_one_bits);   // 1/0 -> 0/-1
                mul_unary_tile(i, custom_inf_bits);  // 0/-1 -> 0/-1e9
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < n; ++i) {
                for (uint32_t h = 0; h < heads_per_item; ++h) {
                    pack_tile</* out_of_order */ true>(i, cb_attention_weights, /* offset */ h * mask_tiles + t0 + i);
#ifdef SDPA_HIGH_PRECISION
                    pack_tile</* out_of_order */ true>(i, cb_exact_scores, /* offset */ h * mask_tiles + t0 + i);
#endif
                }
            }
            tile_regs_release();
        }
        pack_reconfig_l1_acc(0);
        cb_push_back(cb_attention_weights, score_tiles);
#ifdef SDPA_HIGH_PRECISION
        cb_push_back(cb_exact_scores, score_tiles);
#endif
        cb_pop_front(cb_attn_mask, mask_tiles);
#endif

        cb_pop_front(cb_key, k_tiles);

        // Online softmax. The per-row state helpers batch as many rows as fit in DST per pass.
        // (1) running max per row: max(previous max, max of this step's scores)
        cb_wait_front(cb_attention_weights, score_tiles);
        if (!first_step) {
            cb_wait_front(alias_cb_prev_max, rows);
        }
        cb_reserve_back(alias_cb_cur_max, rows);
        const uint32_t max_rows_per_pass = first_step ? kRowsPerPass : kRowsPerPass / 2U;
        for (uint32_t r0 = 0; r0 < rows; r0 += max_rows_per_pass) {
            update_row_max_values<PoolType::MAX, ReduceDim::REDUCE_ROW, Sk_chunk_t>(
                cb_attention_weights,
                cb_reduction_scaler,
                alias_cb_cur_max,
                alias_cb_prev_max,
                /* do_eltwise_max */ !first_step,
                r0,
                rows_in_pass(r0, max_rows_per_pass));
        }
        cb_push_back(alias_cb_cur_max, rows);
        cb_wait_front(alias_cb_cur_max, rows);

        // (2) alpha = exp(scale * (old max - new max)): the running sum and output of the previous steps
        //     were computed against the old max, so they get scaled by alpha before this step's are added.
        //     Alpha uses the accurate exp and the running sum is rescaled in FP32 (see update_exp_max_diffs and
        //     update_cur_exp_sums_inplace), so neither drifts with the step count
        //     (NIGHTLY_SDPAForwardTest_LongRows_Fp64Reference, https://github.com/tenstorrent/tt-metal/issues/64302).
        if (!first_step) {
            cb_reserve_back(cb_exp_max_diff, rows);
            for (uint32_t r0 = 0; r0 < rows; r0 += kRowsPerPass) {
                update_exp_max_diffs<scaler_bits>(
                    alias_cb_prev_max, alias_cb_cur_max, cb_exp_max_diff, r0, rows_in_pass(r0, kRowsPerPass));
            }
            cb_push_back(cb_exp_max_diff, rows);
            cb_pop_front(alias_cb_prev_max, rows);
        }

        // (3) P = exp(scale * (S - max)) written over S (pop + reserve lands on the same slots), plus
        //     each row's sum of P
        cb_pop_front(cb_attention_weights, score_tiles);
        cb_reserve_back(cb_attention_weights, score_tiles);
        cb_reserve_back(alias_cb_cur_sum_exp, rows);
#ifdef SDPA_HIGH_PRECISION
        apply_exact_exp_inplace_and_find_exp_sum<scaler_bits, rows, Sk_chunk_t, sm_block_size>(
            cb_attention_weights, cb_exact_scores, alias_cb_cur_max, alias_cb_cur_sum_exp);
        cb_pop_front(cb_exact_scores, score_tiles);
#else
        apply_exp_inplace_and_find_exp_sum<scaler_bits, scaler_bf16_bits, rows, Sk_chunk_t, sm_block_size>(
            cb_attention_weights, alias_cb_cur_max, alias_cb_cur_sum_exp);
#endif
        cb_push_back(cb_attention_weights, score_tiles);
        cb_push_back(alias_cb_cur_sum_exp, rows);

        // (4) O = P @ V, then O_prev * alpha accumulated onto it in L1
        matmul_qk_by_v<Sk_chunk_t, rows>(
            vWt,
            pv_block_h,
            pv_block_w,
            block_size,
            cb_attention_weights,
            cb_value,
            alias_cb_prev_mm_out,
            cb_exp_max_diff,
            alias_cb_cur_mm_out,
            /* rescale */ !first_step);

        cb_pop_front(cb_attention_weights, score_tiles);
        cb_pop_front(cb_value, v_tiles);

        // (5) sum = sum_prev * alpha + sum_step, in place (CB holds exactly rows tiles, pop + reserve lands
        //     on the same slots)
        if (!first_step) {
            cb_wait_front(alias_cb_prev_sum_exp, rows);
            cb_wait_front(alias_cb_cur_sum_exp, rows);
            cb_pop_front(alias_cb_cur_sum_exp, rows);
            cb_reserve_back(alias_cb_cur_sum_exp, rows);
            for (uint32_t r0 = 0; r0 < rows; r0 += kRowsPerPass / 2U) {
                update_cur_exp_sums_inplace(
                    alias_cb_prev_sum_exp,
                    alias_cb_cur_sum_exp,
                    cb_exp_max_diff,
                    r0,
                    rows_in_pass(r0, kRowsPerPass / 2U));
            }
            cb_push_back(alias_cb_cur_sum_exp, rows);
            cb_pop_front(alias_cb_prev_sum_exp, rows);

            cb_pop_front(cb_exp_max_diff, rows);
            cb_pop_front(alias_cb_prev_mm_out, out_tiles);
        }

        std::swap(alias_cb_prev_max, alias_cb_cur_max);
        std::swap(alias_cb_prev_sum_exp, alias_cb_cur_sum_exp);
        std::swap(alias_cb_prev_mm_out, alias_cb_cur_mm_out);
    }

    finalize_chunk(alias_cb_prev_mm_out, alias_cb_prev_max, alias_cb_prev_sum_exp);
    cb_pop_front(cb_query, q_tiles);
}

void kernel_main() {
    // One-time HW config; each matmul site sets its own state with reconfig_data_format +
    // matmul_block_init (or matmul_init for the per-tile paths).
    compute_kernel_hw_startup(cb_query, cb_key, cb_value);
    packer_cb = cb_value;  // hw_startup set the packer to its ocb

    cb_wait_front(cb_reduction_scaler, onetile);

#ifdef CAUSAL_MASK
    // The causal mask tiles (see the writer) are waited for once and reused by every chunk.
    cb_wait_front(cb_attn_mask, sdpa_items::kNumCausalMaskTiles);
#endif

#ifdef KV_RANGES
    // Key ranges: the runtime args start with the core's item count and each item's K/V step count (the length of
    // the step ranges the reader walks for it) in work-list order, then the work list.
    const uint32_t num_range_items = get_arg_val<uint32_t>(0);
    uint32_t steps_arg = 1U;
    for_each_work_item(/* arg_idx */ 1U + num_range_items, [&](uint32_t item) {
        process_q_chunk(item, get_arg_val<uint32_t>(steps_arg++));
    });
#else
    for_each_work_item(/* arg_idx */ 0, [](uint32_t item) {
        const uint32_t first_row_tile = sdpa_items::first_row_tile_of(item, q_num_chunks, Sq_chunk_t);
        process_q_chunk(item, num_kv_steps_of_chunk<Kt, Sq_chunk_t, Sk_chunk_t>(first_row_tile));
    });
#endif

#ifdef CAUSAL_MASK
    cb_pop_front(cb_attn_mask, sdpa_items::kNumCausalMaskTiles);
#endif
}

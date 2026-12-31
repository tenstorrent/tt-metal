// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "tt-train/sources/ttml/metal/common/sdpa_compute_utils_common.hpp"
#ifdef TRISC_MATH
#include "experimental/llk_sfpu/ckernel_sfpu_sdpa_fw.h"
#endif

constexpr uint32_t onetile = 1U;

// The packer is reconfigured only when the CB it packs to has another format: a reconfig stalls the packer
// (it waits on PACK and THCON and rewrites the config), and most of a step's packs go to fp32 CBs in a row.
// pack_to tracks the CB the packer was last set to and uses the (old, new) form, which skips equal formats;
// every pack site in the kernel goes through it. The kernel seeds it with the ocb of compute_kernel_hw_startup
// and keeps it right after a helper that sets the packer itself (apply_causal_mask_l1_acc).
inline uint32_t packer_cb = 0;
inline void pack_to(uint32_t cb) {
    pack_reconfig_data_format(packer_cb, cb);
    packer_cb = cb;
}

// SFPU intrinsics for first-column-only operations.
// Column vectors (from row-reduce) only have meaningful data in column 0,
// so we process 4 SFPU iterations (half-face) instead of the standard 8,
// saving ~75% of SFPU cycles.
#ifdef TRISC_MATH
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
void sdpa_fw_recip_tile_first_column(uint32_t idst) {
    SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_sdpa_fw_recip_first_column,
        (is_fp32_dest_acc_en),
        idst,
        VectorMode::C);
}
#endif  // TRISC_MATH

// Softmax helpers. Score CB is row-major (row r, K tile n at r * Sk_chunk_t + n); each stat CB is
// rows deep with row r in slot r. The row-range helpers (row0, n) and apply_exp_inplace_and_find_exp_sum
// (the whole block) leave the CB waits/reserves/pushes to the caller; matmul_qk_by_v does its own.
//
// TODO: these re-implement ttnn's SDPA helpers in
// ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/compute/compute_common.hpp:
//   update_row_max_values              -> reduce_c
//   apply_exp_inplace_and_find_exp_sum -> sub_exp_block_bcast_cols_inplace (incl. the L1-acc row sum)
//   update_exp_max_diffs               -> sub_exp_block
//   recip_tiles_inplace                -> recip_block_inplace
//   matmul_qk_by_v, the QK^T loop      -> matmul_blocks
// The causal mask stamp (sdpa_causal_mask_stamp.hpp) is a copy of its apply_causal_mask_lightweight.
// Including them needs template flags for the training-only differences (accurate exp, fp32 stats,
// out-of-order packing for stacked heads, the sdpa_fw first-column reciprocal) and that header's
// REDUCE_OP / EXP_APPROX_MODE defines; tracked in https://github.com/tenstorrent/tt-metal/issues/63774.

// TODO: replace FPU reduce_tile(MAX) + sub_tiles_bcast_cols with SFPU equivalents once LLK
// provides SFPU row-reduce-max and sub_bcast_col. This will allow the full softmax (max, sub,
// exp, sum, reciprocal) to stay in DST at FP32 without pack/unpack round-trips through the CB.
//
// Max over rows [row0, row0 + n) of the score CB, folded with their running max, packed to
// cb_cur_max[row]. One DST pass: slot i holds row i's max, slot n + i its previous max, so n <= 4 without
// the fold and n <= 2 with it.
template <PoolType pool_type, ReduceDim reduce_dim, uint32_t Sk_chunk_t>
void update_row_max_values(
    uint32_t cb_attention_weights,
    uint32_t cb_identity_scaler,
    uint32_t cb_cur_max,
    uint32_t cb_prev_max,
    bool do_eltwise_max,
    uint32_t row0,
    uint32_t n) {
    reconfig_data_format(cb_attention_weights, cb_identity_scaler);
    reduce_init<pool_type, reduce_dim>(cb_attention_weights, cb_identity_scaler, cb_cur_max);
    tile_regs_acquire();
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t k = 0; k < Sk_chunk_t; ++k) {
            reduce_tile<pool_type, reduce_dim>(
                cb_attention_weights,
                cb_identity_scaler,
                /* in0 tile_idx */ (row0 + i) * Sk_chunk_t + k,
                /* in1 tile_idx */ 0,
                /* dst_reg_idx */ i);
        }
    }
    reduce_uninit();

    if (do_eltwise_max) {
        reconfig_data_format_srca(cb_attention_weights, cb_prev_max);
        copy_init(cb_prev_max);
        for (uint32_t i = 0; i < n; ++i) {
            copy_tile(cb_prev_max, /* tile_idx */ row0 + i, /* register idx */ n + i);
        }
        binary_max_tile_init();
        for (uint32_t i = 0; i < n; ++i) {
            binary_max_tile(i, n + i, i, VectorMode::C);
        }
    }
    tile_regs_commit();

    tile_regs_wait();
    pack_to(cb_cur_max);
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile</* out_of_order */ true>(i, cb_cur_max, /* offset */ row0 + i);
    }
    tile_regs_release();
}

// P = exp(scale * (score - max)) written over the whole rows x Sk_chunk_t score block, pass_tiles tiles
// (in row-major order) per DST pass. Each row's sum of P is built in cb_cur_exp_sum[row] by the packer: the
// row's first tile is packed normally, the rest with L1-accumulate on, which adds the tile onto the slot.
// P is truncated to Tf32 in DEST, before both packs: the P @ V matmul reads P through SrcA/SrcB as Tf32, so the row
// sum then adds exactly the weights the matmul uses. Summing the full FP32 P instead makes every row of O small by
// about 2^-12 on average.
template <uint32_t scaler_fp32, uint32_t scaler_bf16, uint32_t rows, uint32_t Sk_chunk_t, uint32_t pass_tiles>
void apply_exp_inplace_and_find_exp_sum(uint32_t cb_attention_weights, uint32_t cb_cur_max, uint32_t cb_cur_exp_sum) {
    constexpr uint32_t total = rows * Sk_chunk_t;

    reconfig_data_format(cb_attention_weights, cb_cur_max);
    sub_bcast_cols_init(cb_attention_weights, cb_cur_max);
    // Fused scale+exp, exp(scale * (score - max)), in one SFPU pass per tile; the exp state is set once
    // here, as nothing below but the subtract (FPU) and the packs runs between the tiles.
    sdpa_exp_tile_scaled_init<scaler_fp32>();

    for (uint32_t t0 = 0; t0 < total; t0 += pass_tiles) {
        const uint32_t n = (total - t0 < pass_tiles) ? (total - t0) : pass_tiles;
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) {
            sub_tiles_bcast_cols(
                cb_attention_weights,
                cb_cur_max,
                /* in0 tile_idx */ t0 + i,
                /* in1 tile_idx (row) */ (t0 + i) / Sk_chunk_t,
                /* dst_reg_idx */ i);
            sdpa_exp_tile_scaled<scaler_fp32, scaler_bf16, /* TRUNC_TF32 */ true>(i);
        }
        tile_regs_commit();

        tile_regs_wait();
        // L1-accumulate is off here: every user of it turns it off before it returns, and so does this
        // loop; toggling it again would stall the packer for nothing.
        pack_to(cb_attention_weights);
        for (uint32_t i = 0; i < n; ++i) {
            pack_tile</* out_of_order */ true>(i, cb_attention_weights, /* offset */ t0 + i);
        }

        // row sums: a row's first tile overwrites its slot, the rest add onto it
        pack_to(cb_cur_exp_sum);
        bool accumulate = false;
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t t = t0 + i;
            const bool first_of_row = (t % Sk_chunk_t == 0U);
            if (first_of_row == accumulate) {
                accumulate = !first_of_row;
                pack_reconfig_l1_acc(accumulate);
            }
            pack_tile</* out_of_order */ true>(i, cb_cur_exp_sum, /* offset */ t / Sk_chunk_t);
        }
        if (accumulate) {
            pack_reconfig_l1_acc(false);
        }
        tile_regs_release();
    }
}

// O_cur = P @ V (+ O_prev * alpha) for the whole item. P is rows x Sk_chunk_t tiles (row-major), V is
// Sk_chunk_t x Wt tiles (row-major, as read from DRAM). P @ V goes first, one block_h x block_w rectangle of
// output tiles per DST pass (the whole DST), packed to cb_cur_mm_out. With `rescale`, O_prev * alpha is then
// added onto it by the packer with L1-accumulate, as on main: rescale_block tiles of one row per DST pass,
// the previous accumulator loaded at full fp32 (UnpackToDestFp32), its row's alpha broadcast through SrcB into
// the spare slot rescale_block, and the product formed on the SFPU. The packs of the two loops go through the
// same packer in order, so the accumulate always finds the matmul result in L1.
// With `rescale_sum`, the first pass of each row also forms prev_sum[r] * alpha[r] in slot rescale_block + 1 and
// adds it onto cur_sum[r] the same way (update_cur_exp_sums_inplace's work, same bits); the caller has waited on both
// sum CBs and popped and re-reserved cb_cur_sum_exp, so the pack lands on the tiles this step's exp wrote.
template <uint32_t Sk_chunk_t, uint32_t rows, bool rescale_sum>
void matmul_qk_by_v(
    uint32_t Wt,
    uint32_t block_h,
    uint32_t block_w,
    uint32_t rescale_block,
    uint32_t cb_attention_weights,
    uint32_t cb_value,
    uint32_t cb_prev_mm_out,
    uint32_t cb_exp_max_diff,
    uint32_t cb_cur_mm_out,
    uint32_t cb_prev_sum_exp,
    uint32_t cb_cur_sum_exp,
    bool rescale) {
    cb_wait_front(cb_attention_weights, rows * Sk_chunk_t);
    cb_wait_front(cb_value, Sk_chunk_t * Wt);
    cb_reserve_back(cb_cur_mm_out, rows * Wt);

    // matmul maps: in0(attention_weights)->SrcB, in1(value)->SrcA
    reconfig_data_format(cb_value, cb_attention_weights);
    pack_to(cb_cur_mm_out);
    matmul_block_init(
        cb_attention_weights,
        cb_value,
        /* transpose */ 0,
        /* ct_dim */ block_w,
        /* rt_dim */ block_h,
        /* kt_dim */ Sk_chunk_t);
    for (uint32_t row0 = 0; row0 < rows; row0 += block_h) {
        for (uint32_t col0 = 0; col0 < Wt; col0 += block_w) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < Sk_chunk_t; ++k) {
                matmul_block(
                    cb_attention_weights,
                    cb_value,
                    /* in0 (P) tile_idx */ row0 * Sk_chunk_t + k,
                    /* in1 (V) tile_idx */ k * Wt + col0,
                    /* dst_idx */ 0,
                    /* transpose */ 0,
                    /* ct_dim */ block_w,
                    /* rt_dim */ block_h,
                    /* kt_dim */ Sk_chunk_t);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < block_h; ++i) {
                for (uint32_t j = 0; j < block_w; ++j) {
                    pack_tile</* out_of_order */ true>(
                        i * block_w + j, cb_cur_mm_out, /* offset */ (row0 + i) * Wt + col0 + j);
                }
            }
            tile_regs_release();
        }
    }

    if (rescale) {
        cb_wait_front(cb_prev_mm_out, rows * Wt);
        cb_wait_front(cb_exp_max_diff, rows);
        // SrcA: the accumulator (and the sums, the same FP32 UnpackToDestFp32 CBs); SrcB: alpha.
        reconfig_data_format(cb_prev_mm_out, cb_exp_max_diff);
        pack_reconfig_l1_acc(1);
        const uint32_t sum_slot = rescale_block + 1U;
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t col0 = 0; col0 < Wt; col0 += rescale_block) {
                const bool with_sum = rescale_sum && col0 == 0U;
                tile_regs_acquire();
                // DST[j] = O_prev[r][col0 + j] * alpha[r]; the copy and the broadcast reprogram the same
                // unpacker MOP, so each pass sets both up again.
                copy_init(cb_prev_mm_out);
                for (uint32_t j = 0; j < rescale_block; ++j) {
                    copy_tile(cb_prev_mm_out, r * Wt + col0 + j, j);
                }
                if (with_sum) {  // the accumulator's copy_init serves: same format and unpack mode
                    copy_tile(cb_prev_sum_exp, r, sum_slot);
                }
                unary_bcast_init<BroadcastType::COL>(cb_exp_max_diff);
                unary_bcast<BroadcastType::COL>(cb_exp_max_diff, r, rescale_block);
                mul_binary_tile_init();
                for (uint32_t j = 0; j < rescale_block; ++j) {
                    mul_binary_tile(j, rescale_block, j);
                }
                if (with_sum) {
                    mul_binary_tile(sum_slot, rescale_block, sum_slot);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < rescale_block; ++j) {
                    pack_tile</* out_of_order */ true>(j, cb_cur_mm_out, /* offset */ r * Wt + col0 + j);
                }
                if (with_sum) {
                    pack_to(cb_cur_sum_exp);
                    pack_tile</* out_of_order */ true>(sum_slot, cb_cur_sum_exp, /* offset */ r);
                    pack_to(cb_cur_mm_out);
                }
                tile_regs_release();
            }
        }
        pack_reconfig_l1_acc(0);
    }
    cb_push_back(cb_cur_mm_out, rows * Wt);
}

// exp(scale * (prev_max - cur_max)) for rows [row0, row0 + n) -> cb_exp_max_diff[row], n <= 4 (one DST slot
// per row), with the FP32 scale and the accurate exp. Both max values are column vectors, so only column 0 is computed.
template <uint32_t scaler_fp32>
void update_exp_max_diffs(
    uint32_t cb_prev_max_value, uint32_t cb_cur_max_value, uint32_t cb_exp_max_diff, uint32_t row0, uint32_t n) {
    reconfig_data_format(cb_prev_max_value, cb_cur_max_value);
    sub_init(cb_prev_max_value, cb_cur_max_value);
    tile_regs_acquire();
    for (uint32_t i = 0; i < n; ++i) {
        sub_tiles(cb_prev_max_value, cb_cur_max_value, /* tile_idx */ row0 + i, /* tile_idx */ row0 + i, i);
    }
    exp_tile_init</* approx */ false>();
    for (uint32_t i = 0; i < n; ++i) {
        sdpa_exp_tile_first_column_scaled<scaler_fp32>(i);
    }
    tile_regs_commit();

    tile_regs_wait();
    pack_to(cb_exp_max_diff);
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile</* out_of_order */ true>(i, cb_exp_max_diff, /* offset */ row0 + i);
    }
    tile_regs_release();
}

// cur_sum[row] += prev_sum[row] * exp_max_diff[row] for rows [row0, row0 + n), in FP32: the product is formed on the
// SFPU and added onto cur_sum in L1 by the packer (L1-accumulate), as matmul_qk_by_v adds O_prev * alpha onto O. The
// sum CBs are UnpackToDestFp32, so the sums reach DST exactly, and the factor is column-broadcast through SrcB as in
// matmul_qk_by_v. Two DST slots per row (sum, factor), so n <= 2. Used where matmul_qk_by_v's rescale pass has no
// slot left for the sum (rescale_block 3).
void update_cur_exp_sums_inplace(
    uint32_t cb_prev_sum_exp, uint32_t cb_cur_sum_exp, uint32_t cb_exp_max_diff, uint32_t row0, uint32_t n) {
    tile_regs_acquire();
    reconfig_data_format(cb_prev_sum_exp, cb_exp_max_diff);
    copy_init(cb_prev_sum_exp);
    for (uint32_t i = 0; i < n; ++i) {
        copy_tile(cb_prev_sum_exp, /* tile_idx */ row0 + i, /* register idx */ i);
    }
    unary_bcast_init<BroadcastType::COL>(cb_exp_max_diff);
    for (uint32_t i = 0; i < n; ++i) {
        unary_bcast<BroadcastType::COL>(cb_exp_max_diff, /* tile_idx */ row0 + i, /* register idx */ n + i);
    }
    mul_binary_tile_init();
    for (uint32_t i = 0; i < n; ++i) {
        mul_binary_tile(i, n + i, i);
    }
    tile_regs_commit();

    tile_regs_wait();
    pack_to(cb_cur_sum_exp);
    pack_reconfig_l1_acc(1);
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile</* out_of_order */ true>(i, cb_cur_sum_exp, /* offset */ row0 + i);
    }
    pack_reconfig_l1_acc(0);
    tile_regs_release();
}

// Row-reduce the running exp sums [row0, row0 + n) of cb_sum in place, n <= 4: each row's 32 columns are summed in
// FP32 on the SFPU, the result in column 0 of the row. cb_sum is UnpackToDestFp32, so the tiles reach DST exactly.
void row_reduce_exp_sums_inplace(uint32_t cb_sum, uint32_t row0, uint32_t n) {
    tile_regs_acquire();
    reconfig_data_format(cb_sum, cb_sum);
    copy_init(cb_sum);
    for (uint32_t i = 0; i < n; ++i) {
        copy_tile(cb_sum, /* tile_idx */ row0 + i, i);
    }
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    for (uint32_t i = 0; i < n; ++i) {
        sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(i);
    }
    tile_regs_commit();

    tile_regs_wait();
    pack_to(cb_sum);
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile</* out_of_order */ true>(i, cb_sum, /* offset */ row0 + i);
    }
    tile_regs_release();
}

// 1/x on tiles [row0, row0 + n) of cb_in_idx in place, n <= 4.
void recip_tiles_inplace(uint32_t cb_in_idx, uint32_t row0, uint32_t n) {
    tile_regs_acquire();
    reconfig_data_format(cb_in_idx, cb_in_idx);
    copy_init(cb_in_idx);
    for (uint32_t i = 0; i < n; ++i) {
        copy_tile(cb_in_idx, /* tile_idx */ row0 + i, i);
    }
    recip_tile_init();
    for (uint32_t i = 0; i < n; ++i) {
        MATH((sdpa_fw_recip_tile_first_column(i)));
    }
    tile_regs_commit();

    tile_regs_wait();
    pack_to(cb_in_idx);
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile</* out_of_order */ true>(i, cb_in_idx, /* offset */ row0 + i);
    }
    tile_regs_release();
}

// lse[row] = scale * max + log(sum_exp) in FP32, packed to cb_out_lse[row] with the value in every column. The row
// max (bf16, exact in TF32) and the row sum (an UnpackToDestFp32 CB, so unary_bcast reads it exactly) are
// column-broadcast into DST. Max is unscaled (raw QK^T max), so it is multiplied by scale.
void compute_and_pack_lse(
    uint32_t cb_sum_exp, uint32_t cb_max, uint32_t cb_out_lse, uint32_t scaler_bits, uint32_t row) {
    const uint32_t lse_reg = 0;
    const uint32_t max_reg = 1U;

    tile_regs_acquire();

    reconfig_data_format(cb_sum_exp, cb_sum_exp);
    unary_bcast_init<BroadcastType::COL>(cb_sum_exp);
    unary_bcast<BroadcastType::COL>(cb_sum_exp, /* tile_idx */ row, lse_reg);

    log_tile_init</* fast_and_approx */ false>();
    log_tile</* fast_and_approx */ false>(lse_reg);

    reconfig_data_format(cb_max, cb_max);
    unary_bcast_init<BroadcastType::COL>(cb_max);
    unary_bcast<BroadcastType::COL>(cb_max, /* tile_idx */ row, max_reg);

    // lse = scale * max + log(sum_exp)
    binop_with_scalar_tile_init();
    mul_unary_tile(max_reg, scaler_bits);

    add_binary_tile_init();
    add_binary_tile(max_reg, lse_reg, lse_reg);

    tile_regs_commit();

    tile_regs_wait();
    pack_to(cb_out_lse);
    pack_tile</* out_of_order */ true>(lse_reg, cb_out_lse, /* offset */ row);
    tile_regs_release();
}

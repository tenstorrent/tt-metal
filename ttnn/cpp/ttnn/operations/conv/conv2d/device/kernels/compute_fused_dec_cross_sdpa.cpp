// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused Decoder Cross/Self-Attention SDPA Compute v3 (Multi-User U + Empty-Slot Skip!):
// Processes U users per core sequentially from locally-sharded cb_q_in (U * DHt tiles).
// Skips empty slots (n_chunks == 0) in ~0 cycles!

#define LLK_ZEROFLAG_OUTLINE 1
#define EXP_APPROX_MODE 1
#define DHT_GRANULARITY 4
#define SUB_EXP_GRANULARITY 7

#include <cstdint>
#include <utility>

#define REDUCE_OP (PoolType::MAX)
#define REDUCE_DIM (ReduceDim::REDUCE_ROW)

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "ttnn/operations/transformer/sdpa/device/kernels/compute/compute_common.hpp"

void kernel_main() {
    constexpr uint32_t KV = get_compile_time_arg_val(0);          // 8 (cross) or 4 (self GQA)
    constexpr uint32_t DHt = get_compile_time_arg_val(1);         // 4
    constexpr uint32_t Sk = get_compile_time_arg_val(2);          // 7 (cross) or 2 (self)
    constexpr uint32_t scale_fp32 = get_compile_time_arg_val(3);  // 1/sqrt(128)
    constexpr uint32_t U = get_compile_time_arg_val(4);           // users per core

    constexpr uint32_t Sq = 1;
    constexpr uint32_t q_chunk_tiles = Sq * DHt;    // 4
    constexpr uint32_t qk_chunk_tiles = Sq * Sk;    // 7 or 2

    constexpr uint32_t cb_q_in = tt::CBIndex::c_0;
    constexpr uint32_t cb_k_in = tt::CBIndex::c_1;
    constexpr uint32_t cb_v_in = tt::CBIndex::c_2;
    constexpr uint32_t cb_mask_in = tt::CBIndex::c_3;
    constexpr uint32_t cb_identity_scale = tt::CBIndex::c_5;
    constexpr uint32_t cb_meta = tt::CBIndex::c_15;
    constexpr uint32_t cb_out_final = tt::CBIndex::c_16;

    constexpr uint32_t cb_qk_im = tt::CBIndex::c_24;
    constexpr uint32_t cb_out_buf0 = tt::CBIndex::c_25;
    constexpr uint32_t cb_out_buf1 = tt::CBIndex::c_26;
    constexpr uint32_t cb_max_1 = tt::CBIndex::c_27;
    constexpr uint32_t cb_max_2 = tt::CBIndex::c_28;
    constexpr uint32_t cb_sum_1 = tt::CBIndex::c_29;
    constexpr uint32_t cb_sum_2 = tt::CBIndex::c_30;
    constexpr uint32_t cb_exp_max_diff = tt::CBIndex::c_31;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q_in, cb_k_in, cb_qk_im);
    matmul_init(cb_q_in, cb_k_in);

    // Wait once for constant identity_scale
    CircularBuffer(cb_identity_scale).wait_front(1);

    // Only rows 0..7 (top 2 faces = VectorMode::R!) hold valid Q heads!
    constexpr VectorMode vector_mode = VectorMode::R;

    for (uint32_t lu = 0; lu < U; ++lu) {
        CircularBuffer(cb_q_in).wait_front(q_chunk_tiles);

        // Read {n_chunks, valid_full_tiles, eff_Sk} from BRISC via cb_meta
        CircularBuffer(cb_meta).wait_front(1);
        const uint32_t n_chunks = read_tile_value(cb_meta, 0, 0);
        const uint32_t valid_full_tiles = read_tile_value(cb_meta, 0, 1);
        const uint32_t eff_Sk = read_tile_value(cb_meta, 0, 2);
        CircularBuffer(cb_meta).pop_front(1);

        if (n_chunks == 0u) {
            CircularBuffer(cb_q_in).pop_front(q_chunk_tiles);
            continue;
        }

        const uint32_t sub_w0 = (eff_Sk <= 8u) ? eff_Sk : ((eff_Sk + 1u) >> 1);
        const uint32_t sub_w1 = eff_Sk - sub_w0;
        const uint32_t qk_in1_subblocks = (sub_w1 > 0u) ? 2u : 1u;

        CircularBuffer(cb_mask_in).wait_front(Sk);

        for (uint32_t h = 0; h < KV; ++h) {
            uint32_t cb_cur_max = cb_max_1;
            uint32_t cb_prev_max = cb_max_2;
            uint32_t cb_cur_sum = cb_sum_1;
            uint32_t cb_prev_sum = cb_sum_2;
            uint32_t cb_out_acc = cb_out_buf1;
            uint32_t cb_out_im = cb_out_buf0;

            for (uint32_t c = 0; c < n_chunks; ++c) {
                const uint32_t cb_out_mm = (c == 0) ? cb_out_acc : cb_out_im;

                // 1. QK = Q @ K_chunk^T (1x4 @ 4xeff_Sk -> 1xeff_Sk tiles; supports exact odd eff_Sk e.g. 13 = 7+6!)
                reconfig_data_format(cb_k_in, cb_q_in);
                pack_reconfig_data_format(cb_qk_im);
                CircularBuffer(cb_k_in).wait_front(Sk * DHt);
                CircularBuffer(cb_qk_im).reserve_back(Sk);
                matmul_block_init(cb_q_in, cb_k_in, true /*transpose*/, sub_w0 /*ct_dim*/, Sq /*rt_dim*/, DHt /*kt_dim*/);
                tile_regs_acquire();
                for (uint32_t d = 0; d < DHt; ++d) {
                    matmul_block(cb_q_in, cb_k_in, d, d * eff_Sk, 0, true, sub_w0, Sq, DHt);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < sub_w0; ++j) {
                    pack_tile<true>(j, cb_qk_im, j);
                }
                tile_regs_release();
                if (sub_w1 > 0u) {
                    if (sub_w1 != sub_w0) {
                        matmul_block_init(
                            cb_q_in, cb_k_in, true /*transpose*/, sub_w1 /*ct_dim*/, Sq /*rt_dim*/, DHt /*kt_dim*/);
                    }
                    tile_regs_acquire();
                    for (uint32_t d = 0; d < DHt; ++d) {
                        matmul_block(cb_q_in, cb_k_in, d, d * eff_Sk + sub_w0, 0, true, sub_w1, Sq, DHt);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t j = 0; j < sub_w1; ++j) {
                        pack_tile<true>(j, cb_qk_im, sub_w0 + j);
                    }
                    tile_regs_release();
                }
                CircularBuffer(cb_k_in).pop_front(Sk * DHt);
                CircularBuffer(cb_qk_im).push_back(Sk);

                // 2. Apply sparse tail mask ONLY on the last chunk & tiles [valid_full_tiles..eff_Sk-1]
                //    (cb_qk_im has rd=0, wr=0 with Sk logical tiles -> in-place pack_tile<true> needs zero pop/push!)
                if (c == n_chunks - 1u && valid_full_tiles < eff_Sk) {
                    reconfig_data_format(cb_qk_im, cb_mask_in);
                    pack_reconfig_data_format(cb_qk_im);
                    add_init(cb_qk_im, cb_mask_in);
                    CircularBuffer(cb_qk_im).wait_front(Sk);
                    for (uint32_t j0 = valid_full_tiles; j0 < eff_Sk; j0 += 8u) {
                        const uint32_t cnt = (j0 + 8u <= eff_Sk) ? 8u : (eff_Sk - j0);
                        tile_regs_acquire();
                        for (uint32_t k = 0; k < cnt; ++k) {
                            add_tiles(cb_qk_im, cb_mask_in, j0 + k, j0 + k, k);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t k = 0; k < cnt; ++k) {
                            pack_tile<true>(k, cb_qk_im, j0 + k);
                        }
                        tile_regs_release();
                    }
                }

                // 3. cur_max = max(prev_max, row_max(QK[0..eff_Sk-1]))
                reconfig_data_format(cb_qk_im, cb_identity_scale);
                pack_reconfig_data_format(cb_cur_max);
                reduce_c<PoolType::MAX, ReduceDim::REDUCE_ROW, cb_qk_im, cb_identity_scale, Sq, vector_mode>(
                    cb_cur_max, cb_prev_max, eff_Sk, c > 0);

                // 4. QK[0..eff_Sk-1] = exp((QK - cur_max) * scale) + fused L1-acc sum -> cb_exp_max_diff (1 tile!)
                //    In-place over rd=0, wr=0 for ANY eff_Sk in 1..14 (including odd 9, 11, 13)!
                reconfig_data_format(cb_qk_im, cb_cur_max);
                sub_bcast_cols_init(cb_qk_im, cb_cur_max);
                exp_tile_init<true /* approx */, scale_fp32, InputClamping::None>();
                PACK((llk_pack_relu_config(ReluConfig::zero())));
                CircularBuffer(cb_cur_max).wait_front(Sq);
                CircularBuffer(cb_exp_max_diff).reserve_back(Sq);
                for (uint32_t u = 0; u < qk_in1_subblocks; ++u) {
                    const uint32_t base_j = (u == 0u) ? 0u : sub_w0;
                    const uint32_t cur_w = (u == 0u) ? sub_w0 : sub_w1;
                    tile_regs_acquire();
                    for (uint32_t j = 0; j < cur_w; ++j) {
                        sub_tiles_bcast_cols(cb_qk_im, cb_cur_max, base_j + j, 0, j);
                        exp_tile<true /* approx */, false /* scale_en */, InputClamping::None, 8>(j, vector_mode);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_data_format(cb_qk_im);
                    for (uint32_t j = 0; j < cur_w; ++j) {
                        pack_tile<true>(j, cb_qk_im, base_j + j);
                    }
                    pack_reconfig_data_format(cb_exp_max_diff);
                    if (u > 0u) {
                        PACK((llk_pack_reconfig_l1_acc(1)));
                    }
                    for (uint32_t j = 0; j < cur_w; ++j) {
                        pack_tile<true>(j, cb_exp_max_diff, 0);
                        if (u == 0u && j == 0u) {
                            PACK((llk_pack_reconfig_l1_acc(1)));
                        }
                    }
                    tile_regs_release();
                    PACK((llk_pack_reconfig_l1_acc(0)));
                }
                CircularBuffer(cb_exp_max_diff).push_back(Sq);
                PACK((llk_pack_relu_config(ReluConfig::none())));

                // 5. cur_sum = row_sum(cb_exp_max_diff) (ONLY 1 tile instead of eff_Sk tiles!)
                reconfig_data_format(cb_exp_max_diff, cb_identity_scale);
                pack_reconfig_data_format(cb_cur_sum);
                reduce_c<PoolType::SUM, ReduceDim::REDUCE_ROW, cb_exp_max_diff, cb_identity_scale, Sq, vector_mode>(
                    cb_cur_sum, cb_cur_sum, 1, false);
                CircularBuffer(cb_exp_max_diff).pop_front(Sq);

                // 6. OUT_MM = QK[0..eff_Sk-1] @ V_chunk[0..eff_Sk-1] (1xeff_Sk @ eff_Skx4 -> 1x4 tiles)
                reconfig_data_format(cb_v_in, cb_qk_im);
                pack_reconfig_data_format(cb_out_mm);
                matmul_blocks(
                    cb_qk_im,
                    cb_v_in,
                    cb_out_mm,
                    Sq,
                    DHt,
                    eff_Sk,
                    1 /*out_num_blocks*/,
                    1 /*in0_num_subblocks*/,
                    1 /*in1_num_subblocks*/,
                    eff_Sk /*in0_block_w*/,
                    Sq /*subblock_h*/,
                    DHt /*subblock_w*/,
                    false /*transpose*/,
                    false,
                    cb_mask_in,
                    cb_identity_scale);
                if (eff_Sk < Sk) {
                    CircularBuffer(cb_v_in).pop_front((Sk - eff_Sk) * DHt);
                }

                reconfig_data_format_srca(cb_out_mm);
                CircularBuffer(cb_qk_im).pop_front(Sk);

                // 7. Online softmax rescale & fused L1-acc accumulate (1 acquire instead of 8!)
                if (c > 0) {
                    reconfig_data_format(cb_prev_max, cb_cur_max);
                    pack_reconfig_data_format(cb_exp_max_diff);
                    sub_exp_block<scale_fp32>(cb_prev_max, cb_cur_max, cb_exp_max_diff, Sq);
                    CircularBuffer(cb_prev_max).pop_front(Sq);

                    mul_block_inplace(cb_prev_sum, cb_exp_max_diff, Sq);

                    reconfig_data_format(cb_cur_sum, cb_prev_sum);
                    pack_reconfig_data_format(cb_cur_sum);
                    add_block_inplace<true>(cb_cur_sum, cb_prev_sum, Sq);

                    // Fused: cb_out_im += cb_out_acc * cb_exp_max_diff (pops cb_out_acc & cb_exp_max_diff!)
                    mul_block_bcast_cols<Sq, DHt, false, true>(cb_out_acc, cb_exp_max_diff, cb_out_im);
                    std::swap(cb_out_acc, cb_out_im);
                }

                // Zero-copy ping-pong!
                std::swap(cb_cur_max, cb_prev_max);
                std::swap(cb_cur_sum, cb_prev_sum);
            }

            // Normalize directly into cb_out_final in 1 acquire (zero copy!)
            reconfig_data_format(cb_prev_sum, cb_prev_sum);
            pack_reconfig_data_format(cb_prev_sum);
            recip_block_inplace(cb_prev_sum, Sq);

            mul_block_bcast_cols<Sq, DHt, false, false>(cb_out_acc, cb_prev_sum, cb_out_final);

            CircularBuffer(cb_prev_max).pop_front(Sq);
        }

        CircularBuffer(cb_mask_in).pop_front(Sk);
        CircularBuffer(cb_q_in).pop_front(q_chunk_tiles);
    }

    CircularBuffer(cb_identity_scale).pop_front(1);
}

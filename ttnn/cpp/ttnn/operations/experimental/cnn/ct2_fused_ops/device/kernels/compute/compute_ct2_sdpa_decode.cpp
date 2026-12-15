// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// TRISC compute kernel for Dual-RISC ct2_sdpa_decode:
// - Processes U_batch (1 or 2) independent users per core, KV heads per user, zero tree reduction
// - Fused causal mask add directly onto FP32 DST in matmul_blocks (only on last chunk when needed)
// - VectorMode::R half-tile exp (rows 0..15 only since H=8<=16 -> 2x faster SFPU exp!)
// - Zero-copy ping-pong swap for (cur_max/prev_max) and (cur_sum/prev_sum)
// - Fused final normalization O *= 1/sum directly into cb_out_head (eliminating extra move_block!)

#define LLK_ZEROFLAG_OUTLINE 1

#include <cstdint>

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
    const uint32_t b_start = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_q_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_k_in = get_compile_time_arg_val(1);
    constexpr uint32_t cb_v_in = get_compile_time_arg_val(2);
    constexpr uint32_t cb_mask_in = get_compile_time_arg_val(3);
    constexpr uint32_t cb_identity_scale = get_compile_time_arg_val(4);
    constexpr uint32_t cb_zero = get_compile_time_arg_val(5);
    constexpr uint32_t cb_pos_compute = get_compile_time_arg_val(6);
    constexpr uint32_t cb_qk_im = get_compile_time_arg_val(7);
    constexpr uint32_t cb_out_im = get_compile_time_arg_val(8);
    constexpr uint32_t cb_out_acc = get_compile_time_arg_val(9);
    constexpr uint32_t cb_max_1 = get_compile_time_arg_val(10);
    constexpr uint32_t cb_max_2 = get_compile_time_arg_val(11);
    constexpr uint32_t cb_sum_1 = get_compile_time_arg_val(12);
    constexpr uint32_t cb_sum_2 = get_compile_time_arg_val(13);
    constexpr uint32_t cb_exp_diff = get_compile_time_arg_val(14);
    constexpr uint32_t cb_out_head = get_compile_time_arg_val(15);
    constexpr uint32_t KV = get_compile_time_arg_val(16);
    constexpr uint32_t D_tiles = get_compile_time_arg_val(17);
    constexpr uint32_t Sk_chunk_t = get_compile_time_arg_val(18);
    constexpr uint32_t U_batch = get_compile_time_arg_val(19);
    constexpr uint32_t scale_fp32 = get_compile_time_arg_val(20);
    constexpr uint32_t cb_v_brisc = get_compile_time_arg_val(21);
    constexpr uint32_t brisc_v_mask = get_compile_time_arg_val(22);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q_in, cb_k_in, cb_qk_im);
    matmul_init(cb_q_in, cb_k_in);

    // Read cur_pos[b_start .. b_start + U_batch - 1] via mailbox-synced read_tile_value
    uint32_t pos_u32[4];
    CircularBuffer(cb_pos_compute).wait_front(1);
    for (uint32_t ub = 0; ub < U_batch; ++ub) {
        pos_u32[ub] = read_tile_value(cb_pos_compute, 0, b_start + ub);
    }
    CircularBuffer(cb_pos_compute).pop_front(1);

    CircularBuffer(cb_identity_scale).wait_front(1);
    CircularBuffer(cb_zero).wait_front(1);

    for (uint32_t ub = 0; ub < U_batch; ++ub) {
        CircularBuffer(cb_q_in).wait_front(D_tiles);

        const int32_t pos = static_cast<int32_t>(pos_u32[ub]);
        if (pos < 0) {
            CircularBuffer(cb_q_in).pop_front(D_tiles);
            continue;
        }

        const uint32_t upos = static_cast<uint32_t>(pos);
        const uint32_t PSt = (upos + 32u) >> 5;
        const uint32_t k_num_chunks = (PSt + Sk_chunk_t - 1u) / Sk_chunk_t;
        const bool need_mask = ((upos + 1u) & 31u) != 0u;
        constexpr uint32_t k_chunk_tiles = Sk_chunk_t * D_tiles;

        for (uint32_t kv = 0; kv < KV; ++kv) {
            const uint32_t cb_v_cur = ((brisc_v_mask & (1u << kv)) != 0u) ? cb_v_brisc : cb_v_in;
            uint32_t cb_cur_max = cb_max_1;
            uint32_t cb_prev_max = cb_max_2;
            uint32_t cb_cur_sum = cb_sum_1;
            uint32_t cb_prev_sum = cb_sum_2;

            for (uint32_t c = 0; c < k_num_chunks; ++c) {
                const uint32_t row_t_base = c * Sk_chunk_t;
                const uint32_t valid_t = (row_t_base + Sk_chunk_t <= PSt) ? Sk_chunk_t : (PSt - row_t_base);
                const uint32_t cb_out_mm = (c == 0) ? cb_out_acc : cb_out_im;
                const bool add_mask_here = need_mask && (c == k_num_chunks - 1u);
                if (add_mask_here && kv == 0u) {
                    CircularBuffer(cb_mask_in).wait_front(1);
                }

                // 1. QK = Q @ K^T over ONLY valid_t tiles (+ single boundary mask tile on last chunk)
                reconfig_data_format(cb_k_in, cb_q_in);
                matmul_block_init(cb_q_in, cb_k_in, true /*transpose*/, valid_t /*ct_dim*/, 1 /*rt_dim*/, D_tiles /*kt_dim*/);
                CircularBuffer(cb_k_in).wait_front(k_chunk_tiles);
                CircularBuffer(cb_qk_im).reserve_back(valid_t);
                tile_regs_acquire();
                for (uint32_t k = 0; k < D_tiles; ++k) {
                    matmul_block(cb_q_in, cb_k_in, k, k * valid_t, 0, true, valid_t, 1, D_tiles);
                }
                if (add_mask_here) {
                    reconfig_data_format(cb_zero, cb_mask_in);
                    add_init(cb_zero, cb_mask_in, true);
                    add_tiles(cb_zero, cb_mask_in, 0, 0, valid_t - 1u);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < valid_t; ++j) {
                    pack_tile(j, cb_qk_im);
                }
                tile_regs_release();
                CircularBuffer(cb_qk_im).push_back(valid_t);
                CircularBuffer(cb_k_in).pop_front(k_chunk_tiles);

                // 2. cur_max = max(prev_max, row_max(QK))
                reconfig_data_format_srca(cb_qk_im);
                reduce_c<PoolType::MAX, ReduceDim::REDUCE_ROW, cb_qk_im, cb_identity_scale, 1, VectorMode::C>(
                    cb_cur_max, cb_prev_max, valid_t, c > 0);

                // 3. QK = exp((QK - cur_max) * scale) (top 16 rows via VectorMode::R since H=8<=16!)
                sub_exp_block_bcast_cols_inplace<cb_qk_im, 1, scale_fp32, true, false, VectorMode::R>(
                    cb_cur_max, cb_cur_sum, valid_t);
                CircularBuffer(cb_qk_im).wait_front(valid_t);

                // 4. cur_sum = row_sum(exp_QK)
                reduce_c<PoolType::SUM, ReduceDim::REDUCE_ROW, cb_qk_im, cb_identity_scale, 1, VectorMode::C>(
                    cb_cur_sum, cb_cur_sum, valid_t, false);

                // 5. out_mm = exp_QK @ V over ONLY valid_t inner tiles
                reconfig_data_format(cb_v_cur, cb_qk_im);
                matmul_block_init(cb_qk_im, cb_v_cur, false /*transpose*/, D_tiles /*ct_dim*/, 1 /*rt_dim*/, valid_t /*kt_dim*/);
                CircularBuffer(cb_v_cur).wait_front(k_chunk_tiles);
                CircularBuffer(cb_out_mm).reserve_back(D_tiles);
                tile_regs_acquire();
                for (uint32_t k = 0; k < valid_t; ++k) {
                    matmul_block(cb_qk_im, cb_v_cur, k, k * D_tiles, 0, false, D_tiles, 1, valid_t);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < D_tiles; ++j) {
                    pack_tile(j, cb_out_mm);
                }
                tile_regs_release();
                CircularBuffer(cb_out_mm).push_back(D_tiles);
                CircularBuffer(cb_v_cur).pop_front(k_chunk_tiles);
                CircularBuffer(cb_qk_im).pop_front(valid_t);
                if (valid_t < Sk_chunk_t) {
                    const uint32_t pad = 2u * (Sk_chunk_t - valid_t);
                    CircularBuffer(cb_qk_im).reserve_back(pad);
                    CircularBuffer(cb_qk_im).push_back(pad);
                    CircularBuffer(cb_qk_im).wait_front(pad);
                    CircularBuffer(cb_qk_im).pop_front(pad);
                }

                // 6. Online softmax rescaling for chunk c > 0
                if (c > 0) {
                    reconfig_data_format_srca(cb_prev_max);
                    sub_exp_block<scale_fp32>(cb_prev_max, cb_cur_max, cb_exp_diff, 1);
                    CircularBuffer(cb_prev_max).pop_front(1);

                    mul_block_inplace(cb_prev_sum, cb_exp_diff, 1);

                    // Rescale cb_out_acc *= cb_exp_diff (all D_tiles in 1 DST pass, pops cb_exp_diff!)
                    mul_block_bcast_cols_inplace<1, D_tiles>(cb_out_acc, cb_exp_diff);

                    add_block_inplace<true>(cb_cur_sum, cb_prev_sum, 1);

                    // Batched D_tiles-wide out_acc += out_im in ONE DST pass (4x fewer DST barriers!)
                    reconfig_data_format(cb_out_acc, cb_out_im);
                    add_init(cb_out_acc, cb_out_im);
                    CircularBuffer(cb_out_acc).wait_front(D_tiles);
                    CircularBuffer(cb_out_im).wait_front(D_tiles);
                    tile_regs_acquire();
                    for (uint32_t j = 0; j < D_tiles; ++j) {
                        add_tiles(cb_out_acc, cb_out_im, j, j, j);
                    }
                    tile_regs_commit();
                    CircularBuffer(cb_out_acc).pop_front(D_tiles);
                    CircularBuffer(cb_out_im).pop_front(D_tiles);
                    CircularBuffer(cb_out_acc).reserve_back(D_tiles);
                    tile_regs_wait();
                    for (uint32_t j = 0; j < D_tiles; ++j) {
                        pack_tile(j, cb_out_acc);
                    }
                    tile_regs_release();
                    CircularBuffer(cb_out_acc).push_back(D_tiles);
                }

                // Zero-copy ping-pong swap!
                const uint32_t tmp_m = cb_cur_max;
                cb_cur_max = cb_prev_max;
                cb_prev_max = tmp_m;
                const uint32_t tmp_s = cb_cur_sum;
                cb_cur_sum = cb_prev_sum;
                cb_prev_sum = tmp_s;
            }

            // 7. Finalize head kv: pop prev_max, recip(prev_sum), fused O_final = O_acc * (1/sum) -> cb_out_head!
            CircularBuffer(cb_prev_max).pop_front(1);
            if (k_num_chunks == 1u) {
                reconfig_data_format_srca(cb_prev_sum);
            }
            recip_block_inplace(cb_prev_sum, 1);

            mul_block_bcast_cols<1, D_tiles, false, false>(cb_out_acc, cb_prev_sum, cb_out_head);
        }

        if (need_mask) {
            CircularBuffer(cb_mask_in).pop_front(1);
        }
        CircularBuffer(cb_q_in).pop_front(D_tiles);
    }

    CircularBuffer(cb_identity_scale).pop_front(1);
    CircularBuffer(cb_zero).pop_front(1);
}

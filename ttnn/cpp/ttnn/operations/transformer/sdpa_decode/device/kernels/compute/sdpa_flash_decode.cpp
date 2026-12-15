// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// This kernel reconfigs ~30x; force the Src zero-flag DEFAULT configurator out-of-line (one shared copy
// reached by a call at each reconfig/init site, instead of an inlined fast path at every one) to reclaim
// kernel-config-buffer space. Must be defined before the compute API includes. Perf-neutral (init-time only).
#define LLK_ZEROFLAG_OUTLINE 1

#include <cstdint>

#define REDUCE_OP (PoolType::MAX)
#define REDUCE_DIM (ReduceDim::REDUCE_ROW)
#define MAX_TREE_REDUCTION_ROUNDS 6

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "api/compute/tilize.h"
#include "api/compute/pack_untilize.h"
#include "ttnn/operations/transformer/sdpa_decode/device/kernels/rt_args_common.hpp"
#include "ttnn/operations/transformer/sdpa/device/kernels/compute/compute_common.hpp"
#include "api/compute/pack_untilize.h"
constexpr uint32_t MAX_PACK_UNTILIZE_WIDTH = 8;
#include "ttnn/kernel_lib/tilize_helpers.hpp"
#include "ttnn/kernel_lib/untilize_helpers.hpp"

template <uint32_t in0_cb, uint32_t scale_fp32, VectorMode vector_mode>
ALWI void sub_exp_eff_inplace(uint32_t in1_cb, uint32_t eff_cols, uint32_t total_cols) {
    CircularBuffer cb_in0(in0_cb);
    CircularBuffer cb_in1(in1_cb);
    reconfig_data_format(in0_cb, in1_cb);
    sub_bcast_cols_init(in0_cb, in1_cb);
    exp_tile_init<true /* approx */, scale_fp32, InputClamping::None>();
    PACK((llk_pack_relu_config(ReluConfig::zero())));

    cb_in0.wait_front(total_cols);
    cb_in1.wait_front(1);

#ifdef SUB_EXP_GRANULARITY
    constexpr uint32_t max_dst = SUB_EXP_GRANULARITY;
#else
    constexpr uint32_t max_dst = 4;
#endif
    uint32_t done = 0;
    while (done < eff_cols) {
        const uint32_t w = (eff_cols - done < max_dst) ? (eff_cols - done) : max_dst;
        tile_regs_acquire();
        for (uint32_t j = 0; j < w; ++j) {
            sub_tiles_bcast_cols(in0_cb, in1_cb, j, 0, j);
            constexpr int iterations = (vector_mode == VectorMode::RC) ? 32 : 8;
            constexpr VectorMode vector_mode_exp = (vector_mode == VectorMode::RC) ? VectorMode::None : vector_mode;
            exp_tile<true /* approx */, false /* scale_en */, InputClamping::None, iterations>(j, vector_mode_exp);
        }
        tile_regs_commit();
        cb_in0.pop_front(w);
        cb_in0.reserve_back(w);
        tile_regs_wait();
        pack_reconfig_data_format(in0_cb);
        for (uint32_t j = 0; j < w; ++j) {
            pack_tile(j, in0_cb);
        }
        cb_in0.push_back(w);
        tile_regs_release();
        done += w;
    }
    const uint32_t rem = total_cols - eff_cols;
    if (rem > 0) {
        cb_in0.pop_front(rem);
        cb_in0.reserve_back(rem);
        cb_in0.push_back(rem);
    }
    PACK((llk_pack_relu_config(ReluConfig::none())));
}

void kernel_main() {
    // Compile time arguments

    // Input dimensions in tiles
    constexpr uint32_t St = get_compile_time_arg_val(0);
    constexpr uint32_t DHt = get_compile_time_arg_val(1);
    constexpr uint32_t vDHt = get_compile_time_arg_val(2);
    constexpr uint32_t Sq_chunk_t = get_compile_time_arg_val(3);
    constexpr uint32_t Sk_chunk_t = get_compile_time_arg_val(4);

    // Matmul configs
    constexpr uint32_t qk_in0_block_w = get_compile_time_arg_val(5);
    constexpr uint32_t qk_subblock_w = get_compile_time_arg_val(6);
    constexpr uint32_t qk_subblock_h = get_compile_time_arg_val(7);
    constexpr uint32_t qk_in0_num_subblocks = get_compile_time_arg_val(8);
    constexpr uint32_t qk_in1_num_subblocks = get_compile_time_arg_val(9);
    constexpr uint32_t qk_num_blocks = get_compile_time_arg_val(10);
    constexpr uint32_t out_in0_block_w = get_compile_time_arg_val(11);
    constexpr uint32_t out_subblock_w = get_compile_time_arg_val(12);
    constexpr uint32_t out_subblock_h = get_compile_time_arg_val(13);
    constexpr uint32_t out_in0_num_subblocks = get_compile_time_arg_val(14);
    constexpr uint32_t out_in1_num_subblocks = get_compile_time_arg_val(15);
    constexpr uint32_t out_num_blocks = get_compile_time_arg_val(16);
    constexpr uint32_t num_cores_per_head = get_compile_time_arg_val(19);
    constexpr uint32_t num_heads_per_core = get_compile_time_arg_val(20);

    // Attention-specific parameters
    constexpr bool is_causal = get_compile_time_arg_val(21) == 1;
    constexpr bool use_attention_mask = get_compile_time_arg_val(22) == 1;
    constexpr bool use_attention_sink = get_compile_time_arg_val(23) == 1;
    constexpr uint32_t max_dynamic_chunk_size = get_compile_time_arg_val(24);
    constexpr bool tilize_q = get_compile_time_arg_val(25) == 1;
    constexpr uint32_t q_heads_parallel_factor = get_compile_time_arg_val(26);
    constexpr bool use_half_tile = get_compile_time_arg_val(27);
    constexpr uint32_t scale_fp32 = get_compile_time_arg_val(28);
    constexpr uint32_t sliding_window_size = get_compile_time_arg_val(29);
    constexpr uint32_t num_tree_reduction_rounds = get_compile_time_arg_val(30);
    constexpr uint32_t original_block_size = get_compile_time_arg_val(31);
    constexpr bool has_block_padding = original_block_size > 0 && original_block_size < 32;
    constexpr uint32_t batches_per_core = get_compile_time_arg_val(32);
    constexpr uint32_t num_active_cores = get_compile_time_arg_val(33);

    constexpr uint32_t q_chunk_tiles = Sq_chunk_t * DHt;
    constexpr uint32_t out_chunk_tiles = Sq_chunk_t * vDHt;
    constexpr bool untilize_output = tilize_q;

    // CB index definitions
    constexpr uint32_t cb_q_in = tt::CBIndex::c_0;
    constexpr uint32_t cb_k_in = tt::CBIndex::c_1;
    constexpr uint32_t cb_v_in = tt::CBIndex::c_2;
    constexpr uint32_t cb_mask_in = tt::CBIndex::c_3;
    constexpr uint32_t cb_sliding_window_mask_in = tt::CBIndex::c_13;  // Separate buffer for sliding window mask
    constexpr uint32_t cb_block_pad_mask = tt::CBIndex::c_14;          // Block padding mask (block_size < TILE_HEIGHT)
    constexpr uint32_t cb_attention_sink = tt::CBIndex::c_4;
    constexpr uint32_t cb_identity_scale_in = tt::CBIndex::c_5;
    constexpr uint32_t cb_m_in = tt::CBIndex::c_6;
    constexpr uint32_t cb_l_in = tt::CBIndex::c_7;
    constexpr uint32_t cb_q_rm = tt::CBIndex::c_10;
    constexpr uint32_t cb_col_identity = tt::CBIndex::c_11;
    constexpr uint32_t cb_zero_in = tt::CBIndex::c_12;
    // #44366: compute reads cur_pos from c_15 (writer reads from c_8) — see reader_decode_all.cpp.
    constexpr uint32_t cb_cur_pos = tt::CBIndex::c_15;

    constexpr uint32_t cb_qk_im = tt::CBIndex::c_24;
    constexpr uint32_t cb_out_im = tt::CBIndex::c_25;
    constexpr uint32_t cb_out_accumulate_im = tt::CBIndex::c_26;
    constexpr uint32_t cb_max_1 = tt::CBIndex::c_27;
    constexpr uint32_t cb_max_2 = tt::CBIndex::c_28;
    constexpr uint32_t cb_sum_1 = tt::CBIndex::c_29;
    constexpr uint32_t cb_sum_2 = tt::CBIndex::c_30;
    constexpr uint32_t cb_exp_max_diff = tt::CBIndex::c_31;
    constexpr uint32_t cb_prev_sum_2 = tt::CBIndex::c_21;
    constexpr uint32_t cb_exp_max_diff_2 = tt::CBIndex::c_22;
    constexpr uint32_t cb_out_accumulate_im_2 = tt::CBIndex::c_23;

    constexpr uint32_t cb_out_o = tt::CBIndex::c_16;
    constexpr uint32_t cb_out_m = tt::CBIndex::c_17;
    constexpr uint32_t cb_out_l = tt::CBIndex::c_18;
    constexpr uint32_t cb_out_final = tt::CBIndex::c_20;

    // Runtime arguments
    uint32_t arg_idx = 0;
    const bool do_reduce = get_arg_val<uint32_t>(arg_idx++) == 1;
    const bool apply_mask_at_last_chunk = do_reduce && is_causal;
    const bool do_output = get_arg_val<uint32_t>(arg_idx++) == 1;
    const uint32_t cur_head = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t base_batch = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t core_num_in_reduce = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t core_num_in_output = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t cur_pos_arg = get_arg_val<uint32_t>(arg_idx++);

    // Tree reduction runtime arguments
    const bool is_tree_root = get_arg_val<uint32_t>(arg_idx++) == 1;
    const uint32_t parent_core_in_group = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t send_at_round = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t num_children = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t my_active_rounds = get_arg_val<uint32_t>(arg_idx++);
    const bool has_parent = parent_core_in_group != UINT32_MAX;

    // Read children_per_round array
    uint32_t children_per_round[MAX_TREE_REDUCTION_ROUNDS];
    for (uint32_t r = 0; r < MAX_TREE_REDUCTION_ROUNDS; ++r) {
        children_per_round[r] = get_arg_val<uint32_t>(arg_idx++);
    }

    // Idle core
    // get_arg_val<uint32_t>(0) can go from 0-63 for the core_num; for active cores 65 is out of range so 65 indicates
    // an idle_core
    if (get_arg_val<uint32_t>(0) == 65) {
        return;
    }

    // Get cur_pos (once for all batches on this core)
    constexpr uint32_t cur_pos_base = St * 32 - 1;
    uint32_t cur_pos_arr[batches_per_core];
    for (uint32_t bi = 0; bi < batches_per_core; ++bi) {
        cur_pos_arr[bi] = cur_pos_base;
    }
    if constexpr (is_causal) {
        if (cur_pos_arg != UINT32_MAX) {
            cur_pos_arr[0] = cur_pos_arg;
        } else {
            // Read cur_pos from CB using mailbox-based synchronization (issue #27979).
            CircularBuffer(cb_cur_pos).wait_front(1);
            for (uint32_t bi = 0; bi < batches_per_core; ++bi) {
                const uint32_t b_i = base_batch + bi * num_active_cores;
                cur_pos_arr[bi] = read_tile_value(cb_cur_pos, 0, b_i / q_heads_parallel_factor);
            }
            CircularBuffer(cb_cur_pos).pop_front(1);
        }
    }

    if constexpr (!tilize_q) {
        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q_in, cb_k_in, cb_qk_im);
        matmul_init(cb_q_in, cb_k_in);
    }

    for (uint32_t bi = 0; bi < batches_per_core; ++bi) {
        const uint32_t cur_batch = base_batch + bi * num_active_cores;
        uint32_t cur_pos = cur_pos_arr[bi];
        if constexpr (is_causal) {
            if (cur_pos == UINT32_MAX) {
                continue;
            }
        }

        // When block_size < TILE_HEIGHT, convert cur_pos to padded tile space.
        if constexpr (has_block_padding && is_causal) {
            cur_pos = (cur_pos / original_block_size) * 32 + (cur_pos % original_block_size);
        }

        auto Sk_chunk_t_dynamic = get_dynamic_Sk_chunk_t<Sk_chunk_t, max_dynamic_chunk_size>(cur_pos);
        auto k_chunk_size_dynamic = Sk_chunk_t_dynamic * tt::constants::TILE_HEIGHT;

        auto [PSt, k_num_chunks, k_chunk_start, k_chunk_end, window_start_unaligned, window_start_chunk] =
            get_workload_for_core(
                cur_pos,
                cur_batch,
                core_num_in_reduce,
                num_cores_per_head,
                k_chunk_size_dynamic,
                sliding_window_size > 0 ? std::optional<uint32_t>(sliding_window_size) : std::nullopt);

        const bool has_local_data = (k_chunk_start != k_chunk_end);
        if (!has_local_data) {
            continue;
        }

        uint32_t num_active_children = 0;
        uint32_t active_children_per_round[MAX_TREE_REDUCTION_ROUNDS];
        uint32_t num_active_rounds = 0;

        for (uint32_t r = 0; r < MAX_TREE_REDUCTION_ROUNDS; ++r) {
            uint32_t child_id = children_per_round[r];
            if (child_id != UINT32_MAX && child_id < k_num_chunks) {
                active_children_per_round[r] = child_id;
                num_active_children++;
                num_active_rounds = r + 1;
            } else {
                active_children_per_round[r] = UINT32_MAX;
            }
        }

        if constexpr (tilize_q) {
            compute_kernel_hw_startup(cb_q_rm, cb_q_in);
            compute_kernel_lib::tilize<
                q_chunk_tiles,
                cb_q_rm,
                cb_q_in,
                compute_kernel_lib::tilize_config::InitUninitMode::InitAndUninit,
                compute_kernel_lib::tilize_config::WaitMode::WaitBlock,
                compute_kernel_lib::tilize_config::ReconfigureRegisterDatatypeMode::NoReconfigure>(1);
            matmul_init(cb_q_in, cb_k_in);
            reconfig_full_operand(cb_k_in, cb_q_in);
        }
        CircularBuffer(cb_q_in).wait_front(q_chunk_tiles);

        if constexpr (has_block_padding) {
            if (bi == 0) {
                uint32_t block_pad_mask_tiles = Sq_chunk_t * Sk_chunk_t_dynamic;
                CircularBuffer(cb_block_pad_mask).wait_front(block_pad_mask_tiles);
            }
        }

    // Define dynamic matmul configs
#ifdef DYNAMIC_CHUNK_SIZE
    const uint32_t qk_subblock_h_dynamic = 1;
    const uint32_t qk_subblock_w_dynamic = Sk_chunk_t_dynamic;  // Guaranteed < DST
    const uint32_t qk_in0_num_subblocks_dynamic = 1;
    const uint32_t qk_in1_num_subblocks_dynamic = 1;
    const uint32_t out_in0_block_w_dynamic = Sk_chunk_t_dynamic;
    const uint32_t out_num_blocks_dynamic = 1;
    const uint32_t qk_chunk_tiles_dynamic = Sq_chunk_t * Sk_chunk_t_dynamic;
#else
    constexpr uint32_t qk_subblock_h_dynamic = qk_subblock_h;
    constexpr uint32_t qk_subblock_w_dynamic = qk_subblock_w;
    constexpr uint32_t qk_in0_num_subblocks_dynamic = qk_in0_num_subblocks;
    constexpr uint32_t qk_in1_num_subblocks_dynamic = qk_in1_num_subblocks;
    constexpr uint32_t out_in0_block_w_dynamic = out_in0_block_w;
    constexpr uint32_t out_num_blocks_dynamic = out_num_blocks;
    constexpr uint32_t qk_chunk_tiles_dynamic = Sq_chunk_t * Sk_chunk_t;
#endif

    // - VectorMode::RC is equivalent to 32x32 tiles
    // - VectorMode::R is equivalent to 16x32 tiles
    // NOTE: Using VectorMode::RC for 16x32 tiles will be correct accuracy, just slower due to unnecessary math
    constexpr VectorMode vector_mode = use_half_tile ? VectorMode::R : VectorMode::RC;

    // We set up Ping Pong intermediate buffers between loops
    uint32_t cb_cur_max = cb_max_1;
    uint32_t cb_prev_max = cb_max_2;
    uint32_t cb_cur_sum = cb_sum_1;
    uint32_t cb_prev_sum = cb_sum_2;

    // Loop through all heads assigned to core
    for (uint32_t cur_head_work = 0; cur_head_work < num_heads_per_core; ++cur_head_work) {
        // Reset ping-pong buffer assignments at the start of each head iteration
        cb_cur_max = cb_max_1;
        cb_prev_max = cb_max_2;
        cb_cur_sum = cb_sum_1;
        cb_prev_sum = cb_sum_2;

        /******************************************************************************
         *                           FLASH ATTENTION LOOP                             *
         ******************************************************************************/
        /**
         * Compute Parameters (most are compile time but some are dynamic):
         * @tparam St - Total sequence length in tiles
         * @tparam DHt - Head dimension in tiles
         * @tparam Sq_chunk_t - Query chunk size in tiles
         * @tparam Sk_chunk_t - Key chunk size in tiles (dynamic)
         * @tparam qk_in0_block_w - QK matmul block width
         * @tparam qk_subblock_w - QK matmul subblock width (dynamic)
         * @tparam qk_subblock_h - QK matmul subblock height (dynamic)
         * @tparam qk_in0_num_subblocks - QK input0 subblocks (dynamic)
         * @tparam qk_in1_num_subblocks - QK input1 subblocks (dynamic)
         * @tparam qk_num_blocks - QK number of blocks
         * @tparam out_in0_block_w - Output matmul block width (dynamic)
         * @tparam out_subblock_w - Output matmul subblock width
         * @tparam out_subblock_h - Output matmul subblock height
         * @tparam out_in0_num_subblocks - Output input0 subblocks
         * @tparam out_in1_num_subblocks - Output input1 subblocks
         * @tparam out_num_blocks - Output number of blocks (dynamic)
         * @tparam is_causal - Whether to use causal attention (if mask is applied)
         * @tparam use_attention_mask - Whether to use attention mask for non-causal attention
         *
         * Circular Buffer Parameters:
         * @tparam cb_q_in - Query input buffer
         * @tparam cb_k_in - Key input buffer
         * @tparam cb_v_in - Value input buffer
         * @tparam cb_mask_in - Mask input buffer
         * @tparam cb_scale_in - Scale input buffer
         * @tparam cb_identity_scale_in - Identity scale buffer
         * @tparam cb_qk_im - QK intermediate buffer
         * @tparam cb_out_im - Output intermediate buffer
         * @tparam cb_out_accumulate_im - Output accumulate buffer
         * @tparam cb_cur_max - Current max buffer
         * @tparam cb_prev_max - Previous max buffer
         * @tparam cb_cur_sum - Current sum buffer
         * @tparam cb_prev_sum - Previous sum buffer
         * @tparam cb_exp_max_diff - Exp max diff buffer
         * @tparam cb_out_o - Output O buffer
         * @tparam cb_out_m - Output M buffer
         * @tparam cb_out_l - Output L buffer
         *
         * Runtime Parameters:
         * @param k_chunk_start - Start index of key chunk
         * @param k_chunk_end - End index of key chunk
         * @param do_reduce - Whether to perform reduction
         * @param qk_chunk_tiles - Number of QK chunk tiles (dynamic)
         * @param out_chunk_tiles - Number of output chunk tiles
         */
        /* START OF FLASH ATTENTION LOOP */
        const bool single_chunk_causal_fast =
            is_causal && (Sk_chunk_t > 0) && (Sq_chunk_t == 1) && (num_cores_per_head == 1) &&
            (sliding_window_size == 0) && !has_block_padding &&
            (k_num_chunks == 1) && (k_chunk_start == 0) && (k_chunk_end == 1);

        if (single_chunk_causal_fast) {
            const uint32_t eff_Sk_t = (cur_pos >> 5) + 1u;
            const bool need_last_tile_mask = ((cur_pos & 31u) != 31u);

            // 1. QK^T over only eff_Sk_t valid tiles + fused 1-tile causal mask directly in DST
            reconfig_data_format(cb_k_in, cb_q_in);
            pack_reconfig_data_format(cb_qk_im);
            CircularBuffer(cb_k_in).wait_front(Sk_chunk_t * DHt);
            CircularBuffer(cb_qk_im).reserve_back(Sk_chunk_t);
            uint32_t cur_w = 0;
            for (uint32_t col = 0; col < eff_Sk_t; col += qk_subblock_w_dynamic) {
                const uint32_t w = (eff_Sk_t - col < qk_subblock_w_dynamic) ? (eff_Sk_t - col) : qk_subblock_w_dynamic;
                const bool is_last_sb = (col + w == eff_Sk_t);
                if (w != cur_w) {
                    matmul_block_init(cb_q_in, cb_k_in, true, w, 1, DHt);
                    cur_w = w;
                }
                tile_regs_acquire();
                for (uint32_t d = 0; d < DHt; ++d) {
                    matmul_block(cb_q_in, cb_k_in, d, col + d * Sk_chunk_t, 0, true, w, 1, DHt);
                }
                if (is_last_sb && need_last_tile_mask) {
                    CircularBuffer(cb_mask_in).wait_front(Sk_chunk_t);
                    CircularBuffer(cb_zero_in).wait_front(1);
                    reconfig_data_format(cb_zero_in, cb_mask_in);
                    add_init(cb_zero_in, cb_mask_in, true);
                    add_tiles(cb_zero_in, cb_mask_in, 0, 0, w - 1);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t c = 0; c < w; ++c) {
                    pack_tile<true>(c, cb_qk_im, col + c);
                }
                tile_regs_release();
            }
            CircularBuffer(cb_qk_im).push_back(Sk_chunk_t);
            CircularBuffer(cb_k_in).pop_front(Sk_chunk_t * DHt);

            // 2. MAX over eff_Sk_t tiles
            reconfig_data_format(cb_qk_im, cb_identity_scale_in);
            pack_reconfig_data_format(cb_cur_max);
            reduce_c<PoolType::MAX, ReduceDim::REDUCE_ROW, cb_qk_im, cb_identity_scale_in, Sq_chunk_t, vector_mode>(
                cb_cur_max, cb_prev_max, eff_Sk_t, false);

            // 3. exp((QK - max) * scale) over eff_Sk_t tiles (keeps cb_qk_im aligned at 0!)
            sub_exp_eff_inplace<cb_qk_im, scale_fp32, vector_mode>(cb_cur_max, eff_Sk_t, Sk_chunk_t);

            // 4. SUM over eff_Sk_t tiles
            reconfig_data_format(cb_qk_im, cb_identity_scale_in);
            pack_reconfig_data_format(cb_cur_sum);
            reduce_c<PoolType::SUM, ReduceDim::REDUCE_ROW, cb_qk_im, cb_identity_scale_in, Sq_chunk_t, vector_mode>(
                cb_cur_sum, cb_cur_sum, eff_Sk_t, false);

            // 5. P @ V over eff_Sk_t K-dim tiles
            reconfig_data_format(cb_v_in, cb_qk_im);
            pack_reconfig_data_format(cb_out_accumulate_im);
            matmul_block_init(cb_qk_im, cb_v_in, false, out_subblock_w, 1, eff_Sk_t);
            CircularBuffer(cb_v_in).wait_front(Sk_chunk_t * vDHt);
            CircularBuffer(cb_out_accumulate_im).reserve_back(out_chunk_tiles);
            for (uint32_t sb = 0; sb < out_in1_num_subblocks; ++sb) {
                tile_regs_acquire();
                uint32_t in1_idx = sb * out_subblock_w;
                for (uint32_t k = 0; k < eff_Sk_t; ++k) {
                    matmul_block(cb_qk_im, cb_v_in, k, in1_idx, 0, false, out_subblock_w, 1, eff_Sk_t);
                    in1_idx += vDHt;
                }
                tile_regs_commit();
                tile_regs_wait();
                const uint32_t col_off = sb * out_subblock_w;
                for (uint32_t c = 0; c < out_subblock_w; ++c) {
                    pack_tile<true>(c, cb_out_accumulate_im, col_off + c);
                }
                tile_regs_release();
            }
            CircularBuffer(cb_out_accumulate_im).push_back(out_chunk_tiles);
            CircularBuffer(cb_v_in).pop_front(Sk_chunk_t * vDHt);
            CircularBuffer(cb_qk_im).pop_front(Sk_chunk_t);

            if (use_attention_sink || untilize_output) {
                reconfig_data_format(cb_cur_max, cb_cur_max);
                pack_reconfig_data_format(cb_prev_max);
                move_block<true>(cb_cur_max, cb_prev_max, Sq_chunk_t);
                move_block<true>(cb_cur_sum, cb_prev_sum, Sq_chunk_t);
            }
        } else {
        uint32_t cb_out_mm = cb_out_accumulate_im;

        // Loop through all K chunks
        for (uint32_t k_chunk = k_chunk_start; k_chunk < k_chunk_end; ++k_chunk) {
            // Reconfig register DF
            reconfig_data_format(cb_k_in, cb_q_in);
            pack_reconfig_data_format(cb_qk_im);

            // OPTIMIZATION: Add the attention mask directly on top of DST if chunk sizes are dynamic
#ifdef DYNAMIC_CHUNK_SIZE
                bool add_causal_mask_fusion = is_causal && k_chunk == k_chunk_end - 1 && apply_mask_at_last_chunk;
                bool add_sliding_window_mask_fusion = k_chunk == window_start_chunk && window_start_unaligned > 0;
                bool add_mask_fusion = add_causal_mask_fusion || use_attention_mask || add_sliding_window_mask_fusion;
#else
                bool add_mask_fusion = false;
                bool add_sliding_window_mask_fusion = false;
#endif

                /* QK = Q_CHUNK @ K_CHUNK */
                // Determine which mask buffer to use for fusion
                uint32_t mask_cb_to_use = cb_mask_in;  // Default to causal mask buffer
                if (add_sliding_window_mask_fusion) {
                    mask_cb_to_use = cb_sliding_window_mask_in;  // Use sliding window mask buffer
                }

                matmul_blocks(
                    cb_q_in,
                    cb_k_in,
                    cb_qk_im,
                    Sq_chunk_t,
                    Sk_chunk_t_dynamic,
                    DHt,
                    qk_num_blocks,
                    qk_in0_num_subblocks_dynamic,
                    qk_in1_num_subblocks_dynamic,
                    qk_in0_block_w,
                    qk_subblock_h_dynamic,
                    qk_subblock_w_dynamic,
                    true,
                    add_mask_fusion,
                    mask_cb_to_use,
                    cb_zero_in);

                /* QK += MASK */
                // Apply block padding mask for every chunk when block_size < TILE_HEIGHT.
                // Uses <false> to NOT pop the mask CB so it can be reused for subsequent chunks.
                // Applied outside mask_fusion conditional since it's always needed independently.
                if constexpr (has_block_padding) {
                    reconfig_data_format(cb_qk_im, cb_block_pad_mask);
                    add_block_inplace<false>(cb_qk_im, cb_block_pad_mask, qk_chunk_tiles_dynamic);
                }

                if (!add_mask_fusion) {
                    if constexpr (is_causal) {
                        // For decode, we only apply mask at the last chunk for causal mode
                        if (k_chunk == k_chunk_end - 1 && apply_mask_at_last_chunk) {
                            reconfig_data_format(cb_qk_im, cb_mask_in);
                            add_block_inplace<false>(cb_qk_im, cb_mask_in, qk_chunk_tiles_dynamic);
                        }
                    } else {
                        if constexpr (use_attention_mask) {
                            reconfig_data_format(cb_qk_im, cb_mask_in);
                            add_block_inplace<true>(cb_qk_im, cb_mask_in, qk_chunk_tiles_dynamic);
                        }
                    }

                    // Apply sliding window mask to the first chunk (only on the core that processes it)
                    if (k_chunk == window_start_chunk && window_start_unaligned > 0) {
                        reconfig_data_format(cb_qk_im, cb_sliding_window_mask_in);
                        add_block_inplace<false>(cb_qk_im, cb_sliding_window_mask_in, qk_chunk_tiles_dynamic);
                    }
                }

                /**
                 * OPTIMIZATION
                 * Typically, scores are multiplied by a scalar here, but an optimization was employed
                 * where the scaling is fused into exp both in exp(x - max) and exp(prev_max - cur_max).
                 * This gives us scaling for free on the performance-critical exp(x - max) computation.
                 */

                reconfig_data_format(cb_qk_im, cb_identity_scale_in);
                pack_reconfig_data_format(cb_cur_max);

                /**
                 * OPTIMIZATION
                 * reduce_c can perform both reduce_max and eltwise max with previous result.
                 * if do_eltwise_max:
                 *  cur_max = eltwise_max(prev_max, max(qk, dim=-1))
                 * else:
                 *  cur_max = max(qk, dim=-1)
                 */
                reduce_c<PoolType::MAX, ReduceDim::REDUCE_ROW, cb_qk_im, cb_identity_scale_in, Sq_chunk_t, vector_mode>(
                    cb_cur_max, cb_prev_max, Sk_chunk_t_dynamic, k_chunk > k_chunk_start);
                /* QK -= cb_cur_max */
                /* QK = exp(QK)*/
                reconfig_data_format(cb_qk_im, cb_cur_max);
                pack_reconfig_data_format(cb_qk_im);

                /**
                 * sub_exp performs `QK = exp((QK - cur_max) * scale)`
                 */
                sub_exp_block_bcast_cols_inplace<cb_qk_im, Sq_chunk_t, scale_fp32, true, false, vector_mode>(
                    cb_cur_max, cb_cur_sum, Sk_chunk_t_dynamic);
                CircularBuffer(cb_qk_im).wait_front(qk_chunk_tiles_dynamic);

                // Reconfig register DF
                reconfig_data_format(cb_qk_im, cb_identity_scale_in);
                pack_reconfig_data_format(cb_cur_sum);

                /* reduce_c performs CUR_SUM = sum(QK, dim = -1) */
                reduce_c<PoolType::SUM, ReduceDim::REDUCE_ROW, cb_qk_im, cb_identity_scale_in, Sq_chunk_t, vector_mode>(
                    cb_cur_sum, cb_cur_sum, Sk_chunk_t_dynamic, false);

                /* OUT_IM = QK @ V_CHUNK */
                reconfig_data_format(cb_v_in, cb_qk_im);  // DEBUG
                pack_reconfig_data_format(cb_out_im);
                matmul_blocks(
                    cb_qk_im,
                    cb_v_in,
                    cb_out_mm,
                    Sq_chunk_t,
                    vDHt,
                    Sk_chunk_t_dynamic,
                    out_num_blocks_dynamic,
                    out_in0_num_subblocks,
                    out_in1_num_subblocks,
                    out_in0_block_w_dynamic,
                    out_subblock_h,
                    out_subblock_w,
                    false /*transpose*/,
                    false,
                    cb_mask_in,
                    cb_zero_in);

                // Reconfig register DF
                reconfig_data_format_srca(cb_out_im);
                CircularBuffer(cb_qk_im).pop_front(qk_chunk_tiles_dynamic);

                /* OUT_ACC += OUT_IM */
                if (k_chunk == k_chunk_start) {
                    cb_out_mm = cb_out_im;
                } else {
                    // When there is more than 1 chunk, we perform Lazy Softmax
                    // Reconfig register DF
                    reconfig_data_format(cb_prev_max, cb_cur_max);
                    pack_reconfig_data_format(cb_exp_max_diff);

                    /* EXP_MAX_DIFF = exp(PREV_MAX - CUR_MAX) */
                    sub_exp_block<scale_fp32>(cb_prev_max, cb_cur_max, cb_exp_max_diff, Sq_chunk_t);
                    CircularBuffer(cb_prev_max).pop_front(Sq_chunk_t);

                    /* PREV_SUM *= EXP_MAX_DIFF */
                    mul_block_inplace(cb_prev_sum, cb_exp_max_diff, Sq_chunk_t);

                    /* OUT_ACC *= EXP_MAX_DIFF */
                    reconfig_data_format(cb_out_accumulate_im, cb_exp_max_diff);
                    pack_reconfig_data_format(cb_out_accumulate_im);
                    mul_block_bcast_cols<Sq_chunk_t, vDHt, true, false>(
                        cb_out_accumulate_im, cb_exp_max_diff, cb_out_accumulate_im);

                    /* CUR_SUM += PREV_SUM */
                    reconfig_data_format(cb_cur_sum, cb_prev_sum);
                    pack_reconfig_data_format(cb_cur_sum);
                    add_block_inplace<true>(cb_cur_sum, cb_prev_sum, Sq_chunk_t);

                    /* OUT_ACC += OUT_IM */
                    reconfig_data_format(cb_out_accumulate_im, cb_out_im);
                    pack_reconfig_data_format(cb_out_accumulate_im);
                    add_block_inplace<true>(cb_out_accumulate_im, cb_out_im, out_chunk_tiles);
                }

                if (!(k_chunk_end - k_chunk_start == 1 && num_active_children == 0 && is_tree_root && !use_attention_sink &&
                      !untilize_output)) {
                    // More local chunks to process - move intermediate sum and max values to ping-pong buffers
                    reconfig_data_format(cb_cur_max, cb_cur_max);
                    pack_reconfig_data_format(cb_prev_max);

                    // PREV_MAX <- CUR_MAX
                    move_block<true>(cb_cur_max, cb_prev_max, Sq_chunk_t);

                    // PREV_SUM <- CUR_SUM
                    move_block<true>(cb_cur_sum, cb_prev_sum, Sq_chunk_t);
                }
        }
        }  // end single_chunk_causal_fast else

        /* END OF FLASH ATTENTION LOOP */

        /******************************************************************************
         *                      TREE REDUCTION LOGIC                                  *
         ******************************************************************************/
        /**
         * Tree reduction reduces the online softmax results in O(log n) rounds.
         *
         * For each round r (0 to my_active_rounds-1):
         *   - If children_per_round[r] != UINT32_MAX, receive from that child
         *   - Combine received data with local accumulator using softmax correction
         *
         * After all receives:
         *   - If is_tree_root: finalize (1/sum normalization) and output
         *   - Else: output intermediate results for writer to send to parent
         */
        // Tree reduction: receive from children and combine
        // Buffer state entering tree reduction:
        //   - cb_out_accumulate_im: local O (output accumulator)
        //   - cb_prev_max: local M (max of logits)
        //   - cb_prev_sum: local L (sum of exp)
        // Only receive from children that actually have data
        if (num_active_children > 0) {
            // Iterate through each round and receive from child if one exists AND has data
            for (uint32_t round = 0; round < num_active_rounds; ++round) {
                uint32_t child_id = active_children_per_round[round];
                if (child_id != UINT32_MAX) {
                    // Writer kernel handles the semaphore wait and data transfer to cb_m_in, cb_l_in, cb_out_o
                    // Data arrives in order: l, m, o

                    // Combine child with existing local/accumulated data
                    // Move child's L to cb_prev_sum_2 for correction
                    move_block<true>(cb_l_in, cb_prev_sum_2, Sq_chunk_t);
                    // Fused Softmax Correction
                    // * Fused Correction is a fused operation that performs the following steps:
                    // * 1. CUR_MAX = max(PREV_MAX, WORKER_MAX)
                    // * 2. EXP_MAX_DIFF_2 = exp((WORKER_MAX - CUR_MAX)*scale)
                    // * 3. PREV_SUM_2 *= EXP_MAX_DIFF_2
                    // * 4. EXP_MAX_DIFF = exp((PREV_MAX - CUR_MAX)*scale)
                    // * 5. PREV_SUM *= EXP_MAX_DIFF
                    // * 6. CUR_SUM = PREV_SUM_2 + PREV_SUM
                    correction_block<scale_fp32, vector_mode>(
                        cb_m_in,        // cb child max
                        cb_prev_sum_2,  // cb child sum
                        cb_cur_max,
                        cb_prev_max,
                        cb_cur_sum,
                        cb_prev_sum,
                        cb_exp_max_diff,
                        cb_exp_max_diff_2,
                        Sq_chunk_t);

                    // OUT_ACC_2 <- CHILD_OUT
                    move_block<true>(cb_out_o, cb_out_accumulate_im_2, out_chunk_tiles);

                    // OUT_ACC *= EXP_MAX_DIFF (scale local accumulator)
                    // OUT_ACC_2 *= EXP_MAX_DIFF_2 (scale child's accumulator)
                    mul_block_bcast_cols_inplace<Sq_chunk_t, vDHt>(cb_out_accumulate_im, cb_exp_max_diff);
                    mul_block_bcast_cols_inplace<Sq_chunk_t, vDHt>(cb_out_accumulate_im_2, cb_exp_max_diff_2);

                    // OUT_ACC = OUT_ACC + OUT_ACC_2
                    add_block_inplace<true>(cb_out_accumulate_im, cb_out_accumulate_im_2, out_chunk_tiles);

                    // Update prev buffers for next round
                    // PREV_MAX <- CUR_MAX
                    // PREV_SUM <- CUR_SUM
                    CircularBuffer(cb_prev_max).pop_front(Sq_chunk_t);
                    CircularBuffer(cb_m_in).pop_front(Sq_chunk_t);
                    move_block<true>(cb_cur_max, cb_prev_max, Sq_chunk_t);
                    move_block<true>(cb_cur_sum, cb_prev_sum, Sq_chunk_t);
                }
            }
        }

        // Finalize output based on tree role
        if (is_tree_root) {
            if (k_chunk_end - k_chunk_start == 1 && num_active_children == 0 && !use_attention_sink && !untilize_output) {
                // Fast single-chunk root path: skip redundant cur->prev moves and write O * (1/sum) directly to cb_out_final
                CircularBuffer(cb_cur_max).pop_front(Sq_chunk_t);
                recip_block_inplace(cb_cur_sum, Sq_chunk_t);
                mul_block_bcast_cols<Sq_chunk_t, vDHt, false, false>(cb_out_accumulate_im, cb_cur_sum, cb_out_final);
            } else {
            // Root node: perform final normalization and output
            // Determine which sum/max buffer to use based on whether we did tree reduction
            // If we had children with data, results are in cb_prev_sum/cb_prev_max after tree reduction
            // If single core (no children with data), results are in cb_cur_sum/cb_cur_max from FA loop

            /* SUM = 1.0 / SUM */
            reconfig_data_format(cb_prev_sum, cb_prev_sum);
            pack_reconfig_data_format(cb_prev_sum);

            // Handle attention sink here
            if constexpr (use_attention_sink) {
                // Use appropriate max buffer based on tree reduction
                uint32_t max_cb_for_sink = cb_prev_max;

                // m_new
                max_block<vector_mode>(cb_attention_sink, max_cb_for_sink, cb_cur_max, Sq_chunk_t);

                // exp(m - m_new)
                sub_exp_block<scale_fp32>(max_cb_for_sink, cb_cur_max, cb_exp_max_diff, Sq_chunk_t);

                // l -> l * exp(m - m_new)
                mul_block_inplace(cb_prev_sum, cb_exp_max_diff, Sq_chunk_t);

                // exp(sink - m_new)
                sub_exp_block<scale_fp32>(cb_attention_sink, cb_cur_max, cb_exp_max_diff_2, Sq_chunk_t);
                CircularBuffer(cb_cur_max).pop_front(Sq_chunk_t);

                // l -> l + exp(sink - m_new)
                add_block_inplace<true>(cb_prev_sum, cb_exp_max_diff_2, Sq_chunk_t);

                // O -> O * exp(m - m_new)
                mul_block_bcast_cols_inplace<Sq_chunk_t, vDHt>(cb_out_accumulate_im, cb_exp_max_diff);
            }

            reconfig_data_format(cb_prev_sum, cb_prev_sum);
            pack_reconfig_data_format(cb_prev_sum);
            recip_block_inplace(cb_prev_sum, Sq_chunk_t);

            /* OUT_ACC *= 1/SUM */
            reconfig_data_format(cb_out_accumulate_im, cb_prev_sum);
            pack_reconfig_data_format(cb_out_accumulate_im);

            // cb_prev_sum is consumed and popped by mul_block_bcast_cols_inplace
            mul_block_bcast_cols_inplace<Sq_chunk_t, vDHt>(cb_out_accumulate_im, cb_prev_sum);
            pack_reconfig_data_format(cb_out_final);

            // Pop the max buffer that still has data
            CircularBuffer(cb_prev_max).pop_front(Sq_chunk_t);

            // Untilize output to ROW MAJOR if input Q was also ROW MAJOR
            if constexpr (untilize_output) {
                // Unified untilize - auto-dispatches based on out_chunk_tiles vs DEST limit
                compute_kernel_lib::untilize<
                    out_chunk_tiles,
                    cb_out_accumulate_im,
                    cb_out_final,
                    compute_kernel_lib::untilize_config::InitUninitMode::InitAndUninit,
                    compute_kernel_lib::untilize_config::WaitMode::WaitBlock,
                    compute_kernel_lib::untilize_config::ReconfigureRegisterDatatypeMode::NoReconfigure>(1);
            } else {
                // Move output to buffer for the writer
                move_block<true>(cb_out_accumulate_im, cb_out_final, out_chunk_tiles);
            }
            }  // end fast single-chunk else

        } else if (has_parent) {
            // Non-root node with parent: send intermediate results
            // We have data (checked at function start), so send it
            // After tree reduction (if any), results are in:
            //   - cb_out_accumulate_im: O
            //   - cb_prev_sum: L
            //   - cb_prev_max: M
            // Move O to output CB
            move_block<true>(cb_out_accumulate_im, cb_out_o, out_chunk_tiles);
            // Move M to output CB
            move_block<true>(cb_prev_max, cb_out_m, Sq_chunk_t);
            // Move L to output CB
            move_block<true>(cb_prev_sum, cb_out_l, Sq_chunk_t);
        }
    }

    // Free up cb_q_in after Q chunks
    CircularBuffer(cb_q_in).pop_front(q_chunk_tiles);
    if constexpr (batches_per_core > 1 && is_causal) {
        CircularBuffer(cb_mask_in).wait_front(qk_chunk_tiles_dynamic);
        CircularBuffer(cb_mask_in).pop_front(qk_chunk_tiles_dynamic);
    }
    }  // end bi loop
}

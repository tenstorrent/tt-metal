// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused Decoder QKV RMSNorm + RoPE Compute (v3 - Multi-User-Per-Core U!):
// IS_SELF == 1: FP32 RMSNorm + Llama RoPE on Q (from BRISC cb_x) -> cb_q_out, and K (from NCRISC cb_k_in) -> cb_k_out
// across U users per core (reusing qn, kn, trans, ones in L1!).
// IS_SELF == 0: FP32 RMSNorm on Cross-Q (from BRISC cb_x) -> cb_q_out across U users per core!

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t IS_SELF = get_compile_time_arg_val(0);
    constexpr uint32_t hd_t = get_compile_time_arg_val(1);  // 4
    constexpr uint32_t inv_hd_u32 = get_compile_time_arg_val(2);
    constexpr uint32_t eps_u32 = get_compile_time_arg_val(3);
    constexpr uint32_t U = get_compile_time_arg_val(4);     // users per core
    constexpr uint32_t KV_IS_BFP8 = get_compile_time_arg_val(5);

    constexpr uint32_t cb_x = tt::CBIndex::c_0;
    constexpr uint32_t cb_qn = tt::CBIndex::c_1;
    constexpr uint32_t cb_ones = tt::CBIndex::c_2;
    constexpr uint32_t cb_kn = tt::CBIndex::c_3;
    constexpr uint32_t cb_cos = tt::CBIndex::c_4;
    constexpr uint32_t cb_sin = tt::CBIndex::c_5;
    constexpr uint32_t cb_trans = tt::CBIndex::c_6;
    constexpr uint32_t cb_k_in = tt::CBIndex::c_8;
    constexpr uint32_t cb_v_in = tt::CBIndex::c_9;
    constexpr uint32_t cb_q_out = tt::CBIndex::c_16;
    constexpr uint32_t cb_k_out = tt::CBIndex::c_17;
    constexpr uint32_t cb_v_out = tt::CBIndex::c_18;
    constexpr uint32_t cb_sq = tt::CBIndex::c_24;
    constexpr uint32_t cb_inv = tt::CBIndex::c_25;
    constexpr uint32_t cb_norm = tt::CBIndex::c_26;
    constexpr uint32_t cb_rot = tt::CBIndex::c_27;

    compute_kernel_hw_startup(cb_x, cb_x, cb_q_out);

    cb_wait_front(cb_qn, hd_t);
    cb_wait_front(cb_ones, 1);

    auto run_rmsnorm = [&](uint32_t cb_in, uint32_t cb_nw, uint32_t cb_dst) {
        cb_wait_front(cb_in, hd_t);

        // 1. Sum of squares across hd_t=4 tiles -> cb_sq
        cb_reserve_back(cb_sq, 1);
        pack_reconfig_data_format(cb_sq);
        tile_regs_acquire();
        mul_init(cb_in, cb_in, true);
        for (uint32_t c = 0; c < hd_t; ++c) {
            mul_tiles(cb_in, cb_in, c, c, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sq);
        tile_regs_release();
        cb_push_back(cb_sq, 1);

        // 2. cb_sq @ cb_ones * inv_hd + eps -> rsqrt -> cb_inv
        cb_wait_front(cb_sq, 1);
        cb_reserve_back(cb_inv, 1);
        tile_regs_acquire();
        matmul_init(cb_sq, cb_ones);
        matmul_tiles(cb_sq, cb_ones, 0, 0, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, inv_hd_u32);
        add_unary_tile(0, eps_u32);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_inv);
        tile_regs_release();
        cb_pop_front(cb_sq, 1);
        cb_push_back(cb_inv, 1);

        // 3. Pure-FPU 4-tile (x * inv_rms) * nw -> cb_dst (ONE acquire for all 4 tiles!)
        cb_wait_front(cb_inv, 1);
        cb_reserve_back(cb_dst, hd_t);
        tile_regs_acquire();
        mul_init(cb_in, cb_inv, true);
        for (uint32_t c = 0; c < hd_t; ++c) {
            mul_tiles(cb_in, cb_inv, c, 0, c);
        }
        mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_nw);
        for (uint32_t c = 0; c < hd_t; ++c) {
            mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_nw, c, c);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < hd_t; ++c) {
            pack_tile(c, cb_dst);
        }
        tile_regs_release();
        cb_pop_front(cb_inv, 1);
        cb_pop_front(cb_in, hd_t);
        cb_push_back(cb_dst, hd_t);
    };

    if constexpr (IS_SELF == 1) {
        auto run_rope = [&](uint32_t cb_out) {
            cb_wait_front(cb_norm, hd_t);
            cb_reserve_back(cb_rot, hd_t);
            tile_regs_acquire();
            matmul_init(cb_norm, cb_trans);
            for (uint32_t c = 0; c < hd_t; ++c) {
                matmul_tiles(cb_norm, cb_trans, c, 0, c);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t c = 0; c < hd_t; ++c) {
                pack_tile(c, cb_rot);
            }
            tile_regs_release();
            cb_push_back(cb_rot, hd_t);

            cb_wait_front(cb_rot, hd_t);
            cb_reserve_back(cb_out, hd_t);
            pack_reconfig_data_format(cb_out);
            tile_regs_acquire();
            mul_init(cb_norm, cb_cos, true);
            for (uint32_t c = 0; c < hd_t; ++c) {
                mul_tiles(cb_norm, cb_cos, c, c, c);
            }
            mul_init(cb_rot, cb_sin, true);
            for (uint32_t c = 0; c < hd_t; ++c) {
                mul_tiles(cb_rot, cb_sin, c, c, c);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t c = 0; c < hd_t; ++c) {
                pack_tile(c, cb_out);
            }
            tile_regs_release();
            cb_pop_front(cb_rot, hd_t);
            cb_pop_front(cb_norm, hd_t);
            cb_push_back(cb_out, hd_t);
        };

        for (uint32_t lu = 0; lu < U; ++lu) {
            // Q RMSNorm starts immediately as soon as BRISC pushes Q!
            run_rmsnorm(cb_x, cb_qn, cb_norm);

            // Pack V -> BFP8_B BEFORE waiting for cos/sin (100% hidden while NCRISC reads/broadcasts cos/sin,
            // and lets NCRISC start V DRAM writes immediately while TRISC runs Q RoPE + K RMSNorm+RoPE!)
            if constexpr (KV_IS_BFP8 >= 1) {
                cb_wait_front(cb_v_in, hd_t);
                cb_reserve_back(cb_v_out, hd_t);
                pack_reconfig_data_format(cb_v_out);
                tile_regs_acquire();
                copy_init(cb_v_in);
                for (uint32_t c = 0; c < hd_t; ++c) {
                    copy_tile(cb_v_in, c, c);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t c = 0; c < hd_t; ++c) {
                    pack_tile(c, cb_v_out);
                }
                tile_regs_release();
                cb_pop_front(cb_v_in, hd_t);
                cb_push_back(cb_v_out, hd_t);
                pack_reconfig_data_format(cb_rot);
            }

            if (lu == 0) {
                cb_wait_front(cb_trans, 1);
            }
            cb_wait_front(cb_cos, hd_t);
            cb_wait_front(cb_sin, hd_t);
            run_rope(cb_q_out);

            // K RMSNorm + RoPE from NCRISC's cb_k_in -> cb_k_out
            if (lu == 0) {
                cb_wait_front(cb_kn, hd_t);
            }
            run_rmsnorm(cb_k_in, cb_kn, cb_norm);
            run_rope(cb_k_out);

            cb_pop_front(cb_cos, hd_t);
            cb_pop_front(cb_sin, hd_t);
        }

        cb_pop_front(cb_kn, hd_t);
        cb_pop_front(cb_trans, 1);
    } else {
        // Cross-Attn Q: RMSNorm directly into sharded cb_q_out across all U users!
        for (uint32_t lu = 0; lu < U; ++lu) {
            run_rmsnorm(cb_x, cb_qn, cb_q_out);
        }
    }

    cb_pop_front(cb_qn, hd_t);
    cb_pop_front(cb_ones, 1);
}

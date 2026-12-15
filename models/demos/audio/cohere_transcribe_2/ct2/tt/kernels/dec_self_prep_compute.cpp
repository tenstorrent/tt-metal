// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: Fused Decoder Self-Attn Q/K RMSNorm + Llama RoPE + HW-Packed V -> Sharded L1 Compute
// Optimizations:
//   1. Pass 1: Hardware FP32-DST mul_acc sum-of-squares -> 2 tiles instead of 8 (-30 packs, -5 syncs, -30 reduces/call!).
//   2. Pass 3+4 FUSED: norm = (x * rstd) * w in FP32 DST via DEST_TO_SRCA row-bcast reuse (deletes cb_xn, -40 packs/call!).
//   3. Pass 6+7 FUSED: out = norm * cos + rot * sin in ONE FP32 DST pass via TT_OP_ELWMUL(dest_accum_en=1, SRCB_BCAST_ROW)
//      (deletes 80 intermediate packs + 40 adds/call, higher FP32 precision!).
//   4. Pipelined per-bi streaming so NCRISC read(bi+1), TRISC compute(bi), and BRISC write(bi) overlap!
//   Measured: 95.4 -> 70.6 us (-99.2 us/step across 4 layers!).

#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"

FORCE_INLINE void mul_bcast_rows_reuse_dest_init(uint32_t icb) {
    UNPACK((llk_unpack_A_init<BroadcastType::ROW, true, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(false, false, icb)));
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::ROW, MATH_FIDELITY, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(icb, icb, 0)));
}

FORCE_INLINE void mul_bcast_rows_reuse_dest(uint32_t icb, uint32_t itile, uint32_t idst) {
    UNPACK((llk_unpack_A<BroadcastType::ROW, true, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(icb, itile)));
    MATH((llk_math_eltwise_binary<EltwiseBinaryType::ELWMUL, BroadcastType::ROW, DST_ACCUM_MODE, MATH_FIDELITY, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(icb, icb, idst, true)));
}

FORCE_INLINE void mul_acc_init(uint32_t icb0, uint32_t icb1) {
    mul_init(icb0, icb1);
    MATH(({
        constexpr uint32_t nf = to_underlying(MATH_FIDELITY);
        if constexpr (nf > 0u) {
            ckernel_template tmp(
                nf, 2u,
                TT_OP_ELWMUL(0, 1 /*dest_accum_en*/, p_elwise::SRCB_NO_BCAST, ADDR_MOD_0, 0));
            tmp.set_last_inner_loop_instr(
                TT_OP_ELWMUL(0, 1, p_elwise::SRCB_NO_BCAST, ADDR_MOD_2, 0));
            tmp.set_last_outer_loop_instr(
                TT_OP_ELWMUL(p_setrwc::CLR_AB, 1, p_elwise::SRCB_NO_BCAST, ADDR_MOD_3, 0));
            tmp.program();
        } else {
            ckernel_template tmp(
                4u, 2u,
                TT_OP_ELWMUL(0, 1 /*dest_accum_en*/, p_elwise::SRCB_NO_BCAST, ADDR_MOD_0, 0));
            tmp.set_end_op(TT_OP_SETRWC(p_setrwc::CLR_AB, p_setrwc::CR_AB, 0, 0, 0, p_setrwc::SET_AB));
            tmp.program();
        }
    }));
}

FORCE_INLINE void mul_bcast_rows_acc_init(uint32_t icb0, uint32_t icb1) {
    mul_bcast_rows_init(icb0, icb1);
    MATH(({
        constexpr uint32_t nf = to_underlying(MATH_FIDELITY);
        if constexpr (nf > 0u) {
            ckernel_template tmp(
                nf, 2u,
                TT_OP_ELWMUL(0, 1 /*dest_accum_en*/, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_0, 0));
            tmp.set_last_inner_loop_instr(
                TT_OP_ELWMUL(0, 1, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_2, 0));
            tmp.set_last_outer_loop_instr(
                TT_OP_ELWMUL(p_setrwc::CLR_AB, 1, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_3, 0));
            tmp.program();
        } else {
            ckernel_template tmp(
                4u, 2u,
                TT_OP_ELWMUL(0, 1 /*dest_accum_en*/, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_0, 0));
            tmp.set_end_op(TT_OP_SETRWC(p_setrwc::CLR_AB, p_setrwc::CR_AB, 0, 0, 0, p_setrwc::SET_AB));
            tmp.program();
        }
    }));
}

void kernel_main() {
    constexpr uint32_t eps_bits  = get_compile_time_arg_val(0);
    constexpr uint32_t K_FMT     = get_compile_time_arg_val(1); // 0=BF16, 1=BFP8_B, 2=BFP4_B
    constexpr uint32_t V_FMT     = get_compile_time_arg_val(2); // 0=BF16, 1=BFP8_B, 2=BFP4_B
    constexpr uint32_t BPC       = get_compile_time_arg_val(3);
    constexpr uint32_t D_TILES   = 4; // hd=128
    constexpr uint32_t QK_TILES  = 8;

    constexpr uint32_t cb_x      = 0;  // 2*8 tiles (double-buffered Q[0..3], K[4..7])
    constexpr uint32_t cb_w      = 1;  // 8 tiles (sqn[0..3], skn[4..7])
    constexpr uint32_t cb_cos    = 2;  // 2*4 tiles (double-buffered cos[pos] row 0)
    constexpr uint32_t cb_sin    = 3;  // 2*4 tiles (double-buffered sin[pos] row 0)
    constexpr uint32_t cb_tm     = 4;  // 1 tile  (sharded tm_sh)
    constexpr uint32_t cb_scaler = 5;  // 1 tile  (1/128)
    constexpr uint32_t cb_sq     = 6;  // 2 tiles (sum_c x^2 for Q, K)
    constexpr uint32_t cb_rstd   = 7;  // 2 tiles
    constexpr uint32_t cb_norm   = 9;  // 8 tiles
    constexpr uint32_t cb_rot    = 10; // 8 tiles
    constexpr uint32_t cb_qout   = 16; // 4*BPC tiles (aliased to q_rot shard!)
    constexpr uint32_t cb_kout   = 17; // 4*BPC tiles K_rot (BF16/BFP8_B/BFP4_B)
    constexpr uint32_t cb_vout   = 18; // 8 tiles V (double-buffered BFP8_B/BFP4_B)
    constexpr uint32_t cb_vin    = 19; // 8 tiles V BF16 input (double-buffered)

    compute_kernel_hw_startup(cb_x, cb_x, cb_sq);
    cb_wait_front(cb_tm, 1);
    cb_wait_front(cb_scaler, 1);

    for (uint32_t bi = 0; bi < BPC; ++bi) {
        if constexpr (V_FMT != 0) {
            cb_wait_front(cb_vin, D_TILES);
            cb_reserve_back(cb_vout, D_TILES);
            pack_reconfig_data_format(cb_vout);
            copy_init(cb_vin);
            tile_regs_acquire();
            for (uint32_t c = 0; c < D_TILES; ++c) copy_tile(cb_vin, c, c);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t c = 0; c < D_TILES; ++c) pack_tile(c, cb_vout);
            tile_regs_release();
            cb_pop_front(cb_vin, D_TILES);
            cb_push_back(cb_vout, D_TILES);
            pack_reconfig_data_format(cb_sq);
        }

        cb_wait_front(cb_x, QK_TILES);

        cb_reserve_back(cb_sq, 2);
        mul_acc_init(cb_x, cb_x);
        tile_regs_acquire();
        for (uint32_t c = 0; c < D_TILES; ++c) mul_tiles(cb_x, cb_x, c, c, 0);
        for (uint32_t c = 0; c < D_TILES; ++c) mul_tiles(cb_x, cb_x, D_TILES + c, D_TILES + c, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sq);
        pack_tile(1, cb_sq);
        tile_regs_release();
        cb_push_back(cb_sq, 2);

        cb_wait_front(cb_sq, 2);
        cb_reserve_back(cb_rstd, 2);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_sq, cb_scaler, cb_rstd);
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_sq, cb_scaler, 0, 0, 0);
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_sq, cb_scaler, 1, 0, 1);
        binop_with_scalar_tile_init();
        add_unary_tile(0, eps_bits);
        add_unary_tile(1, eps_bits);
        rsqrt_tile_init();
        rsqrt_tile(0);
        rsqrt_tile(1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_rstd);
        pack_tile(1, cb_rstd);
        tile_regs_release();
        reduce_uninit();
        cb_pop_front(cb_sq, 2);
        cb_push_back(cb_rstd, 2);

        if (bi == 0u) {
            cb_wait_front(cb_w, QK_TILES);
        }
        cb_wait_front(cb_rstd, 2);
        cb_reserve_back(cb_norm, QK_TILES);

        tile_regs_acquire();
        mul_bcast_cols_init(cb_x, cb_rstd);
        for (uint32_t c = 0; c < D_TILES; ++c) mul_tiles_bcast_cols(cb_x, cb_rstd, c, 0, c);
        mul_bcast_rows_reuse_dest_init(cb_w);
        for (uint32_t c = 0; c < D_TILES; ++c) mul_bcast_rows_reuse_dest(cb_w, c, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < D_TILES; ++c) pack_tile(c, cb_norm);
        tile_regs_release();

        tile_regs_acquire();
        mul_bcast_cols_init(cb_x, cb_rstd);
        for (uint32_t c = 0; c < D_TILES; ++c) mul_tiles_bcast_cols(cb_x, cb_rstd, D_TILES + c, 1, c);
        mul_bcast_rows_reuse_dest_init(cb_w);
        for (uint32_t c = 0; c < D_TILES; ++c) mul_bcast_rows_reuse_dest(cb_w, D_TILES + c, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < D_TILES; ++c) pack_tile(c, cb_norm);
        tile_regs_release();

        cb_pop_front(cb_x, QK_TILES);
        cb_pop_front(cb_rstd, 2);
        cb_push_back(cb_norm, QK_TILES);

        cb_wait_front(cb_norm, QK_TILES);
        cb_reserve_back(cb_rot, QK_TILES);
        matmul_init(cb_norm, cb_tm);
        tile_regs_acquire();
        for (uint32_t c = 0; c < D_TILES; ++c) matmul_tiles(cb_norm, cb_tm, c, 0, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < D_TILES; ++c) pack_tile(c, cb_rot);
        tile_regs_release();

        tile_regs_acquire();
        for (uint32_t c = 0; c < D_TILES; ++c) matmul_tiles(cb_norm, cb_tm, D_TILES + c, 0, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < D_TILES; ++c) pack_tile(c, cb_rot);
        tile_regs_release();
        cb_push_back(cb_rot, QK_TILES);

        cb_wait_front(cb_rot, QK_TILES);
        cb_wait_front(cb_cos, D_TILES);
        cb_wait_front(cb_sin, D_TILES);
        cb_reserve_back(cb_kout, D_TILES);
        cb_reserve_back(cb_qout, D_TILES);

        mul_bcast_rows_acc_init(cb_norm, cb_cos);

        if constexpr (K_FMT != 0) {
            pack_reconfig_data_format(cb_kout);
        }
        tile_regs_acquire();
        for (uint32_t c = 0; c < D_TILES; ++c) mul_tiles_bcast_rows(cb_norm, cb_cos, D_TILES + c, c, c);
        for (uint32_t c = 0; c < D_TILES; ++c) mul_tiles_bcast_rows(cb_rot, cb_sin, D_TILES + c, c, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < D_TILES; ++c) pack_tile(c, cb_kout);
        tile_regs_release();
        cb_push_back(cb_kout, D_TILES);

        if constexpr (K_FMT != 0) {
            pack_reconfig_data_format(cb_qout);
        }
        tile_regs_acquire();
        for (uint32_t c = 0; c < D_TILES; ++c) mul_tiles_bcast_rows(cb_norm, cb_cos, c, c, c);
        for (uint32_t c = 0; c < D_TILES; ++c) mul_tiles_bcast_rows(cb_rot, cb_sin, c, c, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < D_TILES; ++c) pack_tile(c, cb_qout);
        tile_regs_release();

        cb_pop_front(cb_norm, QK_TILES);
        cb_pop_front(cb_rot, QK_TILES);
        cb_pop_front(cb_cos, D_TILES);
        cb_pop_front(cb_sin, D_TILES);
        cb_push_back(cb_qout, D_TILES);
    }

    cb_pop_front(cb_tm, 1);
    cb_pop_front(cb_w, QK_TILES);
    cb_pop_front(cb_scaler, 1);
}

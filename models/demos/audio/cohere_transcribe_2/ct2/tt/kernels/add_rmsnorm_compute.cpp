// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: Fused Residual Add + RMSNorm Compute (TRISC)
// Optimizations:
//   1. ZERO cb_x_out double-packing: packs s = x + h ONCE to cb_sum and signals NCRISC via 1-page cb_x_done.
//   2. Pass 2 hardware FP32-DST mul_acc sum-of-squares -> 1 tile (24x fewer packs/reduces!).
//   3. ZERO Pass-4 cb_tmp L1 spill: fuses Pass 4 (s * rstd, col-bcast) + Pass 5 (* w, row-bcast)
//      directly inside FP32 DST registers via Blackhole hardware DEST_TO_SRCA reuse!

#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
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

void kernel_main() {
    const uint32_t num_rows = get_arg_val<uint32_t>(0);

    constexpr uint32_t Wt       = get_compile_time_arg_val(0); // 24 or 32
    constexpr uint32_t eps_bits = get_compile_time_arg_val(1);
    constexpr uint32_t WRITE_X  = get_compile_time_arg_val(2);
    constexpr uint32_t OUT_BFP8 = get_compile_time_arg_val(3);
    constexpr uint32_t BLK      = get_compile_time_arg_val(4); // 4

    constexpr uint32_t cb_x      = 0;
    constexpr uint32_t cb_h      = 1;
    constexpr uint32_t cb_w      = 2;
    constexpr uint32_t cb_scaler = 3;
    constexpr uint32_t cb_sum    = 4;
    constexpr uint32_t cb_tmp    = 5;
    constexpr uint32_t cb_rstd   = 6;
    constexpr uint32_t cb_x_done = 7;
    constexpr uint32_t cb_nx_out = 16;

    compute_kernel_hw_startup(cb_x, cb_h, cb_sum);
    cb_wait_front(cb_scaler, 1);

    for (uint32_t r = 0; r < num_rows; ++r) {
        if constexpr (OUT_BFP8 != 0) {
            if (r > 0) {
                pack_reconfig_data_format(cb_sum);
            }
        }
        add_init(cb_x, cb_h);
        cb_reserve_back(cb_sum, Wt);
        for (uint32_t c = 0; c < Wt; c += BLK) {
            cb_wait_front(cb_x, BLK);
            cb_wait_front(cb_h, BLK);
            if constexpr (WRITE_X != 0) {
                cb_reserve_back(cb_x_done, 1);
            }
            tile_regs_acquire();
            for (uint32_t i = 0; i < BLK; ++i) {
                add_tiles(cb_x, cb_h, i, i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < BLK; ++i) {
                pack_tile<true>(i, cb_sum, c + i);
            }
            tile_regs_release();
            cb_pop_front(cb_x, BLK);
            cb_pop_front(cb_h, BLK);
            if constexpr (WRITE_X != 0) {
                cb_push_back(cb_x_done, 1);
            }
        }
        cb_push_back(cb_sum, Wt);

        cb_wait_front(cb_sum, Wt);
        cb_reserve_back(cb_tmp, 1);
        mul_acc_init(cb_sum, cb_sum);
        tile_regs_acquire();
        for (uint32_t c = 0; c < Wt; ++c) {
            mul_tiles(cb_sum, cb_sum, c, c, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_tmp);
        tile_regs_release();
        cb_push_back(cb_tmp, 1);

        cb_wait_front(cb_tmp, 1);
        cb_reserve_back(cb_rstd, 1);
        constexpr bool REDUCE_FP32 = (BLK <= 4);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, REDUCE_FP32>(cb_tmp, cb_scaler, cb_rstd);
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, REDUCE_FP32>(cb_tmp, cb_scaler, 0, 0, 0);
        binop_with_scalar_tile_init();
        add_unary_tile(0, eps_bits);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_rstd);
        tile_regs_release();
        reduce_uninit();
        cb_pop_front(cb_tmp, 1);
        cb_push_back(cb_rstd, 1);

        if (r == 0) {
            cb_wait_front(cb_w, Wt);
        }
        cb_wait_front(cb_rstd, 1);
        if constexpr (OUT_BFP8 != 0) {
            pack_reconfig_data_format(cb_nx_out);
        }
        for (uint32_t c = 0; c < Wt; c += BLK) {
            cb_reserve_back(cb_nx_out, BLK);
            tile_regs_acquire();
            mul_bcast_cols_init(cb_sum, cb_rstd);
            for (uint32_t i = 0; i < BLK; ++i) {
                mul_tiles_bcast_cols(cb_sum, cb_rstd, c + i, 0, i);
            }
            mul_bcast_rows_reuse_dest_init(cb_w);
            for (uint32_t i = 0; i < BLK; ++i) {
                mul_bcast_rows_reuse_dest(cb_w, c + i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < BLK; ++i) {
                pack_tile(i, cb_nx_out);
            }
            tile_regs_release();
            cb_push_back(cb_nx_out, BLK);
        }
        cb_pop_front(cb_sum, Wt);
        cb_pop_front(cb_rstd, 1);
    }
}

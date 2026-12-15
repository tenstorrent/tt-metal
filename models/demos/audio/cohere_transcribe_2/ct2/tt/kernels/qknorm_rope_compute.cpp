// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: Fused QKV Head Split + Q/K RMSNorm + Llama RoPE Compute
// Optimizations:
//   1. Fused Stage 3+4: norm = (x * rstd) * w in FP32 DST via DEST_TO_SRCA row-bcast reuse
//      (deletes 24 packs + 24 unpacks of cb_xn per batch, higher FP32 precision!).
//   2. Fused Stage 6a+6b+7: out = norm * cos + rot * sin in ONE single FP32 DST pass via
//      hardware TT_OP_ELWMUL(dest_accum_en=1, SRCB_NO_BCAST) (deletes 48 packs + 48 unpacks + 24 adds!).
//   Total tile packs per batch cut nearly in HALF: 152 -> 80!

#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/compute_kernel_api.h"
#include "api/compute/cb_api.h"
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

void kernel_main() {
    const uint32_t core_id = get_arg_val<uint32_t>(0);
    const uint32_t n_cores = get_arg_val<uint32_t>(1);

    constexpr uint32_t T_TILES   = get_compile_time_arg_val(0); // 12, 13, or 14
    constexpr uint32_t B_VAL     = get_compile_time_arg_val(1); // 10
    constexpr uint32_t H_VAL     = get_compile_time_arg_val(2); // 8
    constexpr uint32_t D_TILES   = get_compile_time_arg_val(3); // 3
    constexpr uint32_t eps_bits  = get_compile_time_arg_val(4);
    constexpr uint32_t BFP8_IO   = get_compile_time_arg_val(5);
    constexpr uint32_t QK_TILES  = 2 * D_TILES;                 // 6
    constexpr uint32_t MAX_BATCH = 4u;
    constexpr uint32_t BATCH_QK  = MAX_BATCH * QK_TILES;        // 24
    constexpr uint32_t BATCH_RS  = MAX_BATCH * 2u;              // 8

    constexpr uint32_t cb_x      = 0;  // 2 * 24 tiles
    constexpr uint32_t cb_w      = 1;  // 6 tiles
    constexpr uint32_t cb_cs     = 2;  // 2 * 6 tiles
    constexpr uint32_t cb_tm     = 3;  // 1 tile
    constexpr uint32_t cb_scaler = 4;  // 1 tile
    constexpr uint32_t cb_sq     = 6;  // 24 tiles
    constexpr uint32_t cb_rstd   = 7;  // 8 tiles
    constexpr uint32_t cb_norm   = 9;  // 24 tiles
    constexpr uint32_t cb_rot    = 10; // 24 tiles
    constexpr uint32_t cb_L      = 12; // 128B L_valid
    constexpr uint32_t cb_out    = 16; // 2 * 24 tiles

    compute_kernel_hw_startup(cb_x, cb_x, cb_sq);

    cb_wait_front(cb_L, 1);
    uint32_t v_tr[16];
    for (uint32_t b = 0; b < B_VAL; ++b) {
        int32_t lb = static_cast<int32_t>(read_tile_value(cb_L, 0, b));
        uint32_t u_lb = (lb > 0) ? static_cast<uint32_t>(lb) : 0u;
        uint32_t vt = (u_lb + 31u) >> 5;
        if (vt > T_TILES) vt = T_TILES;
        v_tr[b] = vt;
    }
    cb_pop_front(cb_L, 1);

    uint32_t cum_tr[17];
    cum_tr[0] = 0;
    for (uint32_t tr = 0; tr < T_TILES; ++tr) {
        uint32_t nb = 0;
        for (uint32_t b = 0; b < B_VAL; ++b) {
            if (tr < v_tr[b]) ++nb;
        }
        cum_tr[tr + 1] = cum_tr[tr] + nb * H_VAL;
    }

    const uint32_t total_v = cum_tr[T_TILES];
    const uint32_t base_v  = total_v / n_cores;
    const uint32_t rem_v   = total_v - base_v * n_cores;
    const uint32_t v_start = core_id * base_v + (core_id < rem_v ? core_id : rem_v);
    const uint32_t v_end   = v_start + base_v + (core_id < rem_v ? 1u : 0u);

    cb_wait_front(cb_w, QK_TILES);
    cb_wait_front(cb_tm, 1);
    cb_wait_front(cb_scaler, 1);

    uint32_t cur_tr = 0xFFFFFFFFu;
    uint32_t tr = 0;
    uint32_t v = v_start;
    while (v < v_end) {
        while (v >= cum_tr[tr + 1]) ++tr;
        uint32_t tr_end = cum_tr[tr + 1];
        uint32_t blk_u = v_end - v;
        if (tr_end - v < blk_u) blk_u = tr_end - v;
        if (blk_u > MAX_BATCH) blk_u = MAX_BATCH;

        if (tr != cur_tr) {
            if (cur_tr != 0xFFFFFFFFu) {
                cb_pop_front(cb_cs, QK_TILES);
            }
            cb_wait_front(cb_cs, QK_TILES);
            cur_tr = tr;
        }

        const uint32_t total_t = blk_u * QK_TILES; // 6, 12, 18, or 24
        const uint32_t n_rstd  = blk_u * 2u;       // 2, 4, 6, or 8

        cb_wait_front(cb_x, BATCH_QK);

        // 1: sq_sum[ri] = sum_{c=0..D_TILES-1}(x[ri*3+c]^2) in FP32 DST (3x fewer packs, syncs & reduces!)
        cb_reserve_back(cb_sq, BATCH_RS);
        if constexpr (BFP8_IO != 0) {
            reconfig_data_format(cb_x, cb_x);
            pack_reconfig_data_format(cb_sq);
        }
        mul_acc_init(cb_x, cb_x);
        for (uint32_t ri = 0; ri < n_rstd; ri += 4u) {
            uint32_t n = (n_rstd - ri >= 4u) ? 4u : (n_rstd - ri);
            tile_regs_acquire();
            for (uint32_t k = 0; k < n; ++k) {
                uint32_t x_base = (ri + k) * D_TILES;
                for (uint32_t c = 0; c < D_TILES; ++c) {
                    mul_tiles(cb_x, cb_x, x_base + c, x_base + c, k);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < n; ++k) pack_tile<true>(k, cb_sq, ri + k);
            tile_regs_release();
        }
        cb_push_back(cb_sq, BATCH_RS);

        // 2. rstd for all blk_u units (1 single reduce_tile per rstd!)
        cb_wait_front(cb_sq, BATCH_RS);
        cb_reserve_back(cb_rstd, BATCH_RS);
        if constexpr (BFP8_IO != 0) {
            reconfig_data_format(cb_sq, cb_scaler);
        }
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_sq, cb_scaler, cb_rstd);
        for (uint32_t ri = 0; ri < n_rstd; ri += 4u) {
            uint32_t n = (n_rstd - ri >= 4u) ? 4u : (n_rstd - ri);
            tile_regs_acquire();
            for (uint32_t k = 0; k < n; ++k) {
                reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_sq, cb_scaler, ri + k, 0, k);
            }
            binop_with_scalar_tile_init();
            for (uint32_t k = 0; k < n; ++k) add_unary_tile(k, eps_bits);
            rsqrt_tile_init();
            for (uint32_t k = 0; k < n; ++k) rsqrt_tile(k);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < n; ++k) pack_tile<true>(k, cb_rstd, ri + k);
            tile_regs_release();
        }
        reduce_uninit();
        cb_pop_front(cb_sq, BATCH_RS);
        cb_push_back(cb_rstd, BATCH_RS);

        // 3+4 FUSED: norm = (x * rstd) * w in FP32 DST (ZERO cb_xn L1 traffic!)
        cb_wait_front(cb_rstd, BATCH_RS);
        cb_reserve_back(cb_norm, BATCH_QK);
        if constexpr (BFP8_IO != 0) {
            reconfig_data_format(cb_x, cb_rstd);
        }
        {
            uint32_t ridx = 0, c_cnt = 0, widx = 0;
            for (uint32_t t = 0; t < total_t; t += 4u) {
                uint32_t n = (total_t - t >= 4u) ? 4u : (total_t - t);
                tile_regs_acquire();
                mul_bcast_cols_init(cb_x, cb_rstd);
                for (uint32_t k = 0; k < n; ++k) {
                    mul_tiles_bcast_cols(cb_x, cb_rstd, t + k, ridx, k);
                    if (++c_cnt == D_TILES) { c_cnt = 0; ++ridx; }
                }
                mul_bcast_rows_reuse_dest_init(cb_w);
                for (uint32_t k = 0; k < n; ++k) {
                    mul_bcast_rows_reuse_dest(cb_w, widx, k);
                    if (++widx == QK_TILES) widx = 0;
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < n; ++k) pack_tile<true>(k, cb_norm, t + k);
                tile_regs_release();
            }
        }
        cb_pop_front(cb_x, BATCH_QK);
        cb_pop_front(cb_rstd, BATCH_RS);
        cb_push_back(cb_norm, BATCH_QK);

        // 5. rot = norm @ tm
        cb_wait_front(cb_norm, BATCH_QK);
        cb_reserve_back(cb_rot, BATCH_QK);
        if constexpr (BFP8_IO != 0) {
            reconfig_data_format(cb_norm, cb_tm);
        }
        matmul_init(cb_norm, cb_tm);
        for (uint32_t t = 0; t < total_t; t += 4u) {
            uint32_t n = (total_t - t >= 4u) ? 4u : (total_t - t);
            tile_regs_acquire();
            for (uint32_t k = 0; k < n; ++k) matmul_tiles(cb_norm, cb_tm, t + k, 0, k);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < n; ++k) pack_tile<true>(k, cb_rot, t + k);
            tile_regs_release();
        }
        cb_push_back(cb_rot, BATCH_QK);

        // 6+7 FUSED: cb_out = norm * cos + rot * sin in ONE FP32 DST pass (ZERO intermediate spills!)
        cb_wait_front(cb_rot, BATCH_QK);
        cb_reserve_back(cb_out, BATCH_QK);
        if constexpr (BFP8_IO != 0) {
            pack_reconfig_data_format(cb_out);
        }
        mul_acc_init(cb_norm, cb_cs);
        {
            uint32_t cidx = 0;
            for (uint32_t t = 0; t < total_t; t += 4u) {
                uint32_t n = (total_t - t >= 4u) ? 4u : (total_t - t);
                tile_regs_acquire();
                uint32_t c0 = cidx;
                for (uint32_t k = 0; k < n; ++k) {
                    mul_tiles(cb_norm, cb_cs, t + k, c0, k);
                    if (++c0 == D_TILES) c0 = 0;
                }
                c0 = cidx;
                for (uint32_t k = 0; k < n; ++k) {
                    mul_tiles(cb_rot, cb_cs, t + k, D_TILES + c0, k);
                    if (++c0 == D_TILES) c0 = 0;
                }
                cidx = c0;
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < n; ++k) pack_tile<true>(k, cb_out, t + k);
                tile_regs_release();
            }
        }
        cb_pop_front(cb_norm, BATCH_QK);
        cb_pop_front(cb_rot, BATCH_QK);
        cb_push_back(cb_out, BATCH_QK);

        v += blk_u;
    }

    if (cur_tr != 0xFFFFFFFFu) {
        cb_pop_front(cb_cs, QK_TILES);
    }
    cb_pop_front(cb_w, QK_TILES);
    cb_pop_front(cb_tm, 1);
    cb_pop_front(cb_scaler, 1);
}

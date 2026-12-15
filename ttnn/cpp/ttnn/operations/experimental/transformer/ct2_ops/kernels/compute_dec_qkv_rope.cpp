// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Fused decoder RMSNorm (+ optional Llama RoPE) on 4-tile [32, 128] strips.
// Compile-time args:
//   arg0: DO_ROPE (1 = self-attn Q and K with RoPE, 0 = cross-attn Q only without RoPE)

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/compute_kernel_hw_startup.h"

FORCE_INLINE void rmsnorm_and_rope_4tiles(
    uint32_t cb_in,
    uint32_t cb_w,
    uint32_t cb_out,
    uint32_t cb_scaler,
    uint32_t cb_eps,
    uint32_t cb_cos,
    uint32_t cb_sin,
    uint32_t cb_tm,
    uint32_t cb_x2sum,
    uint32_t cb_mean,
    uint32_t cb_inv_rms,
    uint32_t cb_tmp,
    uint32_t cb_norm,
    uint32_t cb_rot,
    uint32_t cb_cos_im,
    uint32_t cb_sin_im,
    bool do_rope) {
    cb_wait_front(cb_in, 4);
    cb_wait_front(cb_w, 4);

    // 1. x2sum = sum_{k=0..3} x[k]^2 (hardware FPU FMA accumulates into dst[0])
    mul_init(cb_in, cb_in);
    tile_regs_acquire();
    for (uint32_t k = 0; k < 4; ++k) {
        mul_tiles(cb_in, cb_in, k, k, 0);
    }
    tile_regs_commit();
    cb_reserve_back(cb_x2sum, 1);
    tile_regs_wait();
    pack_tile(0, cb_x2sum);
    tile_regs_release();
    cb_push_back(cb_x2sum, 1);

    // 2. mean = row_sum(x2sum) * (1/128)
    cb_wait_front(cb_x2sum, 1);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_x2sum, cb_scaler, cb_mean);
    tile_regs_acquire();
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_x2sum, cb_scaler, 0, 0, 0);
    tile_regs_commit();
    cb_reserve_back(cb_mean, 1);
    tile_regs_wait();
    pack_tile(0, cb_mean);
    tile_regs_release();
    cb_push_back(cb_mean, 1);
    reduce_uninit(cb_x2sum);
    cb_pop_front(cb_x2sum, 1);

    // 3. inv_rms = rsqrt(mean + eps)
    cb_wait_front(cb_mean, 1);
    add_init(cb_mean, cb_eps);
    tile_regs_acquire();
    add_tiles(cb_mean, cb_eps, 0, 0, 0);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    cb_reserve_back(cb_inv_rms, 1);
    tile_regs_wait();
    pack_tile(0, cb_inv_rms);
    tile_regs_release();
    cb_push_back(cb_inv_rms, 1);
    cb_pop_front(cb_mean, 1);

    // 4. tmp[k] = x[k] * bcast_col(inv_rms)
    cb_wait_front(cb_inv_rms, 1);
    mul_bcast_cols_init(cb_in, cb_inv_rms);
    tile_regs_acquire();
    for (uint32_t k = 0; k < 4; ++k) {
        mul_tiles_bcast_cols(cb_in, cb_inv_rms, k, 0, k);
    }
    tile_regs_commit();
    cb_reserve_back(cb_tmp, 4);
    tile_regs_wait();
    for (uint32_t k = 0; k < 4; ++k) {
        pack_tile(k, cb_tmp);
    }
    tile_regs_release();
    cb_push_back(cb_tmp, 4);
    cb_pop_front(cb_inv_rms, 1);
    cb_pop_front(cb_in, 4);

    // 5. norm[k] = tmp[k] * bcast_row(w[k])
    cb_wait_front(cb_tmp, 4);
    uint32_t norm_dst_cb = do_rope ? cb_norm : cb_out;
    mul_bcast_rows_init(cb_tmp, cb_w);
    tile_regs_acquire();
    for (uint32_t k = 0; k < 4; ++k) {
        mul_tiles_bcast_rows(cb_tmp, cb_w, k, k, k);
    }
    tile_regs_commit();
    cb_reserve_back(norm_dst_cb, 4);
    tile_regs_wait();
    for (uint32_t k = 0; k < 4; ++k) {
        pack_tile(k, norm_dst_cb);
    }
    tile_regs_release();
    cb_push_back(norm_dst_cb, 4);
    cb_pop_front(cb_tmp, 4);
    cb_pop_front(cb_w, 4);

    if (!do_rope) {
        return;
    }

    // 6. rot[k] = norm[k] @ tm_one
    cb_wait_front(cb_norm, 4);
    cb_wait_front(cb_tm, 1);
    matmul_init(cb_norm, cb_tm);
    tile_regs_acquire();
    for (uint32_t k = 0; k < 4; ++k) {
        matmul_tiles(cb_norm, cb_tm, k, 0, k);
    }
    tile_regs_commit();
    cb_reserve_back(cb_rot, 4);
    tile_regs_wait();
    for (uint32_t k = 0; k < 4; ++k) {
        pack_tile(k, cb_rot);
    }
    tile_regs_release();
    cb_push_back(cb_rot, 4);

    // 7. cos_im[k] = norm[k] * bcast_row(cos[k])
    cb_wait_front(cb_cos, 4);
    mul_bcast_rows_init(cb_norm, cb_cos);
    tile_regs_acquire();
    for (uint32_t k = 0; k < 4; ++k) {
        mul_tiles_bcast_rows(cb_norm, cb_cos, k, k, k);
    }
    tile_regs_commit();
    cb_reserve_back(cb_cos_im, 4);
    tile_regs_wait();
    for (uint32_t k = 0; k < 4; ++k) {
        pack_tile(k, cb_cos_im);
    }
    tile_regs_release();
    cb_push_back(cb_cos_im, 4);
    cb_pop_front(cb_norm, 4);

    // 8. sin_im[k] = rot[k] * bcast_row(sin[k])
    cb_wait_front(cb_rot, 4);
    cb_wait_front(cb_sin, 4);
    mul_bcast_rows_init(cb_rot, cb_sin);
    tile_regs_acquire();
    for (uint32_t k = 0; k < 4; ++k) {
        mul_tiles_bcast_rows(cb_rot, cb_sin, k, k, k);
    }
    tile_regs_commit();
    cb_reserve_back(cb_sin_im, 4);
    tile_regs_wait();
    for (uint32_t k = 0; k < 4; ++k) {
        pack_tile(k, cb_sin_im);
    }
    tile_regs_release();
    cb_push_back(cb_sin_im, 4);
    cb_pop_front(cb_rot, 4);

    // 9. out[k] = cos_im[k] + sin_im[k] -> directly into sharded cb_out
    cb_wait_front(cb_cos_im, 4);
    cb_wait_front(cb_sin_im, 4);
    add_init(cb_cos_im, cb_sin_im);
    tile_regs_acquire();
    for (uint32_t k = 0; k < 4; ++k) {
        add_tiles(cb_cos_im, cb_sin_im, k, k, k);
    }
    tile_regs_commit();
    cb_reserve_back(cb_out, 4);
    tile_regs_wait();
    for (uint32_t k = 0; k < 4; ++k) {
        pack_tile(k, cb_out);
    }
    tile_regs_release();
    cb_push_back(cb_out, 4);
    cb_pop_front(cb_cos_im, 4);
    cb_pop_front(cb_sin_im, 4);
}

void kernel_main() {
    constexpr uint32_t DO_ROPE = get_compile_time_arg_val(0);

    constexpr uint32_t cb_q_in    = tt::CBIndex::c_0;
    constexpr uint32_t cb_k_in    = tt::CBIndex::c_1;
    constexpr uint32_t cb_qn      = tt::CBIndex::c_2;
    constexpr uint32_t cb_kn      = tt::CBIndex::c_3;
    constexpr uint32_t cb_cos     = tt::CBIndex::c_4;
    constexpr uint32_t cb_sin     = tt::CBIndex::c_5;
    constexpr uint32_t cb_tm      = tt::CBIndex::c_6;
    constexpr uint32_t cb_scaler  = tt::CBIndex::c_7;
    constexpr uint32_t cb_eps     = tt::CBIndex::c_8;

    constexpr uint32_t cb_out_q   = tt::CBIndex::c_16;
    constexpr uint32_t cb_out_k   = tt::CBIndex::c_17;

    constexpr uint32_t cb_x2sum   = tt::CBIndex::c_24;
    constexpr uint32_t cb_mean    = tt::CBIndex::c_25;
    constexpr uint32_t cb_inv_rms = tt::CBIndex::c_26;
    constexpr uint32_t cb_tmp     = tt::CBIndex::c_27;
    constexpr uint32_t cb_norm    = tt::CBIndex::c_28;
    constexpr uint32_t cb_rot     = tt::CBIndex::c_29;
    constexpr uint32_t cb_cos_im  = tt::CBIndex::c_30;
    constexpr uint32_t cb_sin_im  = tt::CBIndex::c_31;

    compute_kernel_hw_startup(cb_q_in, cb_q_in, cb_out_q);

    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_eps, 1);

    rmsnorm_and_rope_4tiles(
        cb_q_in, cb_qn, cb_out_q, cb_scaler, cb_eps, cb_cos, cb_sin, cb_tm,
        cb_x2sum, cb_mean, cb_inv_rms, cb_tmp, cb_norm, cb_rot, cb_cos_im, cb_sin_im,
        DO_ROPE != 0);

    if constexpr (DO_ROPE != 0) {
        rmsnorm_and_rope_4tiles(
            cb_k_in, cb_kn, cb_out_k, cb_scaler, cb_eps, cb_cos, cb_sin, cb_tm,
            cb_x2sum, cb_mean, cb_inv_rms, cb_tmp, cb_norm, cb_rot, cb_cos_im, cb_sin_im,
            true);
        cb_pop_front(cb_cos, 4);
        cb_pop_front(cb_sin, 4);
        cb_pop_front(cb_tm, 1);
    }

    cb_pop_front(cb_scaler, 1);
    cb_pop_front(cb_eps, 1);
}

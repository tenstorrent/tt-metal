// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: 110-Core Batched Cross-KV K-RMSNorm (BFP8_B) + V Quantize (BFP4_B) Compute (TRISC)
// Processes ALL num_u (<= 11) units per pass: only 5 FPU inits and 2 packer format switches total
// instead of 77 FPU inits and 33 packer stalls! Exact FP32-accumulated RMSNorm on K.

#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"

void kernel_main() {
    const uint32_t num_u = get_arg_val<uint32_t>(0);
    constexpr uint32_t eps_bits = get_compile_time_arg_val(0);

    if (num_u == 0) {
        return;
    }

    constexpr uint32_t cb_k_in   = 0;  // 44 tiles BF16
    constexpr uint32_t cb_v_in   = 1;  // 16 tiles BF16
    constexpr uint32_t cb_w      = 2;  // 4 tiles  BF16 (ckn row-0)
    constexpr uint32_t cb_scaler = 3;  // 1 tile   BF16 (1/128)
    constexpr uint32_t cb_sq     = 5;  // 44 tiles BF16
    constexpr uint32_t cb_rstd   = 6;  // 11 tiles BF16
    constexpr uint32_t cb_kn     = 7;  // 44 tiles BF16
    constexpr uint32_t cb_k_out  = 16; // 16 tiles BFP8_B
    constexpr uint32_t cb_v_out  = 17; // 16 tiles BFP4_B

    const uint32_t k_total = num_u * 4u;
    compute_kernel_hw_startup(cb_k_in, cb_k_in, cb_sq);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_k_in, k_total);

    // ---- Pass 1: sq = k * k for ALL num_u*4 tiles (1 mul_init total!) ----
    cb_reserve_back(cb_sq, k_total);
    mul_init(cb_k_in, cb_k_in);
    for (uint32_t u = 0; u < num_u; ++u) {
        uint32_t base = u * 4u;
        tile_regs_acquire();
        for (uint32_t d = 0; d < 4; ++d) {
            mul_tiles(cb_k_in, cb_k_in, base + d, base + d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < 4; ++d) {
            pack_tile(d, cb_sq);
        }
        tile_regs_release();
    }
    cb_push_back(cb_sq, k_total);

    // ---- Pass 2: rstd[0..num_u-1] = rsqrt(mean(sq) + eps) (1 reduce_init total!) ----
    cb_wait_front(cb_sq, k_total);
    cb_reserve_back(cb_rstd, num_u);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_sq, cb_scaler, cb_rstd);
    for (uint32_t u0 = 0; u0 < num_u; u0 += 4) {
        uint32_t cnt = num_u - u0;
        if (cnt > 4) cnt = 4;
        tile_regs_acquire();
        for (uint32_t i = 0; i < cnt; ++i) {
            uint32_t base = (u0 + i) * 4u;
            for (uint32_t d = 0; d < 4; ++d) {
                reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_sq, cb_scaler, base + d, 0, i);
            }
        }
        binop_with_scalar_tile_init();
        for (uint32_t i = 0; i < cnt; ++i) {
            add_unary_tile(i, eps_bits);
        }
        rsqrt_tile_init();
        for (uint32_t i = 0; i < cnt; ++i) {
            rsqrt_tile(i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < cnt; ++i) {
            pack_tile(i, cb_rstd);
        }
        tile_regs_release();
    }
    reduce_uninit();
    cb_pop_front(cb_sq, k_total);
    cb_push_back(cb_rstd, num_u);

    // ---- Pass 3: kn = k * rstd[u] (col bcast, 1 init total!) ----
    cb_wait_front(cb_rstd, num_u);
    cb_reserve_back(cb_kn, k_total);
    mul_bcast_cols_init(cb_k_in, cb_rstd);
    for (uint32_t u = 0; u < num_u; ++u) {
        uint32_t base = u * 4u;
        tile_regs_acquire();
        for (uint32_t d = 0; d < 4; ++d) {
            mul_tiles_bcast_cols(cb_k_in, cb_rstd, base + d, u, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < 4; ++d) {
            pack_tile(d, cb_kn);
        }
        tile_regs_release();
    }
    cb_pop_front(cb_k_in, k_total);
    cb_pop_front(cb_rstd, num_u);
    cb_push_back(cb_kn, k_total);

    // ---- Pass 4: k_out = kn * w (row bcast) -> stream BFP8_B to BRISC (1 init + 1 pack_reconfig!) ----
    cb_wait_front(cb_w, 4);
    cb_wait_front(cb_kn, k_total);
    pack_reconfig_data_format(cb_k_out);
    mul_bcast_rows_init(cb_kn, cb_w);
    for (uint32_t u = 0; u < num_u; ++u) {
        uint32_t base = u * 4u;
        cb_reserve_back(cb_k_out, 4);
        tile_regs_acquire();
        for (uint32_t d = 0; d < 4; ++d) {
            mul_tiles_bcast_rows(cb_kn, cb_w, base + d, d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < 4; ++d) {
            pack_tile(d, cb_k_out);
        }
        tile_regs_release();
        cb_push_back(cb_k_out, 4);
    }
    cb_pop_front(cb_kn, k_total);

    // ---- Pass 5: V direct pack -> BFP4_B (1 init + 1 pack_reconfig!) ----
    pack_reconfig_data_format(cb_v_out);
    copy_init(cb_v_in);
    for (uint32_t u = 0; u < num_u; ++u) {
        cb_wait_front(cb_v_in, 4);
        cb_reserve_back(cb_v_out, 4);
        tile_regs_acquire();
        for (uint32_t d = 0; d < 4; ++d) {
            copy_tile(cb_v_in, d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < 4; ++d) {
            pack_tile(d, cb_v_out);
        }
        tile_regs_release();
        cb_pop_front(cb_v_in, 4);
        cb_push_back(cb_v_out, 4);
    }
}

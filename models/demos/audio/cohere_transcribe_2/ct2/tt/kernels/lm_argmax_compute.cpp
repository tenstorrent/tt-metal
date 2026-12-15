// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: Fused 110-Core Dual-NOC LM Head + Argmax Compute (TRISC)
// Supports B=110 (Mt=4) through B=550 (Mt=18).

#include <cstdint>
#define REDUCE_OP PoolType::MAX
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "api/compute/reconfig_data_format.h"

void kernel_main() {
    const uint32_t n_cols = get_arg_val<uint32_t>(0); // 4 or 5
    constexpr uint32_t Mt = get_compile_time_arg_val(0); // ceil(B / 32): 4 (B=110) to 18 (B=550)

    constexpr uint32_t cb_h      = 0;
    constexpr uint32_t cb_w0     = 1;
    constexpr uint32_t cb_w1     = 2;
    constexpr uint32_t cb_scaler = 3;
    constexpr uint32_t cb_logits = 4;
    constexpr uint32_t cb_rowmax = 5;

    constexpr uint32_t Kt = 32;
    constexpr uint32_t HKt = 16;
    constexpr uint32_t H_TILES = Mt * Kt;
    const uint32_t total_out_tiles = n_cols * Mt;

    // For matmul_tiles(cb_h, cb_w): SrcA = cb_w (BF16 or BFP8_B), SrcB = cb_h (BF16)!
    compute_kernel_hw_startup(cb_w0, cb_h, cb_logits);
    matmul_init(cb_h, cb_w0);

    cb_wait_front(cb_h, H_TILES);
    cb_reserve_back(cb_logits, total_out_tiles);

    for (uint32_t t = 0; t < n_cols; ++t) {
        cb_wait_front(cb_w0, HKt);
        cb_wait_front(cb_w1, HKt);

        // Process Mt tile-rows in groups of up to 4 FP32 DST regs, reusing SAME L1 cb_w0 & cb_w1 (0 extra DRAM reads!)
        for (uint32_t m0 = 0; m0 < Mt; m0 += 4u) {
            const uint32_t cnt = (Mt - m0 >= 4u) ? 4u : (Mt - m0);
            tile_regs_acquire();
            for (uint32_t k = 0; k < HKt; ++k) {
                for (uint32_t i = 0; i < cnt; ++i) {
                    matmul_tiles(cb_h, cb_w0, (m0 + i) * Kt + k, k, i);
                }
            }
            for (uint32_t k = 0; k < HKt; ++k) {
                for (uint32_t i = 0; i < cnt; ++i) {
                    matmul_tiles(cb_h, cb_w1, (m0 + i) * Kt + HKt + k, k, i);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < cnt; ++i) {
                pack_tile(i, cb_logits);
            }
            tile_regs_release();
        }

        cb_pop_front(cb_w0, HKt);
        cb_pop_front(cb_w1, HKt);
    }

    cb_pop_front(cb_h, H_TILES);
    cb_push_back(cb_logits, total_out_tiles);

    // FPU row-wise MAX reduction on all n_cols * Mt BF16 logit tiles -> reuse empty cb_h (-182KB L1!), signal cb_rowmax!
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_logits, total_out_tiles);
    cb_reserve_back(cb_rowmax, 1);
    reconfig_data_format(cb_logits, cb_scaler);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW, true>(cb_logits, cb_scaler, cb_h);

    for (uint32_t t = 0; t < total_out_tiles; t += 4u) {
        uint32_t cnt = (total_out_tiles - t >= 4u) ? 4u : (total_out_tiles - t);
        tile_regs_acquire();
        for (uint32_t i = 0; i < cnt; ++i) {
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW, true>(cb_logits, cb_scaler, t + i, 0, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < cnt; ++i) {
            pack_tile<true>(i, cb_h, t + i);
        }
        tile_regs_release();
    }
    reduce_uninit();
    cb_pop_front(cb_scaler, 1);
    cb_push_back(cb_rowmax, 1);
}

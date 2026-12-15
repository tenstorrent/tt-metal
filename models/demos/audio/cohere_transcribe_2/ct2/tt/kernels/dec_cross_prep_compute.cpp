// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: Fused Decoder Cross-Q RMSNorm -> Local Sharded L1 Output (4*BPC tiles, hd=128)
// Supports B = 110 (BPC=1) through B = 550 (BPC=5) across all 110 cores!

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

void kernel_main() {
    constexpr uint32_t eps_bits = get_compile_time_arg_val(0);
    constexpr uint32_t BPC      = get_compile_time_arg_val(1);
    constexpr uint32_t D_TILES  = 4; // hd=128

    constexpr uint32_t cb_x      = 0;
    constexpr uint32_t cb_w      = 1;
    constexpr uint32_t cb_scaler = 2;
    constexpr uint32_t cb_sq     = 3;
    constexpr uint32_t cb_rstd   = 4;
    constexpr uint32_t cb_xn     = 5;
    constexpr uint32_t cb_out    = 16; // aliased directly to cq_sh shard (4*BPC tiles)!

    compute_kernel_hw_startup(cb_x, cb_x, cb_sq);
    cb_wait_front(cb_scaler, 1);

    for (uint32_t bi = 0; bi < BPC; ++bi) {
        cb_wait_front(cb_x, D_TILES);

        // 1. sq = x * x
        cb_reserve_back(cb_sq, D_TILES);
        mul_init(cb_x, cb_x);
        tile_regs_acquire();
        for (uint32_t c = 0; c < D_TILES; ++c) mul_tiles(cb_x, cb_x, c, c, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < D_TILES; ++c) pack_tile(c, cb_sq);
        tile_regs_release();
        cb_push_back(cb_sq, D_TILES);

        // 2. rstd = rsqrt(mean(sq) + eps)
        cb_wait_front(cb_sq, D_TILES);
        cb_reserve_back(cb_rstd, 1);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_sq, cb_scaler, cb_rstd);
        tile_regs_acquire();
        for (uint32_t c = 0; c < D_TILES; ++c) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_sq, cb_scaler, c, 0, 0);
        }
        binop_with_scalar_tile_init();
        add_unary_tile(0, eps_bits);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_rstd);
        tile_regs_release();
        reduce_uninit();
        cb_pop_front(cb_sq, D_TILES);
        cb_push_back(cb_rstd, 1);

        // 3. xn = x * rstd (col bcast)
        cb_wait_front(cb_rstd, 1);
        cb_reserve_back(cb_xn, D_TILES);
        mul_bcast_cols_init(cb_x, cb_rstd);
        tile_regs_acquire();
        for (uint32_t c = 0; c < D_TILES; ++c) mul_tiles_bcast_cols(cb_x, cb_rstd, c, 0, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < D_TILES; ++c) pack_tile(c, cb_xn);
        tile_regs_release();
        cb_pop_front(cb_x, D_TILES);
        cb_pop_front(cb_rstd, 1);
        cb_push_back(cb_xn, D_TILES);

        // 4. out = xn * w (row bcast) -> directly into cq_sh L1 shard!
        if (bi == 0u) {
            cb_wait_front(cb_w, D_TILES);
        }
        cb_wait_front(cb_xn, D_TILES);
        cb_reserve_back(cb_out, D_TILES);
        mul_bcast_rows_init(cb_xn, cb_w);
        tile_regs_acquire();
        for (uint32_t c = 0; c < D_TILES; ++c) mul_tiles_bcast_rows(cb_xn, cb_w, c, c, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < D_TILES; ++c) pack_tile(c, cb_out);
        tile_regs_release();
        cb_pop_front(cb_xn, D_TILES);
        cb_push_back(cb_out, D_TILES);
    }

    cb_pop_front(cb_w, D_TILES);
    cb_pop_front(cb_scaler, 1);
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: Fused Decoder Token Embedding + Layer-0 RMSNorm Compute (TRISC)
// B is a multiple of the 110 cores (BPC = B / 110 rows per core).

#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_SCALAR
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

    constexpr uint32_t cb_x      = 0;
    constexpr uint32_t cb_w      = 1;
    constexpr uint32_t cb_scaler = 2;
    constexpr uint32_t cb_sq     = 3;
    constexpr uint32_t cb_rstd   = 4;
    constexpr uint32_t cb_xn     = 5;
    constexpr uint32_t cb_h      = 16;

    compute_kernel_hw_startup(cb_x, cb_x, cb_sq);
    cb_wait_front(cb_scaler, 1);

    for (uint32_t bi = 0; bi < BPC; ++bi) {
        cb_wait_front(cb_x, 1);

        // 1. sq = x * x
        cb_reserve_back(cb_sq, 1);
        mul_init(cb_x, cb_x);
        tile_regs_acquire();
        mul_tiles(cb_x, cb_x, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sq);
        tile_regs_release();
        cb_push_back(cb_sq, 1);

        // 2. rstd = rsqrt(mean(sq) + eps) at [0, 0]
        cb_wait_front(cb_sq, 1);
        cb_reserve_back(cb_rstd, 1);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_SCALAR, true>(cb_sq, cb_scaler, cb_rstd);
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_SCALAR, true>(cb_sq, cb_scaler, 0, 0, 0);
        binop_with_scalar_tile_init();
        add_unary_tile(0, eps_bits);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_rstd);
        tile_regs_release();
        reduce_uninit();
        cb_pop_front(cb_sq, 1);
        cb_push_back(cb_rstd, 1);

        // 3. xn = x * rstd (scalar bcast)
        cb_wait_front(cb_rstd, 1);
        cb_reserve_back(cb_xn, 1);
        mul_bcast_scalar_init(cb_x, cb_rstd);
        tile_regs_acquire();
        mul_tiles_bcast_scalar(cb_x, cb_rstd, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_xn);
        tile_regs_release();
        cb_pop_front(cb_x, 1);
        cb_pop_front(cb_rstd, 1);
        cb_push_back(cb_xn, 1);

        // 4. h = xn * w0
        if (bi == 0u) {
            cb_wait_front(cb_w, 1);
        }
        cb_wait_front(cb_xn, 1);
        cb_reserve_back(cb_h, 1);
        mul_init(cb_xn, cb_w);
        tile_regs_acquire();
        mul_tiles(cb_xn, cb_w, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_h);
        tile_regs_release();
        cb_pop_front(cb_xn, 1);
        cb_push_back(cb_h, 1);
    }

    cb_pop_front(cb_w, 1);
    cb_pop_front(cb_scaler, 1);
}

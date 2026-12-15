// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: 110-core FPU-Accelerated Tiled Argmax Compute (TRISC)
// Runs hardware FPU reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW> on 18-19 tiles per core
// in blocks of 8 (zero mid-loop reconfig!), outputting per-tile row-maxes to cb_max.

#include <cstdint>
#define REDUCE_OP PoolType::MAX
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/compute_kernel_api.h"
#include "api/compute/reduce.h"

void kernel_main() {
    const uint32_t num_nt = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_in     = 0;
    constexpr uint32_t cb_scaler = 1;
    constexpr uint32_t cb_max    = 2;
    constexpr uint32_t cb_done   = 5;

    compute_kernel_hw_startup(cb_in, cb_scaler, cb_max);
    cb_wait_front(cb_scaler, 1);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_in, cb_scaler, cb_max);

    uint32_t t0 = 0;
    while (t0 < num_nt) {
        uint32_t blk = num_nt - t0;
        if (blk > 8u) blk = 8u;
        cb_wait_front(cb_in, t0 + blk);
        tile_regs_acquire();
        for (uint32_t i = 0; i < blk; ++i) {
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_in, cb_scaler, t0 + i, 0, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_max, blk);
        for (uint32_t i = 0; i < blk; ++i) {
            pack_tile(i, cb_max);
        }
        tile_regs_release();
        cb_push_back(cb_max, blk);
        t0 += blk;
    }

    reduce_uninit();

    // Wait for NCRISC + BRISC to finish reading cb_in before popping
    cb_wait_front(cb_done, 1);
    cb_pop_front(cb_done, 1);
    cb_pop_front(cb_in, num_nt);
    cb_pop_front(cb_scaler, 1);
}

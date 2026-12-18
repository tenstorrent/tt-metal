// SPDX-License-Identifier: Apache-2.0
// Per-chip top-32 (sampler_fast.LocalTopK), compute: the row maxima of every logits tile (reduce MAX over the 32
// columns; bf16 max is exact), one output tile per input tile (column 0 = the 32 row maxima) into CB 2.
// Common args: n (tiles of this core, a multiple of 8).
#include "api/debug/kernel_profiler.hpp"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/reduce.h"
#include "api/compute/pack.h"
#include "api/compute/compute_kernel_hw_startup.h"

void kernel_main() {
    const uint32_t n = get_common_arg_val<uint32_t>(0);
    constexpr uint32_t CB_IN = 0, CB_S = 1, CB_OUT = 2;
    compute_kernel_hw_startup(CB_IN, CB_S, CB_OUT);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_IN, CB_S, CB_OUT);
    cb_wait_front(CB_S, 1);
    DeviceZoneScopedN("TK-REDUCE");
    for (uint32_t b = 0; b < n; b += 8) {
        cb_wait_front(CB_IN, 8);
        cb_reserve_back(CB_OUT, 8);
        tile_regs_acquire();
        for (uint32_t j = 0; j < 8; ++j) {
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_IN, CB_S, j, 0, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < 8; ++j) {
            pack_tile<true>(j, CB_OUT, j);
        }
        tile_regs_release();
        cb_pop_front(CB_IN, 8);
        cb_push_back(CB_OUT, 8);
    }
    reduce_uninit();
}

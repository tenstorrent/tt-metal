// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC statistics, finish (mhc_stats.py): per row tile, the NQ chunks' partial tiles summed in chunk order (fp32
// unpack-to-dest copies, fp32 SFPU adds; dest slot i = partial i: 0 = sum-of-squares lanes, 1..WT = projection);
// then slot 0's 32 lanes folded pairwise as compute_sumsq.cpp (column 0 = the row's sum of squares).
// Dest: full sync (8 fp32 tiles): 0..WT accumulators, SCR = WT + 1 scratch.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "fold_lanes.hpp"
#include "work_split.hpp"

namespace {
constexpr uint32_t CB_P = get_compile_time_arg_val(0);
constexpr uint32_t CB_OUT = get_compile_time_arg_val(1);
constexpr uint32_t NQ = get_compile_time_arg_val(2);
constexpr uint32_t U = get_compile_time_arg_val(3);
}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_P, CB_OUT);
    const uint32_t count = core_work().count;

    CircularBuffer cbo(CB_OUT);
    for (uint32_t t = 0; t < count; ++t) {
        tile_regs_acquire();
        sum_partials<CB_P, NQ, U>();
        tile_regs_commit();
        tile_regs_wait();
        cbo.reserve_back(U);
        for (uint32_t i = 0; i < U; ++i) {
            pack_tile<true>(i, CB_OUT, i);
        }
        cbo.push_back(U);
        tile_regs_release();
    }
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// LLK 1.0 row-sum test kernel for the compare harness (pattern "reduce_row").
// in0 = c_0 streams one row of Wt tiles per step, in1 = c_1 holds one scaler tile (preloaded), out = c_16 gets one
// tile per row with the row sums in column 0. Runtime args: [Ht, Wt].

#include <cstdint>

#include "api/compute/reduce.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t Ht = get_arg_val<uint32_t>(0);
    const uint32_t Wt = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_in = 0;
    constexpr uint32_t cb_scaler = 1;
    constexpr uint32_t cb_out = 16;
    DataflowBuffer in(cb_in);
    DataflowBuffer scaler(cb_scaler);
    DataflowBuffer out(cb_out);

    // REDUCE_ROW SUM runs as a matmul with the scaler in SrcA and the data in SrcB.
    compute_kernel_hw_startup(cb_scaler, cb_in, cb_out);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_in, cb_scaler, cb_out);

    scaler.wait_front(1);
    for (uint32_t h = 0; h < Ht; ++h) {
        in.wait_front(Wt);
        tile_regs_acquire();
        for (uint32_t w = 0; w < Wt; ++w) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_in, cb_scaler, w, 0, 0);
        }
        tile_regs_commit();
        out.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        out.push_back(1);
        in.pop_front(Wt);
    }
    reduce_uninit();
}

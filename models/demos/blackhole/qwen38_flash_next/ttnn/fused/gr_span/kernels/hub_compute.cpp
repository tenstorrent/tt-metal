// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_span hub, compute: row i of the stats tiles is one worker's sums of x^2, element (r x BRANCHES + b); the column
// sums over the 80 workers of the mesh / 2560 + eps, then rsqrt, as row 0 of one fp32 tile.
// Compile-time args: 0 1 / hidden size, 1 epsilon (float bits).

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/dataflow/dataflow_buffer.h"
#include "gr_span.h"

using namespace gr_span;

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_ONES, CB_STATS, CB_RECIP_OUT);
    matmul_block_init(CB_ONES, CB_STATS, 0, 1, 1, 1);
    cb_wait_front(CB_ONES, 2);
    cb_wait_front(CB_STATS, DEVICES);
    tile_regs_acquire();
    for (uint32_t q = 0; q < DEVICES; ++q) {
        matmul_block(CB_ONES, CB_STATS, q == 0 ? 0 : 1, q, 0, 0, 1, 1, 1);
    }
    binop_with_scalar_tile_init();
    // row 0 only: two four-row steps (even and odd columns) of the upper faces
    mul_unary_tile<DST_ACCUM_MODE, 2>(0, get_compile_time_arg_val(0), VectorMode::R);
    add_unary_tile<DST_ACCUM_MODE, 2>(0, get_compile_time_arg_val(1), VectorMode::R);
    rsqrt_tile_init();
    rsqrt_tile<RsqrtMode::Default, DST_ACCUM_MODE, 2>(0, VectorMode::R);
    tile_regs_commit();
    cb_reserve_back(CB_RECIP_OUT, 1);
    tile_regs_wait();
    pack_tile(0, CB_RECIP_OUT);
    tile_regs_release();
    cb_push_back(CB_RECIP_OUT, 1);
    cb_pop_front(CB_ONES, 2);
    cb_pop_front(CB_STATS, DEVICES);
}

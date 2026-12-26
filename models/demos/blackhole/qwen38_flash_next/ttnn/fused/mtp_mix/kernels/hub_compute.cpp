// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// mtp_mix hub, compute: the column sums of the workers' rows (this device's sums of squares), then of the devices'
// rows: scale = rsqrt(sum / width + eps), the hidden's in tile 0 and the embedding's in tile 1. Compile-time args: 0 1
// / hidden width, 1 1 / embedding width, 2 epsilon (float bits).

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/dataflow/dataflow_buffer.h"
#include "mtp_mix.h"

using namespace mtp_mix;

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_ONES, CB_STATS, CB_LOCAL);
    matmul_block_init(CB_ONES, CB_STATS, 0, 1, 1, 1);
    cb_wait_front(CB_ONES, 2);
    cb_wait_front(CB_STATS, 1);
    tile_regs_acquire();
    matmul_block(CB_ONES, CB_STATS, 0, 0, 0, 0, 1, 1, 1);
    tile_regs_commit();
    cb_reserve_back(CB_LOCAL, 1);
    tile_regs_wait();
    pack_tile(0, CB_LOCAL);
    tile_regs_release();
    cb_push_back(CB_LOCAL, 1);
    cb_pop_front(CB_STATS, 1);

    cb_wait_front(CB_TOTALS, 2);
    tile_regs_acquire();
    matmul_block(CB_ONES, CB_TOTALS, 1, 0, 0, 0, 1, 1, 1);
    matmul_block(CB_ONES, CB_TOTALS, 1, 1, 1, 0, 1, 1, 1);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, get_compile_time_arg_val(0));
    mul_unary_tile(1, get_compile_time_arg_val(1));
    add_unary_tile(0, get_compile_time_arg_val(2));
    add_unary_tile(1, get_compile_time_arg_val(2));
    rsqrt_tile_init();
    rsqrt_tile(0);
    rsqrt_tile(1);
    tile_regs_commit();
    cb_reserve_back(CB_RECIP, 2);
    tile_regs_wait();
    pack_tile(0, CB_RECIP);
    pack_tile(1, CB_RECIP);
    tile_regs_release();
    cb_push_back(CB_RECIP, 2);
    cb_pop_front(CB_TOTALS, 2);
    cb_pop_front(CB_ONES, 2);
}

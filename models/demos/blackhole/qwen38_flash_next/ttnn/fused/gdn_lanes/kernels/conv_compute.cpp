// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gdn_lanes convolution, compute (HiFi4, fp32 dest): silu(bf16(sum over slots of slot * tap)), the taps broadcast row
// 0.
#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t CB_P = 0, CB_S = 1, CB_T = 2, CB_SUM = 16, CB_OUT = 17;
    compute_kernel_hw_startup(CB_S, CB_T, CB_SUM);
    cb_wait_front(CB_P, 1);
    cb_wait_front(CB_S, 3);
    cb_wait_front(CB_T, 4);
    tile_regs_acquire();
    mul_bcast_rows_init(CB_S, CB_T);
    for (uint32_t i = 0; i < 3; ++i) {
        mul_tiles_bcast_rows(CB_S, CB_T, i, i, 0);
    }
    mul_bcast_rows_init(CB_P, CB_T);
    mul_tiles_bcast_rows(CB_P, CB_T, 0, 3, 0);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(CB_SUM, 1);
    pack_tile(0, CB_SUM);
    cb_push_back(CB_SUM, 1);
    tile_regs_release();
    cb_wait_front(CB_SUM, 1);
    tile_regs_acquire();
    copy_init(CB_SUM);
    copy_tile(CB_SUM, 0, 0);
    silu_tile_init();
    silu_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(CB_OUT, 1);
    pack_tile(0, CB_OUT);
    cb_push_back(CB_OUT, 1);
    tile_regs_release();
}

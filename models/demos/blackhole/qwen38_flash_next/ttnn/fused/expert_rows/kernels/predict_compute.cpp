// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// predict.h, compute: the rows' logits of each of this core's router columns.  Runtime args: 0 core.
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "predict.h"

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_X, CB_RW, CB_LOG);
    matmul_block_init(CB_X, CB_RW, 0, 1, 1, 1);
    cb_wait_front(CB_X, K_TILES);
    for (uint32_t c = get_arg_val<uint32_t>(0); c < COLUMNS; c += PREDICT_CORES) {
        cb_wait_front(CB_RW, K_TILES);
        tile_regs_acquire();
        matmul_block_k(CB_X, CB_RW, 0, 0, 0, 0, 1, 1, 1, K_TILES, 1, 1);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(CB_LOG, 1);
        pack_tile(0, CB_LOG);
        tile_regs_release();
        cb_push_back(CB_LOG, 1);
        cb_pop_front(CB_RW, K_TILES);
    }
}

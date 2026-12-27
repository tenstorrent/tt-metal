// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// expert_rows scan core, compute (HiFi4, fp32 dest): the column's four K quarters summed in K order; on the leader the
// softmax over every row's ten logits.  Compile-time args: 0 rows.  Runtime args: 0 scan core index.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/cb_api.h"
#include "expert_rows.h"
#include "softmax_rows.h"

void kernel_main() {
    compute_kernel_hw_startup(CB_KSUM, CB_KSUM, CB_LOG);
    copy_init(CB_KSUM);
    cb_wait_front(CB_KSUM, K_QUARTERS);
    tile_regs_acquire();
    for (uint32_t q = 0; q < K_QUARTERS; ++q) {
        copy_tile(CB_KSUM, q, q);
    }
    add_binary_tile_init();
    for (uint32_t q = 1; q < K_QUARTERS; ++q) {
        add_binary_tile(0, q, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(CB_LOG, 1);
    pack_tile(0, CB_LOG);
    tile_regs_release();
    cb_push_back(CB_LOG, 1);
    if (get_arg_val<uint32_t>(0) == 0) {
        constexpr uint32_t rows = get_compile_time_arg_val(0);
        softmax_rows_init();
        cb_wait_front(CB_TOP, 1);
        cb_wait_front(CB_SHIFT, 1);
        tile_regs_acquire();
        copy_tile(CB_TOP, 0, 0);
        copy_tile(CB_SHIFT, 0, 1);
        softmax_rows<rows>(0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(CB_WTS, 1);
        pack_tile(0, CB_WTS);
        tile_regs_release();
        cb_push_back(CB_WTS, 1);
    }
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"

// Fixed rank order on all chips, one BF16 round after the FP32 sum and residual.
inline void collective_sum(uint32_t core) {
    if (core >= 84) {
        return;
    }
    cb_wait_front(34, 4);
    cb_wait_front(35, 1);
    tile_regs_acquire();
    copy_init(34);
    copy_tile(34, 0, 0);
    add_binary_tile_init();
    for (uint32_t i = 1; i < 4; ++i) {
        copy_tile(34, i, 1);
        add_binary_tile(0, 1, 0);
    }
    copy_tile(35, 0, 1);
    add_binary_tile(0, 1, 0);
    tile_regs_commit();
    cb_reserve_back(6, 1);
    tile_regs_wait();
    pack_reconfig_data_format(6);
    pack_tile(0, 6);
    cb_push_back(6, 1);
    tile_regs_release();
    cb_pop_front(35, 1);
    cb_pop_front(34, 4);
}

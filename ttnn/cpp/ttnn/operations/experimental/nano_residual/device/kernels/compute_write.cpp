// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_streams = 0;
    constexpr uint32_t cb_update = 1;
    constexpr uint32_t cb_retention = 2;
    constexpr uint32_t cb_write = 3;
    constexpr uint32_t cb_out = 16;
    compute_kernel_hw_startup(cb_streams, cb_retention, cb_out);
    if (num_tiles == 0) {
        return;
    }
    cb_wait_front(cb_retention, 1);
    cb_wait_front(cb_write, 1);
    for (uint32_t tile = 0; tile < num_tiles; ++tile) {
        cb_wait_front(cb_streams, 1);
        cb_wait_front(cb_update, 1);
        cb_reserve_back(cb_out, 1);
        tile_regs_acquire();
        mul_init(cb_streams, cb_retention);
        mul_tiles(cb_streams, cb_retention, 0, 0, 0);
        mul_init(cb_update, cb_write);
        mul_tiles(cb_update, cb_write, 0, 0, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
        cb_pop_front(cb_streams, 1);
        cb_pop_front(cb_update, 1);
    }
}

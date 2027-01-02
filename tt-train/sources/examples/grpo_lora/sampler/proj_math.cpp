// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    matmul_init(0, 1);
    cb_wait_front(0, 64);
    cb_wait_front(1, 64 * 17);
    for (uint32_t n = 0; n < 17; ++n) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < 64; ++k) {
            matmul_tiles(0, 1, k, k * 17 + n, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(16, 1);
        pack_tile(0, 16);
        cb_push_back(16, 1);
        tile_regs_release();
    }
    cb_pop_front(0, 64);
    cb_pop_front(1, 64 * 17);
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Negative: balanced CB credits and DST windows inside a loop (loop-carried).
#include "api/compute/common.h"

void kernel_main() {
    for (uint32_t i = 0; i < 4; ++i) {
        if (i != 0) {
            cb_pop_front(0, 1);
        }
        cb_wait_front(0, 1);
        cb_reserve_back(1, 1);
        cb_push_back(1, 1);
        tile_regs_acquire();
        tile_regs_commit();
        tile_regs_wait();
        tile_regs_release();
    }
}

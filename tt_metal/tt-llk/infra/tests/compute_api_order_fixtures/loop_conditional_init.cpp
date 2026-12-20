// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Regression: a loop-carried conditional init (the same shape as mhc_post_mix's
// cur_r guard and stream_prefill's init_rt/init_ct guard).  One explored path
// initializes inside the loop; a path that skips the guard must not re-report
// missing-init for the operation in the same loop.
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    uint32_t cur_r = 0xFFFFFFFFu;
    for (uint32_t p = 0; p < 4; ++p) {
        const uint32_t r = p / 1;
        if (r != cur_r) {
            copy_init(0);
            cur_r = r;
        }
        copy_tile(0, 0, 0);
    }
}

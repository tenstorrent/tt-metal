// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// lane_ccl reduce-scatter, a summing core, compute (fp32 dest): out[t] = the four ranks' tiles t, rounded once to bf16.
// Runtime args: 0 rank, 1 group.
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/dataflow/circular_buffer.h"
#include "groups.h"

void kernel_main() {
    const uint32_t tiles = group_size(get_arg_val<uint32_t>(1));
    compute_kernel_hw_startup(cb_in, cb_in, cb_out);
    cb_wait_front(cb_in, devices * group_tiles);
    add_init(cb_in, cb_in, true);
    tile_regs_acquire();
    for (uint32_t q = 0; q < devices; q += 2) {
        for (uint32_t t = 0; t < tiles; ++t) {
            add_tiles(cb_in, cb_in, q * group_tiles + t, (q + 1) * group_tiles + t, t);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_out, tiles);
    for (uint32_t t = 0; t < tiles; ++t) {
        pack_tile(t, cb_out);
    }
    tile_regs_release();
    cb_push_back(cb_out, tiles);
    cb_pop_front(cb_in, devices * group_tiles);
}

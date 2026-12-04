// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// key_mask compute (attn role, -PPLX): bf16 tile -> DST -> packed in the mask format (bfp4).
// Runtime args: count

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    constexpr uint32_t i_cb = tt::CBIndex::c_0;
    constexpr uint32_t o_cb = tt::CBIndex::c_16;
    CircularBuffer cb_i(i_cb);
    CircularBuffer cb_o(o_cb);
    compute_kernel_hw_startup(i_cb, o_cb);
    copy_init(i_cb);
    for (uint32_t u = 0; u < count; ++u) {
        cb_i.wait_front(1);
        cb_o.reserve_back(1);
        tile_regs_acquire();
        copy_tile(i_cb, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, o_cb);
        tile_regs_release();
        cb_i.pop_front(1);
        cb_o.push_back(1);
    }
}

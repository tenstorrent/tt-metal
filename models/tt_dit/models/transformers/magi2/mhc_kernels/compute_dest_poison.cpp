// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a35, test only (expert_kernel.poison_dest): fills both dest halves with a NaN (fp32 dest) and releases them
// without clearing, so the next kernel on the core starts with NaN in dest, as after a kernel that leaves dest dirty.

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/fill.h"

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    compute_kernel_hw_startup(cb, cb);
    fill_tile_init();
    for (uint32_t half = 0; half < 2; ++half) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < 4; ++i) {
            fill_tile_bitcast(i, 0x7FC00000u);
        }
        tile_regs_commit();
        tile_regs_wait();
        PACK((_llk_pack_dest_section_done_<DST_SYNC_MODE, DST_ACCUM_MODE, false>()));
    }
}

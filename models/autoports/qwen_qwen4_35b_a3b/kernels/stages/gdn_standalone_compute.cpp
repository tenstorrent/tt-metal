// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/stages/gdn.hpp"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/stages/gdn_standalone_cfg.hpp"

void kernel_main() {
    const uint32_t nb = get_arg_val<uint32_t>(4);
    const uint32_t blk = get_arg_val<uint32_t>(1);
    if (nb == 0) {
        return;
    }
    compute_kernel_hw_startup(GdnStandaloneCfg::CB_VEC, GdnStandaloneCfg::CB_VEC, GdnStandaloneCfg::CB_ST);
    for (uint32_t r = 0; r < GDN_REPS; r++) {
        gdn_compute<GdnStandaloneCfg>(nb, blk);
    }
}

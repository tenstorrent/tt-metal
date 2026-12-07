// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/stages/gdn.hpp"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/stages/gdn_standalone_cfg.hpp"

void kernel_main() {
    const GdnRt a = gdn_standalone_rt();
    for (uint32_t r = 0; r < GDN_REPS; r++) {
        gdn_reader<GdnStandaloneCfg>(a);
    }
}

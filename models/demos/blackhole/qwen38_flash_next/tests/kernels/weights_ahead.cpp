// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The first blocks of a boundary program's weights into gdn_in.WeightAhead's region, as the experts' program leaves them.
// Runtime args: WeightAhead.args, then the number of blocks.
#include "models/demos/blackhole/qwen38_flash_next/ttnn/fused/gdn_in/kernels/weight_ahead.h"

void kernel_main() {
    const uint32_t blocks = get_arg_val<uint32_t>(3);
    uint32_t begun = 0;
    weight_ahead::load(get_arg_val<uint32_t>(1), get_arg_val<uint32_t>(2), get_arg_val<uint32_t>(0), 0, [&]() {
        return begun++ >= blocks;
    });
}

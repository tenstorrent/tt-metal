// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "sdpa_compute.hpp"
#include "api/compute/compute_kernel_hw_startup.h"

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(18, 21, 24);
    unsigned worker = get_arg_val<uint32_t>(0);
    unsigned length = get_arg_val<uint32_t>(2);
    bool full = get_arg_val<uint32_t>(3);
    for (unsigned row = 0; row < length; row += 16) {
        ink::attn::prologue_compute(worker, 16, full, true);
        ink::attn::sdpa_compute(worker, 16, full);
    }
}

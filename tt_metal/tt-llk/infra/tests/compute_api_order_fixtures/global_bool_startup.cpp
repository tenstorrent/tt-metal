// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Regression: the multi-phase startup guard `inline bool g_started = false`
// must fold to the first-call startup path instead of also exploring the
// reconfiguration-only else branch (autoports owner_b_c/owner_c pattern).
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"

namespace guard {

inline bool g_started = false;

ALWI void hw_startup(uint32_t a, uint32_t c) {
    if (!g_started) {
        g_started = true;
        compute_kernel_hw_startup(a, a, c);
    } else {
        reconfig_data_format(a, a);
        pack_reconfig_data_format(c);
    }
}

}  // namespace guard

void kernel_main() {
    guard::hw_startup(0, 16);
    pack_tile(0, 16);
}

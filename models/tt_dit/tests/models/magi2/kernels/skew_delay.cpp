// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Test only: spins DELAY_CYCLES (compile-time arg 0) on one core, so a device starts its next op that much later
// than its peers (test_add_norm_soak's skew).

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t DELAY_CYCLES = get_compile_time_arg_val(0);
    if constexpr (DELAY_CYCLES > 0) {
        riscv_wait(DELAY_CYCLES);
    }
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// The output CB is backed by the resident output shard: wait for the block and release it.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t n = get_compile_time_arg_val(1);
    constexpr uint32_t iters = get_compile_time_arg_val(2);
    for (uint32_t it = 0; it < iters; ++it) {
        cb_wait_front(cb_out, n);
        cb_pop_front(cb_out, n);
    }
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The gather engine's pacing (engine_common.hpp): one core on the compute side writes the control word
// (gen << 2 | state) into every engine core of its chip, in queue order after the compute step before it.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    // [value, ctl, n, (x, y) x n] (virtual coordinates)
    const uint32_t v = get_arg_val<uint32_t>(0);
    const uint32_t ctl = get_arg_val<uint32_t>(1);
    const uint32_t n = get_arg_val<uint32_t>(2);
    for (uint32_t i = 0; i < n; ++i) {
        noc_inline_dw_write(get_noc_addr(get_arg_val<uint32_t>(3 + 2 * i), get_arg_val<uint32_t>(4 + 2 * i), ctl), v);
    }
    noc_async_write_barrier();
}

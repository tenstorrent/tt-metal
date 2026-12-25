// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// join_rows, writer: per unit u = (t, c) the F output tiles (row t, columns c + f * Kt).
// CTAs: Kt, F, TensorAccessorArgs y. RTAs: units, first unit, y addr

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0), F = get_compile_time_arg_val(1);
    constexpr auto args = TensorAccessorArgs<2>();
    constexpr uint32_t cb = 16;
    const uint32_t count = get_arg_val<uint32_t>(0), start = get_arg_val<uint32_t>(1);
    const auto y = TensorAccessor(args, get_arg_val<uint32_t>(2));
    const uint32_t bytes = get_tile_size(cb);
    for (uint32_t u = start; u < start + count; ++u) {
        cb_wait_front(cb, F);
        const uint32_t p = get_read_ptr(cb), t = u / Kt, c = u % Kt;
        for (uint32_t f = 0; f < F; ++f) {
            noc_async_write(p + f * bytes, y.get_noc_addr((t * F + f) * Kt + c), bytes);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb, F);
    }
    noc_async_write_barrier();
}

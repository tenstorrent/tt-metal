// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// join_rows, reader: per unit u the F tiles (rows F * t .. F * t + F - 1, column c) with t = u / Kt, c = u % Kt, t counted over all inputs.
// CTAs: Kt, F, TensorAccessorArgs of an input. RTAs: units, first unit, then per input: address, end of its t

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0), F = get_compile_time_arg_val(1);
    constexpr auto args = TensorAccessorArgs<2>();
    constexpr uint32_t cb = 0;
    const uint32_t count = get_arg_val<uint32_t>(0), start = get_arg_val<uint32_t>(1);
    uint32_t input = 2, base = 0;  // the arguments of the input, its first t
    const uint32_t bytes = get_tile_size(cb);
    for (uint32_t u = start; u < start + count; ++u) {
        cb_reserve_back(cb, F);
        const uint32_t p = get_write_ptr(cb), t = u / Kt, c = u % Kt;
        while (t >= get_arg_val<uint32_t>(input + 1)) {
            base = get_arg_val<uint32_t>(input + 1);
            input += 2;
        }
        const auto x = TensorAccessor(args, get_arg_val<uint32_t>(input));
        for (uint32_t f = 0; f < F; ++f) {
            noc_async_read(x.get_noc_addr(((t - base) * F + f) * Kt + c), p + f * bytes, bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb, F);
    }
}

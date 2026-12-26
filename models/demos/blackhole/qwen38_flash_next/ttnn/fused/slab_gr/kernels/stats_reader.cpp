// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// GR stats: per unit (branch b, row tile t) the residual's hidden tiles.
#include "streams.h"
void kernel_main() {
    const uint32_t residual_addr = get_arg_val<uint32_t>(0), first = get_arg_val<uint32_t>(1),
                   count = get_arg_val<uint32_t>(2);
    constexpr uint32_t hidden = get_named_compile_time_arg_val("hidden");
    constexpr auto residual_args = TensorAccessorArgs<0>();
    const auto residual = TensorAccessor(residual_args, residual_addr);
    constexpr uint32_t cb = 0;
    const uint32_t bytes = get_tile_size(cb);
    for (uint32_t u = first; u < first + count; ++u) {
        cb_reserve_back(cb, hidden);
        read_pages(residual, u * hidden, hidden, get_write_ptr(cb), bytes);
        noc_async_read_barrier();
        cb_push_back(cb, hidden);
    }
}

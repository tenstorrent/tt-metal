// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// GR norm, writer: the unit's tiles into the flat [row tile, (branch, hidden)] rows the down projection reads.
#include "streams.h"
void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0), first = get_arg_val<uint32_t>(1),
                   count = get_arg_val<uint32_t>(2);
    constexpr uint32_t hidden = get_named_compile_time_arg_val("hidden"),
                       block = get_named_compile_time_arg_val("block"),
                       tile_rows = get_named_compile_time_arg_val("tile_rows"),
                       branches = get_named_compile_time_arg_val("branches");
    constexpr uint32_t blocks = hidden / block;
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, out_addr);
    for (uint32_t u = first; u < first + count; ++u) {
        const uint32_t q = u % blocks, bt = u / blocks, b = bt / tile_rows, t = bt % tile_rows;
        write_front(out, 16, t * branches * hidden + b * hidden + q * block, block);
    }
    noc_async_write_barrier();
}

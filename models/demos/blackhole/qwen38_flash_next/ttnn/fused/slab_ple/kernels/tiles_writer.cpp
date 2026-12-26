// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Writer: `run` tiles per unit, in unit order.
#include "ple_common.h"
void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0), first = get_arg_val<uint32_t>(1),
                   end = get_arg_val<uint32_t>(2);
    constexpr uint32_t run = get_named_compile_time_arg_val("run"), cb = 16;
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, out_addr);
    for (uint32_t i = first * run; i < end * run; ++i) {
        cb_wait_front(cb, 1);
        noc_async_write(get_read_ptr(cb), out.get_noc_addr(i), get_tile_size(cb));
        noc_async_writes_flushed();
        cb_pop_front(cb, 1);
    }
    noc_async_write_barrier();
}

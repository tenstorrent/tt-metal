// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// GR up, reader: the devices' partial tiles of the row tiles whose low rank this member forms.
#include "slices.h"
void kernel_main() {
    const uint32_t partial_addr = get_arg_val<uint32_t>(0), first = get_arg_val<uint32_t>(1),
                   count = get_arg_val<uint32_t>(2), self = get_arg_val<uint32_t>(3);
    constexpr uint32_t tile_rows = get_named_compile_time_arg_val("tile_rows"),
                       devices = get_named_compile_time_arg_val("devices"),
                       rank = get_named_compile_time_arg_val("rank"), columns = rank + 1,
                       members = get_named_compile_time_arg_val("members");
    constexpr uint32_t cb_partial = 0;
    constexpr auto partial_args = TensorAccessorArgs<0>();
    const auto partial = TensorAccessor(partial_args, partial_addr);
    const uint32_t bytes = get_tile_size(cb_partial);
    for (uint32_t r = self; r < count; r += members) {
        cb_reserve_back(cb_partial, devices * columns);
        uint32_t l1 = get_write_ptr(cb_partial);
        for (uint32_t c = 0; c < columns; ++c) {
            l1 = read_pages(partial, (first + r) * columns + c, devices, l1, bytes, tile_rows * columns);
        }
        noc_async_read_barrier();
        cb_push_back(cb_partial, devices * columns);
    }
}

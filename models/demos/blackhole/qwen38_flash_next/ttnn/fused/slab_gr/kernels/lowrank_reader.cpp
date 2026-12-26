// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// GR low rank: unit u = (row tile t, column c): the devices' partial tiles of that column.
#include "streams.h"
void kernel_main() {
    const uint32_t partial_addr = get_arg_val<uint32_t>(0), first = get_arg_val<uint32_t>(1),
                   count = get_arg_val<uint32_t>(2);
    constexpr uint32_t width = get_named_compile_time_arg_val("width"), used = get_named_compile_time_arg_val("used"),
                       tile_rows = get_named_compile_time_arg_val("tile_rows"),
                       devices = get_named_compile_time_arg_val("devices");
    constexpr auto partial_args = TensorAccessorArgs<0>();
    const auto partial = TensorAccessor(partial_args, partial_addr);
    const uint32_t bytes = get_tile_size(0);
    for (uint32_t u = first; u < first + count; ++u) {
        cb_reserve_back(0, devices);
        read_pages(partial, u / used * width + u % used, devices, get_write_ptr(0), bytes, tile_rows * width);
        noc_async_read_barrier();
        cb_push_back(0, devices);
    }
}

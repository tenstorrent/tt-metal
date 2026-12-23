// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

// Copies a page of the source buffer to `landing` in this core's L1, and from there to a page of the destination.
//
// Compile-time args: the source's TensorAccessorArgs, then the destination's.
// Runtime args: [source address, source page, landing, destination address, destination page].
void kernel_main() {
    constexpr auto source_args = TensorAccessorArgs<0>();
    constexpr auto destination_args = TensorAccessorArgs<source_args.next_compile_time_args_offset()>();
    const auto source = TensorAccessor(source_args, get_arg_val<uint32_t>(0));
    const uint32_t source_page = get_arg_val<uint32_t>(1);
    const uint32_t landing = get_arg_val<uint32_t>(2);
    const auto destination = TensorAccessor(destination_args, get_arg_val<uint32_t>(3));
    const uint32_t destination_page = get_arg_val<uint32_t>(4);

    noc_async_read_page(source_page, source, landing);
    noc_async_read_barrier();
    noc_async_write_page(destination_page, destination, landing);
    noc_async_write_barrier();
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Writer of a run of consecutive tiles, `block` per unit.
#include "streams.h"
void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0), first = get_arg_val<uint32_t>(1),
                   count = get_arg_val<uint32_t>(2);
    constexpr uint32_t block = get_named_compile_time_arg_val("block");
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, out_addr);
    for (uint32_t u = first; u < first + count; ++u) {
        write_front(out, 16, u * block, block);
    }
    noc_async_write_barrier();
}

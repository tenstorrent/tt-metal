// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "../kernels/stream.hpp"

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0>();
    constexpr auto result = TensorAccessorArgs<args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(args, get_arg_val<uint32_t>(0));
    const auto y = TensorAccessor(result, get_arg_val<uint32_t>(1));
    const uint32_t i = get_arg_val<uint32_t>(2);
    ink::stream<0, 1, 1>(x, 2 * i);
    ink::stream<1, 1, 1>(x, 2 * i + 1);
    const Noc noc;
    DataflowBuffer out(16);
    out.wait_front(2);
    for (unsigned t = 0; t < 2; t++) {
        noc.async_write(out, y, 4096, {.offset_bytes = t * 4096}, {.page_id = 2 * i + t});
    }
    noc.async_write_barrier();
    out.pop_front(2);
}

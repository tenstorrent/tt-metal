// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "../kernels/stream.hpp"

void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(a, get_arg_val<uint32_t>(0));
    const auto weights = TensorAccessor(b, get_arg_val<uint32_t>(1));
    const auto out = TensorAccessor(c, get_arg_val<uint32_t>(2));
    const uint32_t worker = get_arg_val<uint32_t>(3);
    ink::stream<0, 72, 8>(x, 0);
    ink::stream<1, 72, 8>(weights, 72 * worker);
    const Noc noc;
    DataflowBuffer result(16);
    result.wait_front(1);
    noc.async_write(result, out, 4096, {}, {.page_id = worker});
    noc.async_write_barrier();
    result.pop_front(1);
}

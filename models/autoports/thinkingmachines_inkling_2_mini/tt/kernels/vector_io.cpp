// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "stream.hpp"

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0>();
    const auto x = TensorAccessor(args, get_arg_val<uint32_t>(0));
    const auto y = TensorAccessor(args, get_arg_val<uint32_t>(1));
    const uint32_t i = get_arg_val<uint32_t>(2);
    DataflowBuffer src(0), out(16);
    const Noc noc;
    src.reserve_back(1);
    noc.async_read(x, src, 4096, {.page_id = i}, {});
    noc.async_read_barrier();
    src.push_back(1);
    out.wait_front(1);
    noc.async_write(out, y, 4096, {}, {.page_id = i});
    noc.async_write_barrier();
    out.pop_front(1);
}

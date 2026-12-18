// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "stream.hpp"
void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0>();
    const auto x = TensorAccessor(args, get_arg_val<uint32_t>(0));
    const auto y = TensorAccessor(args, get_arg_val<uint32_t>(1));
    const uint32_t i = get_arg_val<uint32_t>(2);
    const uint32_t blocks = get_arg_val<uint32_t>(3);
    DataflowBuffer src(6), out(7);
    const Noc noc;
    src.reserve_back(7);
    for (unsigned j = 0; j < 7; ++j) {
        if (j < blocks || j >= 5) {
            noc.async_read(x, src, 9216, {.page_id = i * 7 + j}, {.offset_bytes = j * 9216});
        }
    }
    noc.async_read_barrier();
    src.push_back(7);
    out.wait_front(1);
    noc.async_write(out, y, 9216, {}, {.page_id = i});
    noc.async_write_barrier();
    out.pop_front(1);
}

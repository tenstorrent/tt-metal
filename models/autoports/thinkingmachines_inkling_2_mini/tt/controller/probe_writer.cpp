// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "dm.hpp"
void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0>();
    const auto states = TensorAccessor(args, get_arg_val<uint32_t>(4));
    const auto params = TensorAccessor(args, get_arg_val<uint32_t>(5));
    const auto dst = TensorAccessor(args, get_arg_val<uint32_t>(6));
    const uint32_t i = get_arg_val<uint32_t>(0), rows = get_arg_val<uint32_t>(1);
    ink::control::writer(i % 24, rows, get_arg_val<uint32_t>(2), get_arg_val<uint32_t>(3), {7}, states, params);
    if (i % 24 < rows) {
        DataflowBuffer result(7);
        result.wait_front(3);
        const Noc noc;
        noc.async_write(result, dst, 9216, {}, {.page_id = (i / 24) * rows + i % 24});
        noc.async_write_barrier();
        result.pop_front(3);
    }
}

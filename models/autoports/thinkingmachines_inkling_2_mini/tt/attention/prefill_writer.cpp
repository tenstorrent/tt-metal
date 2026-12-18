// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "sdpa_dm.hpp"

void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    const auto raw = TensorAccessor(a, get_arg_val<uint32_t>(4));
    const auto kv = TensorAccessor(b, get_arg_val<uint32_t>(5));
    const auto y = TensorAccessor(c, get_arg_val<uint32_t>(6));
    unsigned worker = get_arg_val<uint32_t>(0);
    unsigned length = get_arg_val<uint32_t>(2);
    for (unsigned row = 0; row < length; row += 16) {
        ink::attn::Grid grid{worker, 7, 0, 1, 5 * (row / 16), row + 16 >= length};
        ink::attn::prologue_write(grid, 16, raw, kv, true);
        ink::attn::sdpa_write(grid);
        DataflowBuffer out(3);
        out.wait_front(24);
        if (worker < 24) {
            unsigned tile = (row / 32) * 24 + worker;
            auto base = out.get_read_ptr() + worker * 2048;
            noc_async_write(base, y.get_noc_addr(tile, (row % 32) * 64), 1024);
            if ((row % 32) == 0 && row + 16 >= length) {
                noc_async_write(base + 1024, y.get_noc_addr(tile, 1024), 1024);
            }
            noc_async_write_barrier();
        }
        out.pop_front(24);
    }
}

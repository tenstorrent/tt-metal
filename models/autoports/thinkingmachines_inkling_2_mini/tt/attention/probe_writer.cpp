// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "prologue_dm.hpp"

void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    const auto raw = TensorAccessor(a, get_arg_val<uint32_t>(3));
    const auto kv = TensorAccessor(b, get_arg_val<uint32_t>(4));
    const auto output = TensorAccessor(c, get_arg_val<uint32_t>(5));
    unsigned worker = get_arg_val<uint32_t>(0);
    unsigned batch = get_arg_val<uint32_t>(1);
    ink::attn::Grid grid{worker, 6, 0};
    ink::attn::prologue_write(grid, batch, raw, kv);
    if (worker < 22) {
        auto addr = DataflowBuffer(ink::attn::result_cb).get_read_ptr();
        for (unsigned i = 0; i < batch; ++i) {
            noc_async_write(addr + i * 256, output.get_noc_addr(worker * batch + i), 256);
        }
        noc_async_write_barrier();
    }
    ink::attn::release_prologue(worker);
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "sdpa_dm.hpp"

void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    constexpr auto d = TensorAccessorArgs<c.next_compile_time_args_offset()>();
    constexpr auto e = TensorAccessorArgs<d.next_compile_time_args_offset()>();
    constexpr auto f = TensorAccessorArgs<e.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(a, get_arg_val<uint32_t>(4));
    const auto coeff = TensorAccessor(b, get_arg_val<uint32_t>(5));
    const auto raw = TensorAccessor(c, get_arg_val<uint32_t>(6));
    const auto pages = TensorAccessor(d, get_arg_val<uint32_t>(7));
    const auto kv = TensorAccessor(e, get_arg_val<uint32_t>(8));
    const auto profiles = TensorAccessor(f, get_arg_val<uint32_t>(9));
    unsigned worker = get_arg_val<uint32_t>(0);
    unsigned start = get_arg_val<uint32_t>(1);
    unsigned length = get_arg_val<uint32_t>(2);
    bool full = get_arg_val<uint32_t>(3);
    for (unsigned row = 0; row < length; row += 16) {
        if (worker < 70) {
            DataflowBuffer cb(16);
            cb.reserve_back(1);
            // The first and second halves of a tile contain rows 0:16 and 16:32.
            noc_async_read(x.get_noc_addr((row / 32) * 70 + worker, (row % 32) * 128), cb.get_write_ptr(), 2048);
            noc_async_read_barrier();
            cb.push_back(1);
        }
        ink::attn::Grid grid{worker, 10, 0, 1, 5 * (row / 16), row + 16 >= length};
        ink::attn::ChunkPositions pos{start + row, length - row};
        ink::attn::prologue_read(grid, 16, full, coeff, raw, pos, pages, true);
        ink::attn::sdpa_read(grid, 16, full, pos, pages, kv, profiles, true);
    }
}

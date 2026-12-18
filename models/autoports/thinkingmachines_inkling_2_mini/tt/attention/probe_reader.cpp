// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "sdpa_dm.hpp"

void kernel_main() {
#ifdef INKLING_CHUNK
    constexpr bool contiguous = true;
#else
    constexpr bool contiguous = false;
#endif
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    constexpr auto d = TensorAccessorArgs<c.next_compile_time_args_offset()>();
    constexpr auto e = TensorAccessorArgs<d.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(a, get_arg_val<uint32_t>(3));
    const auto coeff = TensorAccessor(b, get_arg_val<uint32_t>(4));
    const auto raw = TensorAccessor(c, get_arg_val<uint32_t>(5));
    const auto pos = TensorAccessor(d, get_arg_val<uint32_t>(6));
    const auto pages = TensorAccessor(e, get_arg_val<uint32_t>(7));
    unsigned worker = get_arg_val<uint32_t>(0);
    if (worker < 70) {
        DataflowBuffer cb(16);
        cb.reserve_back(1);
        noc_async_read(x.get_noc_addr(worker), cb.get_write_ptr(), 4096);
        noc_async_read_barrier();
        cb.push_back(1);
    }
    constexpr auto f = TensorAccessorArgs<e.next_compile_time_args_offset()>();
    constexpr auto g = TensorAccessorArgs<f.next_compile_time_args_offset()>();
    const auto kv = TensorAccessor(f, get_arg_val<uint32_t>(8));
    const auto profiles = TensorAccessor(g, get_arg_val<uint32_t>(9));
    ink::attn::Grid grid{worker, 10, 0};
    ink::attn::prologue_read(
        grid, get_arg_val<uint32_t>(1), get_arg_val<uint32_t>(2), coeff, raw, pos, pages, contiguous);
#ifdef INKLING_SDPA
    ink::attn::sdpa_read(
        grid, get_arg_val<uint32_t>(1), get_arg_val<uint32_t>(2), pos, pages, kv, profiles, contiguous);
#endif
}

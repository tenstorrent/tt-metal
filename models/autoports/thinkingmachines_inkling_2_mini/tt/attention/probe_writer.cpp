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
    const auto raw = TensorAccessor(a, get_arg_val<uint32_t>(3));
    const auto kv = TensorAccessor(b, get_arg_val<uint32_t>(4));
    const auto output = TensorAccessor(c, get_arg_val<uint32_t>(5));
    unsigned worker = get_arg_val<uint32_t>(0);
    unsigned batch = get_arg_val<uint32_t>(1);
    constexpr auto d = TensorAccessorArgs<c.next_compile_time_args_offset()>();
    const auto gated = TensorAccessor(d, get_arg_val<uint32_t>(6));
    ink::attn::Grid grid{worker, 7, 0};
    grid.rectangles = 7 + 72;
    ink::attn::prologue_write(grid, batch, raw, kv, contiguous);
#ifndef INKLING_TIMING
    if (worker < ink::attn::ProloguePlan::count) {
        ink::attn::ProloguePlan plan(worker, batch, contiguous);
        auto addr = DataflowBuffer(ink::attn::result_cb).get_read_ptr();
        for (unsigned i = plan.first; i < plan.last; ++i) {
            noc_async_write(addr + i * 256, output.get_noc_addr(plan.role * batch + i), 256);
        }
        noc_async_write_barrier();
    }
#endif
#ifdef INKLING_SDPA
#ifdef INKLING_DUAL_KV
    ink::attn::sdpa_values(grid, batch, get_arg_val<uint32_t>(2), kv);
#endif
#ifdef INKLING_TEAM_REDUCE
    ink::attn::sdpa_write(grid, batch);
#else
    ink::attn::sdpa_write(grid);
#endif
    DataflowBuffer cb(3);
    cb.wait_front(24);
#ifndef INKLING_TIMING
    for (unsigned i = 0; i < 24; ++i) {
        noc_async_write(cb.get_read_ptr() + i * 2048, gated.get_noc_addr(worker * 24 + i), 2048);
    }
    noc_async_write_barrier();
#endif
    cb.pop_front(24);
#else
    ink::attn::release_prologue(worker);
#endif
}

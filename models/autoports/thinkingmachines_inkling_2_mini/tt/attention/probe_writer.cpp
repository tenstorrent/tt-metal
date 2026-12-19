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
#ifdef INK_ATTN_CLOCKS
    auto timer = []() { return *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); };
    uint32_t before = timer();
#endif
    ink::attn::prologue_write(grid, batch, raw, kv, contiguous);
#ifdef INK_ATTN_CLOCKS
    uint32_t ready = timer();
#endif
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
#ifdef INK_ATTN_CLOCKS
    uint32_t fetched = timer();
#endif
#ifdef INKLING_TEAM_REDUCE
    ink::attn::sdpa_write(grid, batch, get_arg_val<uint32_t>(2));
#else
    ink::attn::sdpa_write(grid);
#endif
#ifdef INK_ATTN_CLOCKS
    uint32_t done = timer();
    DataflowBuffer clock_buffer(29);
    clock_buffer.wait_front(1);
    auto ticks = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(clock_buffer.get_read_ptr());
    ticks[12] = before;
    ticks[13] = ready;
    ticks[14] = fetched;
    ticks[15] = done;
    auto packed = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(clock_buffer.get_read_ptr() + 64);
    for (unsigned i = 0; i < 16; ++i) {
        auto stamp = ticks[i];
        for (unsigned j = 0; j < 4; ++j) {
            packed[i * 4 + j] = 0x3f00 + ((stamp >> (j * 8)) & 255);
        }
    }
    noc_async_write(clock_buffer.get_read_ptr() + 64, output.get_noc_addr(22 * batch + worker), 128);
    noc_async_write_barrier();
    clock_buffer.pop_front(1);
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

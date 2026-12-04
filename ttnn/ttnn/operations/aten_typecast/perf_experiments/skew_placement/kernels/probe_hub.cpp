// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// skew_placement causality probe — HUB side (NCRISC, NoC0), on one core only.
//
// Question: is the per-core kernel-start skew the profiler shows (~460 ns, column-ordered) a real difference in WHEN
// the cores start, or a difference in the cores' wall-clock BASES (a timer offset)?
//
// Method (NTP-style ping-pong, one responder at a time): the hub reads its clock (tA0), writes ping value r+1 into
// the responder's ping semaphore on NoC0, and spins on its own reply semaphore. The responder's BRISC (NoC1) sees the
// ping, reads ITS clock (tB) and writes tB into the hub's reply semaphore on NoC1. The hub reads its clock again
// (tA3). NoC0 routes east-then-south and NoC1 west-then-north, so the ping (hub->resp on NoC0) and the reply
// (resp->hub on NoC1) traverse the same physical hops reversed: the path is symmetric, and the responder's clock
// offset vs the hub's clock is tB - (tA0 + tA3) / 2, with error at most (tA3 - tA0) / 2 (bounded by the RTT).
//
// Raw dataflow (no helper applies: this is a timing probe, not a data path).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {
FORCE_INLINE uint32_t clk() { return *reinterpret_cast<volatile uint32_t tt_reg_ptr*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
}  // namespace

void kernel_main() {
    const uint32_t t_start = clk();

    constexpr uint32_t ping_sem_id = get_compile_time_arg_val(0);
    constexpr uint32_t reply_sem_id = get_compile_time_arg_val(1);
    constexpr uint32_t cb_table = get_compile_time_arg_val(2);
    constexpr uint32_t rounds = get_compile_time_arg_val(3);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(4);
    constexpr auto out_args = TensorAccessorArgs<5>();

    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t table_byte_off = get_arg_val<uint32_t>(1);
    const uint32_t num_resp = get_arg_val<uint32_t>(2);

    volatile tt_l1_ptr uint32_t* reply = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(reply_sem_id));
    const uint32_t ping_addr = get_semaphore(ping_sem_id);
    volatile tt_l1_ptr uint32_t* table = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_table));

    // Header: hub's own start (same clock as every tA).
    table[0] = t_start;
    table[1] = num_resp;
    table[2] = rounds;
    table[3] = 0;
    uint32_t w = 4;
    for (uint32_t i = 0; i < num_resp; ++i) {
        const uint32_t x = get_arg_val<uint32_t>(3 + 2 * i);
        const uint32_t y = get_arg_val<uint32_t>(4 + 2 * i);
        const uint64_t dst = get_noc_addr(x, y, ping_addr, 0);
        for (uint32_t r = 0; r < rounds; ++r) {
            *reply = 0;
            const uint32_t ta0 = clk();
            noc_inline_dw_write(dst, r + 1, 0xF, 0);
            uint32_t tb;
            while ((tb = *reply) == 0) {
                invalidate_l1_cache();
            }
            const uint32_t ta3 = clk();
            table[w + 0] = ta0;
            table[w + 1] = tb;
            table[w + 2] = ta3;
            table[w + 3] = i;
            w += 4;
        }
    }
    noc_async_write_barrier();

    const auto out = TensorAccessor(out_args, out_addr, page_bytes);
    noc_async_write(get_write_ptr(cb_table), out.get_noc_addr(0, table_byte_off), w * sizeof(uint32_t));
    noc_async_write_barrier();
}

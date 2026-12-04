// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// skew_placement causality probe — RESPONDER side (BRISC, NoC1), on every core of the set.
//
// Records the kernel-start wall clock (the same clock and nearly the same instant as the profiler's BRISC-KERNEL
// zone start: both follow wait_for_go_message), then answers `rounds` pings from the hub: on ping r+1 it reads its
// clock and writes it into the hub's reply semaphore over NoC1 (the reversed physical route of the hub's NoC0 ping).
// Finally it writes its start record (one 64 B slot) to the output buffer.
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
    constexpr uint32_t cb_rec = get_compile_time_arg_val(2);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(3);
    constexpr auto out_args = TensorAccessorArgs<4>();

    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t slot_byte_off = get_arg_val<uint32_t>(1);
    const uint32_t rounds = get_arg_val<uint32_t>(2);
    const uint32_t hub_x = get_arg_val<uint32_t>(3);
    const uint32_t hub_y = get_arg_val<uint32_t>(4);
    const uint32_t tag = get_arg_val<uint32_t>(5);

    volatile tt_l1_ptr uint32_t* ping = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(ping_sem_id));
    const uint64_t reply_dst = get_noc_addr(hub_x, hub_y, get_semaphore(reply_sem_id), 1);
    uint32_t first_ping_seen = 0;
    for (uint32_t r = 0; r < rounds; ++r) {
        while (*ping != r + 1) {
            invalidate_l1_cache();
        }
        uint32_t tb = clk();
        if (r == 0) {
            first_ping_seen = tb;
        }
        tb |= 1;  // never 0 (the hub's "no reply yet")
        noc_inline_dw_write(reply_dst, tb, 0xF, 1);
    }

    volatile tt_l1_ptr uint32_t* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_rec));
    rec[0] = t_start;
    rec[1] = tag;
    rec[2] = my_x[0];
    rec[3] = my_y[0];
    rec[4] = first_ping_seen;
    rec[5] = 0xC0FFEE;
    for (uint32_t k = 6; k < 16; ++k) {
        rec[k] = 0;
    }
    noc_async_write_barrier(1);
    const auto out = TensorAccessor(out_args, out_addr, page_bytes);
    noc_async_write(get_write_ptr(cb_rec), out.get_noc_addr(0, slot_byte_off, 1), 64, 1);
    noc_async_write_barrier(1);
}

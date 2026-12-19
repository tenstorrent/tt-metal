// SPDX-License-Identifier: Apache-2.0
// During GDP, each worker consumes one 32-column gate or latent stripe.
// The delay only schedules DRAM bandwidth. The shortcut and output
// dependencies are explicit notifications plus the program boundary.
#include "api/dataflow/dataflow_api.h"

#ifndef NEMO_ROUTED_PRECISION
#define NEMO_ROUTED_PRECISION 0
#endif
constexpr bool is_gate = get_compile_time_arg_val(0) == 1;

void kernel_main() {
#ifdef NEMO_PRIOR_WEIGHTS
    const auto now = []() { return *reinterpret_cast<volatile uint32_t tt_reg_ptr*>(RISCV_DEBUG_REG_WALL_CLOCK_L); };
    const auto start = now();
    const auto bank = get_arg_val<uint32_t>(0);
    const auto slot = get_arg_val<uint32_t>(1);
    const auto src = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(2)) + slot * 96 * 2048;
    const auto delay = get_arg_val<uint32_t>(3);
    cb_reserve_back(1, 96);
    const auto base = get_write_ptr(1);
    while (now() - start < delay) {
    }
    for (uint32_t off = 0; off < 96 * 2048; off += 8192) {
        noc_async_read_one_packet(src + off, base + off, 8192, noc_index, slot);
    }
    noc_async_read_barrier();
    cb_push_back(1, 96);
#else
    const auto bx = get_arg_val<uint32_t>(0);
    const auto by = get_arg_val<uint32_t>(1);
    const auto slot = get_arg_val<uint32_t>(2);
    const auto x = get_arg_val<uint32_t>(3);
    const auto y = get_arg_val<uint32_t>(4);
    const auto leader = get_arg_val<uint32_t>(5);
    constexpr uint32_t chunks = is_gate || (NEMO_ROUTED_PRECISION & 1) ? 192 : 96;
    constexpr uint32_t bytes = is_gate || (NEMO_ROUTED_PRECISION & 2) ? 128 : 64;
    cb_reserve_back(0, chunks);
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);
    noc_async_read(get_noc_addr(bx, by, x), get_write_ptr(0), 64 * chunks);
    noc_async_read_barrier();
    cb_push_back(0, chunks);
    cb_wait_front(16, 1);
    noc_async_write(get_read_ptr(16), get_noc_addr(bx, by, y + bytes * slot), bytes);
    noc_async_write_barrier();
    cb_pop_front(16, 1);
    if constexpr (is_gate) {
        noc_semaphore_inc(get_noc_addr(leader >> 16, leader & 65535, get_semaphore(2)), 1);
        noc_async_atomic_barrier();
    }
#endif
}

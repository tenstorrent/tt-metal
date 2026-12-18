// SPDX-License-Identifier: Apache-2.0
// Combine test writer (BRISC): plays the all-reduce: puts the local chip sum at slot my_slot of cb_chips and the 3
// remote partials at the other slots (chip order), then writes rn (bf16 2 KB) and wall-clock ticks to DRAM.
// out (bf16 tile 2 KB + 64 B ticks, bank 0).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE uint32_t wall() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

void kernel_main() {
    constexpr uint32_t cb_sum = get_compile_time_arg_val(0);
    constexpr uint32_t cb_remote = get_compile_time_arg_val(1);
    constexpr uint32_t cb_chips = get_compile_time_arg_val(2);
    constexpr uint32_t cb_rn = get_compile_time_arg_val(3);
    constexpr uint32_t cb_ts = get_compile_time_arg_val(4);
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t my_slot = get_arg_val<uint32_t>(1);
    constexpr uint32_t T = 4096;
    auto* ts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ts));

    cb_wait_front(cb_sum, 1);
    ts[1] = wall();
    cb_wait_front(cb_remote, 3);
    cb_reserve_back(cb_chips, 4);
    const uint32_t dst = get_write_ptr(cb_chips);
    for (uint32_t c = 0, r = 0; c < 4; ++c) {
        const uint32_t src = c == my_slot ? get_read_ptr(cb_sum) : get_read_ptr(cb_remote) + (r++) * T;
        noc_async_read(get_noc_addr(src), dst + c * T, T);
    }
    noc_async_read_barrier();
    cb_push_back(cb_chips, 4);
    cb_pop_front(cb_sum, 1);
    cb_pop_front(cb_remote, 3);
    ts[2] = wall();
    cb_wait_front(cb_rn, 1);
    ts[3] = wall();
    noc_async_write(get_read_ptr(cb_rn), get_noc_addr_from_bank_id<true>(0, out_addr), 2048);
    noc_async_write(get_write_ptr(cb_ts), get_noc_addr_from_bank_id<true>(0, out_addr + 2048), 64);
    noc_async_write_barrier();
    cb_pop_front(cb_rn, 1);
}

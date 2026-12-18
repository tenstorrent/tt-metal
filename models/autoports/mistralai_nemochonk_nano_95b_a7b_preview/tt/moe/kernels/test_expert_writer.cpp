// SPDX-License-Identifier: Apache-2.0
// Test writer (BRISC): the core's fp32 partial [1, 768] -> row `row` of out [32, 768] (DRAM interleaved, 3072 B pages).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_y = get_compile_time_arg_val(0);
    constexpr uint32_t cb_ts = get_compile_time_arg_val(1);
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t row = get_arg_val<uint32_t>(1);
    constexpr uint32_t row_bytes = 768 * 4;
    auto* ts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ts));
    cb_wait_front(cb_y, 24);
    ts[3] = *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    noc_async_write(get_read_ptr(cb_y), get_noc_addr_from_bank_id<true>(row % 8, out_addr + (row / 8) * row_bytes), row_bytes);
    noc_async_write_barrier();
    ts[4] = *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    // ticks row (row 32 + row of out): t_start, t_prologue_done, t_reads_done, t_compute_done, t_written
    const uint32_t r2 = 32 + row;
    noc_async_write(get_write_ptr(cb_ts), get_noc_addr_from_bank_id<true>(r2 % 8, out_addr + (r2 / 8) * row_bytes), 64);
    noc_async_write_barrier();
    cb_pop_front(cb_y, 24);
}

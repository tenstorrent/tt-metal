// SPDX-License-Identifier: Apache-2.0
// Test writer (BRISC): the core's fp32 partial [1, 768] -> row `row` of out [32, 768] (DRAM interleaved, 3072 B pages).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_y = get_compile_time_arg_val(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t row = get_arg_val<uint32_t>(1);
    constexpr uint32_t row_bytes = 768 * 4;
    cb_wait_front(cb_y, 24);
    noc_async_write(get_read_ptr(cb_y), get_noc_addr_from_bank_id<true>(row % 8, out_addr + (row / 8) * row_bytes), row_bytes);
    noc_async_write_barrier();
    cb_pop_front(cb_y, 24);
}

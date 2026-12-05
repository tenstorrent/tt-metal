// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_squeeze writer (BRISC / NoC1): store_block = the slot's bank-local runs, each one
// coalesced write to the same bank-local offset in the output, then one flush.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "g6_squeeze_schedule.hpp"

void kernel_main() {
    constexpr uint32_t cb_stage = get_compile_time_arg_val(0);
    constexpr uint32_t aligned_page_size = get_compile_time_arg_val(1);
    constexpr uint32_t num_pages = get_compile_time_arg_val(2);
    constexpr uint32_t block_pages = get_compile_time_arg_val(3);
    constexpr uint32_t run_pages = get_compile_time_arg_val(4);
    constexpr auto output_args = TensorAccessorArgs<5>();

    const uint32_t output_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t q_start = get_arg_val<uint32_t>(0);
    const uint32_t q_count = get_arg_val<uint32_t>(1);

    const auto output = TensorAccessor(output_args, output_addr, aligned_page_size);

    g6_squeeze::for_each_block<block_pages>(q_start, q_count, [&](uint32_t q_block, uint32_t n_block) {
        cb_wait_front(cb_stage, block_pages);
        const uint32_t l1_addr = get_read_ptr(cb_stage);
        g6_squeeze::for_each_run<num_pages, NUM_DRAM_BANKS, run_pages>(
            q_block, n_block, [&](uint32_t page_id, uint32_t n, uint32_t slot_off) {
                noc_async_write(
                    l1_addr + slot_off * aligned_page_size, output.get_noc_addr(page_id), n * aligned_page_size);
            });
        noc_async_writes_flushed();
        cb_pop_front(cb_stage, block_pages);
    });
    // BB-03: no write left in flight at exit.
    noc_async_write_barrier();
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_squeeze reader (NCRISC / NoC0): load_block = one coalesced bank-local read of
// n <= block_pages pages into one whole slot of cb_stage.
// Raw dataflow by design (op_design.md → Helpers considered and rejected): the only
// dataflow copy helper is single-packet L1->L1; this is DRAM->L1, multi-packet.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "g6_squeeze_schedule.hpp"

void kernel_main() {
    constexpr uint32_t cb_stage = get_compile_time_arg_val(0);
    constexpr uint32_t aligned_page_size = get_compile_time_arg_val(1);
    constexpr uint32_t num_pages = get_compile_time_arg_val(2);
    constexpr uint32_t block_pages = get_compile_time_arg_val(3);
    constexpr auto input_args = TensorAccessorArgs<4>();

    const uint32_t input_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t q_start = get_arg_val<uint32_t>(0);
    const uint32_t q_count = get_arg_val<uint32_t>(1);

    const auto input = TensorAccessor(input_args, input_addr, aligned_page_size);

    g6_squeeze::for_each_block<num_pages, NUM_DRAM_BANKS, block_pages>(
        q_start, q_count, [&](uint32_t page_id, uint32_t n) {
            cb_reserve_back(cb_stage, block_pages);
            const uint32_t l1_addr = get_write_ptr(cb_stage);
            noc_async_read(input.get_noc_addr(page_id), l1_addr, n * aligned_page_size);
            noc_async_read_barrier();
            cb_push_back(cb_stage, block_pages);
        });
}

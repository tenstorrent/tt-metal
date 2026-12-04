// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Gather path, reader half: streams this core's contiguous range of input pages (tiles, or row-major
// sticks) from the interleaved input (DRAM or L1) into cb_input_pages, block_pages pages per CB
// handshake: one reserve, block_pages reads in flight, one barrier, one push per block.
//
// Raw NoC reads instead of a kernel_lib helper: no dataflow helper streams interleaved pages of an
// arbitrary page size (tile of any dtype, or aligned RM stick) into a CB in blocks.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_input_pages = get_compile_time_arg_val(0);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(1);  // aligned input page = CB slot stride
    constexpr uint32_t block_pages = get_compile_time_arg_val(2);
    constexpr auto input_args = TensorAccessorArgs<3>();

    const uint32_t input_base = get_common_arg_val<uint32_t>(0);
    const uint32_t first_page = get_arg_val<uint32_t>(0);
    const uint32_t num_pages = get_arg_val<uint32_t>(1);

    const auto input = TensorAccessor(input_args, input_base, page_bytes);

    uint32_t page = first_page;
    const uint32_t end_page = first_page + num_pages;
    while (page < end_page) {
        // A ragged last block pushes only the pages it holds; the consumers count the same way.
        const uint32_t pages = (end_page - page < block_pages) ? end_page - page : block_pages;
        cb_reserve_back(cb_input_pages, pages);
        uint32_t slot_addr = get_write_ptr(cb_input_pages);
        for (uint32_t k = 0; k < pages; ++k) {
            noc_async_read(input.get_noc_addr(page + k), slot_addr, page_bytes);
            slot_addr += page_bytes;
        }
        noc_async_read_barrier();
        cb_push_back(cb_input_pages, pages);
        page += pages;
    }
}

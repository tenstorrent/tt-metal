// SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_split reader (NCRISC, NoC0) — block operation `load_block`.
//
// Streams this core's contiguous flat-page range [p_begin, p_begin + num_pages) of x
// into cb_page_stage, block_tiles pages per CB push and per read barrier.
//
// Raw dataflow API: kernel_lib has no "stream interleaved DRAM pages through a CB"
// helper (see op_design.md, "Helpers considered and rejected").
//
// CT args:  [0] cb_page_stage, [1] block_tiles, [2..] TensorAccessorArgs(x)
// Common RT: [0] x base address
// Per-core RT: [0] p_begin, [1] num_pages

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_page_stage = get_compile_time_arg_val(0);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(1);
    constexpr auto x_args = TensorAccessorArgs<2>();

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t p_begin = get_arg_val<uint32_t>(0);
    const uint32_t num_pages = get_arg_val<uint32_t>(1);

    const uint32_t page_size = get_tile_size(cb_page_stage);
    const auto x_accessor = TensorAccessor(x_args, x_addr, page_size);

    uint32_t page = p_begin;
    uint32_t pages_left = num_pages;
    while (pages_left > 0) {
        const uint32_t this_block_pages = pages_left < block_tiles ? pages_left : block_tiles;
        // Nominal CB quantum (block_tiles) so the ring always closes; only the
        // number of NoC transfers shrinks on the ragged last block.
        cb_reserve_back(cb_page_stage, block_tiles);
        uint32_t l1_addr = get_write_ptr(cb_page_stage);
        for (uint32_t n = 0; n < this_block_pages; ++n) {
            noc_async_read_page(page, x_accessor, l1_addr);
            l1_addr += page_size;
            ++page;
        }
        noc_async_read_barrier();
        cb_push_back(cb_page_stage, block_tiles);
        pages_left -= this_block_pages;
    }
}

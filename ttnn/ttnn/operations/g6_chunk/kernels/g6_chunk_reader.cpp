// SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_chunk reader (NCRISC, NoC0) — block operation `load_block`.
//
// Streams this core's contiguous flat-page range [start_page, start_page + core_pages) of x
// into cb_page_stage, block_tiles pages per slot: one reserve, block_extent back-to-back
// page reads, ONE read barrier, one push per block. Every block — including the ragged
// last one — pushes the nominal block_tiles quantum so the CB ring always closes.
//
// Bank stagger (host knob BANK_STAGGER): the walk starts `walk_rot` pages into the range and
// wraps back to start_page at the range end, so concurrent cores start on different DRAM
// banks. walk_rot = 0 is the plain in-order walk. The writer walks the identical order.
//
// Raw dataflow API: kernel_lib has no "stream interleaved DRAM pages through a CB" helper
// (op_design.md, "Helpers considered and rejected").
//
// CT args:     [0] cb_page_stage, [1] block_tiles, [2] page_size (x's aligned page size = CB
//              slot stride; a TILE page or a ROW_MAJOR row/shard-row), [3..] TensorAccessorArgs(x)
// Common RT:   [0] x base address
// Per-core RT: [0] start_page, [1] core_pages, [2] walk_rot (< core_pages, or 0)

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_page_stage = get_compile_time_arg_val(0);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t page_size = get_compile_time_arg_val(2);
    constexpr auto x_args = TensorAccessorArgs<3>();

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t start_page = get_arg_val<uint32_t>(0);
    const uint32_t core_pages = get_arg_val<uint32_t>(1);
    const uint32_t walk_rot = get_arg_val<uint32_t>(2);

    const auto x_accessor = TensorAccessor(x_args, x_addr, page_size);
    const uint32_t num_blocks = (core_pages + block_tiles - 1) / block_tiles;
    const uint32_t end_page = start_page + core_pages;

    uint32_t page = start_page + walk_rot;
    uint32_t left = core_pages;
    for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
        const uint32_t block_extent = left < block_tiles ? left : block_tiles;
        cb_reserve_back(cb_page_stage, block_tiles);
        uint32_t l1_addr = get_write_ptr(cb_page_stage);
        for (uint32_t n = 0; n < block_extent; ++n) {
            noc_async_read_page(page, x_accessor, l1_addr);
            l1_addr += page_size;
            if (++page == end_page) {
                page = start_page;
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_page_stage, block_tiles);
        left -= block_extent;
    }
}

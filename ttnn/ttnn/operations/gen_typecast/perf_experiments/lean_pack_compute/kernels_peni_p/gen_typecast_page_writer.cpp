// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_typecast page-stream writer (BRISC / NoC1) — regime R6 `rm_page_stream` (Refinement 6), the reader's twin:
// per block of `block_pages` pages, wait block_pages * slot_tiles converted pseudo-tiles, write the leading page_bytes
// of each slot to its output page (TensorAccessor: any placement), flush, release the block; one barrier at exit.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "gen_typecast_zones.hpp"

void kernel_main() {
    constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t block_pages = get_compile_time_arg_val(1);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(2);  // bytes of one output page (unaligned)
    constexpr uint32_t aligned_page_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t slot_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(5);       // bytes of one output pseudo-tile
    constexpr uint32_t chunks_per_page = get_compile_time_arg_val(6);  // units per page (long rows split)
    constexpr auto output_args = TensorAccessorArgs<7>();

    const uint32_t output_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t start_page = get_arg_val<uint32_t>(0);
    const uint32_t core_pages = get_arg_val<uint32_t>(1);

    const auto output_accessor = TensorAccessor(output_args, output_addr, aligned_page_bytes);
    constexpr uint32_t slot_bytes = slot_tiles * tile_bytes;
    const uint32_t end_page = start_page + core_pages;
    for (uint32_t first = start_page; first < end_page; first += block_pages) {
        const uint32_t extent = (end_page - first < block_pages) ? (end_page - first) : block_pages;
        cb_wait_front(cb_output_tiles, extent * slot_tiles);
        G6_ZONE("WRITE_BLOCK");
        uint32_t l1 = get_read_ptr(cb_output_tiles);
        for (uint32_t p = 0; p < extent; ++p) {
            if constexpr (chunks_per_page == 1) {
                noc_async_write(l1, output_accessor.get_noc_addr(first + p), page_bytes);
            } else {
                const uint32_t unit = first + p;
                const uint32_t page = unit / chunks_per_page;
                const uint32_t off = (unit - page * chunks_per_page) * slot_bytes;
                const uint32_t bytes = (page_bytes - off < slot_bytes) ? (page_bytes - off) : slot_bytes;
                noc_async_write(l1, output_accessor.get_noc_addr(page, off), bytes);
            }
            l1 += slot_bytes;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_output_tiles, extent * slot_tiles);
    }
    noc_async_write_barrier();
}

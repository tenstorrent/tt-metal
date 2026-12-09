// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_typecast page-stream reader (NCRISC / NoC0) — regime R6 `rm_page_stream` (Refinement 6).
// ROW_MAJOR tensors the bank-run regime R2 does not take: sharded / ND-sharded placements, an output placement that
// differs from the input's, or a sub_core_grids core set. A page is one row (or one shard-width piece of a row); the
// TensorAccessor resolves any placement. Each page lands at the start of its own slot of `slot_tiles` pseudo-tiles
// (1024 values each) in cb_input_tiles; compute converts whole pseudo-tiles (the lanes past the page are don't-care:
// typecast is elementwise and the writer only stores the page's bytes). Per block of `block_pages` pages: all reads in
// flight, ONE read barrier, ONE reserve / push of block_pages * slot_tiles pseudo-tiles (a ragged last block pushes its
// actual extent; compute's per-block extent is the same product).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "gen_typecast_zones.hpp"

void kernel_main() {
    constexpr uint32_t cb_input_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t block_pages = get_compile_time_arg_val(1);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(2);  // bytes of one input page (unaligned)
    constexpr uint32_t aligned_page_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t slot_tiles = get_compile_time_arg_val(4);       // pseudo-tiles per unit slot
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(5);       // bytes of one input pseudo-tile
    constexpr uint32_t chunks_per_page = get_compile_time_arg_val(6);  // units per page (long rows split)
    constexpr auto input_args = TensorAccessorArgs<7>();

    const uint32_t input_addr = get_common_arg_val<uint32_t>(0);
    // Units: (page, chunk) pairs in page order; a unit is at most slot_tiles * 1024 values of one page.
    const uint32_t start_page = get_arg_val<uint32_t>(0);  // first unit
    const uint32_t core_pages = get_arg_val<uint32_t>(1);  // units of this core

    const auto input_accessor = TensorAccessor(input_args, input_addr, aligned_page_bytes);
    constexpr uint32_t slot_bytes = slot_tiles * tile_bytes;
    const uint32_t end_page = start_page + core_pages;
    for (uint32_t first = start_page; first < end_page; first += block_pages) {
        const uint32_t extent = (end_page - first < block_pages) ? (end_page - first) : block_pages;
        cb_reserve_back(cb_input_tiles, extent * slot_tiles);
        G6_ZONE("READ_BLOCK");
        uint32_t l1 = get_write_ptr(cb_input_tiles);
        for (uint32_t p = 0; p < extent; ++p) {
            if constexpr (chunks_per_page == 1) {
                noc_async_read(input_accessor.get_noc_addr(first + p), l1, page_bytes);
            } else {
                const uint32_t unit = first + p;
                const uint32_t page = unit / chunks_per_page;
                const uint32_t off = (unit - page * chunks_per_page) * slot_bytes;
                const uint32_t bytes = (page_bytes - off < slot_bytes) ? (page_bytes - off) : slot_bytes;
                noc_async_read(input_accessor.get_noc_addr(page, off), l1, bytes);
            }
            l1 += slot_bytes;
        }
        noc_async_read_barrier();
        cb_push_back(cb_input_tiles, extent * slot_tiles);
    }
}

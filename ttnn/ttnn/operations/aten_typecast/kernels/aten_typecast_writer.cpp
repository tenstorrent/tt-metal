// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_typecast writer (BRISC / NoC1) — block operation `store_block`.
//
// Drains cb_output_tiles one block of block_tiles pages per CB handshake, as soon as compute publishes it (compute
// pushes per block, so the writer starts after the core's first block, not after its whole assignment). All of a
// block's writes are issued back to back, then ONE writes-flushed wait (the L1 source may be reused once flushed)
// before the pop, and one write barrier at the end of the kernel. The final block writes only its valid pages but
// waits / pops the nominal block_tiles (ring closure).
//
// Page walk: identical to the reader's — walk position i writes page start_tile + (walk_offset + i) % core_tiles, so
// the CB slot the reader filled for a page is written back to that same page id (bank stagger, see the reader).
//
// The source CB is a compile-time arg so a future `dm_copy` regime can point it at cb_input_tiles directly.
//
// Raw dataflow (no kernel_lib helper streams CB pages into TensorAccessor pages; op_design.md -> API Mapping).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t out_page_bytes = get_compile_time_arg_val(1);
    constexpr auto out_args = TensorAccessorArgs<2>();

    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t start_tile = get_arg_val<uint32_t>(1);
    const uint32_t core_tiles = get_arg_val<uint32_t>(2);
    const uint32_t num_blocks = get_arg_val<uint32_t>(3);
    const uint32_t block_tiles = get_arg_val<uint32_t>(4);
    const uint32_t walk_offset = get_arg_val<uint32_t>(5);

    const auto out_accessor = TensorAccessor(out_args, out_addr, out_page_bytes);

    const uint32_t end_page = start_tile + core_tiles;
    uint32_t page = start_tile + walk_offset;
    uint32_t remaining = core_tiles;
    for (uint32_t block = 0; block < num_blocks; ++block) {
        const uint32_t extent = remaining < block_tiles ? remaining : block_tiles;
        cb_wait_front(cb_output_tiles, block_tiles);
        uint32_t l1_addr = get_read_ptr(cb_output_tiles);
        for (uint32_t i = 0; i < extent; ++i) {
            noc_async_write_page(page, out_accessor, l1_addr);
            l1_addr += out_page_bytes;
            if (++page == end_page) {
                page = start_tile;
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_output_tiles, block_tiles);
        remaining -= extent;
    }
    noc_async_write_barrier();
}

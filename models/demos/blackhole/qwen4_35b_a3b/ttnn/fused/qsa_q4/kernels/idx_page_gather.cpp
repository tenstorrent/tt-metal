// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// IDX G1 (NEW, c-idx/IDX_DESIGN.md s2.4): out page j = pool page table[j], for j < n_pages. The prefill staging gather
// of the paged index pool: pool [P, 1, 32, 128] bf16 TILE (page = one tile row = head_tiles tiles), table = u32 / int32
// ROW_MAJOR [1, 1, 1, N] (N a multiple of 16: entries are read in aligned 64 B groups of 16), out [1, 1, W, 128] bf16
// TILE (page j = tiles j * head_tiles .. + head_tiles - 1). Pure data movement, one reader-config kernel per core, work
// item = a group of 16 pages (the group's table fragment is one 64 B read); a table entry >= pool_pages (garbage) is
// read as page 0 (scratch), never out of bounds. Compile-time args: head_tiles, tile_bytes, TensorAccessorArgs pool,
// table, out. Runtime args: 0 pool, 1 table, 2 out addresses, 3 first group, 4 groups, 5 n_pages, 6 pool_pages. CB 0:
// 64 B table fragment; CB 1: head_tiles tile slots (scratch, reserved once, never pushed).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t pool_addr = get_arg_val<uint32_t>(0);
    const uint32_t table_addr = get_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_arg_val<uint32_t>(2);
    const uint32_t first_group = get_arg_val<uint32_t>(3);
    const uint32_t groups = get_arg_val<uint32_t>(4);
    const uint32_t n_pages = get_arg_val<uint32_t>(5);
    const uint32_t pool_pages = get_arg_val<uint32_t>(6);
    constexpr uint32_t head_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(1);
    constexpr auto pool_args = TensorAccessorArgs<2>();
    constexpr auto table_args = TensorAccessorArgs<pool_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
    const auto pool = TensorAccessor(pool_args, pool_addr);
    const auto table = TensorAccessor(table_args, table_addr);
    const auto out = TensorAccessor(out_args, out_addr);
    const Noc noc;
    CircularBuffer(0).reserve_back(1);
    CircularBuffer(1).reserve_back(head_tiles);
    const uint32_t frag_l1 = CircularBuffer(0).get_write_ptr();
    const uint32_t tiles_l1 = CircularBuffer(1).get_write_ptr();
    const CoreLocalMem<volatile uint32_t> entries(frag_l1);
    for (uint32_t g = first_group; g < first_group + groups; ++g) {
        noc.async_read(table, CoreLocalMem<uint32_t>(frag_l1), 64, {.page_id = 0, .offset_bytes = g * 64}, {});
        noc.async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t i = 0; i < 16; ++i) {
            const uint32_t j = g * 16 + i;
            if (j >= n_pages) {
                break;
            }
            uint32_t phys = entries[i];
            if (phys >= pool_pages) {
                phys = 0;  // garbage entry: the scratch page, never an out-of-bounds read
            }
            for (uint32_t c = 0; c < head_tiles; ++c) {
                noc.async_read(
                    pool,
                    CoreLocalMem<uint32_t>(tiles_l1 + c * tile_bytes),
                    tile_bytes,
                    {.page_id = phys * head_tiles + c, .offset_bytes = 0},
                    {});
            }
            noc.async_read_barrier();
            for (uint32_t c = 0; c < head_tiles; ++c) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(tiles_l1 + c * tile_bytes),
                    out,
                    tile_bytes,
                    {},
                    {.page_id = j * head_tiles + c, .offset_bytes = 0});
            }
            noc.async_write_barrier();
        }
    }
}

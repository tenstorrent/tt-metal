// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// main_tail, staging core writer (one staging core per lane): for this core's lanes the canonical staging tiles back
// to DRAM (in place) and the 32 untilized rows into the lane's KV cache block at lane * lane_rows + (P & ~31) (page =
// row).
// Compile-time args: TensorAccessorArgs staging, cache, kv_block_start, kv_row_hit (+ page table under PAGED).
// Runtime args: 0 staging, 1 cache, 2 kv_block_start, 3 kv_row_hit addresses, 4 rows, 5 lane rows (cache rows per
// lane), 6 lane_first, 7 lane_count; PAGED: 8 page table address, 9 shift, 10 bs.
// PAGED (compile-time define; the unpaged program is unchanged): the cache is the page pool and the block base is
// pt[lane][P_blk >> shift] * bs + (P_blk & (bs - 1)) (P_blk = P & ~31, pt = int32 ROW_MAJOR [1, 1, 32, max_blocks])
// instead of lane * lane_rows + P_blk; the entry comes through one 64-byte aligned window read (CB_PT).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "../kernels/main_tail_cbs.h"
#include "own_position.h"

using namespace main_tail;

void kernel_main() {
    const uint32_t staging_addr = get_arg_val<uint32_t>(0);
    const uint32_t cache_addr = get_arg_val<uint32_t>(1);
    const uint32_t block_start_addr = get_arg_val<uint32_t>(2);
    const uint32_t row_hit_addr = get_arg_val<uint32_t>(3);
    const uint32_t rows = get_arg_val<uint32_t>(4);
    const uint32_t lane_rows = get_arg_val<uint32_t>(5);
    const uint32_t lane_first = get_arg_val<uint32_t>(6);
    const uint32_t lane_count = get_arg_val<uint32_t>(7);
    constexpr auto staging_args = TensorAccessorArgs<0>();
    constexpr auto cache_args = TensorAccessorArgs<staging_args.next_compile_time_args_offset()>();
    constexpr auto block_start_args = TensorAccessorArgs<cache_args.next_compile_time_args_offset()>();
    constexpr auto row_hit_args = TensorAccessorArgs<block_start_args.next_compile_time_args_offset()>();
    const auto staging = TensorAccessor(staging_args, staging_addr);
    const auto cache = TensorAccessor(cache_args, cache_addr);
    const auto block_start = TensorAccessor(block_start_args, block_start_addr);
    const auto row_hit = TensorAccessor(row_hit_args, row_hit_addr);
    const Noc noc;
#ifdef PAGED
    constexpr auto page_table_args = TensorAccessorArgs<row_hit_args.next_compile_time_args_offset()>();
    const auto page_table = TensorAccessor(page_table_args, get_arg_val<uint32_t>(8));
    const uint32_t shift = get_arg_val<uint32_t>(9);
    const uint32_t block_size = get_arg_val<uint32_t>(10);
    CircularBuffer(cb_pt).reserve_back(1);
    const uint32_t page_table_l1 = (CircularBuffer(cb_pt).get_write_ptr() + 63) & ~63u;
#endif

    CircularBuffer(cb_pos_w).reserve_back(1);
    CircularBuffer(cb_poscw).reserve_back(1);
    // cb_pos_w is scratch: reserved once and never pushed
    const CoreLocalMem<volatile uint32_t> positions(CircularBuffer(cb_pos_w).get_write_ptr());
    for (uint32_t i = 0; i < lane_count; ++i) {  // only this core's lanes' positions
        tile_rows::read_own_position(
            positions, block_start, row_hit, lane_first + i, CircularBuffer(cb_poscw).get_write_ptr());
    }

    for (uint32_t i = 0; i < lane_count; ++i) {
        const uint32_t lane = lane_first + i;
        CircularBuffer(cb_stgw).wait_front(pack_tiles);
        for (uint32_t c = 0; c < pack_tiles; ++c) {
            noc.async_write(
                CircularBuffer(cb_stgw),
                staging,
                staging.get_aligned_page_size(),
                {.offset_bytes = c * tile_bytes},
                {.page_id = lane * pack_tiles + c});
        }
        noc.async_write_barrier();
        CircularBuffer(cb_stgw).pop_front(pack_tiles);

        CircularBuffer(cb_rm).wait_front(pack_tiles);
        const uint32_t block = positions[lane] & ~31u;
#ifdef PAGED
        const uint32_t entry_byte = (block >> shift) * 4;
        noc.async_read(
            page_table,
            CoreLocalMem<uint32_t>(page_table_l1),
            64,
            {.page_id = lane, .offset_bytes = entry_byte & ~63u},
            {});
        noc.async_read_barrier();
        invalidate_l1_cache();
        const CoreLocalMem<volatile uint32_t> entries(page_table_l1);
        const uint32_t block_first_row = entries[(entry_byte & 63u) >> 2] * block_size + (block & (block_size - 1));
#else
        const uint32_t block_first_row = lane * lane_rows + block;
#endif
        for (uint32_t k = 0; k < tile_rows::rows_per_tile; ++k) {
            noc.async_write(
                CircularBuffer(cb_rm),
                cache,
                query_row_bytes,
                {.offset_bytes = k * query_row_bytes},
                {.page_id = block_first_row + k, .offset_bytes = 0});
        }
        noc.async_write_barrier();
        CircularBuffer(cb_rm).pop_front(pack_tiles);
    }
}

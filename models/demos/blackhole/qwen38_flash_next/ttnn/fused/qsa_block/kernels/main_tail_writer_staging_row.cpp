// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// main_tail, one-row staging core writer (one lane): the new row (cb_row: two 512 B
// pages, the V half then the K half, canonicalized by the reader) to the KV cache row lane * lane_rows + P (V half at
// byte 0, K half at byte 512 of the row [V | K]), and into row (P % 32) of each of the 16 staging tiles (two 32-byte
// chunks per tile); each half is written when the reader pushes it.  The other staging rows and cache rows are not
// touched.  One write barrier.
// Compile-time args: TensorAccessorArgs staging, cache, kv_block_start, kv_row_hit (+ page table under PAGED).
// Runtime args: 0 staging, 1 cache, 2 kv_block_start, 3 kv_row_hit addresses, 4 rows, 5 lane rows (cache rows per
// lane), 6 lane; PAGED: 7 page table address, 8 shift, 9 bs.
// PAGED (compile-time define; the unpaged program is unchanged): the cache is the page pool and the cache row is
// pt[lane][P >> shift] * bs + (P & (bs - 1)) instead of lane * lane_rows + P; the entry comes through one 64-byte
// aligned window read (cb_pt).  The staging rows are unchanged.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/semaphore.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "main_tail_cbs.h"
#include "main_tail_row.h"
#include "positions.h"

using namespace main_tail;

void kernel_main() {
    const uint32_t staging_addr = get_arg_val<uint32_t>(0);
    const uint32_t cache_addr = get_arg_val<uint32_t>(1);
    const uint32_t block_start_addr = get_arg_val<uint32_t>(2);
    const uint32_t row_hit_addr = get_arg_val<uint32_t>(3);
    const uint32_t rows = get_arg_val<uint32_t>(4);
    const uint32_t lane_rows = get_arg_val<uint32_t>(5);
    const uint32_t lane = get_arg_val<uint32_t>(6);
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
    const auto page_table = TensorAccessor(page_table_args, get_arg_val<uint32_t>(7));
    const uint32_t shift = get_arg_val<uint32_t>(8);
    const uint32_t block_size = get_arg_val<uint32_t>(9);
    CircularBuffer(cb_pt).reserve_back(1);
    const uint32_t page_table_l1 = (CircularBuffer(cb_pt).get_write_ptr() + 63) & ~63u;
#endif

    CircularBuffer(cb_pos_w).reserve_back(1);
    CircularBuffer(cb_poscw).reserve_back(1);
    // cb_pos_w is scratch: reserved once and never pushed
    const CoreLocalMem<volatile uint32_t> positions(CircularBuffer(cb_pos_w).get_write_ptr());
    tile_rows::read_positions(positions, block_start, row_hit, rows, CircularBuffer(cb_poscw).get_write_ptr());
    const uint32_t p = positions[lane];

    const uint32_t slot = p & 31;
#ifdef PAGED
    const uint32_t entry_byte = (p >> shift) * 4;
    noc.async_read(
        page_table,
        CoreLocalMem<uint32_t>(page_table_l1),
        64,
        {.page_id = lane, .offset_bytes = entry_byte & ~63u},
        {});
    noc.async_read_barrier();
    invalidate_l1_cache();
    const CoreLocalMem<volatile uint32_t> entries(page_table_l1);
    const uint32_t cache_row = entries[(entry_byte & 63u) >> 2] * block_size + (p & (block_size - 1));
#else
    const uint32_t cache_row = lane * lane_rows + p;
#endif
    constexpr uint32_t half_bytes = query_row_bytes / 2;
    uint32_t row = 0;
    // page 0 = the V half (row bytes 0..511), page 1 = the K half (512..1023): each half to its cache bytes and its 16
    // staging chunks as soon as the reader pushes it
    for (uint32_t h = 0; h < 2; ++h) {
        if (h == 1) {  // build tiles 12..15 of the K half here (the reader does 8..11), after the key tiles arrived
            Semaphore<> key_rotated_handoff(key_rotated_semaphore_id),
                key_normalized_handoff(key_normalized_semaphore_id), row_done(row_done_semaphore_id);
            key_rotated_handoff.wait_min(1);
            key_normalized_handoff.wait_min(1);
            invalidate_l1_cache();
            build_tiles(
                CircularBuffer(cb_pack).get_write_ptr(),
                head_tiles + head_tiles / 2,
                head_tiles / 2,
                lane,
                row + half_bytes + half_bytes / 2);
            row_done.set(1);
        }
        CircularBuffer(cb_row).wait_front(h + 1);
        if (h == 0) {
            row = CircularBuffer(cb_row).get_read_ptr();
        }
        const uint32_t half_l1 = row + h * half_bytes;
        noc.async_write(
            CoreLocalMem<uint32_t>(half_l1),
            cache,
            half_bytes,
            {},
            {.page_id = cache_row, .offset_bytes = h * half_bytes});
        for (uint32_t t = 0; t < head_tiles; ++t) {
            for (uint32_t half = 0; half < 2; ++half) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(half_l1 + t * 2 * half_row_bytes + half * half_row_bytes),
                    staging,
                    half_row_bytes,
                    {},
                    {.page_id = lane * pack_tiles + h * head_tiles + t, .offset_bytes = chunk_offset(slot, half)});
            }
        }
    }
    noc.async_write_barrier();
    CircularBuffer(cb_row).pop_front(2);
}

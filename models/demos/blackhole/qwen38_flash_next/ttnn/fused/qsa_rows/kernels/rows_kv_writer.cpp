// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// main_tail_rows, the KV core's writer (one core): the rows this pass placed in the current block (cb_block: slots s0
// .. s0 + n0 - 1) to the cache at (P & ~31) + slot (page = row), then, unless single_row, the next block's first n1
// rows (cb_next) at (P & ~31) + 32.  The reader's meta words (cb_kv_pos words 2..4) give s0, n0, n1; the other cache
// rows keep their content (no read-back, no zero fill; see rows_kv_reader.cpp). Compile-time args: TensorAccessorArgs
// cache.  Runtime args: 0 cache address, 1 single_row. PAGED (compile-time define; the unpaged program is unchanged): +
// TensorAccessorArgs page table, + runtime args 2 page table address, 3 shift, 4 bs.  The cache is the page pool; the
// current and the next block each start at the pool row pt[b >> shift] * bs + (b & (bs - 1)) (b = P & ~31 and P & ~31 +
// 32; the next block may sit in the next page or in a padding entry) -- two window reads, one barrier (rows_kv_cbs.h).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "../../qsa_block/kernels/main_tail_cbs.h"
#include "rows_kv_cbs.h"
using namespace main_tail;
using namespace rows_kv;

void kernel_main() {
    const uint32_t cache_addr = get_arg_val<uint32_t>(0);
    // arg 1 (single_row) is folded into the reader's meta words: n1 = 0 for a single-row pass
    constexpr auto cache_args = TensorAccessorArgs<0>();
    const auto cache = TensorAccessor(cache_args, cache_addr);
    const Noc noc;
#ifdef PAGED
    constexpr auto page_table_args = TensorAccessorArgs<cache_args.next_compile_time_args_offset()>();
    const auto page_table = TensorAccessor(page_table_args, get_arg_val<uint32_t>(2));
    const uint32_t shift = get_arg_val<uint32_t>(3);
    const uint32_t block_size = get_arg_val<uint32_t>(4);
#endif
    CircularBuffer(cb_kv_pos).wait_front(1);
    const CoreLocalMem<volatile uint32_t> meta(CircularBuffer(cb_kv_pos).get_read_ptr());
    const uint32_t block = meta[1];  // word 1
#ifdef PAGED
    const uint32_t pt_current_l1 = pt_window_l1(CircularBuffer(cb_kv_pt).get_write_ptr() + pt_writer_offset, 0);
    const uint32_t pt_next_l1 = pt_window_l1(CircularBuffer(cb_kv_pt).get_write_ptr() + pt_writer_offset, 1);
    const uint32_t next_block = block + tile_rows::rows_per_tile;
    pt_window_read(noc, page_table, block, shift, pt_current_l1);
    pt_window_read(noc, page_table, next_block, shift, pt_next_l1);
    noc.async_read_barrier();
    invalidate_l1_cache();
    const uint32_t current_base = pt_base_row(pt_current_l1, block, shift, block_size);
    const uint32_t next_base = pt_base_row(pt_next_l1, next_block, shift, block_size);
#else
    const uint32_t current_base = block, next_base = block + tile_rows::rows_per_tile;
#endif
    // Only the rows the reader placed (see rows_kv_reader.cpp): n0 rows from slot s0 of the current block, n1 rows from
    // slot 0 of the next block, one barrier.
    const uint32_t first_slot = meta[2], current_rows = meta[3], next_rows = meta[4];
    CircularBuffer(cb_block).wait_front(block_pages);
    CircularBuffer(cb_next).wait_front(block_pages);
    for (uint32_t k = first_slot; k < first_slot + current_rows; ++k) {
        noc.async_write(
            CircularBuffer(cb_block),
            cache,
            query_row_bytes,
            {.offset_bytes = k * query_row_bytes},
            {.page_id = current_base + k, .offset_bytes = 0});
    }
    for (uint32_t k = 0; k < next_rows; ++k) {
        noc.async_write(
            CircularBuffer(cb_next),
            cache,
            query_row_bytes,
            {.offset_bytes = k * query_row_bytes},
            {.page_id = next_base + k, .offset_bytes = 0});
    }
    noc.async_write_barrier();
    CircularBuffer(cb_block).pop_front(block_pages);
    CircularBuffer(cb_next).pop_front(block_pages);
    CircularBuffer(cb_kv_pos).pop_front(1);
}

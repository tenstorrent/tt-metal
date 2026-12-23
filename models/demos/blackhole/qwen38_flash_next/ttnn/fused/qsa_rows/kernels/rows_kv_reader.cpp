// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// main_tail_rows, the KV core's reader (one core): the verify chain's packed KV write on the 32-row tile at R real
// rows. The value tiles (8) come from the v projection window, the key's rotated tiles (8, 9) and normalized tiles
// (10..15) from the key cores (main_tail's writer_rope / writer_norm, role 1, into cb_pack with the key-rotated /
// key-normalized semaphores). The current cache block (the 32 row-major rows at P & ~31) is read back, row j < R with
// (P + j) in that block replaces row (P + j) & 31 with the packed row [v_j | k_j] (tile row j of the 16 pack tiles, -0
// -> +0 as the chain's one-hot placement leaves it), its rows past P % 32 + R - 1 are zeroed as the chain leaves them,
// the 32 rows go to the writer (cb_block); then, unless single_row, the NEXT block: 32 zero rows with the rows crossing
// the block edge placed at their slots (cb_next) -- the chain writes that block every pass (stage_b_select @ packed).
// Rows past R (the tile's stale rows) are never read. The row count R is read from a uint32 [1, 1, 1, 1] page as well
// (the verify form's constant k + 1, the commit form's accepted count a*: one program for both), clamped to 32.
// Compile-time args: TensorAccessorArgs cache, v, position, rows. Runtime args: 0 cache, 1 v, 2 position, 3 rows
// addresses, 4 first tile of the value in v, 5 single_row. No read-back: only the rows this pass places are built and
// handed to the writer (the reader never reads the cache, so it takes no page table under PAGED).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/semaphore.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "../../qsa_block/kernels/main_tail_cbs.h"
#include "rows_kv_cbs.h"
using namespace main_tail;
using namespace rows_kv;

void kernel_main() {
    const uint32_t cache_addr = get_arg_val<uint32_t>(0);
    const uint32_t value_addr = get_arg_val<uint32_t>(1);
    const uint32_t position_addr = get_arg_val<uint32_t>(2);
    const uint32_t rows_addr = get_arg_val<uint32_t>(3);
    const uint32_t value_first_tile = get_arg_val<uint32_t>(4);
    const uint32_t single_row = get_arg_val<uint32_t>(5);
    constexpr auto cache_args = TensorAccessorArgs<0>();
    constexpr auto value_args = TensorAccessorArgs<cache_args.next_compile_time_args_offset()>();
    constexpr auto position_args = TensorAccessorArgs<value_args.next_compile_time_args_offset()>();
    constexpr auto rows_args = TensorAccessorArgs<position_args.next_compile_time_args_offset()>();
    const auto cache = TensorAccessor(cache_args, cache_addr);
    const auto value = TensorAccessor(value_args, value_addr);
    const auto position_page = TensorAccessor(position_args, position_addr);
    const auto rows_page = TensorAccessor(rows_args, rows_addr);
    const Noc noc;
    Semaphore<> key_rotated_handoff(key_rotated_semaphore_id), key_normalized_handoff(key_normalized_semaphore_id);

    // the tile's first position P and the row count R (uint32 [1, 1, 1, 1] each) and the value tiles into pack slots
    // 0..7
    CircularBuffer(cb_kv_pos).reserve_back(1);
    CircularBuffer(cb_pack).reserve_back(pack_tiles);
    // cb_pack is scratch: reserved once and never pushed (the key cores write pack tiles 8..15 into it remotely)
    const CoreLocalMem<volatile uint32_t> kv_pos(CircularBuffer(cb_kv_pos).get_write_ptr());
    const uint32_t pack_l1 = CircularBuffer(cb_pack).get_write_ptr();
    noc.async_read(position_page, CircularBuffer(cb_kv_pos), position_page.get_aligned_page_size(), {.page_id = 0}, {});
    noc.async_read(
        rows_page,
        CircularBuffer(cb_kv_pos),
        rows_page.get_aligned_page_size(),
        {.page_id = 0},
        {.offset_bytes = row_count_offset_bytes});
    {
        for (uint32_t c = 0; c < head_tiles; ++c) {
            noc.async_read(
                value,
                CoreLocalMem<uint32_t>(pack_l1),
                value.get_aligned_page_size(),
                {.page_id = value_first_tile + c},
                {.offset_bytes = c * tile_bytes});
        }
        noc.async_read_barrier();
        invalidate_l1_cache();
    }
    const uint32_t first_position = kv_pos[0];
    const uint32_t rows_read = kv_pos[row_count_offset_bytes / sizeof(uint32_t)];
    const uint32_t rows = rows_read < tile_rows::rows_per_tile ? rows_read : tile_rows::rows_per_tile;
    const uint32_t block = first_position & ~31u;
    kv_pos[1] = block;  // the writer reads the block start here

    // No read-back, no zero fill.  Only the rows this pass places go to the cache: the current
    // block's slots P % 32 .. min(P % 32 + R, 32) - 1 and, when rows cross the block edge, the next block's slots
    // 0 .. P % 32 + R - 33.  The rows below P % 32 keep the value the read-back would copy; the rows past P + R - 1
    // keep their earlier content instead of 0 (no sparse row names a position at or past its own row's P + j, so the
    // later passes rewrite them before any read).  The value half of the packed rows needs no key core, so it is
    // copied while the key cores finish.
    const uint32_t first_slot = first_position & 31u;
    const uint32_t room = tile_rows::rows_per_tile - first_slot;
    const uint32_t current_rows = rows < room ? rows : room;
    const uint32_t next_rows = single_row ? 0u : rows - current_rows;
    kv_pos[2] = first_slot;
    kv_pos[3] = current_rows;
    kv_pos[4] = next_rows;
    CircularBuffer(cb_kv_pos).push_back(1);
    CircularBuffer(cb_block).reserve_back(block_pages);
    CircularBuffer(cb_next).reserve_back(block_pages);
    const uint32_t block_l1 = CircularBuffer(cb_block).get_write_ptr();
    const uint32_t next_l1 = CircularBuffer(cb_next).get_write_ptr();
    for (uint32_t j = 0; j < current_rows; ++j) {
        pack_row_to_rm_words(pack_l1, j, block_l1 + (first_slot + j) * query_row_bytes, 0, head_tiles);
    }
    for (uint32_t j = 0; j < next_rows; ++j) {
        pack_row_to_rm_words(pack_l1, current_rows + j, next_l1 + j * query_row_bytes, 0, head_tiles);
    }
    key_rotated_handoff.wait_min(1);
    key_normalized_handoff.wait_min(1);
    invalidate_l1_cache();
    for (uint32_t j = 0; j < current_rows; ++j) {
        pack_row_to_rm_words(
            pack_l1, j, block_l1 + (first_slot + j) * query_row_bytes, head_tiles, main_tail::pack_tiles);
    }
    for (uint32_t j = 0; j < next_rows; ++j) {
        pack_row_to_rm_words(
            pack_l1, current_rows + j, next_l1 + j * query_row_bytes, head_tiles, main_tail::pack_tiles);
    }
    CircularBuffer(cb_block).push_back(block_pages);
    CircularBuffer(cb_next).push_back(block_pages);
    key_rotated_handoff.set(0);
    key_normalized_handoff.set(0);
}

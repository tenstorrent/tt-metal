// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// main_tail, one-row staging core reader (one lane): the value tiles into pack tiles 0..7 (the
// key's rotated tiles 8, 9 and normalized tiles 10..15 arrive from the key cores), then the new row [v | k] as one
// ROW_MAJOR 1 KB row in cb_row with the values canonicalized as the SFPU one-hot select of the default path stores them
// (see ``canonical``).  Neither the staging tiles nor the positions are read here: the writer reads the position and
// places the row. Compile-time args: TensorAccessorArgs v.  Runtime args: 0 v, 1 first tile of the value in v, 2 lane,
// 3-6 the key norm and key rope cores' NoC (x, y).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/semaphore.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "main_tail_cbs.h"
#include "main_tail_row.h"
#include "main_tail_started.h"

using namespace main_tail;

void kernel_main() {
    const uint32_t value_addr = get_arg_val<uint32_t>(0);
    const uint32_t value_first_tile = get_arg_val<uint32_t>(1);
    const uint32_t lane = get_arg_val<uint32_t>(2);
    for (uint32_t k = 0; k < 2; ++k) {  // started: the key cores write into cb_pack
        started_raise(get_arg_val<uint32_t>(3 + 2 * k), get_arg_val<uint32_t>(4 + 2 * k));
    }
    constexpr auto value_args = TensorAccessorArgs<0>();
    const auto value = TensorAccessor(value_args, value_addr);
    const Noc noc;
    Semaphore<> key_rotated_handoff(key_rotated_semaphore_id), key_normalized_handoff(key_normalized_semaphore_id);
    Semaphore<> row_done(row_done_semaphore_id);
    constexpr uint32_t key_tiles = head_tiles / 2;  // tiles 8..11 here, 12..15 on the writer

    CircularBuffer(cb_pack).reserve_back(pack_tiles);
    CircularBuffer(cb_row).reserve_back(2);
    const uint32_t pack_l1 = CircularBuffer(cb_pack).get_write_ptr(), row_l1 = CircularBuffer(cb_row).get_write_ptr();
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
    build_tiles(pack_l1, 0, head_tiles, lane, row_l1);
    CircularBuffer(cb_row).push_back(1);
    key_rotated_handoff.wait_min(1);
    key_normalized_handoff.wait_min(1);
    invalidate_l1_cache();
    build_tiles(pack_l1, head_tiles, key_tiles, lane, row_l1 + query_row_bytes / 2);
    CircularBuffer(cb_row).push_back(1);
    row_done.wait(1);  // the writer has passed its own key wait and built its tiles: the semaphores can be reset
    row_done.set(0);
    key_rotated_handoff.set(0);
    key_normalized_handoff.set(0);
    noc_async_atomic_barrier();  // the started raises
}

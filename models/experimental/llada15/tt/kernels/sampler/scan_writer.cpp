// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Sends this core's statistics to the leader of its tile row; the leader writes the merged ones, NUM_STATS blocks per
// tile row (stats.hpp, merged_page).
//
// Compile-time args: 0 PARTS, 1.. accessor of the output. Common runtime args: 0 output address.
// Runtime args: 0 part, 1-2 leader noc x, y, 3 leader, 4 tile row.

#include "api/dataflow/dataflow_api.h"
#include "stats.hpp"

void kernel_main() {
    using namespace sampler;
    constexpr uint32_t PARTS = get_compile_time_arg_val(0);
    constexpr auto args = TensorAccessorArgs<1>();
    const auto out = TensorAccessor(args, get_common_arg_val<uint32_t>(0));
    const uint32_t part = get_arg_val<uint32_t>(0);
    const uint32_t leader_x = get_arg_val<uint32_t>(1), leader_y = get_arg_val<uint32_t>(2);
    const bool leader = get_arg_val<uint32_t>(3) != 0;
    const uint32_t tile_row = get_arg_val<uint32_t>(4);
    const uint32_t arrived = get_semaphore(0);

    // The slots are at the same address on every core.
    cb_reserve_back(CB_SLOTS, NUM_STATS);
    const uint32_t slots = get_write_ptr(CB_SLOTS) + part * BLOCK_BYTES;
    const uint32_t scratch = get_write_ptr(CB_SCRATCH);

    cb_wait_front(CB_PART, NUM_STATS);
    for (uint32_t s = 0; s < NUM_STATS; ++s) {
        auto* tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(CB_PART) + s * TILE_BYTES);
        auto* block = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + s * BLOCK_BYTES);
        for (uint32_t i = 0; i < ROWS; ++i) {
            block[block_word(i)] = tile[first_column_word(i)];
        }
        noc_async_write(
            scratch + s * BLOCK_BYTES, get_noc_addr(leader_x, leader_y, slots + s * TILE_BYTES), BLOCK_BYTES);
    }
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(leader_x, leader_y, arrived), 1);
    noc_async_atomic_barrier();
    cb_pop_front(CB_PART, NUM_STATS);

    if (leader) {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrived), PARTS);
        cb_push_back(CB_SLOTS, NUM_STATS);
        cb_wait_front(CB_MERGED, 1);
        noc_async_write(
            get_read_ptr(CB_MERGED),
            out.get_noc_addr(merged_page(tile_row), merged_offset(tile_row)),
            NUM_STATS * BLOCK_BYTES);
        noc_async_write_barrier();
        cb_pop_front(CB_MERGED, 1);
    }
}

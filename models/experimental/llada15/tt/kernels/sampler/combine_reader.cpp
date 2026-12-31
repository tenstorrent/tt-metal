// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// One tile row's statistics of every chip, into the slots.
//
// Compile-time args: 0 CHIPS, 1 pages per chip, 2.. accessor of the gathered statistics.
// Common runtime args: 0 address. Runtime args: 0 tile row.

#include "api/dataflow/dataflow_api.h"
#include "stats.hpp"

void kernel_main() {
    using namespace sampler;
    constexpr uint32_t CHIPS = get_compile_time_arg_val(0);
    constexpr uint32_t PAGES = get_compile_time_arg_val(1);
    constexpr auto args = TensorAccessorArgs<2>();
    const auto stats = TensorAccessor(args, get_common_arg_val<uint32_t>(0));
    const uint32_t tile_row = get_arg_val<uint32_t>(0);

    cb_reserve_back(CB_SLOTS, NUM_STATS);
    const uint32_t slots = get_write_ptr(CB_SLOTS);
    for (uint32_t c = 0; c < CHIPS; ++c) {
        for (uint32_t s = 0; s < NUM_STATS; ++s) {
            noc_async_read(
                stats.get_noc_addr(c * PAGES + merged_page(tile_row), merged_offset(tile_row) + s * BLOCK_BYTES),
                slots + s * TILE_BYTES + c * BLOCK_BYTES,
                BLOCK_BYTES);
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_SLOTS, NUM_STATS);
}

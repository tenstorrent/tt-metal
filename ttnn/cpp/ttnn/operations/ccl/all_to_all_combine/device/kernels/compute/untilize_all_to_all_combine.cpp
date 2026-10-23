// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/pack_untilize.h"

// Untilizes this core's units, one chunk of block_ct_dim-tile sub-blocks per unit, into tile_height rows of out_cb.
void kernel_main() {
    constexpr uint32_t in_cb_id = get_compile_time_arg_val(0);
    constexpr uint32_t out_cb_id = get_compile_time_arg_val(1);
    constexpr uint32_t unit_count_cb_id = get_compile_time_arg_val(2);
    constexpr uint32_t chunk_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t block_ct_dim = get_compile_time_arg_val(4);
    constexpr uint32_t tile_height = get_compile_time_arg_val(5);
    constexpr uint32_t sub_blocks_per_chunk = chunk_tiles / block_ct_dim;

    compute_kernel_hw_startup(in_cb_id, out_cb_id);
    pack_untilize_init<block_ct_dim, chunk_tiles>(in_cb_id, out_cb_id);

    // The reader counts this core's units once the hit list is known; read_tile_value hands the count to all threads.
    cb_wait_front(unit_count_cb_id, 1);
    const uint32_t num_units = read_tile_value(unit_count_cb_id, 0, 0);

    for (uint32_t unit = 0; unit < num_units; ++unit) {
        cb_reserve_back(out_cb_id, tile_height);
        for (uint32_t sub_block = 0; sub_block < sub_blocks_per_chunk; ++sub_block) {
            cb_wait_front(in_cb_id, block_ct_dim);
            pack_untilize_block<block_ct_dim, chunk_tiles>(in_cb_id, 1, out_cb_id, sub_block);
            cb_pop_front(in_cb_id, block_ct_dim);
        }
        cb_push_back(out_cb_id, tile_height);
    }

    pack_untilize_uninit(out_cb_id);
}

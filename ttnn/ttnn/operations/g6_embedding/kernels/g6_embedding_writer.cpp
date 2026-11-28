// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_embedding writer (BRISC / NoC1): store_tiles_block.
//
// Per unit: wait for its block_width_tiles tiles, write them to their output tile ids
// (tile_row * tensor_width_tiles + chunk * block_width_tiles + j), flush (the CB slot can
// be recycled once the data left L1), pop. One write barrier at kernel end.
// No kernel_lib helper writes whole tiles to an interleaved tensor (write_sticks_after_untilize
// writes RM sticks), so the writes are raw NoC writes through TensorAccessor.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "g6_embedding_zones.hpp"

void kernel_main() {
    constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t block_width_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t width_chunks = get_compile_time_arg_val(2);
    constexpr uint32_t tensor_width_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t out_page_bytes = get_compile_time_arg_val(4);
    constexpr auto out_args = TensorAccessorArgs<5>();

    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t unit_begin = get_arg_val<uint32_t>(1);
    const uint32_t num_units = get_arg_val<uint32_t>(2);
    // bank_stagger: first tile-column of each unit's walk (wraps); 0 = in-order walk.
    const uint32_t stagger = get_arg_val<uint32_t>(3);

    const auto out_acc = TensorAccessor(out_args, out_addr, out_page_bytes);
    const uint32_t tile_bytes = get_tile_size(cb_output_tiles);

    for (uint32_t j = 0; j < num_units; ++j) {
        const uint32_t u = unit_begin + j;
        const uint32_t tile_row = u / width_chunks;
        const uint32_t chunk = u % width_chunks;
        const uint32_t base_tile = tile_row * tensor_width_tiles + chunk * block_width_tiles;

        {
            G6_ZONE("store_wait_front");
            cb_wait_front(cb_output_tiles, block_width_tiles);
        }
        {
            G6_ZONE("store_tiles_block");
            const uint32_t l1_base = get_read_ptr(cb_output_tiles);
            uint32_t k = stagger;
            for (uint32_t i = 0; i < block_width_tiles; ++i) {
                noc_async_write(l1_base + k * tile_bytes, out_acc.get_noc_addr(base_tile + k), tile_bytes);
                if (++k == block_width_tiles) {
                    k = 0;
                }
            }
            noc_async_writes_flushed();
        }
        cb_pop_front(cb_output_tiles, block_width_tiles);
    }
    {
        G6_ZONE("store_final_barrier");
        noc_async_write_barrier();
    }
}

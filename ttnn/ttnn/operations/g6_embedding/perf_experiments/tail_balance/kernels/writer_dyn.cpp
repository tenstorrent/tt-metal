// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_embedding writer, tail_balance experiment: units come from the reader's claims
// (cb_ctrl_writer pages {first_unit, n}; n = 0 ends). Per unit identical to the op's writer.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "g6_embedding_zones.hpp"

void kernel_main() {
    constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t block_width_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t width_chunks = get_compile_time_arg_val(2);
    constexpr uint32_t tensor_width_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t out_page_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t cb_ctrl_writer = get_compile_time_arg_val(5);
    constexpr auto out_args = TensorAccessorArgs<6>();

    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const auto out_acc = TensorAccessor(out_args, out_addr, out_page_bytes);
    const uint32_t tile_bytes = get_tile_size(cb_output_tiles);

    while (true) {
        cb_wait_front(cb_ctrl_writer, 1);
        volatile tt_l1_ptr uint32_t* c = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_ctrl_writer));
        const uint32_t u0 = c[0];
        const uint32_t n = c[1];
        cb_pop_front(cb_ctrl_writer, 1);
        if (n == 0) {
            break;
        }
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t u = u0 + j;
            const uint32_t tile_row = u / width_chunks;
            const uint32_t chunk = u % width_chunks;
            const uint32_t base_tile = tile_row * tensor_width_tiles + chunk * block_width_tiles;
            {
                G6_ZONE("store_wait_front");
                cb_wait_front(cb_output_tiles, block_width_tiles);
            }
            const uint32_t l1_base = get_read_ptr(cb_output_tiles);
            for (uint32_t i = 0; i < block_width_tiles; ++i) {
                noc_async_write(l1_base + i * tile_bytes, out_acc.get_noc_addr(base_tile + i), tile_bytes);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_output_tiles, block_width_tiles);
        }
    }
    noc_async_write_barrier();
}

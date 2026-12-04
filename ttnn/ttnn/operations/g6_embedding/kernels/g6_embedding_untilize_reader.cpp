// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_embedding table untilize, reader (NCRISC / NoC0): load_table_tiles_block.
//
// Refinement 6: a TILE weight table is untilized by this op's own program before the gather (two programs, as
// ttnn's embedding). Unit u = (tile_row, chunk): chunk_width_tiles consecutive tiles of one tile-row of the
// table. Per block of up to block_units units: reserve their tiles, issue every tile read, ONE read barrier,
// push. Everything that depends on the table's row count (the core's unit range) is a runtime arg, so every
// row count hits one program.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb_table_tiles = get_compile_time_arg_val(0);
constexpr uint32_t chunk_width_tiles = get_compile_time_arg_val(1);
constexpr uint32_t width_chunks = get_compile_time_arg_val(2);
constexpr uint32_t block_units = get_compile_time_arg_val(3);
constexpr uint32_t tile_bytes = get_compile_time_arg_val(4);
constexpr auto table_args = TensorAccessorArgs<5>();

constexpr uint32_t table_width_tiles = chunk_width_tiles * width_chunks;

void kernel_main() {
    const uint32_t table_addr = get_arg_val<uint32_t>(0);
    const uint32_t unit_begin = get_arg_val<uint32_t>(1);
    const uint32_t num_units = get_arg_val<uint32_t>(2);

    const auto table_acc = TensorAccessor(table_args, table_addr, tile_bytes);
    for (uint32_t done = 0; done < num_units;) {
        const uint32_t left = num_units - done;
        const uint32_t units = left < block_units ? left : block_units;
        const uint32_t tiles = units * chunk_width_tiles;
        cb_reserve_back(cb_table_tiles, tiles);
        uint32_t l1 = get_write_ptr(cb_table_tiles);
        for (uint32_t j = 0; j < units; ++j) {
            const uint32_t u = unit_begin + done + j;
            const uint32_t first_tile = (u / width_chunks) * table_width_tiles + (u % width_chunks) * chunk_width_tiles;
            for (uint32_t t = 0; t < chunk_width_tiles; ++t) {
                noc_async_read_tile(first_tile + t, table_acc, l1);
                l1 += tile_bytes;
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_table_tiles, tiles);
        done += units;
    }
}

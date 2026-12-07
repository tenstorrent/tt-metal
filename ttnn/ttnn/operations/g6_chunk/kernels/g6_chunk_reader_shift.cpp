// SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_chunk reader, regime "tile_shift" (TILE input, a piece boundary inside a tile) — `load_sources`.
//
// Walks this core's output tiles [g_start, g_start + g_count) with the shared ShiftCursor and
// stages, per output tile, what the writer needs to build it:
//   shift == 0 : source tile i0             -> cb_direct (1 page; written verbatim)
//   shift != 0 : source tiles i0, i0 + 1    -> cb_pair   (2 pages; shifted by the writer,
//                                              optionally converted bfp8 -> bf16 by compute first)
// Blocks: runs of up to block_tiles output tiles of ONE piece (so of one shift class), read under
// one barrier and published as one push of the nominal quantum (block_tiles direct pages, or
// 2*block_tiles pair pages) — the ragged last block of a run included, so the CB ring always
// closes. The writer (and compute) walk the identical block sequence.
//
// CT args:  [0] cb_direct [1] cb_pair [2] outer [3] inner [4] A_d [5] S [6] P [7] lt_main
//           [8] lt_last [9] block_tiles [10] all_pairs [11..] TensorAccessorArgs(x)
// Common RT: [0] x base address
// Per-core RT: [0] g_start [1] g_count

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "g6_chunk_shift_cursor.hpp"

void kernel_main() {
    constexpr uint32_t cb_direct = get_compile_time_arg_val(0);
    constexpr uint32_t cb_pair = get_compile_time_arg_val(1);
    constexpr uint32_t outer = get_compile_time_arg_val(2);
    constexpr uint32_t inner = get_compile_time_arg_val(3);
    constexpr uint32_t A_d = get_compile_time_arg_val(4);
    constexpr uint32_t S = get_compile_time_arg_val(5);
    constexpr uint32_t P = get_compile_time_arg_val(6);
    constexpr uint32_t lt_main = get_compile_time_arg_val(7);
    constexpr uint32_t lt_last = get_compile_time_arg_val(8);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(9);
    constexpr bool all_pairs = get_compile_time_arg_val(10) != 0;
    constexpr auto x_args = TensorAccessorArgs<11>();

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t g_start = get_arg_val<uint32_t>(0);
    const uint32_t g_count = get_arg_val<uint32_t>(1);

    const uint32_t page_size = get_tile_size(cb_pair);
    const auto x_accessor = TensorAccessor(x_args, x_addr, page_size);

    g6_chunk::ShiftCursor<outer, inner, A_d, S, P, lt_main, lt_last, all_pairs> cur;
    const uint32_t g_end = g_start + g_count;
    uint32_t g = g_start;
    while (g < g_end) {
        cur.decode(g);
        const uint32_t g1 = cur.block_end(g, g_end, block_tiles);
        if (!cur.pair) {
            cb_reserve_back(cb_direct, block_tiles);
            uint32_t l1 = get_write_ptr(cb_direct);
            for (; g < g1; ++g, l1 += page_size) {
                cur.decode(g);
                noc_async_read_page(cur.src_a, x_accessor, l1);
            }
            noc_async_read_barrier();
            cb_push_back(cb_direct, block_tiles);
        } else {
            cb_reserve_back(cb_pair, 2 * block_tiles);
            uint32_t l1 = get_write_ptr(cb_pair);
            for (; g < g1; ++g, l1 += 2 * page_size) {
                cur.decode(g);
                noc_async_read_page(cur.src_a, x_accessor, l1);
                noc_async_read_page(cur.src_b, x_accessor, l1 + page_size);
            }
            noc_async_read_barrier();
            cb_push_back(cb_pair, 2 * block_tiles);
        }
    }
}

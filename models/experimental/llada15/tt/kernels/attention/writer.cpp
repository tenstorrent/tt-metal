// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reads this core's v, exchanges it with the head's other cores, and writes the output.
//
// Compile-time args: 0 keys (tiles), 1 cores per head, 2 heads, 3.. accessors of qkv and the output.
// Common runtime args: 0-1 their addresses. Runtime args: 0 head, 1 first tile row, 2.. see Head.

#include "api/dataflow/dataflow_api.h"
#include "layout.hpp"
#include "share.hpp"

void kernel_main() {
    using namespace attention;
    constexpr uint32_t KEYS = get_compile_time_arg_val(0);
    constexpr uint32_t CORES = get_compile_time_arg_val(1);
    constexpr uint32_t WIDTH = get_compile_time_arg_val(2) * HEAD_TILES;  // of q, k or v, all heads
    constexpr auto qkv_args = TensorAccessorArgs<3>();
    constexpr auto out_args = TensorAccessorArgs<qkv_args.next_compile_time_args_offset()>();
    const auto qkv = TensorAccessor(qkv_args, get_common_arg_val<uint32_t>(0));
    const auto out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(1));
    const uint32_t tile = get_tile_size(CB_V);  // of v and the output: BFLOAT16 or BFLOAT8_B
    const uint32_t head = get_arg_val<uint32_t>(0);
    const uint32_t first = get_arg_val<uint32_t>(1);

    cb_reserve_back(CB_V, KEYS * HEAD_TILES);
    const uint32_t own = get_write_ptr(CB_V) + first * HEAD_TILES * tile;
    for (uint32_t r = 0; r < QUERY_ROWS; ++r) {
        const uint32_t page = (first + r) * 3 * WIDTH + 2 * WIDTH + head * HEAD_TILES;
        for (uint32_t t = 0; t < HEAD_TILES; ++t) {
            noc_async_read(qkv.get_noc_addr(page + t), own + (r * HEAD_TILES + t) * tile, tile);
        }
    }
    noc_async_read_barrier();
    const Head group(2, CORES, V_ARRIVED, V_READY);
    group.give(own, OWN * tile);
    group.collect();
    group.spread(0, get_write_ptr(CB_V), KEYS * HEAD_TILES * tile);
    cb_push_back(CB_V, KEYS * HEAD_TILES);

    for (uint32_t r = 0; r < QUERY_ROWS; ++r) {
        cb_wait_front(CB_OUT, HEAD_TILES);
        const uint32_t l1 = get_read_ptr(CB_OUT);
        for (uint32_t t = 0; t < HEAD_TILES; ++t) {
            noc_async_write(
                l1 + t * tile, out.get_noc_addr((first + r) * WIDTH + head * HEAD_TILES + t), tile);
        }
        noc_async_write_barrier();
        cb_pop_front(CB_OUT, HEAD_TILES);
    }
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_triu writer (BRISC / NoC1).
//
// Block operations (op_design.md Block schedule):
//   prepare_zero_page          : once per kernel, one +0.0 page in cb_zero_tile (never popped)
//   store_zero_tiles_block     : every zero-class entry of the block is written from that page,
//                                issued BEFORE waiting on the reader (stall shadow)
//   store_nonzero_tiles_block  : one cb_wait_front(block_tiles), a write per keep/edge slot,
//                                one noc_async_writes_flushed, one cb_pop_front(block_tiles)
//   noc_async_write_barrier once at kernel end.
//
// Raw dataflow for the DRAM page loop: no kernel_lib helper writes interleaved pages by a computed
// page list with a per-tile class source (op_design.md "Helpers considered and rejected").

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
#include "g6_triu_tile_class.hpp"

void kernel_main() {
    constexpr uint32_t cb_input_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t cb_zero_tile = get_compile_time_arg_val(1);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t tensor_w_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t tensor_h_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t tile_stride = get_compile_time_arg_val(5);  // list stride: num_cores (cyclic) or 1 (contiguous)
    constexpr uint32_t page_bytes = get_compile_time_arg_val(6);
    constexpr auto output_args = TensorAccessorArgs<7>();

    const uint32_t output_addr = get_common_arg_val<uint32_t>(0);
    const int32_t d = static_cast<int32_t>(get_common_arg_val<uint32_t>(1));
    const uint32_t first_tile = get_arg_val<uint32_t>(0);
    const uint32_t core_tiles = get_arg_val<uint32_t>(1);

    const auto output_accessor = TensorAccessor(output_args, output_addr, page_bytes);

    // prepare_zero_page
    dataflow_kernel_lib::prepare_zero_tile<cb_zero_tile>();
    cb_wait_front(cb_zero_tile, 1);
    const uint32_t zero_page_addr = get_read_ptr(cb_zero_tile);

    g6_triu::TileCursor cursor = g6_triu::make_cursor<tensor_w_tiles, tensor_h_tiles, tile_stride>(first_tile);

    for (uint32_t m0 = 0; m0 < core_tiles; m0 += block_tiles) {
        const uint32_t n = (core_tiles - m0) < block_tiles ? (core_tiles - m0) : block_tiles;  // ragged in work only
        const g6_triu::TileCursor block_start = cursor;

        // store_zero_tiles_block (independent of the reader: source is the core-local zero page)
        bool any_nonzero = false;
        for (uint32_t s = 0; s < n; ++s) {
            if (g6_triu::classify(cursor.delta(d)) == g6_triu::TileClass::Zero) {
                noc_async_write_tile(cursor.t, output_accessor, zero_page_addr);
            } else {
                any_nonzero = true;
            }
            g6_triu::advance<tensor_w_tiles, tensor_h_tiles, tile_stride>(cursor);
        }

        // store_nonzero_tiles_block
        cb_wait_front(cb_input_tiles, block_tiles);
        if (any_nonzero) {
            const uint32_t block_addr = get_read_ptr(cb_input_tiles);
            g6_triu::TileCursor c = block_start;
            for (uint32_t s = 0; s < n; ++s) {
                if (g6_triu::classify(c.delta(d)) != g6_triu::TileClass::Zero) {
                    noc_async_write_tile(c.t, output_accessor, block_addr + s * page_bytes);
                }
                g6_triu::advance<tensor_w_tiles, tensor_h_tiles, tile_stride>(c);
            }
            noc_async_writes_flushed();  // slots must be read out before the reader may refill them
        }
        cb_pop_front(cb_input_tiles, block_tiles);
    }
    noc_async_write_barrier();
}

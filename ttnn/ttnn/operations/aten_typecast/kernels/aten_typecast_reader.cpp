// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_typecast reader (NCRISC / NoC0) — block operation `load_block`.
//
// Streams this core's contiguous range of interleaved x pages [start_tile, start_tile + core_tiles) into
// cb_input_tiles, one block of block_tiles pages per CB handshake: all of a block's page reads are issued back to back
// and retired by ONE read barrier. The final block of a core transfers only its valid pages but pushes the nominal
// block_tiles, so every CB call uses the same quantum (ring closure, op_design.md -> Mechanism caps).
//
// Raw dataflow (no kernel_lib helper streams TensorAccessor pages into a CB; op_design.md -> API Mapping).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_input_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t in_page_bytes = get_compile_time_arg_val(1);
    constexpr auto x_args = TensorAccessorArgs<2>();

    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t start_tile = get_arg_val<uint32_t>(1);
    const uint32_t core_tiles = get_arg_val<uint32_t>(2);
    const uint32_t num_blocks = get_arg_val<uint32_t>(3);
    const uint32_t block_tiles = get_arg_val<uint32_t>(4);

    const auto x_accessor = TensorAccessor(x_args, x_addr, in_page_bytes);

    uint32_t tile = start_tile;
    uint32_t remaining = core_tiles;
    for (uint32_t block = 0; block < num_blocks; ++block) {
        const uint32_t extent = remaining < block_tiles ? remaining : block_tiles;
        cb_reserve_back(cb_input_tiles, block_tiles);
        uint32_t l1_addr = get_write_ptr(cb_input_tiles);
        for (uint32_t i = 0; i < extent; ++i) {
            noc_async_read_page(tile + i, x_accessor, l1_addr);
            l1_addr += in_page_bytes;
        }
        noc_async_read_barrier();
        cb_push_back(cb_input_tiles, block_tiles);
        tile += extent;
        remaining -= extent;
    }
}

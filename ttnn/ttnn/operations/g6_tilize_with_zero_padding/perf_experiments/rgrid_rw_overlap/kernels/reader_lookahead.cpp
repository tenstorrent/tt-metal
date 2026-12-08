// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// rgrid_rw_overlap candidate reader (NCRISC / NoC0): cross-unit read lookahead.
//
// Same CT/RT interface as the op's R-grid reader, restricted to sub_blocks == 1 and
// block_tile_rows == 1 (one tile row x block_width_tiles per unit, the focus-shape plan).
// CT arg 9 (read_trids in the op) is reused as the LOOKAHEAD: how many units' reads may be in
// flight at once (must be <= the CB depth in units). Each unit's reads are tagged with their own
// transaction id; unit i+1's reads are issued BEFORE unit i's barrier, so the NoC/DRAM request
// stream of a core never drains between units. Units are retired (trid barrier + push) in order.
// Slots are addressed directly (base + (i % lookahead) * unit_bytes) because the CB write pointer
// only advances on push; the padding-row zero fill targets the slot address via CoreLocalMem.
// Not a helper bypass beyond the op's own reader (which already uses raw NoC reads + trids).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"

void kernel_main() {
    constexpr uint32_t cb_rows_in = get_compile_time_arg_val(0);
    constexpr uint32_t block_width_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t block_tile_rows = get_compile_time_arg_val(2);
    constexpr uint32_t num_col_blocks = get_compile_time_arg_val(3);
    constexpr uint32_t tensor_tile_rows = get_compile_time_arg_val(4);
    constexpr uint32_t tile_rows_per_image = get_compile_time_arg_val(5);
    constexpr uint32_t height = get_compile_time_arg_val(6);
    constexpr uint32_t chunk_bytes = get_compile_time_arg_val(7);
    constexpr uint32_t sub_blocks = get_compile_time_arg_val(8);
    constexpr uint32_t lookahead = get_compile_time_arg_val(9);
    constexpr uint32_t stagger = get_compile_time_arg_val(10);
    constexpr uint32_t row_bytes = get_compile_time_arg_val(11);
    constexpr uint32_t rows_per_image = get_compile_time_arg_val(12);
    constexpr uint32_t row_pages = get_compile_time_arg_val(13);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(14);
    constexpr auto input_args = TensorAccessorArgs<15>();

    constexpr uint32_t tile_height = 32;
    constexpr uint32_t unit_bytes = tile_height * chunk_bytes;
    static_assert(sub_blocks == 1, "lookahead reader: sub_blocks == 1 only");
    static_assert(block_tile_rows == 1, "lookahead reader: block_tile_rows == 1 only");
    static_assert(lookahead >= 1 && lookahead <= 15, "transaction ids 1..15");

    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t unit_start = get_arg_val<uint32_t>(1);
    const uint32_t num_units = get_arg_val<uint32_t>(2);

    const auto input = TensorAccessor(input_args, src_addr);
    Noc noc;

    auto read_row = [&](uint32_t row, uint32_t col, uint32_t dst, uint32_t len) {
        if constexpr (row_pages == 1) {
            noc_async_read(input.get_noc_addr(row, col), dst, len);
        } else {
            while (len > 0) {
                const uint32_t pg = col / page_bytes;
                const uint32_t off = col - pg * page_bytes;
                const uint32_t n = (page_bytes - off) < len ? (page_bytes - off) : len;
                noc_async_read(input.get_noc_addr(row * row_pages + pg, off), dst, n);
                col += n;
                dst += n;
                len -= n;
            }
        }
    };
    CircularBuffer cb(cb_rows_in);
    const uint32_t base = cb.get_write_ptr();  // fresh CB: slot 0

    uint32_t issued = 0;
    uint32_t pushed = 0;
    bool zero_pending = false;
    auto retire_oldest = [&]() {
        dataflow_kernel_lib::async_read_barrier_with_trid(noc, (pushed % lookahead) + 1);
        if (zero_pending) {
            noc.write_zeros_l1_barrier();
            zero_pending = false;
        }
        cb.push_back(block_width_tiles);
        ++pushed;
    };

    for (uint32_t u = unit_start; u < unit_start + num_units; ++u) {
        if (issued - pushed == lookahead) {
            retire_oldest();
        }
        cb.reserve_back((issued - pushed + 1) * block_width_tiles);
        const uint32_t slot = base + (issued % lookahead) * unit_bytes;

        const uint32_t tile_row = u / num_col_blocks;
        const uint32_t col_block = u - tile_row * num_col_blocks;
        const uint32_t col_offset = col_block * chunk_bytes;
        const uint32_t image = tile_row / tile_rows_per_image;
        const uint32_t h0 = (tile_row - image * tile_rows_per_image) * tile_height;
        const uint32_t live = (height - h0) < tile_height ? (height - h0) : tile_height;
        const uint32_t block_live = (row_bytes - col_offset) < chunk_bytes ? (row_bytes - col_offset) : chunk_bytes;

        if (block_live < chunk_bytes) {  // W tail: whole slot zeroed and retired before the reads land
            noc.async_write_zeros(CoreLocalMem<uint8_t>(slot), unit_bytes);
            noc.write_zeros_l1_barrier();
        } else if (live < tile_height) {
            noc.async_write_zeros(CoreLocalMem<uint8_t>(slot + live * chunk_bytes), (tile_height - live) * chunk_bytes);
            zero_pending = true;
        }

        dataflow_kernel_lib::set_read_trid(noc, (issued % lookahead) + 1);
        const uint32_t page0 = image * rows_per_image + h0;
        uint32_t r0 = stagger ? (u & (tile_height - 1)) : 0;
        r0 = r0 < live ? r0 : 0;
        for (uint32_t r = r0; r < live; ++r) {
            read_row(page0 + r, col_offset, slot + r * chunk_bytes, block_live);
        }
        for (uint32_t r = 0; r < r0; ++r) {
            read_row(page0 + r, col_offset, slot + r * chunk_bytes, block_live);
        }
        ++issued;
    }
    while (pushed < issued) {
        retire_oldest();
    }
    dataflow_kernel_lib::set_read_trid(noc, 0);
}

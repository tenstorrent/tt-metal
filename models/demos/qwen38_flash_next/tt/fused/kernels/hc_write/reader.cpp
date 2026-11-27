// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Hyper-connection write (tt/fused/hc_write.py), reader. Per output tile, unit u = (tile row u / row_units, then
// v = u % row_units: stream v % streams, column v / streams), row_units = streams * hidden_tiles: the residual tile
// row_units * row + hidden_tiles * stream + column, the block output tile hidden_tiles * row + column and a gain tile
// whose column 0 (rows 0..31) holds column `stream` of gains tile `row`, which the compute broadcasts along the row.
//
// Units go in batches of `batch` (the last one shorter): one NoC barrier per batch. Every batch but the last fills
// exactly half of the double-buffered CBs, so none wraps around a CB's end. The gains tile of a row is read once into
// cb_gain_row (held by this kernel, never pushed), again where a batch crosses into the next row; each unit's gain tile
// is a local copy of 32 words from it.
//
// After upstream's ttnn/fused/gr_write/kernels/reader.cpp (Apache-2.0).
//
// Named compile-time args: cb_res, cb_block, cb_gain, cb_gain_row, hidden_tiles, streams, batch, grid_y.
// Compile-time args: TensorAccessorArgs of residual, block, gains, chained from 0.
// Common runtime args: 0 residual addr, 1 block addr, 2 gains addr, 3 units per core, 4 cores with one more.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t residual_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t block_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t gains_addr = get_common_arg_val<uint32_t>(2);

    constexpr uint32_t cb_res = get_named_compile_time_arg_val("cb_res");
    constexpr uint32_t cb_block = get_named_compile_time_arg_val("cb_block");
    constexpr uint32_t cb_gain = get_named_compile_time_arg_val("cb_gain");
    constexpr uint32_t cb_gain_row = get_named_compile_time_arg_val("cb_gain_row");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t streams = get_named_compile_time_arg_val("streams");
    constexpr uint32_t batch = get_named_compile_time_arg_val("batch");
    constexpr uint32_t grid_y = get_named_compile_time_arg_val("grid_y");
    // This core's units, from its place in the column-major core order (tt/fused/program.py split_work): no per-core
    // runtime args, so a launch sets only the common args (generic_op re-applies per-core args on every launch).
    const uint32_t units_base = get_common_arg_val<uint32_t>(3);
    const uint32_t units_extra = get_common_arg_val<uint32_t>(4);
    const uint32_t core_index = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    const uint32_t first_unit = core_index * units_base + (core_index < units_extra ? core_index : units_extra);
    const uint32_t units = units_base + (core_index < units_extra ? 1 : 0);
    constexpr uint32_t row_units = streams * hidden_tiles;
    constexpr auto residual_args = TensorAccessorArgs<0>();
    constexpr auto block_args = TensorAccessorArgs<residual_args.next_compile_time_args_offset()>();
    constexpr auto gains_args = TensorAccessorArgs<block_args.next_compile_time_args_offset()>();

    const auto residual = TensorAccessor(residual_args, residual_addr);
    const auto block = TensorAccessor(block_args, block_addr);
    const auto gains = TensorAccessor(gains_args, gains_addr);
    const uint32_t tile_bytes = get_tile_size(cb_res);
    const Noc noc;
    DataflowBuffer residual_tile(cb_res);
    DataflowBuffer block_tile(cb_block);
    DataflowBuffer gain_tile(cb_gain);
    DataflowBuffer gain_row(cb_gain_row);
    gain_row.reserve_back(1);  // this kernel's scratch page for the current row's gains tile
    const CoreLocalMem<volatile uint16_t> row_words(gain_row.get_write_ptr());
    uint32_t cached_row = UINT32_MAX;

    const uint32_t end = first_unit + units;
    for (uint32_t u = first_unit; u < end;) {
        uint32_t n = end - u;
        n = n < batch ? n : batch;
        residual_tile.reserve_back(n);
        block_tile.reserve_back(n);
        gain_tile.reserve_back(n);
        const CoreLocalMem<volatile uint16_t> gain_words(gain_tile.get_write_ptr());
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t row = (u + i) / row_units;
            if (row != cached_row) {  // also waits for this batch's reads so far: rare (once per row and core)
                noc.async_read(gains, gain_row, tile_bytes, {.page_id = row}, {.offset_bytes = 0});
                noc.async_read_barrier();
                cached_row = row;
            }
            const uint32_t v = (u + i) % row_units;
            const uint32_t stream = v % streams;
            const uint32_t column = v / streams;
            noc.async_read(
                residual,
                residual_tile,
                tile_bytes,
                {.page_id = row_units * row + hidden_tiles * stream + column},
                {.offset_bytes = i * tile_bytes});
            noc.async_read(
                block,
                block_tile,
                tile_bytes,
                {.page_id = hidden_tiles * row + column},
                {.offset_bytes = i * tile_bytes});
            // bf16 tile element (r, c) is 16-bit word (r >> 4) * 512 + (c >> 4) * 256 + (r & 15) * 16 + (c & 15).
            // Column `stream` of the row's gains into column 0 of every row of this unit's gain tile; columns 16..31
            // are in faces 1 / 3, 256 words on. The other columns are not read (the compute broadcasts column 0).
            const uint32_t column_offset = (stream >> 4) * 256 + (stream & 15);
            const uint32_t tile_words = i * (tile_bytes / 2);
            for (uint32_t r = 0; r < 32; ++r) {
                const uint32_t row_start = (r >> 4) * 512 + (r & 15) * 16;
                gain_words[tile_words + row_start] = row_words[row_start + column_offset];
            }
        }
        noc.async_read_barrier();
        residual_tile.push_back(n);
        block_tile.push_back(n);
        gain_tile.push_back(n);
        u += n;
    }
}

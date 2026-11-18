// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Hyper-connection write (tt/fused/hc_write.py), reader. Per output tile, unit u = (stream u % streams, column
// u / streams): the residual tile hidden_tiles * stream + column, the block output tile `column` and the gains tile
// with its column `stream` copied into column 0 (rows 0..31), which the compute broadcasts along the row.
//
// After upstream's ttnn/fused/gr_write/kernels/reader.cpp (Apache-2.0).
//
// Named compile-time args: cb_res, cb_block, cb_gain, hidden_tiles, streams.
// Compile-time args: TensorAccessorArgs of residual, block, gains, chained from 0.
// Runtime args: 0 residual addr, 1 block addr, 2 gains addr, 3 first unit, 4 units.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t residual_addr = get_arg_val<uint32_t>(0);
    const uint32_t block_addr = get_arg_val<uint32_t>(1);
    const uint32_t gains_addr = get_arg_val<uint32_t>(2);
    const uint32_t first_unit = get_arg_val<uint32_t>(3);
    const uint32_t units = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_res = get_named_compile_time_arg_val("cb_res");
    constexpr uint32_t cb_block = get_named_compile_time_arg_val("cb_block");
    constexpr uint32_t cb_gain = get_named_compile_time_arg_val("cb_gain");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t streams = get_named_compile_time_arg_val("streams");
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

    for (uint32_t u = first_unit; u < first_unit + units; ++u) {
        const uint32_t stream = u % streams;
        const uint32_t column = u / streams;
        residual_tile.reserve_back(1);
        block_tile.reserve_back(1);
        gain_tile.reserve_back(1);
        noc.async_read(
            residual, residual_tile, tile_bytes, {.page_id = hidden_tiles * stream + column}, {.offset_bytes = 0});
        noc.async_read(block, block_tile, tile_bytes, {.page_id = column}, {.offset_bytes = 0});
        noc.async_read(gains, gain_tile, tile_bytes, {.page_id = 0}, {.offset_bytes = 0});
        noc.async_read_barrier();
        // bf16 tile element (r, c) is 16-bit word (r >> 4) * 512 + (c >> 4) * 256 + (r & 15) * 16 + (c & 15).
        // Column `stream` into column 0 of every row; columns 16..31 are in faces 1 / 3, 256 words on.
        const CoreLocalMem<volatile uint16_t> words(gain_tile.get_write_ptr());
        const uint32_t column_offset = (stream >> 4) * 256 + (stream & 15);
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t row_start = (r >> 4) * 512 + (r & 15) * 16;
            words[row_start] = words[row_start + column_offset];
        }
        residual_tile.push_back(1);
        block_tile.push_back(1);
        gain_tile.push_back(1);
    }
}

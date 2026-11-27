// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Hyper-connection stream norm (tt/fused/hc_stream_norm.py), reader. Unit u = (stream u / tile_rows, tile row
// u % tile_rows): stream-major, so a core's units share a stream. Per unit the stream's hidden_tiles residual tiles of
// that row (pages streams * hidden_tiles * row + hidden_tiles * stream + c) into cb_x, chunk tiles per NoC barrier
// (cb_x holds the whole unit: the compute reads it twice), then the stream's norm-scale tiles (fp32, row 0: page
// hidden_tiles * stream + c of the [1, 1, 1, S*H] scale) into cb_w, chunk by chunk. First the SUM reduce scaler.
//
// Named compile-time args: cb_x, cb_w, cb_scaler, hidden_tiles, streams, tile_rows, chunk, grid_y.
// Compile-time args: TensorAccessorArgs of h, scale, chained from 0.
// Common runtime args: 0 h addr, 1 scale addr, 2 units per core, 3 cores with one more (each core's units from its
// place in the column-major core order, tt/fused/program.py split_work: no per-core runtime args).

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"

void kernel_main() {
    const uint32_t h_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t scale_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t units_base = get_common_arg_val<uint32_t>(2);
    const uint32_t units_extra = get_common_arg_val<uint32_t>(3);

    constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");
    constexpr uint32_t cb_w = get_named_compile_time_arg_val("cb_w");
    constexpr uint32_t cb_scaler = get_named_compile_time_arg_val("cb_scaler");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t streams = get_named_compile_time_arg_val("streams");
    constexpr uint32_t tile_rows = get_named_compile_time_arg_val("tile_rows");
    constexpr uint32_t chunk = get_named_compile_time_arg_val("chunk");
    constexpr uint32_t grid_y = get_named_compile_time_arg_val("grid_y");
    constexpr auto h_args = TensorAccessorArgs<0>();
    constexpr auto scale_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();

    const uint32_t core_index = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    const uint32_t first_unit = core_index * units_base + (core_index < units_extra ? core_index : units_extra);
    const uint32_t end = first_unit + units_base + (core_index < units_extra ? 1 : 0);

    dataflow_kernel_lib::prepare_reduce_scaler<cb_scaler, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(1.0f);

    const auto h = TensorAccessor(h_args, h_addr);
    const auto scale = TensorAccessor(scale_args, scale_addr);
    const uint32_t x_bytes = get_tile_size(cb_x);
    const uint32_t w_bytes = get_tile_size(cb_w);
    const Noc noc;
    DataflowBuffer x_tiles(cb_x);
    DataflowBuffer w_tiles(cb_w);

    for (uint32_t u = first_unit; u < end; ++u) {
        const uint32_t stream = u / tile_rows;
        const uint32_t row = u % tile_rows;
        const uint32_t first_page = streams * hidden_tiles * row + hidden_tiles * stream;
        for (uint32_t c0 = 0; c0 < hidden_tiles; c0 += chunk) {
            const uint32_t n = hidden_tiles - c0 < chunk ? hidden_tiles - c0 : chunk;
            x_tiles.reserve_back(n);
            for (uint32_t i = 0; i < n; ++i) {
                noc.async_read(h, x_tiles, x_bytes, {.page_id = first_page + c0 + i}, {.offset_bytes = i * x_bytes});
            }
            noc.async_read_barrier();
            x_tiles.push_back(n);
        }
        for (uint32_t c0 = 0; c0 < hidden_tiles; c0 += chunk) {
            const uint32_t n = hidden_tiles - c0 < chunk ? hidden_tiles - c0 : chunk;
            w_tiles.reserve_back(n);
            for (uint32_t i = 0; i < n; ++i) {
                noc.async_read(
                    scale,
                    w_tiles,
                    w_bytes,
                    {.page_id = hidden_tiles * stream + c0 + i},
                    {.offset_bytes = i * w_bytes});
            }
            noc.async_read_barrier();
            w_tiles.push_back(n);
        }
    }
}

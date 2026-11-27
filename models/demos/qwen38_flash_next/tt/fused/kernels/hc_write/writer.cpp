// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Hyper-connection write (tt/fused/hc_write.py), writer: the output tile of unit u (tile row u / row_units, then
// v = u % row_units: stream v % streams, column v / streams; row_units = streams * hidden_tiles) -> page
// row_units * row + hidden_tiles * stream + column, the residual's layout. Up to `batch` tiles per NoC barrier.
// After upstream's ttnn/fused/gr_write/kernels/writer.cpp (Apache-2.0).
// Named compile-time args: cb_out, hidden_tiles, streams, batch, grid_y. Compile-time args: TensorAccessorArgs(output)
// from 0. Common runtime args: 0 output addr, 1 units per core, 2 cores with one more.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t streams = get_named_compile_time_arg_val("streams");
    constexpr uint32_t batch = get_named_compile_time_arg_val("batch");
    constexpr uint32_t grid_y = get_named_compile_time_arg_val("grid_y");
    // This core's units, from its place in the column-major core order (tt/fused/program.py split_work): no per-core
    // runtime args, so a launch sets only the common args (generic_op re-applies per-core args on every launch).
    const uint32_t units_base = get_common_arg_val<uint32_t>(1);
    const uint32_t units_extra = get_common_arg_val<uint32_t>(2);
    const uint32_t core_index = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    const uint32_t first_unit = core_index * units_base + (core_index < units_extra ? core_index : units_extra);
    const uint32_t units = units_base + (core_index < units_extra ? 1 : 0);
    constexpr uint32_t row_units = streams * hidden_tiles;
    constexpr auto out_args = TensorAccessorArgs<0>();

    const auto out = TensorAccessor(out_args, out_addr);
    const uint32_t tile_bytes = get_tile_size(cb_out);
    const Noc noc;
    DataflowBuffer out_tile(cb_out);
    const uint32_t end = first_unit + units;
    for (uint32_t u = first_unit; u < end;) {
        uint32_t n = end - u;
        n = n < batch ? n : batch;
        out_tile.wait_front(n);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t v = (u + i) % row_units;
            noc.async_write(
                out_tile,
                out,
                tile_bytes,
                {.offset_bytes = i * tile_bytes},
                {.page_id = row_units * ((u + i) / row_units) + hidden_tiles * (v % streams) + v / streams});
        }
        noc.async_write_barrier();
        out_tile.pop_front(n);
        u += n;
    }
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Hyper-connection gate and stream sum (tt/fused/hc_stream_sum.py), reader. Unit u = output tile (tile row
// u / hidden_tiles, column u % hidden_tiles); per unit the gate and xn tiles of every stream s at page
// streams * hidden_tiles * row + hidden_tiles * s + column, stream 0 first. Up to `batch` units per NoC barrier; every
// batch but the last fills half of the double-buffered CBs, so none wraps around a CB's end.
//
// Named compile-time args: cb_gate, cb_xn, hidden_tiles, streams, batch, grid_y.
// Compile-time args: TensorAccessorArgs of gate, xn, chained from 0.
// Common runtime args: 0 gate addr, 1 xn addr, 2 units per core, 3 cores with one more (each core's units from its
// place in the column-major core order, tt/fused/program.py split_work: no per-core runtime args).

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t gate_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t xn_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t units_base = get_common_arg_val<uint32_t>(2);
    const uint32_t units_extra = get_common_arg_val<uint32_t>(3);

    constexpr uint32_t cb_gate = get_named_compile_time_arg_val("cb_gate");
    constexpr uint32_t cb_xn = get_named_compile_time_arg_val("cb_xn");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t streams = get_named_compile_time_arg_val("streams");
    constexpr uint32_t batch = get_named_compile_time_arg_val("batch");
    constexpr uint32_t grid_y = get_named_compile_time_arg_val("grid_y");
    constexpr auto gate_args = TensorAccessorArgs<0>();
    constexpr auto xn_args = TensorAccessorArgs<gate_args.next_compile_time_args_offset()>();

    const uint32_t core_index = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    const uint32_t first_unit = core_index * units_base + (core_index < units_extra ? core_index : units_extra);
    const uint32_t end = first_unit + units_base + (core_index < units_extra ? 1 : 0);

    const auto gate = TensorAccessor(gate_args, gate_addr);
    const auto xn = TensorAccessor(xn_args, xn_addr);
    const uint32_t tile_bytes = get_tile_size(cb_gate);
    const Noc noc;
    DataflowBuffer gate_tiles(cb_gate);
    DataflowBuffer xn_tiles(cb_xn);

    for (uint32_t u = first_unit; u < end;) {
        uint32_t n = end - u;
        n = n < batch ? n : batch;
        gate_tiles.reserve_back(n * streams);
        xn_tiles.reserve_back(n * streams);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t row = (u + i) / hidden_tiles;
            const uint32_t column = (u + i) % hidden_tiles;
            for (uint32_t s = 0; s < streams; ++s) {
                const uint32_t page = streams * hidden_tiles * row + hidden_tiles * s + column;
                const uint32_t offset = (i * streams + s) * tile_bytes;
                noc.async_read(gate, gate_tiles, tile_bytes, {.page_id = page}, {.offset_bytes = offset});
                noc.async_read(xn, xn_tiles, tile_bytes, {.page_id = page}, {.offset_bytes = offset});
            }
        }
        noc.async_read_barrier();
        gate_tiles.push_back(n * streams);
        xn_tiles.push_back(n * streams);
        u += n;
    }
}

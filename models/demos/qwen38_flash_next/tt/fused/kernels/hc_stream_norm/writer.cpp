// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Hyper-connection stream norm (tt/fused/hc_stream_norm.py), writer: unit u's xn tiles (stream u / tile_rows, tile row
// u % tile_rows) -> pages streams * hidden_tiles * row + hidden_tiles * stream + c of xn [1, 1, N, S*H], h's layout;
// chunk tiles per NoC barrier.
// Named compile-time args: cb_out, hidden_tiles, streams, tile_rows, chunk, grid_y. Compile-time args:
// TensorAccessorArgs(xn) from 0. Common runtime args: 0 xn addr, 1 units per core, 2 cores with one more.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t units_base = get_common_arg_val<uint32_t>(1);
    const uint32_t units_extra = get_common_arg_val<uint32_t>(2);
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t streams = get_named_compile_time_arg_val("streams");
    constexpr uint32_t tile_rows = get_named_compile_time_arg_val("tile_rows");
    constexpr uint32_t chunk = get_named_compile_time_arg_val("chunk");
    constexpr uint32_t grid_y = get_named_compile_time_arg_val("grid_y");
    constexpr auto out_args = TensorAccessorArgs<0>();

    const uint32_t core_index = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    const uint32_t first_unit = core_index * units_base + (core_index < units_extra ? core_index : units_extra);
    const uint32_t end = first_unit + units_base + (core_index < units_extra ? 1 : 0);

    const auto out = TensorAccessor(out_args, out_addr);
    const uint32_t tile_bytes = get_tile_size(cb_out);
    const Noc noc;
    DataflowBuffer out_tiles(cb_out);
    for (uint32_t u = first_unit; u < end; ++u) {
        const uint32_t first_page = streams * hidden_tiles * (u % tile_rows) + hidden_tiles * (u / tile_rows);
        for (uint32_t c0 = 0; c0 < hidden_tiles; c0 += chunk) {
            out_tiles.wait_front(chunk);
            for (uint32_t i = 0; i < chunk; ++i) {
                noc.async_write(
                    out_tiles, out, tile_bytes, {.offset_bytes = i * tile_bytes}, {.page_id = first_page + c0 + i});
            }
            noc.async_write_barrier();
            out_tiles.pop_front(chunk);
        }
    }
}

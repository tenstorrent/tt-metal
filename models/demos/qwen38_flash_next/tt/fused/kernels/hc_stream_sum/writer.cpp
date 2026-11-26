// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Hyper-connection gate and stream sum (tt/fused/hc_stream_sum.py), writer: the output tile of unit u -> page u of x
// [1, 1, N, H] (tile row u / hidden_tiles, column u % hidden_tiles). Up to `batch` tiles per NoC barrier.
// Named compile-time args: cb_out, batch, grid_y. Compile-time args: TensorAccessorArgs(x) from 0.
// Common runtime args: 0 x addr, 1 units per core, 2 cores with one more (as the reader's).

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
    constexpr uint32_t batch = get_named_compile_time_arg_val("batch");
    constexpr uint32_t grid_y = get_named_compile_time_arg_val("grid_y");
    constexpr auto out_args = TensorAccessorArgs<0>();

    const uint32_t core_index = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    const uint32_t first_unit = core_index * units_base + (core_index < units_extra ? core_index : units_extra);
    const uint32_t end = first_unit + units_base + (core_index < units_extra ? 1 : 0);

    const auto out = TensorAccessor(out_args, out_addr);
    const uint32_t tile_bytes = get_tile_size(cb_out);
    const Noc noc;
    DataflowBuffer out_tile(cb_out);
    for (uint32_t u = first_unit; u < end;) {
        uint32_t n = end - u;
        n = n < batch ? n : batch;
        out_tile.wait_front(n);
        for (uint32_t i = 0; i < n; ++i) {
            noc.async_write(out_tile, out, tile_bytes, {.offset_bytes = i * tile_bytes}, {.page_id = u + i});
        }
        noc.async_write_barrier();
        out_tile.pop_front(n);
        u += n;
    }
}

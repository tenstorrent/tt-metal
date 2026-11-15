// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Hyper-connection write (tt/fused/hc_write.py), writer: the output tile of unit u (stream u % streams, column
// u / streams) -> page hidden_tiles * stream + column, the residual's layout.
// After upstream's ttnn/fused/gr_write/kernels/writer.cpp (Apache-2.0).
// Named compile-time args: cb_out, hidden_tiles, streams. Compile-time args: TensorAccessorArgs(output) from 0.
// Runtime args: 0 output addr, 1 first unit, 2 units.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t first_unit = get_arg_val<uint32_t>(1);
    const uint32_t units = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t streams = get_named_compile_time_arg_val("streams");
    constexpr auto out_args = TensorAccessorArgs<0>();

    const auto out = TensorAccessor(out_args, out_addr);
    const uint32_t tile_bytes = get_tile_size(cb_out);
    const Noc noc;
    DataflowBuffer out_tile(cb_out);
    for (uint32_t u = first_unit; u < first_unit + units; ++u) {
        out_tile.wait_front(1);
        noc.async_write(
            out_tile, out, tile_bytes, {.offset_bytes = 0}, {.page_id = hidden_tiles * (u % streams) + u / streams});
        noc.async_write_barrier();
        out_tile.pop_front(1);
    }
}

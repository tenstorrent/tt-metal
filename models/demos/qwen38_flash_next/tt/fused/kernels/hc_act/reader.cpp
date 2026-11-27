// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Hyper-connection activation (tt/fused/hc_act.py), reader: unit u = di tile u (tile row u / di_tiles, column
// u % di_tiles; di is fp32 [1, 1, N, di_tiles * 32]) into cb_di, `batch` tiles per NoC barrier (the last batch shorter;
// every other batch fills half of the double-buffered CB, so none wraps around its end).
// Named compile-time args: cb_di, batch, grid_y. Compile-time args: TensorAccessorArgs(di) from 0.
// Common runtime args: 0 di addr, 1 units per core, 2 cores with one more (each core's units from its place in the
// column-major core order, tt/fused/program.py split_work: no per-core runtime args).

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t di_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t units_base = get_common_arg_val<uint32_t>(1);
    const uint32_t units_extra = get_common_arg_val<uint32_t>(2);
    constexpr uint32_t cb_di = get_named_compile_time_arg_val("cb_di");
    constexpr uint32_t batch = get_named_compile_time_arg_val("batch");
    constexpr uint32_t grid_y = get_named_compile_time_arg_val("grid_y");
    constexpr auto di_args = TensorAccessorArgs<0>();

    const uint32_t core_index = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    const uint32_t first_unit = core_index * units_base + (core_index < units_extra ? core_index : units_extra);
    const uint32_t end = first_unit + units_base + (core_index < units_extra ? 1 : 0);

    const auto di = TensorAccessor(di_args, di_addr);
    const uint32_t tile_bytes = get_tile_size(cb_di);
    const Noc noc;
    DataflowBuffer di_tiles(cb_di);
    for (uint32_t u = first_unit; u < end;) {
        uint32_t n = end - u;
        n = n < batch ? n : batch;
        di_tiles.reserve_back(n);
        for (uint32_t i = 0; i < n; ++i) {
            noc.async_read(di, di_tiles, tile_bytes, {.page_id = u + i}, {.offset_bytes = i * tile_bytes});
        }
        noc.async_read_barrier();
        di_tiles.push_back(n);
        u += n;
    }
}

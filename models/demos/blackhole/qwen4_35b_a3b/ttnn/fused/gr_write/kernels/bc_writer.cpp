// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_write, "bc" form: the `cols` output tiles of (branch, first column) go to pages hidden_tiles * branch + first + j.
// Named compile-time args: cb_out, hidden_tiles, cols.  Compile-time args: TensorAccessorArgs(output) from 0.
// Runtime args: 0 output addr, 1 branch, 2 first column.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t branch = get_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t cols = get_named_compile_time_arg_val("cols");
    constexpr auto out_args = TensorAccessorArgs<0>();

    const auto out = TensorAccessor(out_args, out_addr);
    const uint32_t tile_bytes = get_tile_size(cb_out);
    const Noc noc;
    DataflowBuffer out_tiles(cb_out);
    out_tiles.wait_front(cols);
    for (uint32_t j = 0; j < cols; ++j) {
        noc.async_write(
            out_tiles,
            out,
            tile_bytes,
            {.offset_bytes = j * tile_bytes},
            {.page_id = hidden_tiles * branch + first + j});
    }
    noc.async_write_barrier();
    out_tiles.pop_front(cols);
}

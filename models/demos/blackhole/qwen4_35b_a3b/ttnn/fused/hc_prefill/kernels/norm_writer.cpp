// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// hc_prefill norm, writer: nws tile (rt, b * 64 + ht) of the flat [M, 8192] tensor = page rt * 256 + b * 64 + ht, in
// chunks of `chunk` tiles.  Named compile-time args: cb_out, hidden_tiles, chunk, branches.  Compile-time args:
// TensorAccessorArgs(nws).  Runtime args: 0 nws addr, 1 branch, 2 first row tile, 3 row-tile count.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t nws_addr = get_arg_val<uint32_t>(0);
    const uint32_t branch = get_arg_val<uint32_t>(1);
    const uint32_t rt0 = get_arg_val<uint32_t>(2);
    const uint32_t rt_count = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t chunk = get_named_compile_time_arg_val("chunk");
    constexpr uint32_t branches = get_named_compile_time_arg_val("branches");
    constexpr auto nws_args = TensorAccessorArgs<0>();

    const auto nws = TensorAccessor(nws_args, nws_addr);
    const uint32_t tile_bytes = get_tile_size(cb_out);
    const Noc noc;
    DataflowBuffer out(cb_out);
    for (uint32_t k = 0; k < rt_count; ++k) {
        const uint32_t row_page = (rt0 + k) * branches * hidden_tiles + branch * hidden_tiles;
        for (uint32_t c = 0; c < hidden_tiles / chunk; ++c) {
            out.wait_front(chunk);
            for (uint32_t j = 0; j < chunk; ++j) {
                noc.async_write(
                    out, nws, tile_bytes, {.offset_bytes = j * tile_bytes}, {.page_id = row_page + c * chunk + j});
            }
            noc.async_write_barrier();
            out.pop_front(chunk);
        }
    }
}

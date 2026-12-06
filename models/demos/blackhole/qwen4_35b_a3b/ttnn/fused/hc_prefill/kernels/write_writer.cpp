// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// hc_prefill write, writer: the unit's 4 x cols output tiles to pages (b * mt + rt) * 64 + first + j of the new
// residual [1, 4, M, 2048].  Named compile-time args: cb_out, cols, chunks.  Compile-time args:
// TensorAccessorArgs(output).  Runtime args: 0 output addr, 1 first unit, 2 unit count, 3 row tiles of R (mt).

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t unit0 = get_arg_val<uint32_t>(1);
    const uint32_t unit_count = get_arg_val<uint32_t>(2);
    const uint32_t mt = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t cols = get_named_compile_time_arg_val("cols");
    constexpr uint32_t chunks = get_named_compile_time_arg_val("chunks");
    constexpr uint32_t hidden_tiles = 64;
    constexpr uint32_t branches = 4;
    constexpr auto out_args = TensorAccessorArgs<0>();

    const auto out = TensorAccessor(out_args, out_addr);
    const uint32_t tile_bytes = get_tile_size(cb_out);
    const Noc noc;
    DataflowBuffer out_tiles(cb_out);
    for (uint32_t u = 0; u < unit_count; ++u) {
        const uint32_t rt = (unit0 + u) / chunks;
        const uint32_t first = ((unit0 + u) % chunks) * cols;
        out_tiles.wait_front(branches * cols);
        for (uint32_t b = 0; b < branches; ++b) {
            for (uint32_t j = 0; j < cols; ++j) {
                noc.async_write(
                    out_tiles,
                    out,
                    tile_bytes,
                    {.offset_bytes = (b * cols + j) * tile_bytes},
                    {.page_id = (b * mt + rt) * hidden_tiles + first + j});
            }
        }
        noc.async_write_barrier();
        out_tiles.pop_front(branches * cols);
    }
}

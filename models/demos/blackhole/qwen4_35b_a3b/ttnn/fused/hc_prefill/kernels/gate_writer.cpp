// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// hc_prefill gate, writer: the block tiles (rt, ht0 + j) = page rt * 64 + ht0 + j of [M, 2048].  Named compile-time
// args: cb_out, cols.  Compile-time args: TensorAccessorArgs(block).  Runtime args: 0 block addr, 1 ht0, 2 first row
// tile, 3 row-tile count.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t block_addr = get_arg_val<uint32_t>(0);
    const uint32_t ht0 = get_arg_val<uint32_t>(1);
    const uint32_t rt0 = get_arg_val<uint32_t>(2);
    const uint32_t rt_count = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t cols = get_named_compile_time_arg_val("cols");
    constexpr uint32_t hidden_tiles = 64;
    constexpr auto block_args = TensorAccessorArgs<0>();

    const auto block = TensorAccessor(block_args, block_addr);
    const uint32_t tile_bytes = get_tile_size(cb_out);
    const Noc noc;
    DataflowBuffer out(cb_out);
    for (uint32_t k = 0; k < rt_count; ++k) {
        out.wait_front(cols);
        for (uint32_t j = 0; j < cols; ++j) {
            noc.async_write(
                out,
                block,
                tile_bytes,
                {.offset_bytes = j * tile_bytes},
                {.page_id = (rt0 + k) * hidden_tiles + ht0 + j});
        }
        noc.async_write_barrier();
        out.pop_front(cols);
    }
}

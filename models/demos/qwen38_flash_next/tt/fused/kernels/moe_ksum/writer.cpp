// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// MoE decode weighted sum over k (tt/fused/moe_ksum.py), writer: output column c is tile c of the [1, 1, N, H] TILE
// output (one tile row).
//
// Named compile-time args: cb_out.
// Compile-time args: TensorAccessorArgs of the output.
// Runtime args: 0 output addr, 1 first column, 2 columns.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t first_column = get_arg_val<uint32_t>(1);
    const uint32_t columns = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr auto out_args = TensorAccessorArgs<0>();

    const auto out = TensorAccessor(out_args, out_addr);
    const uint32_t tile_bytes = get_tile_size(cb_out);
    const Noc noc;
    DataflowBuffer out_tile(cb_out);
    for (uint32_t c = first_column; c < first_column + columns; ++c) {
        out_tile.wait_front(1);
        noc.async_write(out_tile, out, tile_bytes, {.offset_bytes = 0}, {.page_id = c});
        noc.async_write_barrier();
        out_tile.pop_front(1);
    }
}

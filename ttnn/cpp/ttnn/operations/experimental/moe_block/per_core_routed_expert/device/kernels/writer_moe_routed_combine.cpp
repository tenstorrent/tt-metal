// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// moe_routed_combine, writer: per token tile u and column block b the block_tiles output tiles, pages
// u * d_tiles + b * block_tiles + i of the [N, d] TILE output.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t DT = get_named_compile_time_arg_val("d_tiles");
    constexpr uint32_t DB = get_named_compile_time_arg_val("block_tiles");
    constexpr uint32_t num_units = get_named_compile_time_arg_val("num_units");
    constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");
    constexpr uint32_t grid_y = get_named_compile_time_arg_val("grid_y");
    constexpr auto out_args = TensorAccessorArgs<0>();

    Noc noc;
    CircularBuffer cbo(cb_out);
    const uint32_t page = cbo.get_tile_size();
    const auto out_acc = TensorAccessor(out_args, get_common_arg_val<uint32_t>(0), page);

    const uint32_t me = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    constexpr uint32_t BASE = num_units / num_cores, REM = num_units % num_cores;
    const uint32_t count = BASE + (me < REM ? 1 : 0);
    const uint32_t start = me * BASE + (me < REM ? me : REM);

    for (uint32_t u = start; u < start + count; ++u) {
        for (uint32_t b = 0; b < DT / DB; ++b) {
            cbo.wait_front(DB);
            for (uint32_t i = 0; i < DB; ++i) {
                noc.async_write(cbo, out_acc, page, {.offset_bytes = i * page}, {.page_id = u * DT + b * DB + i});
            }
            noc.async_write_barrier();
            cbo.pop_front(DB);
        }
    }
}

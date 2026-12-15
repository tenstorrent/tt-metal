// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t tile_start = get_arg_val<uint32_t>(1);
    const uint32_t tile_count = get_arg_val<uint32_t>(2);
    const uint32_t tile_stride = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_out_id = get_compile_time_arg_val(0);
    constexpr uint32_t blk = get_compile_time_arg_val(1);
    constexpr uint32_t TILE_BYTES = get_compile_time_arg_val(2);
    constexpr auto out_args = TensorAccessorArgs<3>();

    const auto sout = TensorAccessor(out_args, out_addr);
    const Noc noc;
    CircularBuffer cb_out(cb_out_id);

    uint32_t t = 0;
    while (t < tile_count) {
        const uint32_t n = (tile_count - t < blk) ? (tile_count - t) : blk;
        cb_out.wait_front(n);
        for (uint32_t i = 0; i < n; ++i) {
            noc.async_write(
                cb_out,
                sout,
                TILE_BYTES,
                {.offset_bytes = i * TILE_BYTES},
                {.page_id = tile_start + (t + i) * tile_stride, .offset_bytes = 0});
        }
        noc.async_writes_flushed();
        cb_out.pop_front(n);
        t += n;
    }
    noc.async_write_barrier();
}

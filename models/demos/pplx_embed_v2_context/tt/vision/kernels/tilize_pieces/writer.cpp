// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer of tilize_pieces: tile rows [start, start + count) of the interleaved output.
// Compile-time args: tiles per row, TensorAccessorArgs(out)
// Runtime args: count, start, output address

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr auto args = TensorAccessorArgs<1>();
    constexpr uint32_t cb = tt::CBIndex::c_16;
    const uint32_t count = get_arg_val<uint32_t>(0);
    const uint32_t start = get_arg_val<uint32_t>(1);
    const auto out = TensorAccessor(args, get_arg_val<uint32_t>(2));
    const uint32_t bytes = get_tile_size(cb);

    for (uint32_t t = start; t < start + count; ++t) {
        cb_wait_front(cb, Wt);
        uint32_t src = get_read_ptr(cb);
        for (uint32_t i = 0; i < Wt; ++i) {
            noc_async_write(src, out.get_noc_addr(t * Wt + i), bytes);
            src += bytes;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb, Wt);
    }
    noc_async_write_barrier();
}

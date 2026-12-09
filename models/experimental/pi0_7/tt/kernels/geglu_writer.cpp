// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Fused geglu: writer. Output tiles t0 .. t0 + n - 1 of [M, F]. Runtime args: out_addr, t0, n
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr auto ta_o = TensorAccessorArgs<0>();
    const uint32_t o_addr = get_arg_val<uint32_t>(0);
    const uint32_t t0 = get_arg_val<uint32_t>(1);
    const uint32_t n = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_out = 16;
    const uint32_t tb = get_tile_size(cb_out);
    const auto acc = TensorAccessor(ta_o, o_addr, tb);
    for (uint32_t t = t0; t < t0 + n; ++t) {
        cb_wait_front(cb_out, 1);
        noc_async_write_page(t, acc, get_read_ptr(cb_out));
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 1);
    }
    noc_async_write_barrier();
}

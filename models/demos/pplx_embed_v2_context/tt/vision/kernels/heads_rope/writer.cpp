// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer of heads_rope: q, k, v tiles of unit u = row * H + h into [B, H, S, 64] tensors.
// Compile-time args: H, St, TensorAccessorArgs(q), (k), (v)
// Runtime args: q_addr, k_addr, v_addr, count, start

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t q_addr = get_arg_val<uint32_t>(0);
    const uint32_t k_addr = get_arg_val<uint32_t>(1);
    const uint32_t v_addr = get_arg_val<uint32_t>(2);
    const uint32_t count = get_arg_val<uint32_t>(3);
    const uint32_t start = get_arg_val<uint32_t>(4);
    constexpr uint32_t H = get_compile_time_arg_val(0);
    constexpr uint32_t St = get_compile_time_arg_val(1);
    constexpr auto q_args = TensorAccessorArgs<2>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();

    Noc noc;
    CircularBuffer cb_o(tt::CBIndex::c_16);  // [q0 q1 k0 k1 v0 v1] per unit
    const uint32_t bytes = get_tile_size(tt::CBIndex::c_16);
    const auto q = TensorAccessor(q_args, q_addr);
    const auto k = TensorAccessor(k_args, k_addr);
    const auto v = TensorAccessor(v_args, v_addr);

    for (uint32_t u = start; u < start + count; ++u) {
        const uint32_t row = u / H;
        const uint32_t page = ((row / St) * H * St + (u % H) * St + row % St) * 2;
        cb_o.wait_front(6);
        for (uint32_t i = 0; i < 2; ++i) {
            noc.async_write(cb_o, q, bytes, {.offset_bytes = i * bytes}, {.page_id = page + i});
            noc.async_write(cb_o, k, bytes, {.offset_bytes = (2 + i) * bytes}, {.page_id = page + i});
            noc.async_write(cb_o, v, bytes, {.offset_bytes = (4 + i) * bytes}, {.page_id = page + i});
        }
        noc.async_writes_flushed();
        cb_o.pop_front(6);
    }
    noc.async_write_barrier();
}

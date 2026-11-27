// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// MEASUREMENT ONLY: the n output tiles of c_16 to the output tensor. CT args: n, then its TensorAccessorArgs.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t n = get_compile_time_arg_val(0);
    constexpr auto ao = TensorAccessorArgs<1>();
    const uint32_t p = get_local_cb_interface(16).fifo_page_size;
    const auto t = TensorAccessor(ao, get_arg_val<uint32_t>(0), p);
    cb_wait_front(16, n);
    for (uint32_t i = 0; i < n; ++i) {
        noc_async_write(get_read_ptr(16) + i * p, t.get_noc_addr(i), p);
    }
    noc_async_write_barrier();
    cb_pop_front(16, n);
}

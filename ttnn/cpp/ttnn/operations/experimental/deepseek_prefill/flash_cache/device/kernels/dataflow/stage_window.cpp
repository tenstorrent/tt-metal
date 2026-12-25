// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "window_requests.hpp"

void kernel_main() {
    constexpr auto ma = TensorAccessorArgs<1>();
    constexpr auto va = TensorAccessorArgs<ma.next_compile_time_args_offset()>();
    constexpr auto sa = TensorAccessorArgs<va.next_compile_time_args_offset()>();
    const auto meta = TensorAccessor(ma, get_arg_val<uint32_t>(0), 12);
    const auto values = TensorAccessor(va, get_arg_val<uint32_t>(1), 1024);
    const auto shard = TensorAccessor(sa, get_arg_val<uint32_t>(2), 1024);
    const uint32_t worker = get_arg_val<uint32_t>(4);
    const uint32_t buf = (get_write_ptr(0) + 63) & ~63u;
    noc_async_read(meta.get_noc_addr(0), buf, 12);
    noc_async_read_barrier();
    const uint32_t slot = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
    if (slot >= get_compile_time_arg_val(0)) {
        return;
    }
    for (uint32_t i = worker; i < flash_window::stripe; i += 32) {
        noc_async_read(values.get_noc_addr(i), buf, 1024);
        noc_async_read_barrier();
        noc_async_write(buf, shard.get_noc_addr(slot * 480 + 320 + i), 1024);
        noc_async_write_barrier();
    }
}

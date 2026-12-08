// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Verify head collapse tail (DSV41_HEAD_COLLTAIL), writer: this core's fp32 column tiles of x and x * x.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_xx = get_compile_time_arg_val(1);
    constexpr auto x_args = TensorAccessorArgs<2>();
    constexpr auto xx_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const uint32_t j0 = get_arg_val<uint32_t>(0);
    const uint32_t nt = get_arg_val<uint32_t>(1);
    Noc noc;
    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), 4096);
    const auto xx_acc = TensorAccessor(xx_args, get_common_arg_val<uint32_t>(1), 4096);
    experimental::CB cx(cb_x), cxx(cb_xx);
    for (uint32_t k = 0; k < nt; ++k) {
        cx.wait_front(1);
        cxx.wait_front(1);
        noc.async_write(cx, x_acc, 4096, {.offset_bytes = 0}, {.page_id = j0 + k, .offset_bytes = 0});
        noc.async_write(cxx, xx_acc, 4096, {.offset_bytes = 0}, {.page_id = j0 + k, .offset_bytes = 0});
        noc.async_write_barrier();
        cx.pop_front(1);
        cxx.pop_front(1);
    }
}

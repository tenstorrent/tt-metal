// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Verify head norm apply (DSV41_HEAD_NORMAPPLY), writer: this core's bf16 output column tiles.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t cb_o = get_compile_time_arg_val(0);
    constexpr auto o_args = TensorAccessorArgs<1>();
    const uint32_t j0 = get_arg_val<uint32_t>(0);
    const uint32_t nt = get_arg_val<uint32_t>(1);
    Noc noc;
    const auto o_acc = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0), 2048);
    experimental::CB co(cb_o);
    for (uint32_t t = 0; t < nt; ++t) {
        co.wait_front(1);
        noc.async_write(co, o_acc, 2048, {.offset_bytes = 0}, {.page_id = j0 + t, .offset_bytes = 0});
        noc.async_write_barrier();
        co.pop_front(1);
    }
}

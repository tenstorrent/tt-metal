// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Drafter router front (DSV41_DRAFT_ROUTER_PRE), writer (BRISC): tile t of score and of rank.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t cb_s = get_compile_time_arg_val(0);
    constexpr uint32_t cb_r = get_compile_time_arg_val(1);
    constexpr auto s_args = TensorAccessorArgs<2>();
    constexpr auto r_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();

    const uint32_t t = get_arg_val<uint32_t>(0);
    Noc noc;
    const auto s_acc = TensorAccessor(s_args, get_common_arg_val<uint32_t>(0), 4096);
    const auto r_acc = TensorAccessor(r_args, get_common_arg_val<uint32_t>(1), 4096);
    experimental::CB cs(cb_s), cr(cb_r);
    cs.wait_front(1);
    cr.wait_front(1);
    noc.async_write(cs, s_acc, 4096, {.offset_bytes = 0}, {.page_id = t, .offset_bytes = 0});
    noc.async_write(cr, r_acc, 4096, {.offset_bytes = 0}, {.page_id = t, .offset_bytes = 0});
    noc.async_write_barrier();
    cs.pop_front(1);
    cr.pop_front(1);
}

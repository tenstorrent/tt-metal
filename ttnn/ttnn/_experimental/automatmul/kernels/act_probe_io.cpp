// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul measurement kernel (not used by the op): data movement for act_probe.cpp. Reads 8 tiles of the input
// (interleaved) into cb 0, then writes the compute's one result page (cb 16) to page 0 of the output.
// Runtime args: 0 input address, 1 output address. Compile-time args: input then output TensorAccessor args.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_in = 0;
    constexpr uint32_t cb_out = 16;
    constexpr auto in_args = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    const auto s_in = TensorAccessor(in_args, get_arg_val<uint32_t>(0));
    const auto s_out = TensorAccessor(out_args, get_arg_val<uint32_t>(1));
    cb_reserve_back(cb_in, 8);
    uint32_t l1 = get_write_ptr(cb_in);
    for (uint32_t i = 0; i < 8; ++i) {
        noc_async_read_page(i, s_in, l1);
        l1 += get_tile_size(cb_in);
    }
    noc_async_read_barrier();
    cb_push_back(cb_in, 8);
    cb_wait_front(cb_out, 1);
    noc_async_write_page(0, s_out, get_read_ptr(cb_out));
    noc_async_write_barrier();
    cb_pop_front(cb_out, 1);
}

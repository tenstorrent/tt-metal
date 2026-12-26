// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gdn_lanes convolution, writer: the core's tile to page t of the output.
// Compile-time args: TensorAccessorArgs output.  Runtime args: 0 output address, 1 t.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t CB_OUT = 17;
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0));
    cb_wait_front(CB_OUT, 1);
    noc_async_write(get_read_ptr(CB_OUT), out.get_noc_addr(get_arg_val<uint32_t>(1)), 2048);
    noc_async_write_barrier();
    cb_pop_front(CB_OUT, 1);
}

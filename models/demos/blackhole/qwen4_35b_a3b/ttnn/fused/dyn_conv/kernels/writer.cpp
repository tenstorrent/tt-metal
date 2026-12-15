// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// dyn_conv, writer: tile column c of the output (bf16 TILE [1,1,32,H], page c). Named compile-time args: cb_out.
// TensorAccessorArgs from 0: out. Runtime args: 0 out addr, 1 first, 2 units.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0));
    const uint32_t first = get_arg_val<uint32_t>(1), units = get_arg_val<uint32_t>(2);
    const Noc noc;
    CircularBuffer OUT(cb_out);
    for (uint32_t c = first; c < first + units; ++c) {
        OUT.wait_front(1);
        noc.async_write(
            CoreLocalMem<uint32_t>(OUT.get_read_ptr()),
            out,
            2048,
            {.offset_bytes = 0},
            {.page_id = c, .offset_bytes = 0});
        noc.async_write_barrier();
        OUT.pop_front(1);
    }
}

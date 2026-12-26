// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Shared expert activation, writer.
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"
void kernel_main() {
    const uint32_t addr = get_arg_val<uint32_t>(0), scalar_addr = get_arg_val<uint32_t>(1),
                   first = get_arg_val<uint32_t>(2), end = get_arg_val<uint32_t>(3);
    constexpr uint32_t half = get_named_compile_time_arg_val("half");
    constexpr auto args = TensorAccessorArgs<0>();
    constexpr auto scalar_args = TensorAccessorArgs<args.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(args, addr);
    const auto scalar = TensorAccessor(scalar_args, scalar_addr);
    for (uint32_t u = first; u < end; ++u) {
        cb_wait_front(16, 1);
        const uint32_t at = u % (half + 1), row = u / (half + 1);
        noc_async_write(
            get_read_ptr(16),
            at == half ? scalar.get_noc_addr(row) : out.get_noc_addr(row * half + at),
            get_tile_size(16));
        noc_async_writes_flushed();
        cb_pop_front(16, 1);
    }
    noc_async_write_barrier();
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Gated rows, writer: both outputs, four tiles of each at a time.
#include "ple_common.h"
void kernel_main() {
    const uint32_t first = get_arg_val<uint32_t>(2), end = get_arg_val<uint32_t>(3);
    constexpr auto gated_args = TensorAccessorArgs<0>();
    constexpr auto normalized_args = TensorAccessorArgs<gated_args.next_compile_time_args_offset()>();
    const auto gated = TensorAccessor(gated_args, get_arg_val<uint32_t>(0));
    const auto normalized = TensorAccessor(normalized_args, get_arg_val<uint32_t>(1));
    const auto send = [](const auto& tensor, uint32_t cb, uint32_t page) {
        cb_wait_front(cb, 4);
        for (uint32_t j = 0; j < 4; ++j) {
            noc_async_write(get_read_ptr(cb) + j * 2048, tensor.get_noc_addr(page + j), 2048);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb, 4);
    };
    for (uint32_t i = first * hidden; i < end * hidden; i += 4) {
        send(gated, 16, i);
        send(normalized, 17, i);
    }
    noc_async_write_barrier();
}

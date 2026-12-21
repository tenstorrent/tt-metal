// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "history_layout.hpp"

constexpr uint32_t capacity = get_compile_time_arg_val(0);
constexpr uint32_t width = get_compile_time_arg_val(1);
constexpr auto meta_args = TensorAccessorArgs<2>();
constexpr auto gathered_args = TensorAccessorArgs<meta_args.next_compile_time_args_offset()>();
constexpr auto active_args = TensorAccessorArgs<gathered_args.next_compile_time_args_offset()>();

void kernel_main() {
    auto meta = TensorAccessor(meta_args, get_arg_val<uint32_t>(0), 12);
    auto gathered = TensorAccessor(gathered_args, get_arg_val<uint32_t>(1), width);
    auto active = TensorAccessor(active_args, get_arg_val<uint32_t>(2), width);
    const uint32_t worker = get_arg_val<uint32_t>(4);
    const uint32_t buf = (get_write_ptr(0) + 63) & ~63u;
    noc_async_read(meta.get_noc_addr(0), buf, 12);
    noc_async_read_barrier();
    const uint32_t stop = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf)[2] / 64 * 32;
    if (stop > capacity) {
        return;
    }
    // Commit granularity is 32 pairs. A 16-row read never crosses a stripe.
    for (uint32_t row = worker * 16; row < stop; row += 32 * 16) {
        const uint32_t first = flash_pairs::gathered_row(row, flash_pairs::stride(capacity));
        for (uint32_t j = 0; j < 16; ++j) {
            noc_async_read(gathered.get_noc_addr(first + j), buf + j * width, width);
        }
        noc_async_read_barrier();
        for (uint32_t j = 0; j < 16; ++j) {
            noc_async_write(buf + j * width, active.get_noc_addr(row + j), width);
        }
        noc_async_write_barrier();
    }
}

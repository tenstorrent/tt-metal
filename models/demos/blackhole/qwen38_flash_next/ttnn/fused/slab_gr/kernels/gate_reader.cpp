// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// GR gate: unit u = `block` consecutive output tiles of a row tile: per output tile the branches' up tiles and
// normalized tiles, both from the flat [row tile, (branch, hidden)] rows.
#include "streams.h"
void kernel_main() {
    const uint32_t up_addr = get_arg_val<uint32_t>(0), norm_addr = get_arg_val<uint32_t>(1),
                   first = get_arg_val<uint32_t>(2), count = get_arg_val<uint32_t>(3);
    constexpr uint32_t hidden = get_named_compile_time_arg_val("hidden"),
                       block = get_named_compile_time_arg_val("block"),
                       branches = get_named_compile_time_arg_val("branches");
    constexpr auto up_args = TensorAccessorArgs<0>();
    constexpr auto norm_args = TensorAccessorArgs<up_args.next_compile_time_args_offset()>();
    const auto up = TensorAccessor(up_args, up_addr);
    const auto norm = TensorAccessor(norm_args, norm_addr);
    const uint32_t bytes = get_tile_size(0);
    for (uint32_t u = first * block; u < (first + count) * block; u += block) {
        cb_reserve_back(0, block * branches);
        cb_reserve_back(1, block * branches);
        uint32_t a = get_write_ptr(0), n = get_write_ptr(1);
        for (uint32_t i = 0; i < block; ++i) {
            const uint32_t page = (u + i) / hidden * hidden * branches + (u + i) % hidden;
            a = read_pages(up, page, branches, a, bytes, hidden);
            n = read_pages(norm, page, branches, n, bytes, hidden);
        }
        noc_async_read_barrier();
        cb_push_back(0, block * branches);
        cb_push_back(1, block * branches);
    }
}

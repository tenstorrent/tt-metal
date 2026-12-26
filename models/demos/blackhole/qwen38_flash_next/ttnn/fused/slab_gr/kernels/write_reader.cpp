// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// GR write: unit u = `block` consecutive residual tiles of (branch b, row tile t): the residual, the block output's
// tiles of the same hidden columns and the branch's coefficient tile.
#include "streams.h"
void kernel_main() {
    const uint32_t residual_addr = get_arg_val<uint32_t>(0), hidden_addr = get_arg_val<uint32_t>(1),
                   coef_addr = get_arg_val<uint32_t>(2), first = get_arg_val<uint32_t>(3),
                   count = get_arg_val<uint32_t>(4);
    constexpr uint32_t hidden = get_named_compile_time_arg_val("hidden"),
                       block = get_named_compile_time_arg_val("block"),
                       tile_rows = get_named_compile_time_arg_val("tile_rows");
    constexpr uint32_t blocks = hidden / block;
    constexpr auto residual_args = TensorAccessorArgs<0>();
    constexpr auto hidden_args = TensorAccessorArgs<residual_args.next_compile_time_args_offset()>();
    constexpr auto coef_args = TensorAccessorArgs<hidden_args.next_compile_time_args_offset()>();
    const auto residual = TensorAccessor(residual_args, residual_addr);
    const auto rows = TensorAccessor(hidden_args, hidden_addr);
    const auto coef = TensorAccessor(coef_args, coef_addr);
    const uint32_t bytes = get_tile_size(0), rows_bytes = get_tile_size(1);
    constexpr uint32_t READ_AHEAD = 4;  // units per barrier: the circular buffers hold twice as many
    for (uint32_t u = first; u < first + count;) {
        const uint32_t units = first + count - u < READ_AHEAD ? first + count - u : READ_AHEAD;
        cb_reserve_back(0, READ_AHEAD * block);
        cb_reserve_back(1, READ_AHEAD * block);
        cb_reserve_back(2, READ_AHEAD);
        for (uint32_t i = 0; i < units; ++i, ++u) {
            const uint32_t q = u % blocks, bt = u / blocks, t = bt % tile_rows;
            read_pages(residual, u * block, block, get_write_ptr(0) + i * block * bytes, bytes);
            read_pages(rows, t * hidden + q * block, block, get_write_ptr(1) + i * block * rows_bytes, rows_bytes);
            read_pages(coef, bt, 1, get_write_ptr(2) + i * bytes, bytes);
        }
        noc_async_read_barrier();
        cb_push_back(0, units * block);
        cb_push_back(1, units * block);
        cb_push_back(2, units);
    }
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// GR norm: unit u = (branch b, row tile t, block q) of `block` hidden tiles: the TP statistics tiles of
// each new (b, t), the gamma tiles of each new b (one row repeated over the tile) and the residual tiles.
#include "streams.h"
void kernel_main() {
    const uint32_t residual_addr = get_arg_val<uint32_t>(0), stats_addr = get_arg_val<uint32_t>(1),
                   gamma_addr = get_arg_val<uint32_t>(2), first = get_arg_val<uint32_t>(3),
                   count = get_arg_val<uint32_t>(4);
    constexpr uint32_t hidden = get_named_compile_time_arg_val("hidden"),
                       block = get_named_compile_time_arg_val("block"),
                       tile_rows = get_named_compile_time_arg_val("tile_rows"),
                       devices = get_named_compile_time_arg_val("devices");
    constexpr uint32_t blocks = hidden / block, READ_AHEAD = 4;
    constexpr auto residual_args = TensorAccessorArgs<0>();
    constexpr auto stats_args = TensorAccessorArgs<residual_args.next_compile_time_args_offset()>();
    constexpr auto gamma_args = TensorAccessorArgs<stats_args.next_compile_time_args_offset()>();
    const auto residual = TensorAccessor(residual_args, residual_addr);
    const auto stats = TensorAccessor(stats_args, stats_addr);
    const auto gamma = TensorAccessor(gamma_args, gamma_addr);
    // tile b: a one at (4 b, 0), so a matmul with it moves the statistics' column 4 b to column 0
    cb_reserve_back(4, 4);
    auto* pick = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(4));
    for (uint32_t i = 0; i < 4 * 1024; ++i) {
        pick[i] = 0;
    }
    for (uint32_t b = 0; b < 4; ++b) {
        pick[b * 1024 + 4 * b * 16] = 0x3F80;
    }
    cb_push_back(4, 4);
    const uint32_t xb = get_tile_size(0), sb = get_tile_size(1), gb = get_tile_size(2);
    uint32_t loaded_branch = ~0u, loaded_row = ~0u, pending = 0, wanted = 0;
    for (uint32_t u = first; u < first + count; ++u) {
        const uint32_t q = u % blocks, bt = u / blocks, b = bt / tile_rows;
        if (bt != loaded_row) {  // one statistics set per (branch, row tile), popped by compute at its last block here
            cb_reserve_back(1, devices);
            read_pages(stats, bt % tile_rows * devices, devices, get_write_ptr(1), sb);
            loaded_row = bt;
            noc_async_read_barrier();
            cb_push_back(1, devices);
        }
        if (b != loaded_branch) {  // the branch's gamma row stays for its units
            cb_reserve_back(2, hidden);
            read_pages(gamma, b * hidden, hidden, get_write_ptr(2), gb);
            loaded_branch = b;
            noc_async_read_barrier();
            cb_push_back(2, hidden);
        }
        // the reads of READ_AHEAD units per barrier (the residual CB holds twice as many)
        if (pending == 0) {
            wanted = first + count - u < READ_AHEAD ? first + count - u : READ_AHEAD;
            cb_reserve_back(0, READ_AHEAD * block);
        }
        read_pages(residual, bt * hidden + q * block, block, get_write_ptr(0) + pending * block * xb, xb);
        if (++pending == wanted) {
            noc_async_read_barrier();
            cb_push_back(0, wanted * block);
            pending = 0;
        }
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gdn_rows_solve.HeldItems: what some items of the two users' solve read from DRAM, into this core's L1 in the program
// before the solve (solve.h HELD_*: a slot an item), behind that program's own reads.  Both data-movement RISCs run
// this, each for every other item: one of them alone does not keep up with the banks. Compile-time args: 0 cycles to
// wait, 1 this core's items, then accessors (base, kcols, record, window, consts). Runtime args: 0-4 their addresses, 5
// L1 address, then per item: user, item, head, block, own q / k tile (NO_QK: none).

#include "api/dataflow/dataflow_api.h"
#include "solve.h"

using namespace gdn_solve;

constexpr auto base_args = TensorAccessorArgs<2>();
constexpr auto kcols_args = TensorAccessorArgs<base_args.next_compile_time_args_offset()>();
constexpr auto record_args = TensorAccessorArgs<kcols_args.next_compile_time_args_offset()>();
constexpr auto window_args = TensorAccessorArgs<record_args.next_compile_time_args_offset()>();
constexpr auto const_args = TensorAccessorArgs<window_args.next_compile_time_args_offset()>();

void kernel_main() {
    const uint32_t start = get_timestamp_32b();
    const auto base = TensorAccessor(base_args, get_arg_val<uint32_t>(0));
    const auto kcols = TensorAccessor(kcols_args, get_arg_val<uint32_t>(1));
    const auto record = TensorAccessor(record_args, get_arg_val<uint32_t>(2));
    const auto window = TensorAccessor(window_args, get_arg_val<uint32_t>(3));
    const auto consts = TensorAccessor(const_args, get_arg_val<uint32_t>(4));
    while (get_timestamp_32b() - start < get_compile_time_arg_val(0)) {
    }
    for (uint32_t i = noc_index; i < get_compile_time_arg_val(1); i += 2) {
        const uint32_t to = get_arg_val<uint32_t>(5) + i * HELD_BYTES;
        const auto arg = [&](uint32_t a) { return get_arg_val<uint32_t>(6 + 5 * i + a); };
        const uint32_t lane = arg(0), item = arg(1), head = arg(2), block = arg(3), own_item = lane * ITEMS + item;
        for (uint32_t kt = 0; kt < HEAD_TILES; ++kt) {
            noc_async_read(base.get_noc_addr(state_page(lane, head, kt, block)), to + HELD_STATE + kt * T32, T32);
        }
        noc_async_read(record.get_noc_addr(2 * own_item), to + HELD_DELTA, S32);
        noc_async_read(record.get_noc_addr(2 * own_item + 1), to + HELD_COEFS, ROWS * COEF_ROW);
        noc_async_read(kcols.get_noc_addr(own_item), to + HELD_KROWS, HELD_WINDOW - HELD_KROWS);
        uint32_t pages[2];
        const uint32_t tiles = conv_tiles(head, block, arg(4), pages);
        for (uint32_t r = 0; r < 2 * tiles; ++r) {
            noc_async_read(
                window.get_noc_addr(lane * WINDOW_TILES + pages[r / 2], r % 2 * FACE16),
                to + HELD_WINDOW + r * WINDOW_RUN,
                WINDOW_RUN);
        }
        noc_async_read(consts.get_noc_addr(item), to + HELD_CONSTS, CONST_BYTES);
    }
    noc_async_read_barrier();
}

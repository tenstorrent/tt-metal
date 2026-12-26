// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// lane_history raw keys, one core per layer: every lane's three raw history rows from its window
// [history rows 0 .. 2 | the pass's raw rows], starting at the lane's committed count.
// Compile-time args: 0 lanes, 1 rows, 2 column tiles, 3 per-lane counts given, 4 the count otherwise, then
//   TensorAccessorArgs history, raw rows, target, counts. Runtime args: those four addresses.
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t KEPT = 3, FACE = 512, ROW = 32, TILE = 2048;

void kernel_main() {
    constexpr uint32_t lanes = get_compile_time_arg_val(0), rows = get_compile_time_arg_val(1);
    constexpr uint32_t tiles = get_compile_time_arg_val(2), every = get_compile_time_arg_val(4);
    constexpr bool counted = get_compile_time_arg_val(3) != 0;
    static_assert(rows <= 16, "the rows are in the upper faces");
    constexpr auto history_args = TensorAccessorArgs<5>();
    constexpr auto raw_args = TensorAccessorArgs<history_args.next_compile_time_args_offset()>();
    constexpr auto target_args = TensorAccessorArgs<raw_args.next_compile_time_args_offset()>();
    constexpr auto counts_args = TensorAccessorArgs<target_args.next_compile_time_args_offset()>();
    const auto history = TensorAccessor(history_args, get_arg_val<uint32_t>(0));
    const auto raw = TensorAccessor(raw_args, get_arg_val<uint32_t>(1));
    const auto target = TensorAccessor(target_args, get_arg_val<uint32_t>(2));
    const uint32_t counts_l1 = get_write_ptr(0), base = counts_l1 + TILE;
    if constexpr (counted) {
        const auto counts = TensorAccessor(counts_args, get_arg_val<uint32_t>(3));
        noc_async_read(counts.get_noc_addr(0), counts_l1, 128);
    }
    // slot (u, t): the history tile's upper faces, the raw tile's, then the three rows to write
    const auto slot = [&](uint32_t u, uint32_t t) { return base + (u * tiles + t) * 3 * TILE; };
    for (uint32_t u = 0; u < lanes; ++u) {
        for (uint32_t t = 0; t < tiles; ++t) {
            noc_async_read(history.get_noc_addr(u * tiles + t), slot(u, t), 2 * FACE);
            noc_async_read(raw.get_noc_addr(u * tiles + t), slot(u, t) + TILE, 2 * FACE);
        }
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t u = 0; u < lanes; ++u) {
        const uint32_t count = counted ? reinterpret_cast<const uint32_t*>(counts_l1)[u] : every;
        for (uint32_t t = 0; t < tiles; ++t) {
            const uint32_t at = slot(u, t);
            for (uint32_t i = 0; i < KEPT; ++i) {
                const uint32_t w = count + i, from = w < KEPT ? at + w * ROW : at + TILE + (w - KEPT) * ROW;
                for (uint32_t face = 0; face < 2; ++face) {
                    noc_async_read(get_noc_addr(from + face * FACE), at + 2 * TILE + face * FACE + i * ROW, ROW);
                }
            }
        }
    }
    noc_async_read_barrier();
    for (uint32_t u = 0; u < lanes; ++u) {
        for (uint32_t t = 0; t < tiles; ++t) {
            for (uint32_t face = 0; face < 2; ++face) {
                noc_async_write(
                    slot(u, t) + 2 * TILE + face * FACE, target.get_noc_addr(u * tiles + t, face * FACE), KEPT * ROW);
            }
        }
    }
    noc_async_write_barrier();
}

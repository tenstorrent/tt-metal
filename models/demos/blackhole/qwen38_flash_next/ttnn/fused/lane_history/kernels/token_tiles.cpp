// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// lane_history token tiles, one core per lane and column tile: the lane's kept token tiles move on by its committed
// count over [history | the pass's token tiles]. A tile holds the token's `height` rows, in the upper faces.
// Compile-time args: 0 kept tokens, 1 the pass's tokens per lane, 2 column tiles, 3 height, then TensorAccessorArgs
//   history, token rows, counts. Runtime args: those three addresses, 3 lane, 4 column tile.
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t FACE = 512, ROW = 32, TILE = 2048;

void kernel_main() {
    constexpr uint32_t kept = get_compile_time_arg_val(0), rows = get_compile_time_arg_val(1);
    constexpr uint32_t columns = get_compile_time_arg_val(2), bytes = get_compile_time_arg_val(3) * ROW;
    static_assert(bytes <= FACE && bytes % 64 == 0, "whole DRAM runs in the upper faces");
    constexpr auto history_args = TensorAccessorArgs<4>();
    constexpr auto rows_args = TensorAccessorArgs<history_args.next_compile_time_args_offset()>();
    constexpr auto counts_args = TensorAccessorArgs<rows_args.next_compile_time_args_offset()>();
    const auto history = TensorAccessor(history_args, get_arg_val<uint32_t>(0));
    const auto token_rows = TensorAccessor(rows_args, get_arg_val<uint32_t>(1));
    const auto counts = TensorAccessor(counts_args, get_arg_val<uint32_t>(2));
    const uint32_t lane = get_arg_val<uint32_t>(3), column = get_arg_val<uint32_t>(4);
    const uint32_t scratch = get_write_ptr(0), slots = scratch + TILE;
    noc_async_read(counts.get_noc_addr(0), scratch, 128);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t count = reinterpret_cast<const uint32_t*>(scratch)[lane];
    if (count == 0) {
        return;
    }
    for (uint32_t i = 0; i < kept; ++i) {
        const uint32_t w = count + i;
        for (uint32_t face = 0; face < 2; ++face) {
            const uint64_t from =
                w < kept ? history.get_noc_addr((lane * kept + w) * columns + column, face * FACE)
                         : token_rows.get_noc_addr((lane * rows + w - kept) * columns + column, face * FACE);
            noc_async_read(from, slots + i * TILE + face * FACE, bytes);
        }
    }
    noc_async_read_barrier();
    for (uint32_t i = 0; i < kept; ++i) {
        for (uint32_t face = 0; face < 2; ++face) {
            noc_async_write(
                slots + i * TILE + face * FACE,
                history.get_noc_addr((lane * kept + i) * columns + column, face * FACE),
                bytes);
        }
    }
    noc_async_write_barrier();
}

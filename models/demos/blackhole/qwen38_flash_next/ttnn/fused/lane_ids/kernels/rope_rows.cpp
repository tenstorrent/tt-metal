// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// lane_ids rope rows: with lane u at P_u + step, out[u] = P_u + step; row r = u R + j takes the table index P_u + step
// + j less the lane's shift, pooled row 2 u + i the index ((P_u + step) & ~3) + 4 i less the shift. The rows past the
// lanes' take lane 0's last row and first block: valid indices nothing reads. Compile-time args: 0 lanes, 1 rows, 2
// step, 3 shifts given, then TensorAccessorArgs positions, shifts, out positions,
//   index rows, block rows. Runtime args: those five addresses.
#include "lane_ids.h"
#include "../../kernels/settle.h"

void kernel_main() {
    constexpr uint32_t lanes = get_compile_time_arg_val(0), rows = get_compile_time_arg_val(1);
    constexpr uint32_t step = get_compile_time_arg_val(2);
    constexpr bool shifted = get_compile_time_arg_val(3) != 0;
    constexpr auto positions_args = TensorAccessorArgs<4>();
    constexpr auto shift_args = TensorAccessorArgs<positions_args.next_compile_time_args_offset()>();
    constexpr auto moved_args = TensorAccessorArgs<shift_args.next_compile_time_args_offset()>();
    constexpr auto index_args = TensorAccessorArgs<moved_args.next_compile_time_args_offset()>();
    constexpr auto block_args = TensorAccessorArgs<index_args.next_compile_time_args_offset()>();
    const uint32_t base = get_write_ptr(0);
    const uint32_t shift = base + ROW_BYTES, moved = base + 2 * ROW_BYTES, index = base + 3 * ROW_BYTES;
    const uint32_t block = base + 4 * ROW_BYTES;
    noc_async_read(TensorAccessor(positions_args, get_arg_val<uint32_t>(0)).get_noc_addr(0), base, ROW_BYTES);
    if constexpr (shifted) {
        noc_async_read(TensorAccessor(shift_args, get_arg_val<uint32_t>(1)).get_noc_addr(0), shift, ROW_BYTES);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    const auto position = [&](uint32_t u) { return words(base)[u] + step; };
    const auto back = [&](uint32_t u) { return shifted ? words(shift)[u] : 0; };
    for (uint32_t r = 0; r < 32; ++r) {
        words(moved)[r] = r < lanes ? position(r) : words(base)[r];
        const uint32_t u = r < lanes * rows ? r / rows : 0, j = r < lanes * rows ? r % rows : rows - 1;
        words(index)[r] = position(u) + j - back(u);
        const uint32_t v = r < 2 * lanes ? r / 2 : 0, i = r < 2 * lanes ? r % 2 : 0;
        words(block)[r] = (position(v) & ~3u) + 4 * i - back(v);
    }
    fence();
    settle(block + 31 * 4);
    noc_async_write(moved, TensorAccessor(moved_args, get_arg_val<uint32_t>(2)).get_noc_addr(0), ROW_BYTES);
    noc_async_write(index, TensorAccessor(index_args, get_arg_val<uint32_t>(3)).get_noc_addr(0), ROW_BYTES);
    noc_async_write(block, TensorAccessor(block_args, get_arg_val<uint32_t>(4)).get_noc_addr(0), ROW_BYTES);
    noc_async_write_barrier();
}

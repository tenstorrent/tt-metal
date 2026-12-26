// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// lane_ids rope: rope_rows.cpp's index rows looked up in the rotary table, one output tile row [32, 64] a core: core 0
// the cosines and core 1 the sines at the rows' indices, cores 2 and 3 at the pooled blocks'. Core 0 also writes the
// lanes' positions moved on by the step. Compile-time args: 0 lanes, 1 rows, 2 step, 3 shifts given, then
// TensorAccessorArgs positions, shifts, table (bf16 ROW_MAJOR [.., 64]), out, out positions. Runtime args: those five
// addresses, 5 whether this core looks blocks up, 6 whether it writes the positions.
#include "../../kernels/settle.h"
#include "lane_ids.h"

void kernel_main() {
    constexpr uint32_t lanes = get_compile_time_arg_val(0), rows = get_compile_time_arg_val(1);
    constexpr uint32_t step = get_compile_time_arg_val(2);
    constexpr bool shifted = get_compile_time_arg_val(3) != 0;
    constexpr auto positions_args = TensorAccessorArgs<4>();
    constexpr auto shift_args = TensorAccessorArgs<positions_args.next_compile_time_args_offset()>();
    constexpr auto table_args = TensorAccessorArgs<shift_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
    constexpr auto moved_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr uint32_t piece = 32, page = 4 * piece, tile_bytes = 4 * FACE_BF16;  // a face's row; a table row
    const uint32_t base = get_write_ptr(0), shift = base + ROW_BYTES, moved = base + 2 * ROW_BYTES;
    const uint32_t looked = base + 3 * ROW_BYTES, tiles = looked + 32 * page;
    const bool blocks = get_arg_val<uint32_t>(5) != 0;
    noc_async_read(TensorAccessor(positions_args, get_arg_val<uint32_t>(0)).get_noc_addr(0), base, ROW_BYTES);
    if constexpr (shifted) {
        noc_async_read(TensorAccessor(shift_args, get_arg_val<uint32_t>(1)).get_noc_addr(0), shift, ROW_BYTES);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    const auto position = [&](uint32_t u) { return words(base)[u] + step; };
    const auto back = [&](uint32_t u) { return shifted ? words(shift)[u] : 0; };
    const auto table = TensorAccessor(table_args, get_arg_val<uint32_t>(2));
    for (uint32_t r = 0; r < 32; ++r) {
        uint32_t index;
        if (blocks) {
            const uint32_t u = r < 2 * lanes ? r / 2 : 0, i = r < 2 * lanes ? r % 2 : 0;
            index = (position(u) & ~3u) + 4 * i - back(u);
        } else {
            const uint32_t u = r < lanes * rows ? r / rows : 0, j = r < lanes * rows ? r % rows : rows - 1;
            index = position(u) + j - back(u);
        }
        noc_async_read(table.get_noc_addr(index), looked + r * page, page);
    }
    if (get_arg_val<uint32_t>(6) != 0) {
        for (uint32_t r = 0; r < 32; ++r) {
            words(moved)[r] = r < lanes ? position(r) : words(base)[r];
        }
        settle(moved + 31 * 4);
        noc_async_write(moved, TensorAccessor(moved_args, get_arg_val<uint32_t>(4)).get_noc_addr(0), ROW_BYTES);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t r = 0; r < 32; ++r) {
        const uint32_t row = (r >> 4) * 2 * FACE_BF16 + (r & 15) * piece;
        for (uint32_t c = 0; c < 4; ++c) {  // tile c / 2, face c % 2 of its half
            const uint32_t* from = words(looked + r * page + c * piece);
            volatile tt_l1_ptr uint32_t* to = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                tiles + (c >> 1) * tile_bytes + row + (c & 1) * FACE_BF16);
#pragma GCC unroll 8
            for (uint32_t w = 0; w < piece / 4; ++w) {
                to[w] = from[w];
            }
        }
    }
    settle(tiles + 2 * tile_bytes - 4);
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(3));
    noc_async_write(tiles, out.get_noc_addr(0), tile_bytes);
    noc_async_write(tiles + tile_bytes, out.get_noc_addr(1), tile_bytes);
    noc_async_write_barrier();
}

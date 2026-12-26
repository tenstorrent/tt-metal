// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// greedy_rows.pick_row: row `index` (< 16, a uint32 lane on the device) of bf16 tiles [first, first + tiles) of the
// source into row 0 of the same tiles of the output.  A 64 B DRAM grain holds two tile rows. Compile-time args: 0 cb,
// accessors (source, index, output).  Runtime args: the three buffers, 3 first tile, 4 tiles.

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb = get_compile_time_arg_val(0);
constexpr auto src_args = TensorAccessorArgs<1>();
constexpr auto index_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
constexpr auto out_args = TensorAccessorArgs<index_args.next_compile_time_args_offset()>();

void kernel_main() {
    const auto src = TensorAccessor(src_args, get_arg_val<uint32_t>(0));
    const auto index = TensorAccessor(index_args, get_arg_val<uint32_t>(1));
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(2));
    const uint32_t first = get_arg_val<uint32_t>(3), tiles = get_arg_val<uint32_t>(4);
    constexpr uint32_t face = 512, grain = 64, half = 32;
    const uint32_t base = get_write_ptr(cb), rows = base + grain;
    noc_async_read(index.get_noc_addr(0), base, grain);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t row = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    const uint32_t from = (row / 2) * grain, within = (row % 2) * half;
    for (uint32_t t = 0; t < tiles; ++t) {
        const uint64_t page = src.get_noc_addr(first + t);
        noc_async_read(page + from, rows + 2 * t * grain, grain);
        noc_async_read(page + face + from, rows + (2 * t + 1) * grain, grain);
    }
    noc_async_read_barrier();
    for (uint32_t t = 0; t < tiles; ++t) {
        const uint64_t page = out.get_noc_addr(first + t);
        noc_async_write(rows + 2 * t * grain + within, page, half);
        noc_async_write(rows + (2 * t + 1) * grain + within, page + face, half);
    }
    noc_async_write_barrier();
}

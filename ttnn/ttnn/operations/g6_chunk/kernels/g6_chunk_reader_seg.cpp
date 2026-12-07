// SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_chunk reader, regime "seg" (Refinement 2b) — `load_segments`.
//
// Walks this core's units [g_start, g_start + g_count) with SegCursor. Each unit's source run
// (src_row, bytes [src_elem*es, +n*es)) is read from its aligned-down start: one NoC read of
// round_up(m + n*es, align) bytes into a slot of slot_stride bytes, the run starting m bytes in
// (m = misalignment of the source offset; the writer realigns it). Blocks of block_units units:
// one reserve, the reads, ONE barrier, one push of the nominal quantum (ragged last included).
//
// Raw dataflow API: kernel_lib has no byte-range DRAM stream helper (op_design.md).
//
// CT args:  [0] cb_seg [1] block_units [2] slot_stride [3] align [4] es [5] x page size
//           [6] P [7] S [8] L_last [9] cut_last [10] A_d [11] inner [12] rows_main [13] rows_last
//           [14] width_main [15] width_last [16] cw_e [17..] TensorAccessorArgs(x)
// Common RT: [0] x base address
// Per-core RT: [0] g_start [1] g_count

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "g6_chunk_seg_cursor.hpp"

void kernel_main() {
    constexpr uint32_t cb_seg = get_compile_time_arg_val(0);
    constexpr uint32_t block_units = get_compile_time_arg_val(1);
    constexpr uint32_t slot_stride = get_compile_time_arg_val(2);
    constexpr uint32_t align = get_compile_time_arg_val(3);
    constexpr uint32_t es = get_compile_time_arg_val(4);
    constexpr uint32_t x_page = get_compile_time_arg_val(5);
    using Cursor = g6_chunk::SegCursor<
        get_compile_time_arg_val(6),
        get_compile_time_arg_val(7),
        get_compile_time_arg_val(8),
        get_compile_time_arg_val(9),
        get_compile_time_arg_val(10),
        get_compile_time_arg_val(11),
        get_compile_time_arg_val(12),
        get_compile_time_arg_val(13),
        get_compile_time_arg_val(14),
        get_compile_time_arg_val(15),
        get_compile_time_arg_val(16)>;
    constexpr auto x_args = TensorAccessorArgs<17>();

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t g_start = get_arg_val<uint32_t>(0);
    const uint32_t g_count = get_arg_val<uint32_t>(1);
    const auto x_accessor = TensorAccessor(x_args, x_addr, x_page);

    Cursor cur;
    const uint32_t g_end = g_start + g_count;
    for (uint32_t g = g_start; g < g_end;) {
        const uint32_t g1 = (g_end - g) < block_units ? g_end : g + block_units;
        cb_reserve_back(cb_seg, block_units);
        uint32_t slot = get_write_ptr(cb_seg);
        for (; g < g1; ++g, slot += slot_stride) {
            cur.decode(g);
            const uint32_t off = cur.src_elem * es;
            const uint32_t a0 = off & ~(align - 1);
            const uint32_t len = (off - a0 + cur.n * es + align - 1) & ~(align - 1);
            noc_async_read(x_accessor.get_noc_addr(cur.src_row, a0), slot, len);
        }
        noc_async_read_barrier();
        cb_push_back(cb_seg, block_units);
    }
}

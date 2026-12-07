// SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_chunk writer, regime "seg" (Refinement 2b) — `store_segments`.
//
// Walks the same units as g6_chunk_reader_seg.cpp. A unit's run sits m = (src_elem*es) mod align
// bytes into its slot. m a multiple of 16: written straight from slot + m. Otherwise it is first
// realigned to the slot start in place (forward word funnel shift; the destination trails the
// source, so no word is overwritten before it is read). Destination: piece k's row out_row at
// byte dst_elem*es (a multiple of align). Per block: one wait, the writes, ONE writes_flushed
// before the pop; one final write barrier.
//
// CT args:  [0] cb_seg [1] block_units [2] slot_stride [3] align [4] es [5] page size of
//           pieces 0..P-2 [6..16] SegCursor geometry (as the reader) [17] windowed
//           [18] page size of piece P-1
//           [19..] TensorAccessorArgs(piece_0), then TensorAccessorArgs(piece_{P-1})
// Common RT: [0..P-1] piece base addresses (windowed = 0)
// Per-core RT: [0] g_start [1] g_count; windowed: [2] k0 [3..] addresses of pieces k0..k1

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "g6_chunk_copy_util.hpp"
#include "g6_chunk_piece_addr.hpp"
#include "g6_chunk_seg_cursor.hpp"

void kernel_main() {
    constexpr uint32_t cb_seg = get_compile_time_arg_val(0);
    constexpr uint32_t block_units = get_compile_time_arg_val(1);
    constexpr uint32_t slot_stride = get_compile_time_arg_val(2);
    constexpr uint32_t align = get_compile_time_arg_val(3);
    constexpr uint32_t es = get_compile_time_arg_val(4);
    constexpr uint32_t page_main = get_compile_time_arg_val(5);
    constexpr uint32_t P = get_compile_time_arg_val(6);
    using Cursor = g6_chunk::SegCursor<
        P,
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
    constexpr bool windowed = get_compile_time_arg_val(17) != 0;
    constexpr uint32_t page_last = get_compile_time_arg_val(18);
    constexpr auto main_args = TensorAccessorArgs<19>();
    constexpr auto last_args = TensorAccessorArgs<main_args.next_compile_time_args_offset()>();

    const uint32_t g_start = get_arg_val<uint32_t>(0);
    const uint32_t g_count = get_arg_val<uint32_t>(1);
    const g6_chunk::PieceAddr<windowed, 3> piece_addr;

    Cursor cur;
    const uint32_t g_end = g_start + g_count;
    for (uint32_t g = g_start; g < g_end;) {
        const uint32_t g1 = (g_end - g) < block_units ? g_end : g + block_units;
        cb_wait_front(cb_seg, block_units);
        uint32_t slot = get_read_ptr(cb_seg);
        for (; g < g1; ++g, slot += slot_stride) {
            cur.decode(g);
            const uint32_t m = (cur.src_elem * es) & (align - 1);
            const uint32_t bytes = cur.n * es;
            uint32_t src = slot + m;
            if ((m & 15u) != 0) {
                g6_chunk::l1_copy_round4(slot, src, bytes);
                src = slot;
            }
            const uint32_t addr = piece_addr(cur.k);
            uint64_t dst;
            if (cur.k + 1 < P) {
                dst = TensorAccessor(main_args, addr, page_main).get_noc_addr(cur.out_row, cur.dst_elem * es);
            } else {
                dst = TensorAccessor(last_args, addr, page_last).get_noc_addr(cur.out_row, cur.dst_elem * es);
            }
            noc_async_write(src, dst, bytes);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_seg, block_units);
    }
    noc_async_write_barrier();
}

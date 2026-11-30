// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_slice lean kernel (Perf 1, lean_tiny): ONE data-movement kernel per core for programs whose cores move at
// most LEAN_MAX_PAGES whole pages (page_copy tiles or stick_copy sticks, interleaved, host-list begins).
//
//   issue every read of the core's pages into L1 scratch -> one read barrier -> [stick realign]
//   -> issue every write -> one write barrier.
//
// L1_OWN (L1-interleaved output): the host placed every output page on the core that owns it; the page is read
// straight into its output slot (the low 32 bits of a NoC address are the L1 address on that core): no write.
//
// Raw NoC, and no reader/writer CB pair, on purpose — measured (perf_experiments/lean_tiny, BH, 1350 MHz):
// the fixed reader->writer chain (reserve, push, wait, flush, pop, a second RISC's kernel) is what dominates a
// 1..8-page core: a1478 721 -> 633 ns, b1454 799 -> 642, c857 778 -> 684; L1 owner a1941 593 -> 245. No
// kernel_lib dataflow helper does "gather N pages, then scatter them" on one RISC.
//
// READ_NOC / WRITE_NOC: 0xFF = the kernel's own NoC (<= 2 cores, L1 owner); else the kernel runs in DM_DYNAMIC_NOC
// mode and reads / writes (and their barriers) go on the given NoCs: reads NoC0 / writes NoC1, as the two-kernel
// split (one NoC for both regressed many-core programs: 916 8667 -> 12601 ns, 1474 2979 -> 4727), and on the
// noc_mix group (Perf 2, one core in 3 of a >= 64-core program) reads NoC1 / writes NoC0: 1895 3424 -> 3127 ns.
//
// NARROW_COL (Perf 3, perf_experiments/half_tile_narrow_col): the last output tile column holds <= 16 columns
// (16/32-bit TILE): only faces 0 and 2 carry data, faces 1 and 3 land in output padding. Its pages are read as faces
// 0..2 (ONE 3/4-tile read) and written as faces 0 and 2 (two face writes). These programs are DRAM-bank-bound on reads
// (the column hits a few banks): BH 12x10, ns: 1352 1318 -> 1158, 834 2266 -> 1635. Two face reads tie on 834 and lose
// 2 % on 1352 (request count); a whole write loses 6 % on 834 (bytes).
// SHORT_ROW (Perf 3): the last output tile row holds <= 16 rows: only faces 0 and 1 (contiguous) carry data, so
// those pages move faces 0..1 in ONE read and ONE write (face 0 alone when the page is also in a narrow column).

#include "api/dataflow/dataflow_api.h"
#include "g6_slice_runs.hpp"

void kernel_main() {
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(0);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(1);  // tile page, or stick staging slot
    constexpr uint32_t in_ht = get_compile_time_arg_val(2);
    constexpr uint32_t in_wt = get_compile_time_arg_val(3);
    constexpr uint32_t in_lead1 = get_compile_time_arg_val(4);
    constexpr uint32_t out_ht = get_compile_time_arg_val(5);
    constexpr uint32_t out_wt = get_compile_time_arg_val(6);
    constexpr uint32_t out_lead1 = get_compile_time_arg_val(7);
    constexpr bool STICKS = get_compile_time_arg_val(8) != 0;
    constexpr uint32_t x_page_bytes = get_compile_time_arg_val(9);
    constexpr uint32_t out_page_bytes = get_compile_time_arg_val(10);
    constexpr uint32_t stick_bytes = get_compile_time_arg_val(11);
    constexpr bool L1_OWN = get_compile_time_arg_val(12) != 0;
    constexpr uint32_t WRITE_NOC_ARG = get_compile_time_arg_val(13);
    constexpr uint8_t wnoc = WRITE_NOC_ARG == 0xFF ? noc_index : uint8_t(WRITE_NOC_ARG);
    constexpr uint32_t READ_NOC_ARG = get_compile_time_arg_val(14);
    constexpr uint8_t rnoc = READ_NOC_ARG == 0xFF ? noc_index : uint8_t(READ_NOC_ARG);
    constexpr uint32_t FACE_TRIM = get_compile_time_arg_val(15);  // bit 0 NARROW_COL, bit 1 SHORT_ROW
    constexpr bool NARROW_COL = (FACE_TRIM & 1) != 0;
    constexpr bool SHORT_ROW = (FACE_TRIM & 2) != 0;
    constexpr auto x_args = TensorAccessorArgs<16>();
    constexpr auto out_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr uint32_t xfer_bytes = STICKS ? stick_bytes : page_bytes;
    constexpr uint32_t face_bytes = page_bytes / 4;
    constexpr bool NARROW_ALL = out_wt == 1;  // every output page is in the narrow last column
    constexpr bool SHORT_ALL = out_ht == 1;   // every output page is in the short last row

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t stick_byte_offset = get_common_arg_val<uint32_t>(2);

    const uint32_t core_pages = get_arg_val<uint32_t>(0);

    const auto x = TensorAccessor(x_args, x_addr, x_page_bytes);
    const auto out = TensorAccessor(out_args, out_addr, out_page_bytes);
    const uint32_t src_offset = STICKS ? stick_byte_offset : 0;

    if constexpr (L1_OWN) {
        // Runtime args: n, then n (input page, output page) pairs, each output page owned by this core.
        {
            G6_ZONE("G6_LEAN_READ_ISSUE");
            for (uint32_t i = 0; i < core_pages; ++i) {
                const uint32_t in_page = get_arg_val<uint32_t>(1 + 2 * i);
                const uint32_t out_page = get_arg_val<uint32_t>(2 + 2 * i);
                noc_async_read<xfer_bytes>(
                    x.get_noc_addr(in_page, src_offset, rnoc), uint32_t(out.get_noc_addr(out_page)), xfer_bytes, rnoc);
            }
        }
        G6_ZONE("G6_LEAN_READ_BARRIER");
        noc_async_read_barrier(rnoc);
        return;
    }

    const uint32_t out_start = get_arg_val<uint32_t>(1);
    const uint32_t base = get_write_ptr(cb_scratch);
    const uint32_t read_land = STICKS ? g6_slice::stick_read_land(stick_byte_offset, base) : 0;
    const uint32_t write_land = STICKS ? g6_slice::stick_write_land(stick_byte_offset, base) : 0;

    {
        G6_ZONE("G6_LEAN_READ_ISSUE");
        auto read_page = [&](uint32_t in_page, uint32_t slot, bool narrow, bool shortr) {
            if (SHORT_ROW && shortr && NARROW_COL && narrow) {
                noc_async_read<face_bytes>(x.get_noc_addr(in_page, 0, rnoc), slot, face_bytes, rnoc);
            } else if (SHORT_ROW && shortr) {
                noc_async_read<2 * face_bytes>(x.get_noc_addr(in_page, 0, rnoc), slot, 2 * face_bytes, rnoc);
            } else if (NARROW_COL && narrow) {
                noc_async_read<3 * face_bytes>(x.get_noc_addr(in_page, 0, rnoc), slot, 3 * face_bytes, rnoc);
            } else {
                noc_async_read<xfer_bytes>(x.get_noc_addr(in_page, src_offset, rnoc), slot, xfer_bytes, rnoc);
            }
        };
        if (core_pages == 1) {
            read_page(
                get_arg_val<uint32_t>(2),
                base + read_land,
                NARROW_ALL || get_arg_val<uint32_t>(5) == out_wt - 1,
                SHORT_ALL || get_arg_val<uint32_t>(4) == out_ht - 1);
        } else {
            g6_slice::OutPageWalk<in_ht, in_wt, in_lead1, out_ht, out_wt, out_lead1> walk;
            walk.in_page = get_arg_val<uint32_t>(2);
            walk.o1 = get_arg_val<uint32_t>(3);
            walk.th = get_arg_val<uint32_t>(4);
            walk.tw = get_arg_val<uint32_t>(5);
            uint32_t slot = base + read_land;
            for (uint32_t p = 0; p < core_pages; ++p) {
                read_page(walk.in_page, slot, NARROW_ALL || walk.last_tile_col(), SHORT_ALL || walk.last_tile_row());
                slot += page_bytes;
                walk.advance();
            }
        }
    }
    {
        G6_ZONE("G6_LEAN_READ_BARRIER");
        noc_async_read_barrier(rnoc);
    }
    if constexpr (STICKS) {
        // Runs after the barrier, which invalidates the L1 cache for these loads.
        if (read_land != write_land) {
            G6_ZONE("G6_STICK_REALIGN");
            for (uint32_t p = 0, s = base + read_land; p < core_pages; ++p, s += page_bytes) {
                g6_slice::shift_bytes_down(s, read_land - write_land, stick_bytes);
            }
        }
    }
    {
        G6_ZONE("G6_LEAN_WRITE_ISSUE");
        uint32_t slot = base + write_land;
        for (uint32_t p = 0; p < core_pages; ++p) {
            const uint32_t out_page = out_start + p;
            const bool narrow = NARROW_COL && (NARROW_ALL || out_page % out_wt == out_wt - 1);
            const bool shortr = SHORT_ROW && (SHORT_ALL || (out_page / out_wt) % out_ht == out_ht - 1);
            if (shortr && narrow) {
                noc_async_write<face_bytes>(slot, out.get_noc_addr(out_page, 0, wnoc), face_bytes, wnoc);
            } else if (shortr) {
                noc_async_write<2 * face_bytes>(slot, out.get_noc_addr(out_page, 0, wnoc), 2 * face_bytes, wnoc);
            } else if (narrow) {
                noc_async_write<face_bytes>(slot, out.get_noc_addr(out_page, 0, wnoc), face_bytes, wnoc);
                noc_async_write<face_bytes>(
                    slot + 2 * face_bytes, out.get_noc_addr(out_page, 2 * face_bytes, wnoc), face_bytes, wnoc);
            } else {
                noc_async_write<xfer_bytes>(slot, out.get_noc_addr(out_page, 0, wnoc), xfer_bytes, wnoc);
            }
            slot += page_bytes;
        }
    }
    G6_ZONE("G6_LEAN_WRITE_BARRIER");
    noc_async_write_barrier(wnoc);
}

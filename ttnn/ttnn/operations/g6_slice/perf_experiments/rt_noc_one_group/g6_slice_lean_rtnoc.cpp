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

#include "api/dataflow/dataflow_api.h"
#include "../../kernels/g6_slice_runs.hpp"

// rt_noc_one_group: ct 13 (WRITE_NOC) selects how the NoCs are chosen.
//   0..1 / 0xFF: compile-time NoCs (as the op; ct 14 = READ_NOC).
//   RT_VAR (0xFE): one kernel group on every core; NoCs are runtime values (read NoC = runtime arg 6).
//   RT_BRANCH (0xFD): one kernel group; runtime arg 6 picks one of two compile-time-NoC instances (one branch).
constexpr uint32_t RT_VAR = 0xFE;
constexpr uint32_t RT_BRANCH = 0xFD;
constexpr uint32_t RT_NOC_SLOT = 6;

template <uint32_t RN, uint32_t WN>
FORCE_INLINE void run() {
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
    // RN / WN: a NoC id, 0xFF = the kernel's NoC, RT_VAR = the core's runtime arg RT_NOC_SLOT (read NoC; it
    // writes on the other one). kernel_main picks the instance (see the bottom).
    uint8_t rnoc_v, wnoc_v;
    if constexpr (RN == RT_VAR) {
        rnoc_v = uint8_t(get_arg_val<uint32_t>(RT_NOC_SLOT));
        wnoc_v = uint8_t(1 - rnoc_v);
    } else {
        rnoc_v = RN == 0xFF ? noc_index : uint8_t(RN);
        wnoc_v = WN == 0xFF ? noc_index : uint8_t(WN);
    }
    const uint8_t rnoc = rnoc_v;
    const uint8_t wnoc = wnoc_v;
    constexpr auto x_args = TensorAccessorArgs<15>();
    constexpr auto out_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr uint32_t xfer_bytes = STICKS ? stick_bytes : page_bytes;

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
        if (core_pages == 1) {
            noc_async_read<xfer_bytes>(
                x.get_noc_addr(get_arg_val<uint32_t>(2), src_offset, rnoc), base + read_land, xfer_bytes, rnoc);
        } else {
            g6_slice::OutPageWalk<in_ht, in_wt, in_lead1, out_ht, out_wt, out_lead1> walk;
            walk.in_page = get_arg_val<uint32_t>(2);
            walk.o1 = get_arg_val<uint32_t>(3);
            walk.th = get_arg_val<uint32_t>(4);
            walk.tw = get_arg_val<uint32_t>(5);
            uint32_t slot = base + read_land;
            for (uint32_t p = 0; p < core_pages; ++p) {
                noc_async_read<xfer_bytes>(x.get_noc_addr(walk.in_page, src_offset, rnoc), slot, xfer_bytes, rnoc);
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
            noc_async_write<xfer_bytes>(slot, out.get_noc_addr(out_start + p, 0, wnoc), xfer_bytes, wnoc);
            slot += page_bytes;
        }
    }
    G6_ZONE("G6_LEAN_WRITE_BARRIER");
    noc_async_write_barrier(wnoc);
}

void kernel_main() {
    constexpr uint32_t WRITE_NOC_ARG = get_compile_time_arg_val(13);
    constexpr uint32_t READ_NOC_ARG = get_compile_time_arg_val(14);
    if constexpr (WRITE_NOC_ARG == RT_BRANCH) {
        if (get_arg_val<uint32_t>(RT_NOC_SLOT)) {
            run<1, 0>();
        } else {
            run<0, 1>();
        }
    } else if constexpr (WRITE_NOC_ARG == RT_VAR) {
        run<RT_VAR, RT_VAR>();
    } else {
        run<READ_NOC_ARG, WRITE_NOC_ARG>();
    }
}

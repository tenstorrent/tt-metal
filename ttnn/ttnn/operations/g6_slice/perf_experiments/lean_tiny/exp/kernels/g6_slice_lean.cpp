// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_slice lean kernel (lean_tiny experiment): ONE data-movement kernel per core for cores that move
// only a few whole pages (page_copy tiles or stick_copy sticks, interleaved, host-list begins).
//
//   issue every read of the core's pages into L1 scratch -> one read barrier -> [stick realign]
//   -> issue every write -> one write barrier.
//
// No CB handshake (the scratch CB is plain L1, never reserved/pushed), no second kernel: the fixed
// reader->writer chain (reserve, push, wait, flush, pop, a second RISC's launch) is what dominates a
// 1-page core. Raw NoC calls; no kernel_lib dataflow helper does "gather N pages, then scatter them"
// on one RISC (the bypassed pattern is the reader/writer CB pair of the op itself).

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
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
    constexpr bool RAW = get_compile_time_arg_val(12) != 0;
    constexpr bool X_DRAM = get_compile_time_arg_val(13) != 0;
    constexpr bool OUT_DRAM = get_compile_time_arg_val(14) != 0;
    // L1OWN: 1 = this core owns the output page (read straight into it, no write); 2 = it owns the input
    // page (write straight from it, no read). One page per core.
    constexpr uint32_t L1OWN = get_compile_time_arg_val(15);
    // WRITE_NOC: 0xFF = the kernel's own NoC; else the writes (and their barrier) go on that NoC (the kernel
    // runs in DM_DYNAMIC_NOC mode): reads on NoC0, writes on NoC1, as the two-kernel reader/writer split.
    constexpr uint32_t WRITE_NOC_ARG = get_compile_time_arg_val(16);
    constexpr uint8_t wnoc = WRITE_NOC_ARG == 0xFF ? noc_index : uint8_t(WRITE_NOC_ARG);
    // STREAM: multi-page cores tag page p's read with trid p + 1 and store page p as soon as it lands.
    constexpr bool STREAM = get_compile_time_arg_val(17) != 0;
    constexpr auto x_args = TensorAccessorArgs<18>();
    constexpr auto out_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr uint32_t xfer_bytes = STICKS ? stick_bytes : page_bytes;

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t stick_byte_offset = get_common_arg_val<uint32_t>(2);

    const uint32_t core_pages = get_arg_val<uint32_t>(0);
    const uint32_t out_start = get_arg_val<uint32_t>(1);

    const uint32_t base = get_write_ptr(cb_scratch);
    const uint32_t read_land = STICKS ? g6_slice::stick_read_land(stick_byte_offset, base) : 0;
    const uint32_t write_land = STICKS ? g6_slice::stick_write_land(stick_byte_offset, base) : 0;
    const uint32_t src_offset = STICKS ? stick_byte_offset : 0;

    auto x_noc = [&](uint32_t page) -> uint64_t {
        if constexpr (RAW) {
            constexpr uint32_t banks = X_DRAM ? NUM_DRAM_BANKS : NUM_L1_BANKS;
            return get_noc_addr_from_bank_id<X_DRAM>(page % banks, x_addr + (page / banks) * x_page_bytes + src_offset);
        } else {
            const auto x = TensorAccessor(x_args, x_addr, x_page_bytes);
            return x.get_noc_addr(page, src_offset);
        }
    };
    auto out_noc = [&](uint32_t page) -> uint64_t {
        if constexpr (RAW) {
            constexpr uint32_t banks = OUT_DRAM ? NUM_DRAM_BANKS : NUM_L1_BANKS;
            return get_noc_addr_from_bank_id<OUT_DRAM>(page % banks, out_addr + (page / banks) * out_page_bytes, wnoc);
        } else {
            const auto out = TensorAccessor(out_args, out_addr, out_page_bytes);
            return out.get_noc_addr(page, 0, wnoc);
        }
    };

#if defined(LEAN_STOP) && LEAN_STOP == 1
    return;  // ablation: args + scratch pointer only
#endif
    if constexpr (L1OWN != 0) {
        // Runtime args: n, then n (input page, output page) pairs. The low 32 bits of a NoC address are the
        // L1 address on that core: here, this core (the host placed every pair on the page's owner core).
        for (uint32_t i = 0; i < core_pages; ++i) {
            const uint32_t in_page = get_arg_val<uint32_t>(1 + 2 * i);
            const uint32_t out_page = get_arg_val<uint32_t>(2 + 2 * i);
            if constexpr (L1OWN == 1) {
                noc_async_read<xfer_bytes>(x_noc(in_page), uint32_t(out_noc(out_page)), xfer_bytes);
            } else {
                noc_async_write<xfer_bytes>(uint32_t(x_noc(in_page)), out_noc(out_page), xfer_bytes, wnoc);
            }
        }
        if constexpr (L1OWN == 1) {
            noc_async_read_barrier();
        } else {
            noc_async_write_barrier(wnoc);
        }
        return;
    }
    if (core_pages == 1) {
        // The common tiny case: no walk at all.
        noc_async_read<xfer_bytes>(x_noc(get_arg_val<uint32_t>(2)), base + read_land, xfer_bytes);
#if defined(LEAN_STOP) && LEAN_STOP == 2
        return;  // ablation: read issued, no barrier
#endif
        noc_async_read_barrier();
#if defined(LEAN_STOP) && LEAN_STOP == 3
        return;  // ablation: read landed, no write
#endif
        if constexpr (STICKS) {
            if (read_land != write_land) {
                g6_slice::shift_bytes_down(base + read_land, read_land - write_land, stick_bytes);
            }
        }
        noc_async_write<xfer_bytes>(base + write_land, out_noc(out_start), xfer_bytes, wnoc);
#if defined(LEAN_STOP) && LEAN_STOP == 4
        return;  // ablation: write issued, no barrier
#endif
        noc_async_write_barrier(wnoc);
        return;
    }

    g6_slice::OutPageWalk<in_ht, in_wt, in_lead1, out_ht, out_wt, out_lead1> walk;
    walk.in_page = get_arg_val<uint32_t>(2);
    walk.o1 = get_arg_val<uint32_t>(3);
    walk.th = get_arg_val<uint32_t>(4);
    walk.tw = get_arg_val<uint32_t>(5);
    if constexpr (STREAM && !STICKS) {
        const Noc noc;
        uint32_t slot = base;
        for (uint32_t p = 0; p < core_pages; ++p) {
            dataflow_kernel_lib::set_read_trid(noc, p + 1);
            noc_async_read<xfer_bytes>(x_noc(walk.in_page), slot, xfer_bytes);
            slot += page_bytes;
            walk.advance();
        }
        dataflow_kernel_lib::set_read_trid(noc, 0);
        slot = base;
        for (uint32_t p = 0; p < core_pages; ++p) {
            dataflow_kernel_lib::async_read_barrier_with_trid(noc, p + 1);
            noc_async_write<xfer_bytes>(slot, out_noc(out_start + p), xfer_bytes, wnoc);
            slot += page_bytes;
        }
        noc_async_write_barrier(wnoc);
        return;
    }
    uint32_t slot = base;
    for (uint32_t p = 0; p < core_pages; ++p) {
        noc_async_read<xfer_bytes>(x_noc(walk.in_page), slot + read_land, xfer_bytes);
        slot += page_bytes;
        walk.advance();
    }
    noc_async_read_barrier();
    if constexpr (STICKS) {
        if (read_land != write_land) {
            for (uint32_t p = 0, s = base + read_land; p < core_pages; ++p, s += page_bytes) {
                g6_slice::shift_bytes_down(s, read_land - write_land, stick_bytes);
            }
        }
    }
    slot = base + write_land;
    for (uint32_t p = 0; p < core_pages; ++p) {
        noc_async_write<xfer_bytes>(slot, out_noc(out_start + p), xfer_bytes, wnoc);
        slot += page_bytes;
    }
    noc_async_write_barrier(wnoc);
}

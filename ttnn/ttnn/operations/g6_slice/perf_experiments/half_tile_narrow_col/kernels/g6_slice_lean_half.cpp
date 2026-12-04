// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// perf_experiments/half_tile_narrow_col: g6_slice_lean.cpp + G6_HALF_MODE (define) for a narrow last output tile
// column (<= 16 valid columns, 16/32-bit TILE, page_copy whole_page plan). Only faces 0 and 2 (the left 16
// columns) hold logical data; faces 1 and 3 land in output padding (undefined by the contract).
//   bit0 RH: read faces 0 and 2 only (two face_bytes reads at 0 and 2*face_bytes)
//   bit1 WH: write faces 0 and 2 only (two face_bytes writes)
//   bit2 R3: read faces 0..2 as ONE contiguous 3*face_bytes read
//   bit3 W3: write faces 0..2 as ONE contiguous 3*face_bytes write
// Whole-tile read/write otherwise. Same raw-NoC structure as the op's lean kernel (no helper bypassed beyond it).
#include "api/dataflow/dataflow_api.h"
#include "../../../kernels/g6_slice_runs.hpp"

#ifndef G6_HALF_MODE
#define G6_HALF_MODE 0
#endif
constexpr uint32_t HM = G6_HALF_MODE;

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
    constexpr auto x_args = TensorAccessorArgs<15>();
    constexpr auto out_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr uint32_t xfer_bytes = STICKS ? stick_bytes : page_bytes;
    constexpr uint32_t fb = page_bytes / 4;   // face bytes (TILE only)
    constexpr bool NARROW_ALL = out_wt == 1;  // every output page is the narrow last column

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
        auto rd = [&](uint32_t in_page, uint32_t slot, bool narrow) {
            if constexpr (!STICKS && (HM & 1)) {
                if (narrow) {
                    noc_async_read<fb>(x.get_noc_addr(in_page, 0, rnoc), slot, fb, rnoc);
                    noc_async_read<fb>(x.get_noc_addr(in_page, 2 * fb, rnoc), slot + 2 * fb, fb, rnoc);
                    return;
                }
            }
            if constexpr (!STICKS && (HM & 4)) {
                if (narrow) {
                    noc_async_read<3 * fb>(x.get_noc_addr(in_page, 0, rnoc), slot, 3 * fb, rnoc);
                    return;
                }
            }
            noc_async_read<xfer_bytes>(x.get_noc_addr(in_page, src_offset, rnoc), slot, xfer_bytes, rnoc);
        };
        if (core_pages == 1) {
            rd(get_arg_val<uint32_t>(2), base + read_land, NARROW_ALL || get_arg_val<uint32_t>(5) == out_wt - 1);
        } else {
            g6_slice::OutPageWalk<in_ht, in_wt, in_lead1, out_ht, out_wt, out_lead1> walk;
            walk.in_page = get_arg_val<uint32_t>(2);
            walk.o1 = get_arg_val<uint32_t>(3);
            walk.th = get_arg_val<uint32_t>(4);
            walk.tw = get_arg_val<uint32_t>(5);
            uint32_t slot = base + read_land;
            for (uint32_t p = 0; p < core_pages; ++p) {
                rd(walk.in_page, slot, NARROW_ALL || walk.last_tile_col());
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
            const uint32_t op = out_start + p;
            bool narrow = false;
            if constexpr (!STICKS && (HM & 10)) {
                narrow = NARROW_ALL || (op % out_wt) == out_wt - 1;
            }
            if constexpr (!STICKS && (HM & 2)) {
                if (narrow) {
                    noc_async_write<fb>(slot, out.get_noc_addr(op, 0, wnoc), fb, wnoc);
                    noc_async_write<fb>(slot + 2 * fb, out.get_noc_addr(op, 2 * fb, wnoc), fb, wnoc);
                    slot += page_bytes;
                    continue;
                }
            }
            if constexpr (!STICKS && (HM & 8)) {
                if (narrow) {
                    noc_async_write<3 * fb>(slot, out.get_noc_addr(op, 0, wnoc), 3 * fb, wnoc);
                    slot += page_bytes;
                    continue;
                }
            }
            noc_async_write<xfer_bytes>(slot, out.get_noc_addr(op, 0, wnoc), xfer_bytes, wnoc);
            slot += page_bytes;
        }
    }
    G6_ZONE("G6_LEAN_WRITE_BARRIER");
    noc_async_write_barrier(wnoc);
}

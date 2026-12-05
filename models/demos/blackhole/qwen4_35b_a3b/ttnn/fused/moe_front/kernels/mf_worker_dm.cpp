// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// moe_front, worker c, data-movement kernel on NOC 0 (the writer slot; the NOC 1 kernel streams the weights, writes the
// x rows and runs the top-8).  The 64 workers form a 16 x 4 grid: worker c = (K group kg, N group ng), K group kg = x
// tiles 4 kg .. 4 kg + 3, N group ng = its nw of the 17 output tiles (router 0..3, router 4..7, gate 0..3, up 0..3 +
// scalar gate).
//   1  read the 4 x tiles of K group kg, hand them to the compute kernel (nw > 0 only)
//   2  send the nw partial tiles (sum over the 4 K tiles) as the compute kernel packs them: tile j goes into slot kg of
//   the
//      landing CB of its reducer (page = tile + flag tail).  Each reducer receives exactly the 16 partials of its
//      output tile. The destination order is rotated by kg so the 16 workers of an N group do not all hit the same
//      reducer first.
//   1b do_xrm: the row-major activation of moe_compute: the compute kernel untilizes the 4 x tiles (32 rows x 256 B)
//   into
//      cb_xu; the 4 workers of a K group split the rows (worker ng: rows 8 ng .. 8 ng + 7) and write them as 256 B
//      segments (column 256 kg) into the RM rows, while the partial matmul runs
//   3  do_shared: wait the 5 pages multicast by the gather core (mid 0..3, sigmoid gate), hand them to the compute
//   kernel,
//      write the finished block tile c.
// A status record (timeouts, polls of the mid wait) goes to page c of the status tensor.
// Named compile-time args: cb_x, cb_q, cb_part, cb_mid, cb_out, cb_sb, cb_xu, part_page, mid_page, mid_pages,
// do_shared, do_xrm, spin_limit, part_delay_cycles. Compile-time args: TensorAccessorArgs(x), TensorAccessorArgs(out),
// TensorAccessorArgs(status), TensorAccessorArgs(x_rows). Runtime args: 0 x addr, 1 out addr, 2 c, 3 kg, 4 nw (partial
// tiles of this worker, 0..5), 5 status addr, 6 x_rows addr, 7 first x row of this worker (8 ng), 8.. (noc x, noc y) of
// the reducers of the nw tiles.

#include <cstdint>

#include "api/debug/kernel_profiler.hpp"
#include "api/compile_time_args.h"
#include "mf_common.h"

void kernel_main() {
    if constexpr (get_named_compile_time_arg_val("noop") != 0) {  // debug: the dispatch floor of this program shape
        return;
    }
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t c = get_arg_val<uint32_t>(2);
    const uint32_t kg = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");
    constexpr uint32_t cb_q = get_named_compile_time_arg_val("cb_q");
    constexpr uint32_t cb_part = get_named_compile_time_arg_val("cb_part");
    constexpr uint32_t cb_mid = get_named_compile_time_arg_val("cb_mid");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    const uint32_t nw = get_arg_val<uint32_t>(4);
    constexpr uint32_t part_page = get_named_compile_time_arg_val("part_page");
    constexpr uint32_t mid_page = get_named_compile_time_arg_val("mid_page");
    constexpr uint32_t mid_pages = get_named_compile_time_arg_val("mid_pages");
    constexpr bool do_shared = get_named_compile_time_arg_val("do_shared") != 0;
    constexpr uint32_t cb_sb = get_named_compile_time_arg_val("cb_sb");
    constexpr uint32_t cb_xu = get_named_compile_time_arg_val("cb_xu");
    constexpr bool do_xrm = get_named_compile_time_arg_val("do_xrm") != 0;
    constexpr uint32_t spin_limit = get_named_compile_time_arg_val("spin_limit");
    constexpr uint32_t part_delay = get_named_compile_time_arg_val("part_delay_cycles");
    constexpr uint32_t end_delay = get_named_compile_time_arg_val("end_delay_cycles");
    constexpr uint32_t kt = 4;  // K tiles of x per worker
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto status_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto xrows_args = TensorAccessorArgs<status_args.next_compile_time_args_offset()>();

    const auto x_tensor = TensorAccessor(x_args, x_addr);
    const Noc noc;
    DataflowBuffer x(cb_x);
    DataflowBuffer q(cb_q);
    DataflowBuffer part(cb_part);
    DataflowBuffer mid(cb_mid);
    DataflowBuffer out(cb_out);
    const uint32_t x_bytes = get_tile_size(cb_x);

    const uint32_t t_start = get_timestamp_32b();
    if constexpr (do_shared) {
        mid.reserve_back(mid_pages);
        mf_clear_flags(mid.get_write_ptr(), mid_page, mid_pages);
    }
    if (nw > 0) {
        mf_set_flags(q.get_read_ptr(), part_page, nw);  // the compute kernel packs only the tile part of a partial page
    }
    if (nw > 0 || do_xrm) {
        DeviceZoneScopedN("wd_x");
        x.reserve_back(kt);
        for (uint32_t k = 0; k < kt; ++k) {
            noc.async_read(x_tensor, x, x_bytes, {.page_id = kg * kt + k}, {.offset_bytes = k * x_bytes});
        }
        noc.async_read_barrier();
        x.push_back(kt);
    }

    DataflowBuffer xu(cb_xu);
    if constexpr (do_xrm) {
        DeviceZoneScopedN("wd_xrm");
        xu.wait_front(kt);
        const auto xrows = TensorAccessor(xrows_args, get_arg_val<uint32_t>(6));
        const uint32_t row0 = get_arg_val<uint32_t>(7);
        const uint32_t src = xu.get_read_ptr();
        for (uint32_t r = row0; r < row0 + 8; ++r) {
            noc.async_write(
                CoreLocalMem<uint32_t>(src + r * 256), xrows, 256, {}, {.page_id = r, .offset_bytes = kg * 256});
        }
    }

    if (nw > 0) {
        {
            // The receivers clear their flag tails at their own kernel start: the first partial must not land before
            // that, whatever the go-signal skew between the core ranges (a clear after the flag arrived costs the
            // receiver its whole wait budget).
            DeviceZoneScopedN("wd_delay");
            while (static_cast<uint32_t>(get_timestamp_32b() - t_start) < part_delay) {
            }
        }
        DeviceZoneScopedN("wd_part");
        const uint32_t src = q.get_read_ptr();
        uint32_t j = kg;  // first destination of this worker: rotated by kg (kg mod nw, no divide on the RISC)
        while (j >= nw) {
            j -= nw;
        }
        for (uint32_t i = 0; i < nw; ++i) {
            q.wait_front(i + 1);  // partial page i (output tile j) is sent as soon as the compute kernel has packed it
            mf_send(
                noc,
                src + i * part_page,  // page i = output tile j (packed in the rotated order)
                part_page,
                get_arg_val<uint32_t>(8 + 2 * j),
                get_arg_val<uint32_t>(9 + 2 * j),
                part.get_write_ptr() + kg * part_page);
            j = (j + 1 == nw) ? 0 : j + 1;
        }
        noc.async_write_barrier();
        q.pop_front(nw);
    }

    MfWait mid_wait{0, 0};
    if constexpr (do_shared) {
        {
            DeviceZoneScopedN("wd_mid");
            mid_wait = mf_wait_flags(mid.get_write_ptr(), mid_page, mid_pages, spin_limit);
            mf_clear_flags(
                mid.get_write_ptr(), mid_page, mid_pages);  // consumed: leave the tails clean for the next launch
            mid.push_back(mid_pages);
        }
        DeviceZoneScopedN("wd_out");
        const auto out_tensor = TensorAccessor(out_args, out_addr);
        out.wait_front(1);
        noc.async_write(out, out_tensor, get_tile_size(cb_out), {.offset_bytes = 0}, {.page_id = c});
        noc.async_write_barrier();
        out.pop_front(1);
    }
    {
        DataflowBuffer sb(cb_sb);
        const auto status = TensorAccessor(status_args, get_arg_val<uint32_t>(5));
        mf_write_status(noc, status, c, sb.get_write_ptr(), mid_wait, do_shared ? mid_pages : 0);
    }
    noc.async_write_barrier();
    if constexpr (do_xrm) {
        xu.pop_front(kt);  // the row writes have completed
    }
    if constexpr (end_delay > 0) {  // debug knob (FrontOpts.end_delay_us)
        const uint32_t t_end = get_timestamp_32b();
        while (static_cast<uint32_t>(get_timestamp_32b() - t_end) < end_delay) {
        }
    }
}

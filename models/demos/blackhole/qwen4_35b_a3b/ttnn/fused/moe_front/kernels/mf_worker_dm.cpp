// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// moe_front, worker c (K tile c of x), data-movement kernel on NOC 0 (the writer slot; the NOC 1 kernel streams the
// weights).
//   1  read x tile c (page c of x); with do_xrm also write its 32 rows (64 B each) into the RM activation of
//   moe_compute 2  send the 17 partial tiles (x_c @ W_c[n], n = router 0..7, gate 0..3, up 0..3, scalar gate) in 3
//   groups of 8 / 8 / 1 as
//      the compute kernel packs them: tile n goes into slot c of reducer n's landing CB (page = tile + flag tail)
//   3  do_shared: wait the 5 pages multicast by the gather core (mid 0..3, sigmoid gate), hand them to the compute
//   kernel,
//      write the finished block tile c.
// Named compile-time args: cb_x, cb_xs, cb_q, cb_part, cb_mid, cb_out, nt, part_page, mid_page, mid_pages, do_xrm,
// do_shared. Compile-time args: TensorAccessorArgs(x), TensorAccessorArgs(x_rows), TensorAccessorArgs(out). Runtime
// args: 0 x addr, 1 x_rows addr, 2 out addr, 3 c, 4.. (noc x, noc y) of the nt reducers.

#include <cstdint>

#include "api/debug/kernel_profiler.hpp"
#include "api/compile_time_args.h"
#include "mf_common.h"

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t xrows_addr = get_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_arg_val<uint32_t>(2);
    const uint32_t c = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");
    constexpr uint32_t cb_xs = get_named_compile_time_arg_val("cb_xs");
    constexpr uint32_t cb_q = get_named_compile_time_arg_val("cb_q");
    constexpr uint32_t cb_part = get_named_compile_time_arg_val("cb_part");
    constexpr uint32_t cb_mid = get_named_compile_time_arg_val("cb_mid");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t nt = get_named_compile_time_arg_val("nt");
    constexpr uint32_t part_page = get_named_compile_time_arg_val("part_page");
    constexpr uint32_t mid_page = get_named_compile_time_arg_val("mid_page");
    constexpr uint32_t mid_pages = get_named_compile_time_arg_val("mid_pages");
    constexpr bool do_xrm = get_named_compile_time_arg_val("do_xrm") != 0;
    constexpr bool do_shared = get_named_compile_time_arg_val("do_shared") != 0;
    constexpr uint32_t group_size[3] = {8, 8, 1};
    constexpr uint32_t ngroups = do_shared ? 3 : 1;  // router tiles only without the shared path
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto xrows_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<xrows_args.next_compile_time_args_offset()>();

    const auto x_tensor = TensorAccessor(x_args, x_addr);
    const Noc noc;
    DataflowBuffer x(cb_x);
    DataflowBuffer xs(cb_xs);
    DataflowBuffer q(cb_q);
    DataflowBuffer part(cb_part);
    DataflowBuffer mid(cb_mid);
    DataflowBuffer out(cb_out);
    const uint32_t x_bytes = get_tile_size(cb_x);

    x.reserve_back(1);
    if constexpr (do_shared) {
        mid.reserve_back(mid_pages);
        mf_clear_flags(mid.get_write_ptr(), mid_page, mid_pages);
    }
    mf_set_flags(q.get_read_ptr(), part_page, nt);  // the compute kernel packs only the tile part of a partial page

    {
        DeviceZoneScopedN("wd_x");
        noc.async_read(x_tensor, x, x_bytes, {.page_id = c}, {.offset_bytes = 0});
        noc.async_read_barrier();
    }
    if constexpr (do_xrm) {
        DeviceZoneScopedN("wd_xrm");
        // tile rows -> a [32][64 B] staging block -> 32 writes of 64 B into the RM rows (row r, bytes 64 c .. 64 c +
        // 63)
        xs.reserve_back(1);
        const volatile uint32_t* tile = reinterpret_cast<const volatile uint32_t*>(x.get_write_ptr());
        volatile uint32_t* rows = reinterpret_cast<volatile uint32_t*>(xs.get_write_ptr());
        for (uint32_t r = 0; r < 32; ++r) {
            mf_tile_row_to_words(tile, r, rows + r * 16);
        }
        const auto xrows = TensorAccessor(xrows_args, xrows_addr);
        for (uint32_t r = 0; r < 32; ++r) {
            noc.async_write(xs, xrows, 64, {.offset_bytes = r * 64}, {.page_id = r, .offset_bytes = c * 64});
        }
    }
    x.push_back(1);

    uint32_t n0 = 0;
    for (uint32_t g = 0; g < ngroups; ++g) {
        const uint32_t cnt = group_size[g];
        {
            DeviceZoneScopedN("wd_waitq");
            q.wait_front(cnt);
        }
        DeviceZoneScopedN("wd_part");
        const uint32_t src = q.get_read_ptr();
        for (uint32_t i = 0; i < cnt; ++i) {
            const uint32_t n = n0 + i;
            mf_send(
                noc,
                src + i * part_page,
                part_page,
                get_arg_val<uint32_t>(4 + 2 * n),
                get_arg_val<uint32_t>(5 + 2 * n),
                part.get_write_ptr() + c * part_page);
        }
        noc.async_write_barrier();
        q.pop_front(cnt);
        n0 += cnt;
    }

    if constexpr (do_shared) {
        {
            DeviceZoneScopedN("wd_mid");
            mf_wait_flags(mid.get_write_ptr(), mid_page, mid_pages);
            mid.push_back(mid_pages);
        }
        DeviceZoneScopedN("wd_out");
        const auto out_tensor = TensorAccessor(out_args, out_addr);
        out.wait_front(1);
        noc.async_write(out, out_tensor, get_tile_size(cb_out), {.offset_bytes = 0}, {.page_id = c});
        noc.async_write_barrier();
        out.pop_front(1);
    }
    noc.async_write_barrier();
}

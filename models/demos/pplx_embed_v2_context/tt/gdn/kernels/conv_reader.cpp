// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// pplx GDN causal conv, reader. Work items L in [l_start, l_start + l_count) are (column tile c, row tile r) in
// column-major order, L = c * R + r; a SEGMENT is the run of items in one column. Per segment: the column's 4
// diagonal tap tiles (cb_w). Per BATCH of up to G consecutive rows of a segment: one prev tile x(r0-1, c) (cb_sp;
// not read, only pushed, when r0 starts a sequence) and exactly G slots of cb_x holding x(r0.. r0+n-1, c) (the
// rest unread padding), so the compute can index the whole batch without CB wrap. Once: [S1, S2, S3, P1, P2, P3].
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t R = get_compile_time_arg_val(0);    // row tiles (N / 32)
    constexpr uint32_t Wt = get_compile_time_arg_val(1);   // input width in tiles (page row pitch)
    constexpr uint32_t c0 = get_compile_time_arg_val(2);   // first input column tile of the conv channels
    constexpr uint32_t mt = get_compile_time_arg_val(3);   // row tiles per sequence
    constexpr uint32_t G = get_compile_time_arg_val(4);    // batch
    constexpr uint32_t MODE = get_compile_time_arg_val(5);  // debug: 2 = push x without reading (compute floor)
    constexpr auto x_args = TensorAccessorArgs<6>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto s_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t s_addr = get_arg_val<uint32_t>(2);
    const uint32_t l_start = get_arg_val<uint32_t>(3);
    const uint32_t l_count = get_arg_val<uint32_t>(4);
    constexpr uint32_t cb_x = 0, cb_s = 1, cb_w = 3, cb_sp = 6;
    const auto x_acc = TensorAccessor(x_args, x_addr);
    const auto w_acc = TensorAccessor(w_args, w_addr);
    const auto s_acc = TensorAccessor(s_args, s_addr);
    Noc noc;
    DataflowBuffer x(cb_x), sm(cb_s), w(cb_w), sp(cb_sp);
    const uint32_t xb = x.get_entry_size(), wb = w.get_entry_size(), sb = sm.get_entry_size();

    sm.reserve_back(6);
    for (uint32_t d = 0; d < 6; d++) {
        noc.async_read(s_acc, sm, sb, {.page_id = d}, {.offset_bytes = d * sb});
    }
    noc.async_read_barrier();
    sm.push_back(6);

    uint32_t L = l_start;
    const uint32_t end = l_start + l_count;
    while (L < end) {
        const uint32_t c = L / R, r = L % R;
        const uint32_t seg = (end - L < R - r) ? end - L : R - r;
        w.reserve_back(4);
        for (uint32_t d = 0; d < 4; d++) {
            noc.async_read(w_acc, w, wb, {.page_id = c * 4 + d}, {.offset_bytes = d * wb});
        }
        noc.async_read_barrier();
        w.push_back(4);
        for (uint32_t j = 0; j < seg; j += G) {
            const uint32_t r0 = r + j;
            const uint32_t n = (seg - j < G) ? seg - j : G;
            sp.reserve_back(1);
            if (MODE != 2 && r0 % mt != 0) {
                noc.async_read(x_acc, sp, xb, {.page_id = (r0 - 1) * Wt + c0 + c}, {.offset_bytes = 0});
            }
            x.reserve_back(G);
            for (uint32_t t = 0; t < (MODE == 2 ? 0 : n); t++) {
                noc.async_read(x_acc, x, xb, {.page_id = (r0 + t) * Wt + c0 + c}, {.offset_bytes = t * xb});
            }
            noc.async_read_barrier();
            sp.push_back(1);
            x.push_back(G);
        }
        L += seg;
    }
}

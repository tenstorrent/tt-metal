// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DFlash lane penalties: row copies between the staging rows (page 0 of each staging tensor: cnt, a, sp, sn, ring) and
// the tables' state slot rows. MODE 0: staging -> slot D (the host-written rows); 1: slot S -> staging; 2: slot S ->
// slot D (a slot remap moves the rows with the request, through the staging rows for a cycle). One core.
// compile-time args: [W, RING, CH, accessors: staging cnt, a, sp, sn, ring, then table cnt, a, sp, sn, ring]
// runtime args: [D, S, MODE]; common runtime args: the ten addresses.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t W = get_compile_time_arg_val(0);
    constexpr uint32_t RING = get_compile_time_arg_val(1);
    constexpr uint32_t CH = get_compile_time_arg_val(2);
    constexpr auto g0 = TensorAccessorArgs<3>();
    constexpr auto g1 = TensorAccessorArgs<g0.next_compile_time_args_offset()>();
    constexpr auto g2 = TensorAccessorArgs<g1.next_compile_time_args_offset()>();
    constexpr auto g3 = TensorAccessorArgs<g2.next_compile_time_args_offset()>();
    constexpr auto g4 = TensorAccessorArgs<g3.next_compile_time_args_offset()>();
    constexpr auto t0 = TensorAccessorArgs<g4.next_compile_time_args_offset()>();
    constexpr auto t1 = TensorAccessorArgs<t0.next_compile_time_args_offset()>();
    constexpr auto t2 = TensorAccessorArgs<t1.next_compile_time_args_offset()>();
    constexpr auto t3 = TensorAccessorArgs<t2.next_compile_time_args_offset()>();
    constexpr auto t4 = TensorAccessorArgs<t3.next_compile_time_args_offset()>();
    const uint32_t d = get_arg_val<uint32_t>(0);
    const uint32_t s = get_arg_val<uint32_t>(1);
    const uint32_t mode = get_arg_val<uint32_t>(2);
    const uint32_t buf = get_write_ptr(0);
    auto move = [&](const auto& src, uint32_t sp_, const auto& dst, uint32_t dp_, uint32_t bytes) {
        for (uint32_t o = 0; o < bytes; o += CH) {
            const uint32_t n = bytes - o < CH ? bytes - o : CH;
            noc_async_read(src.get_noc_addr(sp_, o), buf, n);
            noc_async_read_barrier();
            noc_async_write(buf, dst.get_noc_addr(dp_, o), n);
            noc_async_write_barrier();
        }
    };
    auto copy = [&](const auto& stg, const auto& tab, uint32_t bytes) {
        if (mode == 0) {
            move(stg, 0, tab, d, bytes);
        } else if (mode == 1) {
            move(tab, s, stg, 0, bytes);
        } else {
            move(tab, s, tab, d, bytes);
        }
    };
    uint32_t ai = 0;
    const auto sc = TensorAccessor(g0, get_common_arg_val<uint32_t>(ai++), W * 4);
    const auto sa = TensorAccessor(g1, get_common_arg_val<uint32_t>(ai++), W * 2);
    const auto sp = TensorAccessor(g2, get_common_arg_val<uint32_t>(ai++), W * 2);
    const auto sn = TensorAccessor(g3, get_common_arg_val<uint32_t>(ai++), W * 2);
    const auto sr = TensorAccessor(g4, get_common_arg_val<uint32_t>(ai++), RING * 8);
    const auto dc = TensorAccessor(t0, get_common_arg_val<uint32_t>(ai++), W * 4);
    const auto da = TensorAccessor(t1, get_common_arg_val<uint32_t>(ai++), W * 2);
    const auto dp = TensorAccessor(t2, get_common_arg_val<uint32_t>(ai++), W * 2);
    const auto dn = TensorAccessor(t3, get_common_arg_val<uint32_t>(ai++), W * 2);
    const auto dr = TensorAccessor(t4, get_common_arg_val<uint32_t>(ai++), RING * 8);
    copy(sc, dc, W * 4);
    copy(sa, da, W * 2);
    copy(sp, dp, W * 2);
    copy(sn, dn, W * 2);
    copy(sr, dr, RING * 8);
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "fabric.hpp"

// Replicate a row of up to ten columns, then distribute the contiguous
// block down each column.
template <bool across>
inline uint64_t line_addr(uint32_t core, uint32_t target) {
    const uint32_t lo = get_arg_val<uint32_t>(6);
    const uint32_t hi = get_arg_val<uint32_t>(7);
    constexpr uint32_t xy[] = {
        get_compile_time_arg_val(0),
        get_compile_time_arg_val(1),
        get_compile_time_arg_val(2),
        get_compile_time_arg_val(3),
        get_compile_time_arg_val(4),
        get_compile_time_arg_val(5),
        get_compile_time_arg_val(6),
        get_compile_time_arg_val(7),
        get_compile_time_arg_val(8),
        get_compile_time_arg_val(9)};
    const uint32_t x = xy[core % 10] & 255;
    const uint32_t y = xy[core / 10] >> 8;
    const uint32_t x0 = across ? (lo & 255) : x;
    const uint32_t x1 = across ? (hi & 255) : x;
    const uint32_t y0 = across ? y : lo >> 8;
    const uint32_t y1 = across ? y : hi >> 8;
    return noc_index ? get_noc_multicast_addr(x1, y1, x0, y0, target) : get_noc_multicast_addr(x0, y0, x1, y1, target);
}

template <bool fan_row, bool fan_col>
inline void redistribute(uint32_t core, uint32_t width, uint32_t src, uint32_t dst) {
    const uint32_t base = core / 10 * 10;
    if (core < width) {
        const uint32_t target = dst + 2048 * core;
        if constexpr (fan_row) {
            noc_async_write_multicast_loopback_src(src, line_addr<true>(core, target), 2048, 10);
        } else {
            for (uint32_t i = 0; i < 10; i++) {
                noc_async_write(src, peer_addr(base + (core + i) % 10, target), 2048);
            }
        }
    }
    barrier(core);
    if (base < width) {
        const uint32_t n = width - base < 10 ? width - base : 10;
        const uint32_t target = dst + 2048 * base;
        if constexpr (fan_col) {
            noc_async_write_multicast(target, line_addr<false>(core, target), n * 2048, 9);
        } else {
            for (uint32_t i = 1; i < 10; i++) {
                noc_async_write(target, peer_addr((core + 10 * i) % 100, target), 2048 * n);
            }
        }
    }
}

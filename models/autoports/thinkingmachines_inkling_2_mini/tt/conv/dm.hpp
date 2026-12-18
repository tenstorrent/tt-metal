// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../kernels/stream.hpp"
#include "shape.hpp"
#include "../kernels/tp_clock.hpp"
namespace ink::conv {
inline uint32_t slot(volatile tt_l1_ptr Input* a, unsigned user, unsigned pos) {
    return a->pages[user][pos / 128 % 16] * 3 + (pos % 128) % 3;
}
template <typename X, typename Taps, typename Index, typename Pages>
inline void convolve(
    unsigned worker,
    unsigned rows,
    bool chunk,
    bool add_base,
    const X& base,
    const X& out,
    const X& cache,
    const Taps& taps,
    const Index& positions,
    const Pages& pages,
    unsigned phase = 0) {
    DataflowBuffer in(32), dst(33);
    in.reserve_back(3);
    auto a = reinterpret_cast<volatile tt_l1_ptr Input*>(in.get_write_ptr());
    const unsigned stripe = worker * 128;
    noc_async_read(positions.get_noc_addr(0), reinterpret_cast<uint32_t>(a->pos), 64);
    noc_async_read(taps.get_noc_addr(worker), reinterpret_cast<uint32_t>(a->taps), 512);
    noc_async_read_barrier();
    tp_clock(phase, 5);
    for (unsigned i = 0; i < rows; ++i) {
        auto p = a->pos[i];
        if (p == UINT32_MAX) {
            continue;
        }
        auto index = p / 128;
        noc_async_read(
            pages.get_noc_addr(chunk ? 0 : i, (index & ~15u) * 4),
            reinterpret_cast<uint32_t>(a->pages[i]),
            (index % 16 < 8) ? 32 : 64);
        if (index && !(index % 16) && p % 128 < 3) {
            noc_async_read(
                pages.get_noc_addr(chunk ? 0 : i, (index - 16) * 4 + 32),
                reinterpret_cast<uint32_t>(&a->pages[i][8]),
                32);
        }
        if (add_base) {
            noc_async_read(base.get_noc_addr(i, stripe), reinterpret_cast<uint32_t>(a->base[i]), 128);
        }
    }
    noc_async_read_barrier();
    tp_clock(phase, 6);
    for (unsigned i = 0; i < rows; ++i) {
        unsigned pos = a->pos[i];
        if (pos == UINT32_MAX) {
            continue;
        }
        for (unsigned d = (chunk ? i : 0) + 1; d <= 3 && d <= pos; ++d) {
            noc_async_read(
                cache.get_noc_addr(slot(a, i, pos - d), stripe), reinterpret_cast<uint32_t>(a->history[i][d - 1]), 128);
        }
    }
    noc_async_read_barrier();
    in.push_back(3);
    tp_clock(phase, 7);
    dst.wait_front(1);
    tp_clock(phase, 8);
    auto y = reinterpret_cast<volatile tt_l1_ptr Output*>(dst.get_read_ptr());
    for (unsigned i = 0; i < rows; ++i) {
        auto p = a->pos[i];
        if (p == UINT32_MAX) {
            continue;
        }
        if (!chunk || i + 3 >= rows || p % 128 >= 125 || a->pos[i + 3] == UINT32_MAX) {
            noc_async_write(reinterpret_cast<uint32_t>(y->raw[i]), cache.get_noc_addr(slot(a, i, p), stripe), 128);
        }
        noc_async_write(reinterpret_cast<uint32_t>(y->sum[i]), out.get_noc_addr(i, stripe), 128);
    }
    noc_async_write_barrier();
    dst.pop_front(1);
    tp_clock(phase, 9);
}
}  // namespace ink::conv

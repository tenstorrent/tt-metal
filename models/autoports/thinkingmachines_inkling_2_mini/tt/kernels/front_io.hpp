// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "stream.hpp"
#ifdef INK_FAST_RELEASE
#include "../attention/multicast.hpp"
#endif
#include "api/core_local_mem.h"
#include "api/semaphore.h"

namespace ink {
// Each multicast must be confined to one contiguous rectangle of translated worker coordinates.
struct Group {
    uint32_t x, y, first;
    Group(uint32_t base) : x(get_arg_val<uint32_t>(base)), y(get_arg_val<uint32_t>(base + 1)), first(base + 2) {}
    void send(uint32_t src, uint32_t row, unsigned group, uint32_t offset = 0, unsigned bytes = 4608) const {
        const Noc noc;
        DataflowBuffer landing(2);
        const auto index = first + get_arg_val<uint32_t>(first + group);
        const auto count = get_arg_val<uint32_t>(index);
        for (uint32_t r = 0; r < count; ++r) {
            uint32_t rect = get_arg_val<uint32_t>(index + r + 1);
            uint32_t left = rect & 255, top = (rect >> 8) & 255, right = (rect >> 16) & 255, bottom = rect >> 24;
            uint32_t n = (right - left + 1) * (bottom - top + 1);
            constexpr bool reverse = noc_index != 0;
            const auto target = noc_dst_args_mcast_t<DataflowBuffer>{
                .noc_x_start = reverse ? right : left,
                .noc_y_start = reverse ? bottom : top,
                .noc_x_end = reverse ? left : right,
                .noc_y_end = reverse ? top : bottom,
                .offset_bytes = row * 4608 + offset};
            if (my_x[0] >= left && my_x[0] <= right && my_y[0] >= top && my_y[0] <= bottom) {
                noc.async_write_multicast<NocOptions::MCAST_INCL_SRC>(
                    CoreLocalMem<uint32_t>(src), landing, bytes, n, {}, target);
            } else {
                noc.async_write_multicast(CoreLocalMem<uint32_t>(src), landing, bytes, n, {}, target);
            }
        }
    }
    void complete(uint32_t i, uint32_t rows) const { finish(i, i < rows, rows); }
    void finish(uint32_t i, bool producer, uint32_t rows) const {
        const Noc noc;
        Semaphore<> done(0), ready(1);
        if (producer) {
            noc.async_write_barrier();
            done.up(noc, x, y, 1);
            noc.async_atomic_barrier();
        }
        if (i == 0) {
            done.wait(rows);
            done.set(0);
            const auto index = first + get_arg_val<uint32_t>(first);
#ifdef INK_FAST_RELEASE
            ready.set(1);
            auto address = get_semaphore(1);
            attn::broadcast<true>(index, address, address);
#else
            const auto count = get_arg_val<uint32_t>(index);
            for (uint32_t r = 0; r < count; ++r) {
                uint32_t rect = get_arg_val<uint32_t>(index + r + 1);
                uint32_t left = rect & 255, top = (rect >> 8) & 255, right = (rect >> 16) & 255, bottom = rect >> 24;
                for (uint32_t col = left; col <= right; ++col) {
                    for (uint32_t line = top; line <= bottom; ++line) {
                        ready.up(noc, col, line, 1);
                    }
                }
            }
            noc.async_atomic_barrier();
#endif
        }
        ready.wait(1);
        ready.set(0);
    }
};

template <bool Separate = false, typename States, typename Queries>
void deliver(
    const States& states,
    const Queries& queries,
    uint32_t i,
    uint32_t rows,
    uint32_t blocks,
    uint32_t groups,
    unsigned route_arg = 7) {
    DataflowBuffer in(6), mixed(7), landing(2);
    const Noc noc;
    Group grid(route_arg);
    landing.reserve_back(72);
    if (i < rows) {
        in.reserve_back(11);
        for (uint32_t b = 0; b < blocks; ++b) {
            if constexpr (Separate) {
                states.read(b, i, in.get_write_ptr() + b * 9216);
            } else {
                noc.async_read(states, in, 9216, {.page_id = b * rows + i}, {.offset_bytes = b * 9216});
            }
        }
        for (uint32_t j = 0; j < groups * 2; ++j) {
            noc.async_read(queries, in, 9216, {.page_id = j}, {.offset_bytes = (5 + j) * 9216});
        }
        noc.async_read_barrier();
        in.push_back(11);
        mixed.wait_front(3);
        if (groups == 1) {
            grid.send(mixed.get_read_ptr(), i, 0);
        } else {
            grid.send(mixed.get_read_ptr(), i, 1);
            grid.send(mixed.get_read_ptr() + 9216, i, 2);
            grid.send(mixed.get_read_ptr() + 18432, i, 3);
        }
    }
    grid.complete(i, rows);
    if (i < rows) {
        mixed.pop_front(3);
    }
    landing.push_back(72);
}
}  // namespace ink

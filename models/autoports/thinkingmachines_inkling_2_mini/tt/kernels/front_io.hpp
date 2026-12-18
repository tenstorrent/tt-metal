// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "stream.hpp"
#include "api/core_local_mem.h"
#include "api/semaphore.h"

namespace ink {
// Worker coordinates are the logical 9 x 8 rectangle in the NoC0 virtual grid.
struct Group {
    uint32_t x, y;
    Group(uint32_t i) : x(my_x[0] - i % 9), y(my_y[0] - i / 9) {}
    void send(uint32_t src, uint32_t row, unsigned worker, unsigned lo, unsigned hi) const {
        const Noc noc;
        DataflowBuffer landing(2);
        while (lo <= hi) {
            const uint32_t left = lo % 9, top = lo / 9;
            const uint32_t end = left == 0 && hi - lo >= 8 ? (hi + 1) / 9 * 9 - 1 : (hi / 9 == top ? hi : top * 9 + 8);
            const uint32_t right = end % 9, bottom = end / 9;
            constexpr bool reverse = noc_index != 0;
            const auto target = noc_dst_args_mcast_t<DataflowBuffer>{
                .noc_x_start = x + (reverse ? right : left),
                .noc_y_start = y + (reverse ? bottom : top),
                .noc_x_end = x + (reverse ? left : right),
                .noc_y_end = y + (reverse ? top : bottom),
                .offset_bytes = row * 4608};
            if (worker >= lo && worker <= end) {
                noc.async_write_multicast<NocOptions::MCAST_INCL_SRC>(
                    CoreLocalMem<uint32_t>(src), landing, 4608, end - lo + 1, {}, target);
            } else {
                noc.async_write_multicast(CoreLocalMem<uint32_t>(src), landing, 4608, end - lo + 1, {}, target);
            }
            lo = end + 1;
        }
    }
    void complete(uint32_t i, uint32_t rows) const {
        const Noc noc;
        Semaphore<> done(0), ready(1);
        if (i < rows) {
            noc.async_write_barrier();
            done.up(noc, x, y, 1);
            noc.async_atomic_barrier();
        }
        if (i == 0) {
            done.wait(rows);
            done.set(0);
            ready.set(1);
            constexpr bool rev = noc_index != 0;
            ready.set_multicast<NocOptions::MCAST_INCL_SRC>(
                noc, x + (rev ? 8 : 0), y + (rev ? 7 : 0), x + (rev ? 0 : 8), y + (rev ? 0 : 7), 72);
            noc.async_write_barrier();
        }
        ready.wait(1);
        ready.set(0);
    }
};

template <typename States, typename Queries>
void deliver(
    const States& states, const Queries& queries, uint32_t i, uint32_t rows, uint32_t blocks, uint32_t groups) {
    DataflowBuffer in(6), mixed(7), landing(2);
    const Noc noc;
    Group grid(i);
    landing.reserve_back(72);
    if (i < rows) {
        in.reserve_back(11);
        for (uint32_t b = 0; b < blocks; ++b) {
            noc.async_read(states, in, 9216, {.page_id = b * rows + i}, {.offset_bytes = b * 9216});
        }
        for (uint32_t j = 0; j < groups * 2; ++j) {
            noc.async_read(queries, in, 9216, {.page_id = j}, {.offset_bytes = (5 + j) * 9216});
        }
        noc.async_read_barrier();
        in.push_back(11);
        mixed.wait_front(3);
        if (groups == 1) {
            grid.send(mixed.get_read_ptr(), i, i, 0, 71);
        } else {
            grid.send(mixed.get_read_ptr(), i, i, 0, 51);
            grid.send(mixed.get_read_ptr() + 9216, i, i, 52, 60);
            grid.send(mixed.get_read_ptr() + 18432, i, i, 61, 71);
        }
    }
    grid.complete(i, rows);
    if (i < rows) {
        mixed.pop_front(3);
    }
    landing.push_back(72);
}
}  // namespace ink

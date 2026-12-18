// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/semaphore.h"

namespace ink::wide {
// Four workers project the same 3 columns on disjoint token rows.
// Fetch a distinct quarter on each, retaining each 72-tile column in
// ascending K order. Only the receiver's reserve makes CB1 reusable
// after a distributed program's overlapping CB6 input buffers.
template <typename Tensor>
inline void share_weights(const Tensor& source, unsigned group, unsigned local, unsigned base_arg) {
    DataflowBuffer w(1);
    w.reserve_back(216);
    const Noc noc;
    auto visit = [&](auto action) {
        for (unsigned i = 1; i < 4; ++i) {
            auto xy = get_arg_val<uint32_t>(base_arg + (i + group) % 4);
            action(xy & 255, xy >> 8);
        }
    };
    visit([&](unsigned x, unsigned y) { Semaphore<>(0).up(noc, x, y, 1); });
    for (unsigned slot = 0; slot < 3; ++slot) {
        unsigned col = local + 24 * slot;
        unsigned base = (col < 70 ? col : 0) * 72 + 18 * group;
        unsigned offset = (slot * 72 + 18 * group) * 2048;
        for (unsigned j = 0; j < 18; ++j) {
            noc.async_read(source, w, 2048, {.page_id = base + j}, {.offset_bytes = offset + 2048 * j});
        }
        noc.async_read_barrier();
    }
    Semaphore<>(0).wait(3);
    for (unsigned slot = 0; slot < 3; ++slot) {
        unsigned addr = w.get_write_ptr() + (slot * 72 + 18 * group) * 2048;
        visit([&](unsigned x, unsigned y) {
            noc_async_write(addr, get_noc_addr(x, y, addr), 16384);
            noc_async_write(addr + 16384, get_noc_addr(x, y, addr + 16384), 16384);
            noc_async_write(addr + 32768, get_noc_addr(x, y, addr + 32768), 4096);
        });
    }
    noc.async_write_barrier();
    visit([&](unsigned x, unsigned y) { Semaphore<>(1).up(noc, x, y, 1); });
    Semaphore<>(1).wait(3);
    noc.async_atomic_barrier();
    w.push_back(216);
}
}  // namespace ink::wide

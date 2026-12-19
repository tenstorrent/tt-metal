// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../kernels/stream.hpp"
#include "down.hpp"
#include "api/dataflow/endpoints.h"
#include "api/semaphore.h"

namespace ink::control {
template <typename Weights>
inline void reader(unsigned local, unsigned branch, const Weights& weights) {
#ifdef INK_CTRL_PLANES
    constexpr unsigned planes = INK_CTRL_PLANES;
#else
    constexpr unsigned planes = 1;
#endif
    const unsigned base = branch * 576 * planes;
    if (local < down_workers) {
        ink::stream<15, 36 * planes, 6>(weights, base + (local % 8) * 36 * planes);
    }
    ink::stream<15, 12 * planes, 6>(weights, base + (288 + local * 12) * planes);
}

struct Group {
    unsigned arg;
    unsigned coord(unsigned i) const { return get_arg_val<uint32_t>(arg + i); }
    void send(const DataflowBuffer& src, uint32_t offset, unsigned peer, uint32_t addr, unsigned bytes) const {
        const Noc noc;
        unsigned xy = coord(peer);
        noc.async_write(
            src,
            UnicastEndpoint{},
            bytes,
            {.offset_bytes = offset},
            {.noc_x = xy & 255, .noc_y = xy >> 8, .addr = addr});
    }
    void notify(unsigned count, unsigned sem) const {
        const Noc noc;
        Semaphore<> ready(sem);
        noc.async_write_barrier();
        for (unsigned p = 0; p < count; ++p) {
            unsigned xy = coord(p);
            ready.up(noc, xy & 255, xy >> 8, 1);
        }
        noc.async_atomic_barrier();
    }
    void await(unsigned sem, unsigned n) const {
        Semaphore<> ready(sem);
        ready.wait(n);
        ready.set(0);
    }
};

template <bool Separate = false, typename States, typename Params>
inline void writer(
    unsigned local,
    unsigned rows,
    unsigned blocks,
    unsigned branch,
    Group group,
    const States& states,
    const Params& params) {
    const Noc noc;
    DataflowBuffer in(6), pair(8), x(9), partials(10), out(11), gates(12), down(16);
    if (local < 8) {
        x.reserve_back(36);
    }
    partials.reserve_back(8);
    if (local < rows) {
        gates.reserve_back(5);
        in.reserve_back(11);
        for (unsigned b = 0; b < blocks + 2; ++b) {
            unsigned d = b < blocks ? b : 5 + (b - blocks);
            if constexpr (Separate) {
                states.read(b, local, in.get_write_ptr() + d * 9216);
            } else {
                noc.async_read(states, in, 9216, {.page_id = b * rows + local}, {.offset_bytes = d * 9216});
            }
        }
        for (unsigned k = 0; k < 3; ++k) {
            noc.async_read(params, in, 9216, {.page_id = branch * 3 + k}, {.offset_bytes = (7 + k) * 9216});
        }
        noc.async_read_barrier();
        in.push_back(11);
        pair.wait_front(1);
        for (unsigned p = 0; p < 8; ++p) {
            group.send(pair, (p / 2) * 2304, p, x.get_write_ptr() + local * 2304, 2304);
        }
        group.notify(8, 5);
        pair.pop_front(1);
    }
    if (local < 8) {
        group.await(5, rows);
        x.push_back(36);
        down.wait_front(1);
        for (unsigned p = 0; p < 24; ++p) {
            group.send(down, 0, p, partials.get_write_ptr() + local * 4096, 4096);
        }
        group.notify(24, 6);
        down.pop_front(1);
    }
    group.await(6, 8);
    partials.push_back(8);
    out.wait_front(6);
    for (unsigned r = 0; r < rows; ++r) {
        for (unsigned t = 0; t < 6; ++t) {
            auto src = t * 4096 + (r / 16) * 2048 + (r % 16) * 64;
            auto dst = gates.get_write_ptr() + (t / 3) * 9216 + local * 384 + t % 3 * 128;
            group.send(out, src, r, dst, 64);
            group.send(out, src + 1024, r, dst + 64, 64);
        }
    }
    group.notify(rows, 7);
    out.pop_front(6);
    if (local < rows) {
        group.await(7, 24);
        gates.push_back(5);
    }
}
}  // namespace ink::control

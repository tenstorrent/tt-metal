// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace ink::moe::prefill {
// Each replica contains 32 planes of nine 16 KiB packets. 96 workers
// store three packets each. CB47 starts with at most 64*512 bytes of
// counts. Nothing above that prefix is reused until the first dispatch
// barrier, which follows consumption of every router score.
struct RouterBank {
    static constexpr uint32_t copies = INK_MOE_ROUTER_BANK;
    static constexpr uint32_t owners = 96, packets = 3, size = 8 * 2048;
    static_assert(copies == 1 || copies == 2 || copies == 4);
    static_assert(20 + copies * packets * 8 <= 116);
    static_assert(router_burst == 8 && router_weights == 1);
    const uint32_t worker;
    const uint32_t base = DataflowBuffer(47).get_write_ptr() + 20 * 2048;

    static uint32_t xy(uint32_t owner) { return get_arg_val<uint32_t>(7 + owner); }

    // Semaphore 5 is otherwise first used for W2 in this program. The
    // same reader resets its own value before reaching the W13 fence.
    template <class Tensor>
    void stage(const Tensor& bank) const {
        if (worker >= owners) {
            return;
        }
        const Noc noc;
        Semaphore<> done(5);
        for (uint32_t c = 0; c < copies; ++c) {
            const uint32_t first = (worker + owners - c * 23) % owners;
            for (uint32_t s = 0; s < packets; ++s) {
                auto start = (first + s * owners) * 8;
                auto dst = base + (c * packets + s) * size;
                for (uint32_t i = 0; i < 8; ++i) {
                    noc_async_read(bank.get_noc_addr(start + i), dst + i * 2048, 2048);
                }
            }
            noc.async_read_barrier();
        }
        if (worker == 0) {
            done.wait_min(owners - 1);
            done.set(0);
            for (uint32_t i = 1; i < 64; ++i) {
                const auto peer = xy(i);
                done.up(noc, peer & 255, peer >> 8, 1);
            }
        } else {
            const auto origin = xy(0);
            done.up(noc, origin & 255, origin >> 8, 1);
            if (worker < 64) {
                done.wait_min(1);
                done.set(0);
            }
        }
        noc.async_atomic_barrier();
    }

    // The reader fills the two 72-page halves of CB1 alternately.
    // Plane-major, then increasing K, exactly as in the DRAM stream.
    void feed(uint32_t column) const {
        const Noc noc;
        DataflowBuffer weights(1);
        const uint32_t copy = worker % copies;
#ifdef INK_MOE_FOLD_STAGGER
        for (uint32_t lane = 0; lane < 8; ++lane) {
            const uint32_t p = column * 8 + shift_plane(worker, lane);
            weights.reserve_back(72);
            for (uint32_t i = 0; i < 9; ++i) {
                const uint32_t j = shift_packet(worker, i);
#else
        for (uint32_t p = column * 8; p < (column + 1) * 8; ++p) {
            weights.reserve_back(72);
            for (uint32_t j = 0; j < 9; ++j) {
#endif
                uint32_t packet = p * 9 + j;
                auto src = base + (copy * packets + packet / owners) * size;
                auto peer = xy((packet + copy * 23) % owners);
                noc_async_read(get_noc_addr(peer & 255, peer >> 8, src), weights.get_write_ptr() + j * size, size);
            }
            noc.async_read_barrier();
            weights.push_back(72);
        }
    }
};
}  // namespace ink::moe::prefill

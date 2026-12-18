// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "layout.hpp"

namespace ink::moe::prefill::resident {
// Each live row occupies four 64-byte slices in each of two FP32 tiles.
// The source and destination are local and have identical 64-byte alignment.
template <bool Restore>
inline void move_rows(const volatile Compact* plan, uint32_t part, uint32_t first, uint32_t n, uint32_t tile) {
    const uint32_t high = DataflowBuffer(16).get_write_ptr();
    const uint32_t low = DataflowBuffer(17).get_write_ptr();
    noc_async_read_one_packet_set_state(get_noc_addr(my_x[0], my_y[0], tile), 64);
    for (uint32_t j = 0; j < n; ++j) {
        const uint32_t b = plan->list[part][first + j];
        const uint32_t rows = plan->length[b];
        for (uint32_t i = 0; i < rows; ++i) {
            const uint32_t offset = (plan->token[b][i] & 0xfff0) * 4;
#pragma GCC unroll 2
            for (uint32_t c = 0; c < 2; ++c) {
                const uint32_t dst = offset + c * 4096;
                const uint32_t src = tile + (2 * j + c) * 4096 + i * 64;
                auto move = [](uint32_t slot, uint32_t dense) {
                    noc_async_read_one_packet_with_state(Restore ? dense : slot, Restore ? slot : dense);
                };
                move(src, high + dst);
                move(src + 1024, high + dst + 1024);
                move(src + 2048, low + dst);
                move(src + 3072, low + dst + 1024);
            }
        }
    }
    noc_async_read_barrier();
}

// The PACK and BRISC share CB49/51. At most two outstanding batches
// occupy eight tiles. Retire every batch before changing expert or
// requesting the next group so no dependent restore can race a scatter.
inline void exchange(const volatile Compact* plan, uint32_t part, uint32_t group, uint32_t count) {
    DataflowBuffer done(55);
#ifdef INK_MOE_RESTORE_DM
    DataflowBuffer prior(51);
    uint32_t in_flight = 0;
#else
    DataflowBuffer partial(49);
#endif
    auto expert = [&](uint32_t pos) { return plan->expert[plan->list[part][pos]]; };
    const uint32_t stop = count < group + 4 ? count : group + 4;
    for (uint32_t i = group; i < stop;) {
        const uint32_t e = expert(i);
        const uint32_t n = (i % 2 == 0 && i + 1 < stop && e == expert(i + 1)) ? 2 : 1;
        const uint32_t pages = 2 * n;
#ifdef INK_MOE_RESTORE_DM
        prior.reserve_back(pages);
        move_rows<true>(plan, part, i, n, prior.get_write_ptr());
        prior.push_back(pages);
        ++in_flight;
        if (in_flight == 2 || i + n == stop || e != expert(i + n)) {
            do {
                done.wait_front(1);
                done.pop_front(1);
            } while (--in_flight);
        }
#else
        partial.wait_front(pages);
        move_rows<false>(plan, part, i, n, partial.get_read_ptr());
        partial.pop_front(pages);
        done.reserve_back(1);
        done.push_back(1);
#endif
        i += n;
    }
}
}  // namespace ink::moe::prefill::resident

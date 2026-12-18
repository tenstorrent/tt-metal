// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "compact.hpp"

namespace ink::moe::prefill::resident {
template <typename Pair, typename Down, typename Mark>
inline void read(uint32_t worker, const Pair& pair, const Down& down, DataflowBuffer& factors, Mark mark) {
    const Noc noc;
    Semaphore<> epoch(6);
    // CB1 overlaps the full dispatch plan until each worker has made its
    // own compact copy. Every router projection is also retired by now.
    epoch.wait_min(3);
    const auto* plan = reinterpret_cast<volatile tt_l1_ptr Compact*>(DataflowBuffer(54).get_read_ptr());
    const uint32_t waves = plan->waves;
    const uint32_t start = worker / 9 * waves;
    const auto f = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(factors.get_write_ptr());
    for (uint32_t i = 0; i < waves; ++i) {
        const uint32_t expert = plan->expert[start + i];
        f[2 * i] = f[512 + 2 * expert];
        f[2 * i + 1] = f[513 + 2 * expert];
        // Bit eight retires W13 at the last local use. Low eight bits
        // mark the last global use of W2 within this group of eight.
        uint32_t flags = (i + 1 == waves || expert != plan->expert[start + i + 1]) ? 256u : 0u;
        for (uint32_t j = 0; j < 8; ++j) {
            const uint32_t block = i * 8 + j;
            if (block + 1 == 8 * waves || plan->expert[block] != plan->expert[block + 1]) {
                flags |= 1u << j;
            }
        }
        f[factors_flags + i] = flags;
    }
    factors.push_back(1);
#ifdef INK_MOE_SPLIT_X
    auto column = [](uint32_t i) { return i % 9 + (i % 9 >= 7 ? 2 : 0); };
    const uint32_t x0 = my_x[0] - column(worker);
    const uint32_t y0 = my_y[0] - worker / 9;
    const uint32_t cache_addr = DataflowBuffer(6).get_write_ptr();
#endif
    for (uint32_t i = 0; i < waves; ++i) {
        const uint32_t expert = plan->expert[start + i];
        mark(16 + 6 * i);
        if (i == 0 || expert != plan->expert[start + i - 1]) {
            ink::stream<1, 144, 16>(pair, (expert * 9 + worker % 9) * 144);
        }
#ifdef INK_MOE_SPLIT_X
        else {
            // The writer owns the only producer pointer. When these
            // weights are already resident, split the input transfers
            // across both NoCs. Full-slab pushes leave CB7 at its base.
            Semaphore<>(3).wait_min(i + 1);
            DataflowBuffer dense(7);
            const uint32_t b = start + i;
            const uint32_t n = plan->length[b];
            for (uint32_t j = 0; j < n; ++j) {
                const uint32_t index = (j + worker + 8) % n;
                const uint32_t token = plan->token[b][index];
                const uint32_t src = cache_addr + token / 72 * 9216;
                const uint32_t x = x0 + column(token), y = y0 + token % 72 / 9;
                noc.async_read(
                    UnicastEndpoint{},
                    dense,
                    4608,
                    {.noc_x = x, .noc_y = y, .addr = src + 4608},
                    {.offset_bytes = (16 + index) * 4608});
            }
            noc.async_read_barrier();
            Semaphore<>(4).set(i + 1);
        }
#endif
        mark(17 + 6 * i);
    }
    mark(8);
    // CB48 now reuses the retired dense input staging buffer.
    epoch.wait_min(4);
    DataflowBuffer weights(48);
    for (uint32_t block = 0; block < waves * 8; ++block) {
        const uint32_t expert = plan->expert[block];
        if (block != 0 && expert == plan->expert[block - 1]) {
            continue;
        }
        const uint32_t base = (expert * 72 + worker) * 9;
        weights.reserve_back(9);
        for (uint32_t k = 0; k < 9; ++k) {
            noc.async_read(down, weights, 2048, {.page_id = base + k}, {.offset_bytes = k * 2048});
        }
        noc.async_read_barrier();
        weights.push_back(9);
    }
    mark(11);
}
}  // namespace ink::moe::prefill::resident

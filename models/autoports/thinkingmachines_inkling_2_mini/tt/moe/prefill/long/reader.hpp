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
    for (uint32_t i = 0; i < waves; ++i) {
        const uint32_t expert = plan->expert[start + i];
        if (i == 0 || expert != plan->expert[start + i - 1]) {
            ink::stream<1, 144, 16>(pair, (expert * 9 + worker % 9) * 144);
        }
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

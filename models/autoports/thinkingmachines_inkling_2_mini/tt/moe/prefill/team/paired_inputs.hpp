// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "dispatch.hpp"

namespace ink::moe::prefill::resident {
// A product covers one or two adjacent slots of the same expert.
// First publish both high halves, then the corresponding low halves.
// The two returned pages use the ordinary high-over-low stash format.
template <typename Mark>
inline void paired_inputs(
    uint32_t worker,
    const volatile tt_l1_ptr Compact* plan,
    uint32_t start,
    uint32_t waves,
    uint32_t cache,
    uint32_t stash,
    Mark mark) {
    const Noc noc;
    DataflowBuffer dense(7), scales(45), source(46);
    const auto send = [&](uint32_t i, uint32_t count) {
        source.wait_front(2);
        for (uint32_t h = 0; h < count; ++h) {
            mark(20 + 6 * (i + h));
            const uint32_t b = start + i + h;
            const uint32_t peer = xy((b % teams) * 9 + worker % 9);
            noc.async_write(
                source,
                UnicastEndpoint{},
                2048,
                {.offset_bytes = h * 2048},
                {.noc_x = peer & 255, .noc_y = peer >> 8, .addr = stash + b / teams * 2048});
        }
        noc.async_write_barrier();
        source.pop_front(2);
        for (uint32_t h = 0; h < count; ++h) {
            mark(21 + 6 * (i + h));
        }
    };

    uint32_t previous = 0;
    [[maybe_unused]] uint32_t products = 0;
    for (uint32_t i = 0; i < waves;) {
        const uint32_t b = start + i;
        const uint32_t count = row_slots(plan->expert, b, start + waves);
        const uint32_t length[2] = {plan->length[b], count == 2 ? uint32_t(plan->length[b + 1]) : 0u};
        for (uint32_t h = 0; h < count; ++h) {
            mark(18 + 6 * (i + h));
        }
        for (uint32_t term = 0; term < 2; ++term) {
            dense.reserve_back(72);
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t n = length[h];
                if (n < 16) {
                    noc.async_write_zeros(dense, (16 - n) * 4608, {.offset_bytes = (16 * h + n) * 4608});
                }
            }
            noc.write_zeros_l1_barrier();
            for (uint32_t h = 0; h < count; ++h) {
                const uint32_t n = length[h];
                for (uint32_t j = 0; j < n; ++j) {
                    const uint32_t index = (j + worker) % n;
                    const uint32_t token = plan->token[b + h][index];
                    const uint32_t peer = xy(token % workers);
                    const uint32_t src = cache + token / workers * 9216 + term * 4608;
                    noc.async_read(
                        UnicastEndpoint{},
                        dense,
                        4608,
                        {.noc_x = peer & 255, .noc_y = peer >> 8, .addr = src},
                        {.offset_bytes = (16 * h + index) * 4608});
                }
            }
            noc.async_read_barrier();
            dense.push_back(72);
        }
        for (uint32_t h = 0; h < count; ++h) {
            mark(19 + 6 * (i + h));
        }

        scales.reserve_back(1);
        auto* dst = reinterpret_cast<Words>(scales.get_write_ptr());
        for (uint32_t h = 0; h < 2; ++h) {
            for (uint32_t j = 0; j < 16; ++j) {
                const uint32_t weight = j < length[h] ? plan->weight[i + h][j] : 0;
#pragma GCC unroll 16
                for (uint32_t k = 0; k < 16; ++k) {
                    dst[512 * h + 16 * j + k] = weight;
                    dst[512 * h + 16 * j + k + 256] = weight;
                }
            }
        }
        scales.push_back(1);
        if (previous) {
            send(i - previous, previous);
        }
        previous = count;
        ++products;
        i += count;
    }
    send(waves - previous, previous);
#ifdef INK_MOE_TIMES
    reinterpret_cast<Words>(DataflowBuffer(53).get_write_ptr())[15] = products;
#endif
}
}  // namespace ink::moe::prefill::resident

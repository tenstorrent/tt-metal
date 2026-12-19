// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace ink::moe::prefill::resident {
// One group computes and selects 16 rows. Router workers read each
// other's FP32 scores in place. Their CB44 cannot be reused until all
// row owners have consumed the records and crossed dispatch barrier 1.
template <class Tensor>
inline void route_short(uint32_t worker, uint32_t rows, const Tensor& x, const Tensor& low) {
    static_assert(router_parts == 2 || router_parts == 4);
    static_assert(router_step == 16 && router_rows == 16);
    constexpr uint32_t owned = 16 / router_parts;
    const uint32_t team = worker / router_parts * router_parts;
    const uint32_t base = team * owned;
    const Noc noc;
    // Neither semaphore is needed again before W2.
    Semaphore<> ready(0), delivered(1);
    DataflowBuffer dense(7), scores(44), scratch(42);
    if (base < rows) {
        dense.reserve_back(72);
        for (uint32_t i = 0; i < 16; ++i) {
            noc.async_read(x, dense, 4608, {.page_id = base + i}, {.offset_bytes = i * 4608});
            noc.async_read(low, dense, 4608, {.page_id = base + i}, {.offset_bytes = (16 + i) * 4608});
        }
        noc.async_read_barrier();
        dense.push_back(72);
        scores.wait_front(2 * router_columns);
        for (uint32_t j = 0; j < router_parts; ++j) {
            if (team + j != worker) {
                auto dest = xy(team + j);
                ready.up(noc, dest & 255, dest >> 8, 1);
            }
        }
        ready.wait_min(router_parts - 1);
        ready.set(0);
        const uint32_t first = worker * owned;
        if (first < rows) {
            // CB42 bytes 0..1023 hold one row, 1024..3071 the original
            // 32 dispatch records, 3072..4095 the outgoing selection.
            auto temp = reinterpret_cast<Words>(scratch.get_write_ptr());
            const uint32_t valid = rows - first < owned ? rows - first : owned;
            for (uint32_t r = 0; r < valid; ++r) {
                const auto row = first + r - base;
                for (uint32_t col = 0; col < 4; ++col) {
                    const auto peer = xy(team + col / router_columns);
                    for (uint32_t k = 0; k < 4; ++k) {
                        auto src = (col % router_columns * 2 + k / 2) * 4096 + k % 2 * 1024 + row * 64;
                        noc.async_read(
                            UnicastEndpoint{},
                            scratch,
                            64,
                            {.noc_x = peer & 255, .noc_y = peer >> 8, .addr = scores.get_read_ptr() + src},
                            {.offset_bytes = k / 2 * 512 + col * 128 + k % 2 * 64});
                    }
                }
                noc.async_read_barrier();
                route(temp, temp + 768 + r * 16);
            }
            const auto dest = xy(first / 32);
            noc.async_write(
                scratch,
                UnicastEndpoint{},
                valid * 64,
                {.offset_bytes = 3072},
                {.noc_x = dest & 255, .noc_y = dest >> 8, .addr = scratch.get_write_ptr() + 1024 + first % 32 * 64});
            noc.async_write_barrier();
            delivered.up(noc, dest & 255, dest >> 8, 1);
        }
        scores.pop_front(2 * router_columns);
        noc.async_atomic_barrier();
    }
    if (worker * 32 < rows) {
        const uint32_t remaining = rows - worker * 32;
        const uint32_t length = remaining < 32 ? remaining : 32;
        delivered.wait_min((length + owned - 1) / owned);
        delivered.set(0);
    }
}
}  // namespace ink::moe::prefill::resident

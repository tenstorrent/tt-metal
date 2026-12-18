// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "compact.hpp"

namespace ink::moe::prefill::resident {
template <typename Input>
inline void cache_input(uint32_t worker, uint32_t rows, const Input& x, const Input& low) {
    DataflowBuffer cache(6);
    cache.reserve_back(x_pages);
    const Noc noc;
    // Interleave tokens over all 72 workers. Each holds at most 29 rows.
    for (uint32_t token = worker; token < rows; token += 72) {
        const uint32_t dst = token / 72 * 9216;
        noc.async_read(x, cache, 4608, {.page_id = token}, {.offset_bytes = dst});
        noc.async_read(low, cache, 4608, {.page_id = token}, {.offset_bytes = dst + 4608});
    }
    noc.async_read_barrier();
}

template <typename Release, typename Mark>
inline void write(
    uint32_t worker,
    uint32_t blocks,
    uint32_t x0,
    uint32_t y0,
    volatile tt_l1_ptr Full* full,
    Release release,
    Mark mark) {
    DataflowBuffer compact(54), dense(7), scales(45), source(46), stash(47), activation(56);
    const Noc noc;
    auto column = [](uint32_t i) { return i % 9 + (i % 9 >= 7 ? 2 : 0); };
    auto barrier = [&](uint32_t value) {
        Semaphore<> arrivals(7), epoch(6);
        arrivals.up(noc, x0, y0, 1);
        if (worker == 0) {
            arrivals.wait_min(72 * value);
            release(value);
        } else {
            epoch.wait_min(value);
        }
    };
    compact.reserve_back(compact_pages);
    auto* plan = reinterpret_cast<volatile tt_l1_ptr Compact*>(compact.get_write_ptr());
    const uint32_t waves = full->waves;
    const uint32_t start = (worker / 9) * waves;
    plan->waves = waves;
#ifdef INK_MOE_PACKED
    // Local DMA for the entire token index, then one contiguous read
    // for this worker row's weights from the coordinator. Barrier 3
    // holds the shared schedule in place until all row reads finish.
    const uint32_t addr = reinterpret_cast<uint32_t>(full);
    noc.async_read(
        UnicastEndpoint{},
        compact,
        header_bytes + 8 * waves * token_bytes,
        {.noc_x = my_x[0], .noc_y = my_y[0], .addr = addr},
        {});
    noc.async_read(
        UnicastEndpoint{},
        compact,
        waves * weight_bytes,
        {.noc_x = x0, .noc_y = y0, .addr = addr + prefix_bytes + start * weight_bytes},
        {.offset_bytes = prefix_bytes});
    noc.async_read_barrier();
#else
    for (uint32_t b = 0; b < waves * 8; ++b) {
        const uint32_t n = full->length[b];
        plan->length[b] = n;
        // No output is taken from padding blocks. Reuse the last expert
        // for those blocks so that padding never causes an extra load.
        plan->expert[b] = (n || b == 0) ? full->expert[b] : plan->expert[b - 1];
        for (uint32_t i = 0; i < n; ++i) {
            plan->token[b][i] = full->items[b][i].token;
        }
    }
    for (uint32_t i = 0; i < waves; ++i) {
        const uint32_t b = start + i;
        const uint32_t n = plan->length[b];
        for (uint32_t j = 0; j < n; ++j) {
            plan->weight[i][j] = full->items[b][j].weight;
        }
    }
#endif
    compact.push_back(compact_pages);
    // The two synchronization points in parallel dispatch have each
    // added 72 arrivals. All cached input and compact plans are now live.
    barrier(3);
    mark(7);
    const uint32_t cache_addr = DataflowBuffer(6).get_write_ptr();
    const uint32_t stash_addr = stash.get_write_ptr();
    auto send = [&](uint32_t i) {
        source.wait_front(1);
        mark(20 + 6 * i);
        const uint32_t b = start + i;
        // Stripe all 8 neighboring blocks over distinct rows. Each of the
        // nine columns holds one activation tile from each assigned block.
        noc.async_write(
            source,
            UnicastEndpoint{},
            2048,
            {},
            {.noc_x = x0 + column(worker), .noc_y = y0 + b % 8, .addr = stash_addr + (b / 8) * 2048});
        noc.async_write_barrier();
        source.pop_front(1);
        mark(21 + 6 * i);
    };
    for (uint32_t i = 0; i < waves; ++i) {
        const uint32_t b = start + i;
        const uint32_t n = plan->length[b];
        dense.reserve_back(72);
        mark(18 + 6 * i);
#ifdef INK_MOE_SPLIT_X
        const bool split = i != 0 && plan->expert[b] == plan->expert[b - 1];
        if (split) {
            Semaphore<>(3).set(i + 1);
        }
#endif
        if (n < 16) {
            noc.async_write_zeros(dense, (16 - n) * 4608, {.offset_bytes = n * 4608});
            noc.async_write_zeros(dense, (16 - n) * 4608, {.offset_bytes = (16 + n) * 4608});
            noc.write_zeros_l1_barrier();
        }
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t index = (j + worker) % n;
            const uint32_t token = plan->token[b][index];
            const uint32_t src = cache_addr + token / 72 * 9216;
            const uint32_t x = x0 + column(token), y = y0 + token % 72 / 9;
            noc.async_read(
                UnicastEndpoint{}, dense, 4608, {.noc_x = x, .noc_y = y, .addr = src}, {.offset_bytes = index * 4608});
#ifdef INK_MOE_SPLIT_X
            if (!split)
#endif
            {
                noc.async_read(
                    UnicastEndpoint{},
                    dense,
                    4608,
                    {.noc_x = x, .noc_y = y, .addr = src + 4608},
                    {.offset_bytes = (16 + index) * 4608});
            }
        }
        noc.async_read_barrier();
#ifdef INK_MOE_SPLIT_X
        if (split) {
            Semaphore<>(4).wait_min(i + 1);
        }
#endif
        dense.push_back(72);
        mark(19 + 6 * i);
        if (i > 0) {
            send(i - 1);
        }
        scales.reserve_back(1);
        auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scales.get_write_ptr());
        for (uint32_t j = 0; j < 16; ++j) {
            const uint32_t value = j < n ? plan->weight[i][j] : 0;
#pragma GCC unroll 16
            for (uint32_t k = 0; k < 16; ++k) {
                dst[16 * j + k] = value;
                dst[16 * j + k + 256] = value;
            }
        }
        scales.push_back(1);
    }
    send(waves - 1);
    mark(9);
    // Every source has been packed and stored before any of the aliased
    // CBs are reused for rank-local accumulation or down projection.
    barrier(4);
    mark(10);
    noc.async_write_zeros(DataflowBuffer(16), blocks * 4096);
    noc.async_write_zeros(DataflowBuffer(17), blocks * 4096);
    noc.write_zeros_l1_barrier();
    mark(13);
#ifdef INK_MOE_TIMES
    uint32_t gather_ticks = 0;
#endif
    for (uint32_t i = 0; i < waves * 2; ++i) {
        activation.reserve_back(36);
#ifdef INK_MOE_TIMES
        const auto begin = get_timestamp_32b();
#endif
        for (uint32_t j = 0; j < 36; ++j) {
            const uint32_t tile = (j + worker) % 36;
            const uint32_t peer = (i % 2) * 36 + tile;
            noc.async_read(
                UnicastEndpoint{},
                activation,
                2048,
                {.noc_x = x0 + column(peer), .noc_y = y0 + peer / 9, .addr = stash_addr + (i / 2) * 2048},
                {.offset_bytes = tile * 2048});
        }
        noc.async_read_barrier();
        activation.push_back(36);
#ifdef INK_MOE_TIMES
        gather_ticks += get_timestamp_32b() - begin;
#endif
    }
    mark(12);
#ifdef INK_MOE_TIMES
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(DataflowBuffer(53).get_write_ptr())[14] = gather_ticks;
#endif
}
}  // namespace ink::moe::prefill::resident

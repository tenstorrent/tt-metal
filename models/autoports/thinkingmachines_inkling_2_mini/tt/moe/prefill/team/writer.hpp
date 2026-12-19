// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "dispatch.hpp"
#ifdef INK_MOE_W13_ROWS
#include "paired_inputs.hpp"
#endif
#if defined(INK_MOE_FOLD_GRID) || defined(INK_MOE_FOLD_LOCAL)
#include "fold_grid.hpp"
#endif
#if defined(INK_MOE_RESTORE_DM) || defined(INK_MOE_SCATTER_DM)
#include "exchange.hpp"
#endif

namespace ink::moe::prefill::resident {
template <typename Input>
inline void cache_input(uint32_t worker, uint32_t rows, const Input& x, const Input& low) {
    DataflowBuffer cache(6);
    cache.reserve_back(x_pages);
    const Noc noc;
    for (uint32_t t = worker; t < rows; t += workers) {
        const uint32_t offset = t / workers * 9216;
        noc.async_read(x, cache, 4608, {.page_id = t}, {.offset_bytes = offset});
        noc.async_read(low, cache, 4608, {.page_id = t}, {.offset_bytes = offset + 4608});
    }
    noc.async_read_barrier();
}

#ifdef INK_MOE_ROUTER_PAIR
template <typename Input>
inline void paired_input(
    uint32_t worker, [[maybe_unused]] uint32_t rows, DataflowBuffer& dense, const Input& x, const Input& low) {
    const Noc noc;
    dense.reserve_back(144);
    for (uint32_t r = 0; r < 32; ++r) {
        const uint32_t t = worker * 32 + r;
        const uint32_t pos = (r / 16 * 32 + r % 16) * 4608;
        noc.async_read(x, dense, 4608, {.page_id = t}, {.offset_bytes = pos});
        noc.async_read(low, dense, 4608, {.page_id = t}, {.offset_bytes = pos + 16 * 4608});
    }
    noc.async_read_barrier();
#ifdef INK_MOE_SCATTER_INPUT
    // Publish exactly one copy of each live high and low input row.
    // The first dispatch barrier precedes all expert cache reads.
    const uint32_t cache = DataflowBuffer(6).get_write_ptr();
    const uint32_t base = dense.get_write_ptr();
    for (uint32_t r = 0; r < 32 && worker * 32 + r < rows; ++r) {
        const uint32_t t = worker * 32 + r;
        const uint32_t peer = xy(t % workers);
        const uint32_t pos = base + (r / 16 * 32 + r % 16) * 4608;
        const uint32_t dst = cache + t / workers * 9216;
        for (uint32_t h = 0; h < 2; ++h) {
            noc.async_write(
                UnicastEndpoint{},
                UnicastEndpoint{},
                4608,
                {.addr = pos + h * 16 * 4608},
                {.noc_x = peer & 255, .noc_y = peer >> 8, .addr = dst + h * 4608});
        }
    }
    noc.async_write_barrier();
#endif
    dense.push_back(144);
}
#endif

template <typename Mark>
inline uint32_t write(
    uint32_t worker, uint32_t rows, uint32_t blocks, volatile tt_l1_ptr Full* full, Words data, Mark mark) {
    Grid grid(worker);
    distribute(worker, rows, blocks, full, data, grid);
    mark(4);
    const Noc noc;
    DataflowBuffer compact(54), dense(7), scales(45), source(46), stash(47), activation(56);
    compact.reserve_back(compact_pages);
    const uint32_t addr = reinterpret_cast<uint32_t>(full);
    const uint32_t average = full->waves;
#ifdef INK_MOE_FOLD_COLUMNS
    const ColumnSpan span{worker};
#endif
#ifdef INK_MOE_FOLD_WORK
#ifdef INK_MOE_FOLD_COLUMNS
    const unsigned groups = span.columns() == 2 ? span.width : span.singles;
    const unsigned rank = span.columns() == 2 ? worker % span.width : worker - span.cutoff;
#else
    constexpr unsigned groups = teams;
    const unsigned rank = worker / 9;
#endif
    const auto interval = fold_span(full->length, full->expert, average * teams, blocks, groups, rank);
    const unsigned start = interval.start;
    const unsigned waves = interval.waves;
#elif defined(INK_MOE_FOLD_COLUMNS)
    const unsigned start = span.boundary(average * teams, 0);
    const unsigned waves = span.boundary(average * teams, 1) - start;
#elif defined(INK_MOE_BALANCE) || defined(INK_MOE_W13_ROWS)
    const uint32_t start = full->pad[worker / 9];
    const uint32_t waves = full->pad[worker / 9 + 1] - start;
#else
    const uint32_t waves = average;
    const uint32_t start = worker / 9 * waves;
#endif
    const uint32_t origin = xy(0);
    auto* plan = reinterpret_cast<volatile tt_l1_ptr Compact*>(compact.get_write_ptr());
    noc.async_read(
        UnicastEndpoint{},
        compact,
        header + teams * average * 32,
        {.noc_x = my_x[0], .noc_y = my_y[0], .addr = addr},
        {});
    noc.async_read(
        UnicastEndpoint{},
        compact,
        waves * 64,
        {.noc_x = origin & 255, .noc_y = origin >> 8, .addr = addr + prefix + start * 64},
        {.offset_bytes = prefix});
    noc.async_read_barrier();
#if defined(INK_MOE_FOLD_COLUMNS) || defined(INK_MOE_FOLD_WORK)
    plan->waves = waves;
    plan->pad[19] = start;
#elif defined(INK_MOE_BALANCE) || defined(INK_MOE_W13_ROWS)
    plan->waves = waves;
#endif
    compact.push_back(compact_pages);
    grid.barrier(3, []() {});
    mark(7);
    const uint32_t cache = DataflowBuffer(6).get_write_ptr();
    const uint32_t stash_base = stash.get_write_ptr();
#ifdef INK_MOE_W13_ROWS
    paired_inputs(worker, plan, start, waves, cache, stash_base, mark);
#else
    auto send = [&](uint32_t i) {
#ifdef INK_MOE_FOLD_COLUMNS
        const unsigned pages = span.columns();
        source.wait_front(pages);
#else
        source.wait_front(1);
#endif
        mark(20 + 6 * i);
#ifdef INK_MOE_ROTATE
        const uint32_t b = start + wave_index(i, worker, waves);
#else
        const uint32_t b = start + i;
#endif
#ifdef INK_MOE_FOLD_COLUMNS
        for (unsigned c = 0; c < pages; ++c) {
            const uint32_t dst = xy((b % teams) * 9 + span.column() + c);
            noc.async_write(
                source,
                UnicastEndpoint{},
                2048,
                {.offset_bytes = c * 2048},
                {.noc_x = dst & 255, .noc_y = dst >> 8, .addr = stash_base + b / teams * 2048});
        }
        noc.async_write_barrier();
        source.pop_front(pages);
#else
        const uint32_t peer = xy((b % teams) * 9 + worker % 9);
        noc.async_write(
            source,
            UnicastEndpoint{},
            2048,
            {},
            {.noc_x = peer & 255, .noc_y = peer >> 8, .addr = stash_base + b / teams * 2048});
        noc.async_write_barrier();
        source.pop_front(1);
#endif
        mark(21 + 6 * i);
    };
#ifdef INK_MOE_FOLD_COOP
    LocalInputs input{.noc = {}, .worker = worker};
    input.init();
#elif defined(INK_MOE_FOLD_GRID)
    FoldGrid input{.noc = {}, .worker = worker};
    input.init();
#endif
    for (uint32_t i = 0; i < waves; ++i) {
        const uint32_t b = start + wave_index(i, worker, waves);
        const uint32_t n = plan->length[b];
#ifdef INK_MOE_FOLD_GRID
        mark(18 + 6 * i);
#ifdef INK_MOE_FOLD_COOP
        input.gather(plan, b, blocks, cache);
#elif defined(INK_MOE_FOLD_PUBLISH)
        DataflowBuffer expanded(57);
        input.gather(expanded, plan, b, blocks, cache);
#else
        input.gather(dense, plan, b, blocks, cache);
#endif
#else
        dense.reserve_back(72);
        mark(18 + 6 * i);
#ifdef INK_MOE_SPLIT_X
#ifdef INK_MOE_ROTATE
        const bool split = i && plan->expert[b] == plan->expert[start + wave_index(i - 1, worker, waves)];
#else
        const bool split = i && plan->expert[b] == plan->expert[b - 1];
#endif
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
            const uint32_t token = unpack_token(plan->token[b][index], blocks);
            const uint32_t peer = xy(token % workers);
            const uint32_t src = cache + token / workers * 9216;
            noc.async_read(
                UnicastEndpoint{},
                dense,
                4608,
                {.noc_x = peer & 255, .noc_y = peer >> 8, .addr = src},
                {.offset_bytes = index * 4608});
#ifdef INK_MOE_SPLIT_X
            if (split) {
                continue;
            }
#endif
            noc.async_read(
                UnicastEndpoint{},
                dense,
                4608,
                {.noc_x = peer & 255, .noc_y = peer >> 8, .addr = src + 4608},
                {.offset_bytes = (16 + index) * 4608});
        }
        noc.async_read_barrier();
#ifdef INK_MOE_SPLIT_X
        if (split) {
            Semaphore<>(4).wait_min(i + 1);
        }
#endif
        dense.push_back(72);
#endif
        mark(19 + 6 * i);
#ifdef INK_MOE_FOLD_ASSIST
        // CB46 is only one column pair when the router score storage
        // contributes two K chunks. Retire the entire preceding pair
        // before allowing compute to publish the current activation.
        if (i > 0) {
            send(i - 1);
        }
#else
        if (i >= 2) {
            send(i - 2);
        }
#endif
        scales.reserve_back(1);
        auto* dst = reinterpret_cast<Words>(scales.get_write_ptr());
        for (uint32_t j = 0; j < 16; ++j) {
            const uint32_t weight = j < n ? plan->weight[wave_index(i, worker, waves)][j] : 0;
#pragma GCC unroll 16
            for (uint32_t k = 0; k < 16; ++k) {
                dst[16 * j + k] = weight;
                dst[16 * j + k + 256] = weight;
            }
        }
        scales.push_back(1);
    }
#ifndef INK_MOE_FOLD_ASSIST
    if (waves >= 2) {
        send(waves - 2);
    }
#endif
    send(waves - 1);
#endif
#ifdef INK_MOE_FOLD_GRID
    noc.async_atomic_barrier();
#endif
#ifdef INK_MOE_FOLD_TEAMS
    // After the last W13 transfer all arrivals have been counted.
    // The global fence precedes every W2 notification.
    Semaphore<>(3).set(0);
    Semaphore<>(4).set(0);
#endif
    mark(9);
    grid.barrier(4, []() {});
    mark(10);
    const uint32_t part = worker % 3;
    const uint32_t pages = local_pages(blocks, part);
    if (pages) {
        noc.async_write_zeros(DataflowBuffer(16), pages * 4096);
        noc.async_write_zeros(DataflowBuffer(17), pages * 4096);
        noc.write_zeros_l1_barrier();
    }
    mark(13);
    const uint32_t count = plan->count[part];
#ifdef INK_MOE_TIMES
    uint32_t elapsed = 0;
#endif
#ifdef INK_MOE_FOLD_LOCAL
#ifdef INK_MOE_FOLD_TEAMS
    DownGrid shared{.noc = {}, .worker = worker, .base = stash_base};
    shared.init();
#else
    noc.async_write_zeros(activation, 72 * 2048);
    noc.write_zeros_l1_barrier();
#endif
    for (unsigned i = 0; i < count; ++i) {
#ifdef INK_MOE_FOLD_TEAMS
        [[maybe_unused]] auto interval = shared.gather(activation, plan, i, plan->list[part][i]);
#else
        [[maybe_unused]] auto interval = gather_down(activation, plan, worker, plan->list[part][i], stash_base);
#endif
#ifdef INK_MOE_TIMES
        elapsed += interval;
#endif
    }
#else
    for (uint32_t group = 0; group < count; group += 4) {
        activation.reserve_back(36);
#ifdef INK_MOE_TIMES
        const auto begin = get_timestamp_32b();
#endif
        const uint32_t live = count - group >= 4 ? 36 : (count - group) * 9;
        for (uint32_t j = 0; j < live; ++j) {
            const uint32_t index = (j + worker / 3) % live;
            const uint32_t block = plan->list[part][group + index / 9];
            const uint32_t peer = xy(block % teams * 9 + index % 9);
            noc.async_read(
                UnicastEndpoint{},
                activation,
                2048,
                {.noc_x = peer & 255, .noc_y = peer >> 8, .addr = stash_base + block / teams * 2048},
                {.offset_bytes = index * 2048});
        }
        noc.async_read_barrier();
        activation.push_back(36);
#ifdef INK_MOE_TIMES
        elapsed += get_timestamp_32b() - begin;
#endif
#if defined(INK_MOE_RESTORE_DM) || defined(INK_MOE_SCATTER_DM)
        exchange(plan, part, group, count);
#endif
    }
#endif
#ifdef INK_MOE_FOLD_TEAMS
    noc.async_atomic_barrier();
#endif
    mark(12);
#ifdef INK_MOE_TIMES
    reinterpret_cast<Words>(DataflowBuffer(53).get_write_ptr())[14] = elapsed;
#endif
    return waves;
}
}  // namespace ink::moe::prefill::resident

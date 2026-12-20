// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "layout.hpp"

namespace ink::moe::prefill::resident {
#ifdef INK_MOE_RECORDS
constexpr uint32_t coords_arg = 6;
#else
constexpr uint32_t coords_arg = 5;
#endif
inline uint32_t xy(uint32_t i) { return get_arg_val<uint32_t>(coords_arg + i); }

// The host checks the translated map before entering this program.
// Rectangles contain worker cores only, even across skipped columns.
class Grid {
    const Noc noc;
    const uint32_t worker;
    const uint32_t origin;
    Semaphore<> epoch{6}, arrivals{7};

    template <typename Fn>
    void for_each_region(Fn send) const {
        const uint32_t regions = get_arg_val<uint32_t>(coords_arg + workers);
        for (uint32_t i = 0; i < regions; ++i) {
            const uint32_t rect = get_arg_val<uint32_t>(coords_arg + workers + 1 + i);
            const uint32_t l = rect & 255, t = rect >> 8 & 255, r = rect >> 16 & 255, b = rect >> 24;
            const uint32_t x = origin & 255, y = origin >> 8;
            const bool local = l <= x && x <= r && t <= y && y <= b;
            const uint32_t count = (r - l + 1) * (b - t + 1) - local;
            if (count) {
                send(l, t, r, b, count);
            }
        }
    }

public:
    explicit Grid(uint32_t id) : worker(id), origin(xy(0)) {}

    void publish(const DataflowBuffer& source, uint32_t bytes) {
        auto copy = [&](uint32_t target) {
            noc.async_write(
                source,
                UnicastEndpoint{},
                bytes,
                {},
                {.noc_x = target & 255, .noc_y = target >> 8, .addr = source.get_write_ptr()});
        };
#ifdef INK_MOE_UNICAST
        for (uint32_t i = 1; i < workers; ++i) {
            copy(xy(i));
        }
#else
        for_each_region([&](uint32_t l, uint32_t t, uint32_t r, uint32_t b, uint32_t count) {
            if (count == 1) {
                const uint32_t first = l | (t << 8);
                copy(first == origin ? (r | (b << 8)) : first);
                return;
            }
            constexpr bool reverse = noc_index != 0;
            noc.async_write_multicast(
                source,
                MulticastEndpoint{},
                bytes,
                count,
                {},
                {.noc_x_start = reverse ? r : l,
                 .noc_y_start = reverse ? b : t,
                 .noc_x_end = reverse ? l : r,
                 .noc_y_end = reverse ? t : b,
                 .addr = source.get_write_ptr()});
        });
#endif
        noc.async_write_barrier();
    }
    template <typename Fn>
    void barrier(uint32_t phase, Fn finish) {
        arrivals.up(noc, origin & 255, origin >> 8, 1);
        if (worker != 0) {
            epoch.wait_min(phase);
            return;
        }
        arrivals.wait_min(workers * phase);
        finish();
        epoch.set(phase);
#ifdef INK_MOE_UNICAST
        for (uint32_t i = 1; i < workers; ++i) {
            const uint32_t dst = xy(i);
            epoch.up(noc, dst & 255, dst >> 8, 1);
        }
#else
        for_each_region([&](uint32_t l, uint32_t t, uint32_t r, uint32_t b, uint32_t count) {
            if (count == 1) {
                const uint32_t first = l | (t << 8);
                const uint32_t dst = first == origin ? (r | (b << 8)) : first;
                epoch.up(noc, dst & 255, dst >> 8, 1);
                return;
            }
            constexpr bool reverse = noc_index != 0;
            epoch.set_multicast(noc, reverse ? r : l, reverse ? b : t, reverse ? l : r, reverse ? t : b, count);
        });
#endif
        noc.async_write_barrier();
        noc.async_atomic_barrier();
    }
};

#ifdef INK_MOE_FOLD_PACK15
#if !defined(INK_MOE_FOLD_COLUMNS) || defined(INK_MOE_COALESCE) || defined(INK_MOE_BALANCE)
#error "Compact triple slots require the column planner with per-token scatter"
#endif
// Keep physical slots at 16 rows. Nominally fill only five complete
// triples. Revert to the original layout as a unit if any list would
// overflow. The slot-count limit is already a multiple of teams.
inline bool five_triples(Words totals) {
    uint32_t slots = 0;
    for (uint32_t p = 0; p < partitions; ++p) {
        uint32_t n = 0;
        for (uint32_t e = 0; e < 128; ++e) {
            n += (totals[128 * p + e] + 14) / 15;
        }
        if (n > max_partition) {
            return false;
        }
        slots += n;
    }
    return slots <= max_slots;
}
constexpr uint32_t slot_flag = 1u << 31;
inline uint32_t physical_row(uint32_t position) {
    if (position & slot_flag) {
        const uint32_t index = position & ~slot_flag;
        return index + index / 15;
    }
    return position;
}
#endif

inline void assign(volatile tt_l1_ptr Full* schedule, Words counts, uint32_t blocks) {
    const auto bases = counts + 128 * blocks;
    for (uint32_t p = 0; p < partitions * 128; ++p) {
        bases[p] = 0;
    }
    for (uint32_t i = 0; i < blocks; ++i) {
        const auto owner = bases + partition(i, blocks) * 128;
        const auto data = counts + i * 128;
#pragma GCC unroll 8
        for (uint32_t e = 0; e < 128; ++e) {
            const auto old = owner[e];
            owner[e] = old + data[e];
            data[e] = old;
        }
    }
#ifdef INK_MOE_FOLD_PACK15
    const bool compact = five_triples(bases);
    const uint32_t capacity = compact ? 15 : 16;
#else
    constexpr uint32_t capacity = 16;
#endif
    uint32_t sizes[3] = {};
#ifdef INK_MOE_SHARE_W2
    uint32_t positions[3] = {};
#endif
    uint32_t slot = 0;
#ifdef INK_MOE_BALANCE
    uint32_t experts = 0;
#endif
    // The list for each partition is a subsequence of the full table.
    // The global ordering keeps each pair of W13 stripes resident across
    // all three partitions. Within a partition, W2 is likewise ordered.
    for (uint32_t e = 0; e < 128; ++e) {
#ifdef INK_MOE_BALANCE
        const uint32_t first = slot;
#endif
#ifdef INK_MOE_SHARE_W2
        uint32_t targets = 0;
#endif
        for (uint32_t p = 0; p < partitions; ++p) {
            const auto index = 128 * p + e;
            const auto n = bases[index];
#ifdef INK_MOE_FOLD_PACK15
            // This bit accompanies the usual prefix and per-row count.
            // A partition never crosses either table bound.
            bases[index] = slot * capacity | (compact ? slot_flag : 0);
#else
            bases[index] = slot * 16;
#endif
#ifdef INK_MOE_SHARE_W2
            // Each CB48 slot holds 18 tiles. Only participating workers
            // advance, so each may receive this expert at a different slot.
            if (n != 0) {
                targets |= (128u + positions[p]++ % down_slots * 18) << (8 * p);
            }
#endif
            for (uint32_t j = 0; j < n; j += capacity) {
                schedule->expert[slot] = e;
                schedule->length[slot] = n - j < capacity ? n - j : capacity;
                schedule->list[p][sizes[p]++] = slot++;
            }
        }
#ifdef INK_MOE_BALANCE
        experts += slot != first;
#endif
#ifdef INK_MOE_SHARE_W2
        if (targets) {
            uint32_t owner = e % 3;
            while (!(targets & (128u << (8 * owner)))) {
                owner = (owner + 1) % 3;
            }
            schedule->destinations[e] = targets | (owner << 24);
        }
#endif
    }
    for (uint32_t p = 0; p < partitions; ++p) {
        schedule->count[p] = sizes[p];
    }
    while (slot % teams != 0) {
        schedule->expert[slot] = schedule->expert[slot - 1];
        schedule->length[slot++] = 0;
    }
    schedule->waves = slot / teams;
#ifdef INK_MOE_W13_ROWS
    divide_rows(schedule->expert, slot, schedule->pad);
#elif defined(INK_MOE_BALANCE)
    // Count each new 288 KiB W13 stripe like two 144 KiB input blocks.
    // Bound both ends of each span so the remaining teams can always
    // fit the suffix, including uniform and highly concentrated routes.
    const uint32_t total = slot + 2 * experts;
    uint32_t cost = 0;
    uint32_t team = 1;
    uint32_t begin = 0;
    schedule->pad[0] = 0;
    for (uint32_t i = 0; i < slot && team < teams; ++i) {
        cost += 1 + 2 * (i == 0 || schedule->expert[i] != schedule->expert[i - 1]);
        const uint32_t remaining = slot - (i + 1);
        const uint32_t groups = teams - team;
        if (remaining <= groups * max_span &&
            (cost * teams >= total * team || i + 1 == begin + max_span || remaining == groups)) {
            begin = i + 1;
            schedule->pad[team++] = begin;
        }
    }
    schedule->pad[teams] = slot;
#endif
}

inline void distribute(
    uint32_t worker, uint32_t rows, uint32_t blocks, volatile tt_l1_ptr Full* schedule, Words data, Grid& grid) {
    const Noc noc;
    DataflowBuffer dispatch(47), meta(50);
    const auto counts = reinterpret_cast<Words>(dispatch.get_write_ptr());
    grid.barrier(1, [&]() {
        assign(schedule, counts, blocks);
        grid.publish(dispatch, (blocks + 3) * 512);
    });
    if (worker < blocks) {
        const auto base = counts + (blocks + partition(worker, blocks)) * 128;
        for (uint32_t e = 0; e < 128; ++e) {
            data[e] = base[e] + counts[worker * 128 + e];
        }
        const uint32_t origin = xy(0);
        auto put = [&](auto& cell, uint32_t value) {
            cell = value;
#ifndef INK_MOE_COALESCE
            if (worker != 0) {
                const auto addr = reinterpret_cast<uint32_t>(&cell);
                noc.async_write(
                    UnicastEndpoint{},
                    UnicastEndpoint{},
                    sizeof(cell),
                    {.addr = addr},
                    {.noc_x = origin & 255, .noc_y = origin >> 8, .addr = addr});
            }
#endif
        };
        for (uint32_t i = 0; i < 32 && worker * 32 + i < rows; ++i) {
            for (uint32_t j = 0; j < 8; ++j) {
                const uint32_t e = data[256 + 16 * i + j];
#ifdef INK_MOE_FOLD_PACK15
                const uint32_t cursor = data[e];
                data[e] = cursor + 1;
                const uint32_t pos = physical_row(cursor);
#else
                const uint32_t pos = data[e];
                data[e] = pos + 1;
#endif
                put(schedule->token[pos / 16][pos % 16], pack_token(worker * 32 + i, blocks));
                put(schedule->weight[pos / 16][pos % 16], data[256 + 16 * i + j + 8]);
            }
        }
#ifdef INK_MOE_COALESCE
        // The prefix scan reserves one contiguous run per owner and
        // expert. Publish each run from its exact destination offset.
        if (worker != 0) {
            auto put_run = [&](auto& cell, uint32_t n) {
                const auto addr = reinterpret_cast<uint32_t>(&cell);
                noc.async_write(
                    UnicastEndpoint{},
                    UnicastEndpoint{},
                    sizeof(cell) * n,
                    {.addr = addr},
                    {.noc_x = origin & 255, .noc_y = origin >> 8, .addr = addr});
            };
            for (uint32_t e = 0; e < 128; ++e) {
                const uint32_t start = base[e] + counts[worker * 128 + e];
                const uint32_t n = data[e] - start;
                if (n) {
                    put_run(schedule->token[start / 16][start % 16], n);
                    put_run(schedule->weight[start / 16][start % 16], n);
                }
            }
        }
#endif
        noc.async_write_barrier();
    }
    grid.barrier(2, [&]() { grid.publish(meta, header + teams * schedule->waves * 32); });
}
}  // namespace ink::moe::prefill::resident

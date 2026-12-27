// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
// Each K slice contains four consecutive rows of tiles. In dual mode
// NCRISC takes the second half, using the other NoC and its own
// neighbor semaphore. BRISC remains the sole CB2 and CB50 owner.
namespace prompt_relay {
#ifdef PROMPT_SPAN
constexpr uint32_t span = PROMPT_SPAN;
static_assert(84 % span == 0);
#else
constexpr uint32_t span = 21;
#endif
#ifdef SPLIT_PROMPT
// Every row has high and low operands. Each processor delivers
// a different 8 KiB half of the 16 KiB source into its column.
static_assert(span == 14 && (PROMPT_DUAL == 3 || PROMPT_DUAL == 11));
constexpr uint32_t operands = 8;
#else
constexpr uint32_t operands = 4;
#endif
constexpr uint32_t slice = operands * 2048;

template <bool reader>
inline void signal() {
    auto* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(reader ? 3 : 2));
    noc_semaphore_set(flag, 1);
}

template <bool reader>
inline void wait() {
    auto* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(reader ? 2 : 3));
    noc_semaphore_wait(flag, 1);
    noc_semaphore_set(flag, 0);
}

template <bool reader, bool split>
inline void step(uint32_t core, uint32_t first, uint32_t cb2, uint32_t group) {
    constexpr uint32_t bytes = split ? slice / 2 : slice;
    constexpr uint32_t part = reader ? bytes : 0;
    // Active BRISCs hold the current write pointer at the start of
    // the group. Forwarding workers and NCRISCs hold the allocation
    // base. An odd number of stages swaps halves on alternate groups.
    const uint32_t offset = group * 84 % (2 * span);
    const uint32_t origin = cb2 - ((!reader && core < WIDTH) ? offset * slice : 0);
    const uint32_t base = origin + ((offset + first) % (2 * span)) * slice + part;
    if constexpr (!reader) {
        if (core < WIDTH) {
            cb_reserve_back(2, span * operands);
        }
        // Normalization runs after the last matmul popped both halves.
        // Its grid barrier already protects the first two destinations.
        if (!(PROMPT_DUAL & 1) || first >= span * 2) {
            barrier(core);
        }
        if constexpr (split) {
            signal<false>();
        }
    } else {
        wait<true>();
    }
    if (core >= first && core < first + span) {
        const uint32_t target = base + (core - first) * slice;
        const uint32_t source = get_read_ptr(50) + part;
#ifdef DIRECT_COLUMN
        constexpr uint32_t height = (WIDTH + 9) / 10;
        for (uint32_t j = 0; j < height; ++j) {
            const uint32_t peer = ((core / 10 + j) % height) * 10 + core % 10;
            noc_async_write(source, peer_addr(peer, target), bytes);
        }
#else
        noc_async_write_multicast_loopback_src(source, stripe<false>(core, target), bytes, 10);
#endif
    }
    if constexpr (reader) {
        noc_async_write_barrier();
        signal<true>();
        wait<true>();
    } else {
        if constexpr (split) {
            wait<false>();
        }
        barrier(core);
        if constexpr (split) {
            signal<false>();
        }
    }
    if (core / 10 <= (WIDTH - 1) / 10) {
        const uint32_t col = core % 10;
        const uint32_t right = (core / 10) * 10 + (col + (noc_index == 1 ? 9 : 1)) % 10;
        constexpr uint32_t sem = reader ? 5 : 4;
        auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem));
        const uint64_t doorbell = peer_addr(right, get_semaphore(sem));
        uint32_t start = (col + 100 - first) % 10;
        // Once both halves reach the column, the two row directions
        // can carry whole slices. Four hops one way and five the other
        // deliver nine distinct sources to each of the ten columns.
        constexpr bool both = split && (PROMPT_DUAL & 8);
        constexpr uint32_t hops = both ? (reader ? 4 : 5) : 9;
        for (uint32_t hop = 0; hop < hops; ++hop) {
            for (uint32_t i = start; i < span; i += 10) {
                const uint32_t addr = base + i * slice - (both ? part : 0);
                noc_async_write(addr, peer_addr(right, addr), both ? slice : bytes);
            }
            noc_async_write_barrier();
            noc_semaphore_inc(doorbell, 1);
            noc_semaphore_wait_min(ready, hop + 1);
            start = (start + (noc_index == 1 ? 1 : 9)) % 10;
        }
        noc_semaphore_set(ready, 0);
    }
    if constexpr (reader) {
        // The last outgoing semaphore uses NoC0. Ensure the next wave
        // cannot reuse either row counter before the write completes.
        noc_async_atomic_barrier();
        signal<true>();
    } else {
        if constexpr (split) {
            wait<false>();
        }
        barrier(core);
        if (core < WIDTH) {
            cb_push_back(2, span * operands);
        }
    }
}

template <bool reader>
inline void gather(uint32_t core, uint32_t group, uint32_t cb2) {
    constexpr bool dual = (PROMPT_DUAL & 2) != 0;
    if constexpr (!reader) {
        if (core < 84) {
            cb_wait_front(50, operands);
        }
        barrier(core);
        stamp(4);
    }
    // The reader's CB2 pointer stays at the original allocation.
    for (uint32_t first = 0; first < 84; first += span) {
        if (dual && (!(PROMPT_DUAL & 4) || group != 0 || first != 0)) {
            step<reader, true>(core, first, cb2, group);
#ifndef SPLIT_PROMPT
        } else if constexpr (!reader) {
            step<false, false>(core, first, cb2, group);
#endif
        }
    }
    if constexpr (!reader) {
        stamp(5);
        if (core < 84) {
            cb_pop_front(50, operands);
        }
    }
}
}  // namespace prompt_relay

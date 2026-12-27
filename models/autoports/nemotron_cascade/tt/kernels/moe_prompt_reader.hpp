// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "moe_prompt_plan.hpp"
#ifdef READER_GATHER
#include "moe_rows.hpp"
#endif

#ifdef SHARE_UP
#include "fabric.hpp"
// One 84-tile up column fits in CB3. Both sides of the exchange must
// have retired their old column before either writes to its peer.
inline void paired_column(uint32_t core, uint32_t peer, uint32_t first, uint32_t wave) {
    constexpr uint32_t half = 42;
    constexpr uint32_t bytes = 2048;
    const auto ready = get_semaphore(3 + (wave & 1));
#ifdef EXPERT_TP
    // The ring leaves slot 5 unused. Slot 6 on an expert worker is
    // free until TP starts, after all up columns have been consumed
    // and every worker has passed the final exchange barrier.
    const auto done = get_semaphore(6);
#else
    const auto done = get_semaphore(5);
#endif
    cb_reserve_back(3, 84);
    const auto local = get_write_ptr(3) + (core < peer ? 0 : half * bytes);
    const auto tile = first + (core < peer ? 0 : half * 15);
    const InterleavedAddrGen<true> src = {.bank_base_address = get_arg_val<uint32_t>(16), .page_size = bytes};
    noc_semaphore_inc(peer_addr(peer, ready), 1);
    // Separate ready counters prevent a different next-wave partner
    // from satisfying this wait. The writer synchronizes the whole
    // grid after each column is consumed, so two waves cannot overlap.
    auto* pending = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready);
#if SHARE_UP == 3
    constexpr uint32_t chunk = 14;
#else
    constexpr uint32_t chunk = 42;
#endif
    for (uint32_t k = 0; k < half; k += chunk) {
        const auto ptr = local + k * bytes;
        for (uint32_t i = 0; i < chunk; i++) {
            noc_async_read_page(tile + (k + i) * 15, src, ptr + i * bytes);
        }
        noc_async_read_barrier();
        if (!k) {
            noc_semaphore_wait(pending, 1);
            noc_semaphore_set(pending, 0);
        }
        noc_async_write(ptr, peer_addr(peer, ptr), chunk * bytes);
    }
    noc_async_write_barrier();
    // A partner cannot signal completion of another exchange until
    // this core has reserved that column and explicitly signaled ready.
    noc_semaphore_inc(peer_addr(peer, done), 1);
    auto* incoming = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(done);
    noc_semaphore_wait(incoming, 1);
    noc_semaphore_set(incoming, 0);
    cb_push_back(3, 84);
}
#endif

inline void stream_down(uint32_t first) {
#ifdef PAIRED_EXPERT_DOWN
#ifdef BFP8_DOWN
    static_assert(expert_down_bytes == 1088);
#else
    static_assert(expert_down_bytes == 2048);
#endif
    const InterleavedAddrGen<true> high = {
        .bank_base_address = get_arg_val<uint32_t>(17), .page_size = expert_down_bytes};
    const InterleavedAddrGen<true> low = {
        .bank_base_address = get_arg_val<uint32_t>(23), .page_size = expert_down_bytes};
    cb_reserve_back(15, 30);
    const uint32_t dest = get_write_ptr(15);
    for (uint32_t j = 0; j < 15; ++j) {
        noc_async_read_page(first + j * 84, high, dest + 2 * j * expert_down_bytes);
        noc_async_read_page(first + j * 84, low, dest + (2 * j + 1) * expert_down_bytes);
    }
    noc_async_read_barrier();
    cb_push_back(15, 30);
#else
    fetch<expert_down_bytes>(15, get_arg_val<uint32_t>(17), first, 15, 84);
#endif
}

#ifdef PAIRED_EXPERT_UP
#if defined(SHARE_UP) || DENSE_TILES & 2 || SHARED_TAIL & 1
#error "Cannot retain a double up column in 84 tiles"
#endif
inline void stream_pair(uint32_t first) {
    static_assert(expert_up_bytes == 1088 || expert_up_bytes == 2048);
    const InterleavedAddrGen<true> high = {
        .bank_base_address = get_arg_val<uint32_t>(16), .page_size = expert_up_bytes};
    const InterleavedAddrGen<true> low = {.bank_base_address = get_arg_val<uint32_t>(22), .page_size = expert_up_bytes};
    for (uint32_t start = 0; start < 84; start += 6) {
        cb_reserve_back(expert_up, 12);
        const uint32_t dest = get_write_ptr(expert_up);
        for (uint32_t j = 0; j < 6; ++j) {
            const uint32_t page = first + (start + j) * 15;
            noc_async_read_page(page, high, dest + 2 * j * expert_up_bytes);
            noc_async_read_page(page, low, dest + (2 * j + 1) * expert_up_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(expert_up, 12);
    }
}
#endif

inline void prompt_reader(uint32_t core) {
    using namespace prompt_moe;
#ifdef EXPERT_BURST
    constexpr uint32_t burst = EXPERT_BURST;
#else
    constexpr uint32_t burst = 12;
#endif
    // Both the reader and the matmul retire complete 84-tile columns.
    // The two increments can differ within a column because it fits in
    // its entirety in the FIFO. A retained column occupies every slot.
    static_assert(84 % burst == 0);
#ifdef BATCH_ROUTER
    // All four gate matmuls per row tile have a dedicated worker.
    // Keep gate weights resident until the last group of 128 rows.
    if (core >= 84) {
#ifdef GATE_PLANES
        // The two planes no longer fit in CB3 at once. Stream 6 pairs
        // per reader burst and repeat only for a new group of rows.
        for (uint32_t first = 0; first < blocks; first += 4) {
            for (uint32_t k = 0; k < 168; k += 12) {
                fetch(3, get_arg_val<uint32_t>(3), k * 4 + (core - 84) % 4, 12, 4);
            }
        }
#else
        fetch(3, get_arg_val<uint32_t>(3), (core - 84) % 4, 84, 4);
#endif
    } else {
        fetch(1, get_arg_val<uint32_t>(2), core, 1);
        for (uint32_t first = 0; first < blocks; first += 4) {
            if (core < 48) {
                fetch<input_tile_bytes>(0, get_arg_val<uint32_t>(1), first * 84 + core * 7, 7);
            }
            fetch<input_tile_bytes>(49, get_arg_val<uint32_t>(1), first * 84 + core, 4, 84);
        }
    }
#else
#ifdef PIPELINE_ROUTER
    const auto partial = core - 84;
    const auto router = core - 96;
#else
    const auto partial = core;
    const auto router = core;
#endif
    for (uint32_t b = 0; b < blocks; ++b) {
        if (partial < 12) {
            fetch<input_tile_bytes>(0, get_arg_val<uint32_t>(1), 84 * b + partial * 7, 7);
        }
        if (core < 84) {
            fetch<input_tile_bytes>(49, get_arg_val<uint32_t>(1), 84 * b + core, 1);
            fetch(1, get_arg_val<uint32_t>(2), core, 1);
        }
        if (router < 4) {
            for (uint32_t k = 0; k < 84; k += 12) {
                fetch(3, get_arg_val<uint32_t>(3), 4 * k + router, 12, 4);
            }
        }
    }
#endif
    cb_wait_front(14, 18);
    auto plan = words(get_read_ptr(14));
#ifdef LONG_PROMPT
    for (uint32_t begin = 0; begin < plan[0]; begin += 6) {
        uint32_t n = plan[0] - begin > 6 ? 6 : plan[0] - begin;
        auto list = plan + 1 + begin;
#ifdef READER_GATHER
        if (core < 84 && (READER_GATHER == 1 || (READER_GATHER == 3 && !begin))) {
            prepare_inputs(plan, begin);
        }
#endif
        if (core < n * 15
#if DENSE_TILES & 2
            && (!begin || (plan[begin + 1 + core / 15 - 6] >> 24) != (list[core / 15] >> 24))
#endif
        ) {
            const uint32_t first = (list[core / 15] >> 24) * 1260 + core % 15;
#ifdef SHARE_UP
            const auto peer = partner(plan, begin, n, core / 15) * 15 + core % 15;
            if (core != peer) {
                paired_column(core, peer, first, begin / 6);
            } else
#endif
            {
#ifdef PAIRED_EXPERT_UP
                stream_pair(first);
#else
                for (uint32_t k = 0; k < 84; k += burst) {
                    fetch<expert_up_bytes>(expert_up, get_arg_val<uint32_t>(16), first + k * 15, burst, 15);
                }
#endif
            }
        }
        if (core < 84) {
#if READER_GATHER == 2
            prepare_inputs(plan, begin);
#elif READER_GATHER == 3
            // This wave's staged inputs are consumed before it needs a
            // down weight. Refill their slot during this up product.
            if (begin + 6 < plan[0]) {
                prepare_inputs(plan, begin + 6);
            }
#endif
            for (uint32_t i = 0; i < n; i++) {
#ifdef RETAIN_DOWN
                const uint32_t pos = begin + i;
                if (pos && (plan[pos] >> 24) == (list[i] >> 24)) {
                    continue;
                }
#endif
                stream_down((list[i] >> 24) * 1260 + core);
            }
        }
    }
#else
#if SHARED_TAIL & 1
    uint32_t issued = 0;
#endif
#ifdef CARRY_EXPERT
    WaveOwners owners;
#endif
    for (uint32_t g = 0; g < plan[0]; ++g) {
        auto wave = plan + header + g * stride;
#if SHARED_TAIL & 1
        // Both shared columns remain live in place for the last
        // one to four groups. Align a pair straddling the end of CB15.
        if (wave[2] == 128) {
            if (core < 84 && issued % 6 == 5) {
                cb_reserve_back(15, 15);
                cb_push_back(15, 15);
            }
        }
        issued += wave[0];
#endif
#ifdef CARRY_EXPERT
        const auto column = owners.column(core);
        const auto skip_up = (CARRY_EXPERT & 2) && owners.held && column < 15;
        const uint32_t skip_down = (CARRY_EXPERT & 1) && owners.held;
        issued -= skip_down;
        owners.advance(wave, g + 1 < plan[0]);
#else
        const auto column = core;
        constexpr bool skip_up = false;
        constexpr uint32_t skip_down = 0;
#endif
        if (column < wave[0] * 15 && !skip_up) {
            const uint32_t first = wave[2 + column / 15] * 1260 + column % 15;
#ifdef PAIRED_EXPERT_UP
            stream_pair(first);
#else
            for (uint32_t k = 0; k < 84; k += burst) {
                fetch<expert_up_bytes>(expert_up, get_arg_val<uint32_t>(16), first + k * 15, burst, 15);
            }
#endif
        }
        if (core < 84) {
            for (uint32_t i = skip_down; i < wave[0]; ++i) {
                stream_down(wave[2 + i] * 1260 + core);
            }
        }
#if SHARED_TAIL & 1
        if (wave[2] == 128) {
            break;
        }
#endif
    }
#endif
    cb_pop_front(14, 18);
#ifdef EXPERT_TP
    if (core < 84) {
        for (uint32_t r = 0; r < blocks; r += 4) {
            fetch<4096>(35, get_arg_val<uint32_t>(1), r * 84 + core, 4, 84);
        }
    }
#endif
}

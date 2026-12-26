// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#define PROJECTION_ONLY 1
#include "fabric.hpp"
#include "profile.hpp"

#ifndef POST
inline void normalize(uint32_t core) {
#ifdef FP32_INPUT
    constexpr uint32_t bytes = 4096;
#else
    constexpr uint32_t bytes = 2048;
#endif
    if (core < 84) {
        cb_wait_front(49, 4);
    }
    barrier(core);
    stamp(1);
    // Preserve the decoder's 12 groups of 7 feature tiles per row.
    if (core < 48) {
        cb_reserve_back(0, 7);
        for (uint32_t k = 0; k < 7; ++k) {
            noc_async_read(
                peer_addr((core % 12) * 7 + k, get_read_ptr(49) + (core / 12) * bytes),
                get_write_ptr(0) + k * bytes,
                bytes);
        }
        noc_async_read_barrier();
        cb_push_back(0, 7);
        cb_wait_front(33, 1);
    }
    barrier(core);
    stamp(2);
    if (core < 4) {
        cb_reserve_back(7, 12);
        for (uint32_t i = 0; i < 12; ++i) {
            noc_async_read(peer_addr(core * 12 + i, get_read_ptr(33)), get_write_ptr(7) + i * 4096, 4096);
        }
        noc_async_read_barrier();
        cb_push_back(7, 12);
        cb_wait_front(8, 1);
    }
#ifdef RMS_MULTICAST
    if (core < 84) {
        cb_reserve_back(9, 4);
    }
#endif
    barrier(core);
    stamp(3);
    if (core < 48) {
        cb_pop_front(33, 1);
    }
#ifdef RMS_MULTICAST
    // Every feature column needs the same four inverse scales. Multicast
    // from their four owners instead of serving 84 reads from each.
    if (core < 4) {
        exchange(core, get_read_ptr(8), get_write_ptr(9) + core * 4096, 4096);
    }
    barrier(core);
    if (core < 84) {
        cb_push_back(9, 4);
    }
#else
    if (core < 84) {
        cb_reserve_back(9, 4);
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t row = (core + i) % 4;
            noc_async_read(peer_addr(row, get_read_ptr(8)), get_write_ptr(9) + row * 4096, 4096);
        }
        noc_async_read_barrier();
        cb_push_back(9, 4);
    }
#endif
}
#endif

#ifdef STRIPED
template <bool horizontal>
inline uint64_t stripe(uint32_t core, uint32_t offset) {
    constexpr uint32_t xy[] = {
        get_compile_time_arg_val(0),
        get_compile_time_arg_val(1),
        get_compile_time_arg_val(2),
        get_compile_time_arg_val(3),
        get_compile_time_arg_val(4),
        get_compile_time_arg_val(5),
        get_compile_time_arg_val(6),
        get_compile_time_arg_val(7),
        get_compile_time_arg_val(8),
        get_compile_time_arg_val(9)};
    const uint32_t a = noc_index == 1 ? 9 : 0;
    const uint32_t b = 9 - a;
    if constexpr (horizontal) {
        const uint32_t row = xy[core / 10] >> 8;
        return get_noc_multicast_addr(xy[a] & 255, row, xy[b] & 255, row, offset);
    } else {
        const uint32_t column = xy[core % 10] & 255;
        return get_noc_multicast_addr(column, xy[a] >> 8, column, xy[b] >> 8, offset);
    }
}
#endif

template <uint32_t cb, uint32_t cols>
inline void gather(uint32_t core) {
    if (core < cols) {
        cb_wait_front(cb, 4);
    }
    barrier(core);
    stamp(4);
#ifdef UNICAST_INPUT
    // All producers send one 32-token tile per phase. Stagger the
    // starting receiver to avoid sending all 84 tiles to one endpoint.
    const uint32_t buffer = get_write_ptr(2);
    for (uint32_t row = 0; row < 4; ++row) {
        if (core < WIDTH) {
            cb_reserve_back(2, cols);
        }
        barrier(core);
        if (core < cols) {
            const uint32_t src = get_read_ptr(cb) + row * 2048;
            const uint32_t dest = buffer + ((row % (cols == 84 ? 2 : 4)) * cols + core) * 2048;
            const uint32_t first = core % WIDTH;
            for (uint32_t i = 0; i < WIDTH; ++i) {
                uint32_t target = i + first;
                if (target >= WIDTH) {
                    target -= WIDTH;
                }
                noc_async_write(src, peer_addr(target, dest), 2048);
            }
        }
        barrier(core);
        if (core < WIDTH) {
            cb_push_back(2, cols);
        }
    }
#elif defined(MULTICAST_INPUT)
    constexpr uint32_t depth = cols == 84 ? 21 : 32;
    const uint32_t buffer = get_write_ptr(2);
    for (uint32_t base = 0; base < cols; base += depth) {
        if (core < WIDTH) {
            cb_reserve_back(2, depth * 4);
        }
        barrier(core);
        if (core >= base && core < base + depth) {
            const uint32_t lane = (base % (2 * depth)) + core - base;
#ifdef DIRECT_COLUMN
            constexpr uint32_t height = (WIDTH + 9) / 10;
            for (uint32_t i = 0; i < height; ++i) {
                const uint32_t target = ((core / 10 + i) % height) * 10 + core % 10;
                noc_async_write(get_read_ptr(cb), peer_addr(target, buffer + lane * 8192), 8192);
            }
#elif defined(STRIPED)
            // Stage each sender on its column. All ten disjoint rows can
            // then gather these disjoint slices concurrently.
            noc_async_write_multicast_loopback_src(
                get_read_ptr(cb), stripe<false>(core, buffer + lane * 8192), 8192, 10);
#else
            exchange(core, get_read_ptr(cb), buffer + lane * 8192, 8192);
#endif
        }
#ifdef RELAY
        // Relay consecutive 128-token feature slices one hop at a time
        // along independent rows. Keep the original K order in CB2.
        barrier(core);
        if (core / 10 <= (WIDTH - 1) / 10) {
            const uint32_t column = core % 10;
            const uint32_t right = (core / 10) * 10 + (column + (noc_index == 1 ? 9 : 1)) % 10;
            auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
            const uint64_t signal = peer_addr(right, get_semaphore(4));
            uint32_t start = (column + 100 - base) % 10;
            for (uint32_t hop = 0; hop < 9; ++hop) {
                for (uint32_t i = start; i < depth; i += 10) {
                    const uint32_t addr = buffer + (base % (2 * depth) + i) * 8192;
                    noc_async_write(addr, peer_addr(right, addr), 8192);
                }
                noc_async_write_barrier();
                noc_semaphore_inc(signal, 1);
                noc_semaphore_wait_min(ready, hop + 1);
                start = (start + (noc_index == 1 ? 1 : 9)) % 10;
            }
            noc_semaphore_set(ready, 0);
        }
#elif defined(STRIPED)
        barrier(core);
        for (uint32_t i = (core + 100 - base) % 10; i < depth; i += 10) {
            const uint32_t addr = buffer + (base % (2 * depth) + i) * 8192;
            noc_async_write_multicast(addr, stripe<true>(core, addr), 8192, 9);
        }
#endif
        barrier(core);
        if (core < WIDTH) {
            cb_push_back(2, depth * 4);
        }
    }
#else
    if (core < WIDTH) {
        constexpr uint32_t depth = cols == 84 ? 21 : 32;
        // Double-buffer 21 input columns to leave room for the ring
        // helpers and resident sampler while keeping all weights in L1.
        for (uint32_t base = 0; base < cols; base += depth) {
            cb_reserve_back(2, depth * 4);
            for (uint32_t i = 0; i < depth; ++i) {
                const uint32_t lane = (core + i) % depth;
                noc_async_read(peer_addr(base + lane, get_read_ptr(cb)), get_write_ptr(2) + lane * 8192, 8192);
            }
            noc_async_read_barrier();
            cb_push_back(2, depth * 4);
        }
    }
#endif
#if GROUPS > 1 && !defined(MULTICAST_INPUT)
    // Prevent a fast producer from reusing its payload while other
    // receivers still consume the previous group.
    barrier(core);
#endif
    stamp(5);
    if (core < cols) {
        cb_pop_front(cb, 4);
    }
}

#ifdef POST
inline uint64_t helper(uint32_t xy, uint32_t addr) { return get_noc_addr(xy & 255, xy >> 8, addr); }

#ifdef PAIRED
// Two independent receiver sites per pair, one for each 32-token row.
// The local partial stays on CB6 until its peers have arrived.
inline void exchange_pair(uint32_t core, uint32_t pair, uint32_t group) {
    constexpr uint32_t payload = 42 * 2048;
    const uint32_t link = core / 42;
    const uint32_t sender = get_arg_val<uint32_t>(29 + link);
    const uint32_t slots = get_arg_val<uint32_t>(10) + (core % 42) * 2048;
    const uint32_t rank = get_arg_val<uint32_t>(13);
#ifdef OVERLAP_ROWS
    // All four outgoing rows fit exactly in the sender. The local CB6
    // read pointer is four-tile aligned even when it also carries output.
    if (pair == 0) {
        for (uint32_t r = 0; r < 4; ++r) {
            noc_async_write(get_read_ptr(6) + r * 2048, helper(sender, slots + r * payload), 2048);
#ifdef EARLY_ROWS
            // Publish the first two rows independently. Rows 2 and 3
            // remain protected by this barrier and the later read ACKs.
            if (r < 2) {
                noc_async_write_barrier();
                noc_semaphore_inc(helper(sender, get_semaphore(r ? 2 : 6)), 1);
            }
#endif
        }
        noc_async_write_barrier();
#ifndef EARLY_ROWS
        noc_semaphore_inc(helper(sender, get_semaphore(6)), 1);
#endif
    }
#else
    cb_wait_front(6, 2);
    for (uint32_t r = 0; r < 2; ++r) {
        noc_async_write(get_read_ptr(6) + r * 2048, helper(sender, slots + r * payload), 2048);
    }
    noc_async_write_barrier();
    noc_semaphore_inc(helper(sender, get_semaphore(6)), 1);
#endif
    for (uint32_t r = 0; r < 2; ++r) {
#ifdef WORKER_PAIRS
        // Each 4 KiB packet belongs to an adjacent pair of tile columns.
        // The even worker receives it and releases the odd worker only
        // after all three remote ranks have published to its local slot.
        const uint32_t row = 2 * pair + r;
        if ((core & 1) == 0) {
            auto* gate = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(35 + row));
            noc_semaphore_wait(gate, 3);
            noc_semaphore_set(gate, 0);
            noc_semaphore_inc(peer_addr(core + 1, get_semaphore(6)), 1);
        } else {
            auto* gate = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6));
            noc_semaphore_wait_min(gate, group * 4 + row + 1);
        }
        const uint32_t inbox = get_arg_val<uint32_t>(10) + row * 16384 + (core & 1) * 2048;
#else
        auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore((r ? 2 : 7) + link));
        noc_semaphore_wait(ready, 1);
        noc_semaphore_set(ready, 0);
        const uint32_t worker = r ? 25 + pair * 2 : 11 + pair * 4;
        const uint32_t receiver = get_arg_val<uint32_t>(worker + link);
#ifdef STRIPE_PAIRS
        const uint32_t alternate = get_arg_val<uint32_t>((r ? 11 + pair * 4 : 25 + pair * 2) + link);
#endif
#endif
        cb_reserve_back(34, 4);
        for (uint32_t peer = 0; peer < 4; ++peer) {
#ifdef WORKER_PAIRS
            const auto source =
                peer == rank ? get_noc_addr(get_read_ptr(6)) : peer_addr(core & ~1U, inbox + peer * 4096);
#else
#ifdef STRIPE_PAIRS
            const uint32_t site = peer & 1 ? alternate : receiver;
#else
            const uint32_t site = receiver;
#endif
            const auto source = peer == rank ? get_noc_addr(get_read_ptr(6)) : helper(site, slots + peer * payload);
#endif
            noc_async_read(source, get_write_ptr(34) + peer * 2048, 2048);
        }
        noc_async_read_barrier();
        cb_pop_front(6, 1);
        cb_push_back(34, 4);
#ifdef OVERLAP_ROWS
        // Send row r+2 once every local consumer has drained row r.
        // This makes row r's release semaphore safe to reuse and lets
        // peers reclaim their receive buffers in the following group.
        if (pair == 0) {
#ifdef WORKER_PAIRS
            noc_semaphore_inc(helper(sender, get_semaphore(r == 0 ? 4 : 3)), 1);
        } else if (r == 1) {
            auto* done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(7 + link));
            noc_semaphore_wait(done, 1);
            noc_semaphore_set(done, 0);
#else
            noc_semaphore_inc(helper(sender, get_semaphore(r == 0 ? 4 : 6)), 1);
#endif
        }
#endif
    }
}
#else
inline void exchange_row(uint32_t core, uint32_t row) {
    // All outgoing packets originate at the even helper pair. The
    // alternation only changes where remote receive slots reside.
    constexpr uint32_t payload = 42 * 2048;
    const uint32_t link = core / 42;
    const uint32_t sender = get_arg_val<uint32_t>(11 + link);
    const uint32_t target = row % 2 ? get_arg_val<uint32_t>(15 + link) : sender;
    const uint32_t slots = get_arg_val<uint32_t>(10) + (core % 42) * 2048;
    const uint32_t rank = get_arg_val<uint32_t>(13);
    cb_wait_front(6, 1);
    noc_async_write(get_read_ptr(6), helper(sender, slots + rank * payload), 2048);
    noc_async_write_barrier();
    cb_pop_front(6, 1);
    noc_semaphore_inc(helper(sender, get_semaphore(6)), 1);
    auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore((row % 2 ? 2 : 7) + link));
    noc_semaphore_wait(ready, 1);
    noc_semaphore_set(ready, 0);
    cb_reserve_back(34, 4);
    for (uint32_t peer = 0; peer < 4; ++peer) {
        noc_async_read(
            helper(peer == rank ? sender : target, slots + peer * payload), get_write_ptr(34) + 2048 * peer, 2048);
    }
    noc_async_read_barrier();
    cb_push_back(34, 4);
}
#endif
#endif

inline void write_prompt_group(uint32_t core, uint32_t group) {
    stamp(0);
#ifdef POST
#ifndef PARTIAL_ONLY
    gather<49, 32>(core);
#endif
    if (core >= 84) {
        return;
    }
    cb_wait_front(6, 4);
    stamp(6);
#ifdef PAIRED
    for (uint32_t pair = 0; pair < 2; ++pair) {
        exchange_pair(core, pair, group);
        stamp(8 + 2 * pair);
    }
#else
    for (uint32_t row = 0; row < 4; ++row) {
        exchange_row(core, row);
        stamp(7 + row);
    }
#endif
#else
    normalize(core);
    gather<50, 84>(core);
    if (core < 4) {
        cb_pop_front(8, 1);
    }
    if (core >= WIDTH) {
        return;
    }
#endif
#ifdef FP32_OUTPUT
    constexpr uint32_t dst = 52, bytes = 4096;
#else
    constexpr uint32_t dst = 6, bytes = 2048;
#endif
    const InterleavedAddrGen<true> out = {.bank_base_address = get_arg_val<uint32_t>(5), .page_size = bytes};
    cb_wait_front(dst, 4);
    stamp(11);
    for (uint32_t r = 0; r < 4; ++r) {
        noc_async_write_page((group * 4 + r) * WIDTH + core, out, get_read_ptr(dst) + r * bytes);
    }
    noc_async_write_barrier();
    cb_pop_front(dst, 4);
#ifdef STAGE_TIMES
    stamp(12);
    const InterleavedAddrGen<true> timing = {.bank_base_address = get_arg_val<uint32_t>(4), .page_size = 128};
    noc_async_write_page(core, timing, get_write_ptr(36));
    noc_async_write_barrier();
#endif
}

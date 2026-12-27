// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "attention_query.hpp"
#define PROJECTION_ONLY 1
#include "fabric.hpp"
#include "profile.hpp"

#ifndef POST
#if PROMPT_NORM & 3
#include "norm_column.hpp"
#endif

inline void normalize(uint32_t core, uint32_t group) {
#if PROMPT_NORM & 3
    const uint32_t packed = get_write_ptr(37);
#ifndef PROMPT_FACES
    const uint32_t scalars = packed + 128;
#endif
    const uint32_t receive = packed + 256;
#endif
#ifdef FP32_INPUT
    constexpr uint32_t bytes = 4096;
#else
    constexpr uint32_t bytes = 2048;
#endif
    if (core < 84) {
        cb_wait_front(49, 4);
    }
#if PROMPT_PHASE & 2
    if (!group && core < 84) {
        cb_wait_front(1, 1);
    }
#endif
    barrier(core);
#if PROMPT_PHASE & 2
    if (!group && core < WIDTH) {
        // Keep every gamma transfer ahead of the first weight burst.
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6)), 1);
    }
#endif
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
#if (PROMPT_NORM & 2) || defined(PROMPT_FACES)
        norm_column(get_read_ptr(33), packed, true);
#endif
    }
    barrier(core);
    stamp(2);
    if (core < 4) {
#ifdef PROMPT_FACES
        // One four-row stripe per producer. Write into its first two
        // rows and leave the other half unused. Four stripes per face.
        cb_reserve_back(7, 1);
        for (uint32_t i = 0; i < 12; ++i) {
            noc_async_read(peer_addr(core * 12 + i, packed), get_write_ptr(7) + i * 256, 128);
        }
        noc_async_read_barrier();
        cb_push_back(7, 1);
#else
        cb_reserve_back(7, 12);
#if PROMPT_NORM & 2
        for (uint32_t i = 0; i < 12; ++i) {
            noc_async_read(peer_addr(core * 12 + i, packed), receive + i * 128, 128);
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < 12; ++i) {
            norm_column(get_write_ptr(7) + i * 4096, receive + i * 128, false);
        }
#else
        for (uint32_t i = 0; i < 12; ++i) {
            noc_async_read(peer_addr(core * 12 + i, get_read_ptr(33)), get_write_ptr(7) + i * 4096, 4096);
        }
        noc_async_read_barrier();
#endif
        cb_push_back(7, 12);
#endif
        cb_wait_front(8, 1);
#if (PROMPT_NORM & 1) && !defined(PROMPT_FACES)
        norm_column(get_read_ptr(8), scalars, true);
#endif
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
#ifdef PROMPT_FACES
            noc_async_read(peer_addr(row, get_read_ptr(8)), receive + row * 128, 128);
#elif PROMPT_NORM & 1
            noc_async_read(peer_addr(row, scalars), receive + row * 128, 128);
#else
            noc_async_read(peer_addr(row, get_read_ptr(8)), get_write_ptr(9) + row * 4096, 4096);
#endif
        }
        noc_async_read_barrier();
#if PROMPT_NORM & 1
        for (uint32_t i = 0; i < 4; ++i) {
            norm_column(get_write_ptr(9) + i * 4096, receive + i * 128, false);
        }
#endif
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

#ifdef PROMPT_DUAL
#include "prompt_dual.hpp"
#endif

#if WIDE_RETURN >= 3
template <uint32_t cb>
inline void wide_return(uint32_t core) {
    // Every group starts at the same allocation base, including
    // forwarding cores 84..89 that never advance their CB pointers.
    const uint32_t buffer = get_write_ptr(2);
    constexpr uint32_t depth = WIDE_RETURN == 3 ? 32 : 16;
    constexpr uint32_t slice = 16384;
    if (core < 32) {
        cb_wait_front(cb, 8);
    }
#ifndef PIPE_POST
    stamp(4);
#endif
    for (uint32_t k = 0; k < 32; k += depth) {
        if (core < 84) {
            // Unpack retires each 16-column half independently. Wait
            // for every receiver to release this half before reuse.
            cb_reserve_back(2, 8 * depth);
        }
        barrier(core);
        if (core >= k && core < k + depth) {
            const uint32_t src = get_read_ptr(cb);
            const uint32_t dest = buffer + core * slice;
#if WIDE_RETURN == 5
            for (uint32_t part = 0; part < slice; part += 8192) {
                exchange(core, src + part, dest + part, 8192);
            }
#else
            for (uint32_t i = 0; i < 9; ++i) {
                const uint32_t target = ((core / 10 + i) % 9) * 10 + core % 10;
                noc_async_write(src, peer_addr(target, dest), slice);
            }
#endif
        }
#if WIDE_RETURN != 5
        // The nine active rows form independent, directed rings.
        // Every hop publishes the K columns received the hop before.
        barrier(core);
        if (core < 90) {
            const uint32_t col = core % 10;
            const uint32_t peer = core - col + (col + (noc_index == 1 ? 9 : 1)) % 10;
            auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
            const uint64_t signal = peer_addr(peer, get_semaphore(4));
            uint32_t first = (col + 100 - k) % 10;
            for (uint32_t hop = 0; hop < 9; ++hop) {
                for (uint32_t i = first; i < depth; i += 10) {
                    const uint32_t addr = buffer + (k + i) * slice;
                    noc_async_write(addr, peer_addr(peer, addr), slice);
                }
                noc_async_write_barrier();
                noc_semaphore_inc(signal, 1);
                noc_semaphore_wait_min(ready, hop + 1);
                first = (first + (noc_index == 1 ? 1 : 9)) % 10;
            }
            noc_semaphore_set(ready, 0);
        }
#endif
        barrier(core);
        if (core < 84) {
            cb_push_back(2, 8 * depth);
        }
    }
}
#endif

template <uint32_t cb, uint32_t cols>
inline void gather(uint32_t core) {
#if WIDE_RETURN >= 3
    static_assert(cols == 32 && WIDTH == 84 && WIDE_RETURN <= 5);
    wide_return<cb>(core);
#else
#ifdef WIDE_RETURN
    static_assert(cols == 32 && WIDTH == 84);
    if (core < WIDTH) {
        cb_reserve_back(2, 256);
    }
#endif
    if (core < cols) {
#ifdef SPLIT_PROMPT
        cb_wait_front(cb, 8);
#else
        cb_wait_front(cb, 4);
#endif
    }
    barrier(core);
#ifndef PIPE_POST
    stamp(4);
#endif
#ifdef WIDE_RETURN
    // One complete block of four split rows fits in the 256-tile CB.
    // No second publication may overwrite it before every K is consumed.
    const uint32_t buffer = get_write_ptr(2);
    if (core < 32) {
        for (uint32_t part = 0; part < 16384; part += 8192) {
            const uint32_t src = get_read_ptr(cb) + part;
            const uint32_t dst = buffer + core * 16384 + part;
#if WIDE_RETURN == 2
            noc_async_write_multicast_loopback_src(src, stripe<false>(core, dst), 8192, 10);
#else
            exchange(core, src, dst, 8192);
#endif
        }
    }
#if WIDE_RETURN == 2
    barrier(core);
    for (uint32_t i = core % 10; i < 32; i += 10) {
        for (uint32_t part = 0; part < 16384; part += 8192) {
            const uint32_t addr = buffer + i * 16384 + part;
            noc_async_write_multicast(addr, stripe<true>(core, addr), 8192, 9);
        }
    }
#endif
    barrier(core);
    if (core < WIDTH) {
        cb_push_back(2, 256);
    }
#elif defined(SPLIT_PROMPT)
    if (core < WIDTH) {
        constexpr uint32_t depth = cols == 84 ? 14 : 16;
        for (uint32_t base = 0; base < cols; base += depth) {
            cb_reserve_back(2, depth * 8);
            for (uint32_t i = 0; i < depth; ++i) {
                const uint32_t lane = (core + i) % depth;
                const auto src = peer_addr(base + lane, get_read_ptr(cb));
                const uint32_t dst = get_write_ptr(2) + lane * 16384;
                noc_async_read(src, dst, 8192);
                noc_async_read(src + 8192, dst + 8192, 8192);
            }
            noc_async_read_barrier();
            cb_push_back(2, depth * 8);
        }
    }
#elif defined(UNICAST_INPUT)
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
#endif
#if GROUPS > 1 && !defined(MULTICAST_INPUT) && !defined(WIDE_RETURN)
    // Prevent a fast producer from reusing its payload while other
    // receivers still consume the previous group.
    barrier(core);
#endif
#ifndef PIPE_POST
    stamp(5);
#endif
    if (core < cols) {
#ifdef SPLIT_PROMPT
        cb_pop_front(cb, 8);
#else
        cb_pop_front(cb, 4);
#endif
    }
}

#ifdef POST
#include "prompt_tp.hpp"
#if TP_OWNER
#include "prompt_owner.hpp"
#endif
#endif

inline void write_prompt_group(uint32_t core, uint32_t group) {
    stamp(0);
#ifdef POST
#if !defined(PARTIAL_ONLY) && !defined(PIPE_POST)
    gather<49, 32>(core);
#endif
    if (core >= 84) {
        return;
    }
#if TP_OWNER
    owner_exchange(core, group);
    return;
#endif
#ifdef POST_GRANULE
    cb_wait_front(6, POST_GRANULE);
#else
    cb_wait_front(6, 4);
#endif
    stamp(6);
#ifdef PAIRED
    for (uint32_t pair = 0; pair < 2; ++pair) {
        exchange_pair(core, pair, group);
        stamp(8 + 2 * pair);
    }
#ifdef TP_DEFER_STORE
    if (group + 1 < GROUPS) {
        return;
    }
#endif
#else
    for (uint32_t row = 0; row < 4; ++row) {
        exchange_row(core, row);
        stamp(7 + row);
    }
#endif
#else
    normalize(core, group);
#ifdef PROMPT_DUAL
    prompt_relay::gather<false>(core, group, get_write_ptr(2));
#else
    gather<50, 84>(core);
#endif
    if (core < 4) {
        cb_pop_front(8, 1);
    }
    if (core >= WIDTH) {
        return;
    }
#endif
#if defined(SPLIT_PROMPT) && !defined(POST) && !defined(SPLIT_QKV)
    constexpr uint32_t dst = 6, bytes = 4096;
#elif defined(FP32_OUTPUT)
    constexpr uint32_t dst = 52, bytes = 4096;
#else
    constexpr uint32_t dst = 6, bytes = 2048;
#endif
    const InterleavedAddrGen<true> out = {.bank_base_address = get_arg_val<uint32_t>(5), .page_size = bytes};
#ifdef SPLIT_QUERY
    constexpr uint32_t stride = cascade_query::stride;
    const uint32_t count = core < cascade_query::low_columns ? 8 : 4;
#else
    constexpr uint32_t stride = WIDTH, count = 4;
#endif
    cb_wait_front(dst, count);
    stamp(11);
    for (uint32_t r = 0; r < 4; ++r) {
        const uint32_t tile = (group * 4 + r) * stride + core;
        noc_async_write_page(tile, out, get_read_ptr(dst) + r * bytes);
#ifdef SPLIT_QUERY
        if (core < cascade_query::low_columns) {
            noc_async_write_page(tile + WIDTH, out, get_read_ptr(dst) + (r + 4) * bytes);
        }
#endif
    }
    noc_async_write_barrier();
    cb_pop_front(dst, count);
#ifdef STAGE_TIMES
    stamp(12);
    const InterleavedAddrGen<true> timing = {.bank_base_address = get_arg_val<uint32_t>(4), .page_size = 128};
    noc_async_write_page(core, timing, get_write_ptr(36));
    noc_async_write_barrier();
#endif
}

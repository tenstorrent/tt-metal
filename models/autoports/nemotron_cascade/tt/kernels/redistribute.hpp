// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "fabric.hpp"

// Replicate a row of up to ten columns, then distribute the contiguous
// block down each column.
template <bool across>
inline uint64_t line_addr(uint32_t core, uint32_t target) {
    const uint32_t lo = get_arg_val<uint32_t>(6);
    const uint32_t hi = get_arg_val<uint32_t>(7);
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
    const uint32_t x = xy[core % 10] & 255;
    const uint32_t y = xy[core / 10] >> 8;
    const uint32_t x0 = across ? (lo & 255) : x;
    const uint32_t x1 = across ? (hi & 255) : x;
    const uint32_t y0 = across ? y : lo >> 8;
    const uint32_t y1 = across ? y : hi >> 8;
    return noc_index ? get_noc_multicast_addr(x1, y1, x0, y0, target) : get_noc_multicast_addr(x0, y0, x1, y1, target);
}

template <bool fan_row, bool fan_col>
inline void redistribute(uint32_t core, uint32_t width, uint32_t src, uint32_t dst) {
    const uint32_t base = core / 10 * 10;
    if (core < width) {
        const uint32_t target = dst + 2048 * core;
        if constexpr (fan_row) {
            noc_async_write_multicast_loopback_src(src, line_addr<true>(core, target), 2048, 10);
        } else {
            for (uint32_t i = 0; i < 10; i++) {
                noc_async_write(src, peer_addr(base + (core + i) % 10, target), 2048);
            }
        }
    }
    barrier(core);
    if (base < width) {
        const uint32_t n = width - base < 10 ? width - base : 10;
        const uint32_t target = dst + 2048 * base;
        if constexpr (fan_col) {
            noc_async_write_multicast(target, line_addr<false>(core, target), n * 2048, 9);
        } else {
            for (uint32_t i = 1; i < 10; i++) {
                noc_async_write(target, peer_addr((core + 10 * i) % 100, target), 2048 * n);
            }
        }
    }
}

// Scatter each column to its row once, then forward contiguous groups
// to the next worker in the vertical ring. Each hop writes a different
// K range. Wait for data acknowledgement before notifying the receiver.
template <bool reverse, bool horizontal = false, uint32_t payload = 2048, bool paired = false>
inline void relay_tiles(
    uint32_t core,
    uint32_t width,
    uint32_t src,
    uint32_t dst,
    uint32_t logical = 100,
    uint32_t low_input = 0,
    bool staged = false,
    uint32_t low_output = 0) {
    static_assert(!paired || (horizontal && payload == 1024));
#ifdef EXPERT_RELAY
    static_assert(RELAY_PACKET == 2 && payload == 2048);
    const uint32_t low = get_write_ptr(60);
#endif
    static_assert(horizontal || payload == 2048);
    const uint32_t row = core / 10, col = core % 10;
#ifdef RELAY_PACKET
    static_assert(horizontal && !reverse && payload == 2048);
    // A five-column ring duplicates the initial scatter on each half.
    // The two rings have disjoint destination columns and sync counters.
    constexpr uint32_t span = RELAY_PACKET == 3 || RELAY_PACKET == 6 ? 5 : 10;
#if RELAY_PACKET >= 4
    // Keep each forwarded range contiguous. The rotation spreads adjacent
    // producers over target rows even when they share a destination column.
    const uint32_t run = RELAY_PACKET == 4 ? 9 : (width + span - 1) / span;
#endif
    const auto owner = logical == 100 ? core : logical;
#ifdef STAGE_PAGE
    if (staged) {
        // Copy this lane's own segment while forwarding it directly
        // from scratch. Only the other segments travel in CB2/60.
        for (uint32_t k = col; k < width; k += 10) {
            const uint32_t from = get_write_ptr(7) + (k / 10) * 4096;
            noc_async_read(get_noc_addr(from), dst + k * 2048, 2048);
            noc_async_read(get_noc_addr(from + 2048), low + k * 2048, 2048);
        }
    } else {
#endif
        if (owner < width) {
            for (uint32_t i = 0; i < 10; ++i) {
                for (uint32_t half = 0; half < 10; half += span) {
#if RELAY_PACKET >= 4
                    const uint32_t target = (row + col + i) % 10 * 10 + half + owner / run;
#else
                const uint32_t target = (row + i) % 10 * 10 + half + owner % span;
#endif
                    noc_async_write(src, peer_addr(target, dst + 2048 * owner), payload);
#ifdef EXPERT_RELAY
                    noc_async_write(low_input, peer_addr(target, low + 2048 * owner), payload);
#endif
                }
            }
        }
        barrier(core);
#ifdef STAGE_PAGE
    }
#endif
    const uint32_t direction = noc_index == 1 ? span - 1 : 1;
    const uint32_t adjacent = core - col % span + (col + direction) % span;
    auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    const auto signal = peer_addr(adjacent, get_semaphore(2));
#if RELAY_PACKET < 4
    // Only the atomic command buffer is used by the semaphore increments.
    // Keep the adjacent worker and transfer size in the write command buffer.
    noc_async_write_one_packet_set_state(peer_addr(adjacent, 0), payload);
#endif
    uint32_t sender = col % span;
    for (uint32_t hop = 1; hop < span; hop++) {
#if RELAY_PACKET >= 4
        const auto first = sender * run;
        if (first < width) {
            const auto n = width - first < run ? width - first : run;
            const auto p = dst + 2048 * first;
            noc_async_write(p, peer_addr(adjacent, p), n * payload);
        }
#else
#if RELAY_PACKET >= 2
#pragma GCC unroll 3
#endif
        for (uint32_t k = sender; k < width; k += span) {
            const uint32_t p = dst + 2048 * k;
#ifdef STAGE_PAGE
            if (staged && hop == 1) {
                const auto from = get_write_ptr(7) + (k / 10) * 4096;
                noc_async_write_one_packet_with_state(from, p);
                noc_async_write_one_packet_with_state(from + 2048, low + 2048 * k);
                continue;
            }
#endif
            noc_async_write_one_packet_with_state(p, p);
#ifdef EXPERT_RELAY
            // The adjacent worker has the same CB60 layout. Reuse the
            // packet destination and signal readiness of both planes.
            const uint32_t q = low + 2048 * k;
            noc_async_write_one_packet_with_state(q, q);
#endif
        }
#endif
        noc_async_write_barrier();
        noc_semaphore_inc(signal, 1);
        noc_semaphore_wait_min(ready, hop);
        sender = (sender + span - direction) % span;
    }
#else
    // A producer can retain a column whose logical K index moved.
    // Only the first scatter changes. Hops still use physical neighbors.
    const uint32_t owner = logical == 100 ? core : logical;
    if (owner < width) {
        for (uint32_t i = 0; i < 10; ++i) {
            const uint32_t target = horizontal ? (row + i) % 10 * 10 + owner % 10 : row * 10 + (col + i) % 10;
            noc_async_write(src, peer_addr(target, dst + 2048 * owner), payload);
            if constexpr (paired) {
                noc_async_write(low_input, peer_addr(target, low_output + 2048 * owner), payload);
            }
        }
    }
    barrier(core);
    const uint32_t direction = ((noc_index == 1) != reverse) ? 9 : 1;
    const uint32_t adjacent = horizontal ? row * 10 + (col + direction) % 10 : (row + direction) % 10 * 10 + col;
    auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    const uint64_t signal = peer_addr(adjacent, get_semaphore(2));
    uint32_t sender = horizontal ? col : row;
#if UNION_RING & 4
    if constexpr (paired) {
        noc_async_write_one_packet_set_state(peer_addr(adjacent, 0), payload);
    }
#endif
    for (uint32_t hop = 0; hop < 9; hop++) {
        if constexpr (horizontal) {
            for (uint32_t k = sender; k < width; k += 10) {
                const uint32_t p = dst + 2048 * k;
                if constexpr (paired) {
                    // The ready notification covers both halves. Both
                    // destination buffers are at identical offsets on peers.
                    const uint32_t q = low_output + 2048 * k;
#if UNION_RING & 4
                    noc_async_write_one_packet_with_state(p, p);
                    noc_async_write_one_packet_with_state(q, q);
#else
                    noc_async_write(p, peer_addr(adjacent, p), payload);
                    noc_async_write(q, peer_addr(adjacent, q), payload);
#endif
                } else {
                    noc_async_write(p, peer_addr(adjacent, p), payload);
                }
            }
        } else if (sender * 10 < width) {
            const uint32_t left = width - sender * 10;
            const uint32_t p = dst + 20480 * sender;
            noc_async_write(p, peer_addr(adjacent, p), 2048 * (left < 10 ? left : 10));
        }
        noc_async_write_barrier();
        noc_semaphore_inc(signal, 1);
        noc_semaphore_wait_min(ready, hop + 1);
        sender = (sender + 10 - direction) % 10;
    }
#endif
    noc_semaphore_set(ready, 0);
#ifdef STAGE_PAGE
    if (staged) {
        noc_async_read_barrier();
    }
#endif
}

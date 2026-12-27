// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifdef WIDE_GATHER
// The input uses only the first sixteen rows of either plane. Reads
// retire the optional NoC1 weight tail before CB53 is released.
inline void gather_normalized(uint32_t core) {
    static_assert(BATCH_SIZE == 1 || BATCH_SIZE == 16);
    if (core < 84) {
        cb_wait_front(50, 1);
        cb_wait_front(61, 1);
    }
    const uint32_t hi = get_read_ptr(50), lo = get_read_ptr(61);
    constexpr uint32_t bytes = BATCH_SIZE == 1 ? 32 : 1024;
#if WIDE_GATHER <= 3
    barrier(core);
    if (core < WIDTH) {
        constexpr uint32_t group = WIDE_GATHER == 2 ? 12 : WIDE_GATHER == 3 ? 28 : 84;
        for (uint32_t k = 0; k < 84; k += group) {
            cb_reserve_back(2, group);
            cb_reserve_back(60, group);
            const uint32_t upper = get_write_ptr(2), lower = get_write_ptr(60);
            for (uint32_t i = 0; i < group; ++i) {
                const uint32_t j = (i + core) % group;
                noc_async_read_one_packet_set_state(peer_addr(k + j, hi), bytes);
                noc_async_read_one_packet_with_state(hi, upper + 2048 * j);
                noc_async_read_one_packet_with_state(lo, lower + 2048 * j);
                if constexpr (BATCH_SIZE == 1) {
                    noc_async_read_one_packet_with_state(hi + 512, upper + 2048 * j + 512);
                    noc_async_read_one_packet_with_state(lo + 512, lower + 2048 * j + 512);
                }
            }
            noc_async_read_barrier();
            cb_push_back(60, group);
            cb_push_back(2, group);
        }
    }
#else
    cb_reserve_back(2, 84);
    cb_reserve_back(60, 84);
    const uint32_t upper = get_write_ptr(2), lower = get_write_ptr(60);
    if (core < 84) {
        auto send = [&](uint32_t peer) {
            noc_async_write_one_packet_set_state(peer_addr(peer, 0), bytes);
            noc_async_write_one_packet_with_state(hi, upper + 2048 * core);
            noc_async_write_one_packet_with_state(lo, lower + 2048 * core);
            if constexpr (BATCH_SIZE == 1) {
                noc_async_write_one_packet_with_state(hi + 512, upper + 2048 * core + 512);
                noc_async_write_one_packet_with_state(lo + 512, lower + 2048 * core + 512);
            }
        };
#if WIDE_GATHER == 4
        for (uint32_t i = 0; i < WIDTH; ++i) {
            send((core + i) % WIDTH);
        }
#else
        for (uint32_t i = 0; i < 10; ++i) {
            if constexpr (WIDE_GATHER == 5) {
                send((core / 10 + i) % 10 * 10 + core % 10);
            } else {
                send(core / 10 * 10 + (core + i) % 10);
            }
        }
#endif
    }
    barrier(core);
#if WIDE_GATHER >= 5
    static_assert(BATCH_SIZE == 16);
    constexpr bool horizontal = WIDE_GATHER == 5;
    const uint32_t row = core / 10, col = core % 10;
    const uint32_t direction = noc_index == 1 ? 9 : 1;
    const uint32_t adjacent = horizontal ? row * 10 + (col + direction) % 10 : (row + direction) % 10 * 10 + col;
    auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    const auto signal = peer_addr(adjacent, get_semaphore(2));
    uint32_t source = horizontal ? col : row;
    noc_async_write_one_packet_set_state(peer_addr(adjacent, 0), bytes);
    for (uint32_t hop = 1; hop < 10; ++hop) {
        const auto first = horizontal ? source : source * 10;
        for (uint32_t i = 0; i < 10; ++i) {
            const uint32_t n = first + i * (horizontal ? 10 : 1);
            if (n >= 84) {
                break;
            }
            const uint32_t h = upper + 2048 * n, l = lower + 2048 * n;
            noc_async_write_one_packet_with_state(h, h);
            noc_async_write_one_packet_with_state(l, l);
        }
        noc_async_write_barrier();
        noc_semaphore_inc(signal, 1);
        noc_semaphore_wait_min(ready, hop);
        source = (source + 10 - direction) % 10;
    }
    noc_semaphore_set(ready, 0);
#endif
    noc_async_read_barrier();
    cb_push_back(60, 84);
    cb_push_back(2, 84);
#endif
    if (core < 84) {
        cb_pop_front(50, 1);
        cb_pop_front(61, 1);
    }
}
#endif

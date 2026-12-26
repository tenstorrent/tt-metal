// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "fabric.hpp"
#include "profile.hpp"

#ifdef MAMBA
#include "mamba_writer.hpp"
#elif defined(ATTENTION)
#include "attention_writer.hpp"
#endif

#ifndef POST_ONLY
// CB6 has eight entries. Cores 0..11 write seven norm tiles first.
// All workers observe the producer's payload before any wrap can occur.
inline void pull(uint32_t worker, uint32_t source, uint32_t target) {
#if BATCH_SIZE > 16 || defined(PROJECTION_ONLY) || defined(LM_HEAD)
    noc_async_read(peer_addr(worker, source), target, 2048);
#elif BATCH_SIZE == 16
    noc_async_read(peer_addr(worker, source), target, 1024);
#else
    noc_async_read(peer_addr(worker, source), target, 32 * BATCH_SIZE);
    noc_async_read(peer_addr(worker, source + 512), target + 512, 32 * BATCH_SIZE);
#endif
}

template <uint32_t N>
inline void collect(uint32_t core, uint32_t active, uint32_t dst, uint32_t base) {
    cb_reserve_back(dst, active * N);
#if BATCH_SIZE > 16 || defined(PROJECTION_ONLY) || defined(LM_HEAD)
    if constexpr (N == 7) {
        // A full normalized stripe serves the entire grid. Send it once.
        if (core < active) {
            cb_wait_front(6, N);
            exchange(core, get_read_ptr(6), get_write_ptr(dst) + core * N * 2048, N * 2048);
            noc_async_write_barrier();
            cb_pop_front(6, N);
        }
        barrier(core);
        cb_push_back(dst, active * N);
        return;
    }
#endif
    if (core < active) {
        cb_wait_front(6, N);
    }
    barrier(core);
    auto dest = get_write_ptr(dst);
    for (uint32_t i = 0; i < active; i++) {
        uint32_t peer = (i + core) % active;
        uint32_t src = base + (N == 1 && peer < 12 ? 7 * 2048 : 0);
#if BATCH_SIZE > 16 || defined(PROJECTION_ONLY) || defined(LM_HEAD)
        noc_async_read(peer_addr(peer, src), dest + peer * N * 2048, N * 2048);
#else
        for (uint32_t t = 0; t < N; t++) {
            pull(peer, src + t * 2048, dest + (peer * N + t) * 2048);
        }
#endif
    }
    noc_async_read_barrier();
    barrier(core);
    if (core < active) {
        cb_pop_front(6, N);
    }
    cb_push_back(dst, active * N);
}

#ifdef MOE
inline void pull_experts(uint32_t core, uint32_t base, uint32_t group, bool separate = false) {
    barrier(core);
    if (core < 84) {
        for (uint32_t i = 0; i < 120; i++) {
            uint32_t col = (i + core) % 120;
            uint32_t peer = col % 100;
            uint32_t offset =
                ((peer < 12 ? 7 : 0) + group * (peer < 20 ? 2 : 1) + col / 100 + (separate ? group : 0)) % 8;
            pull(peer, base + offset * 2048, get_write_ptr(5) + col * 2048);
        }
        noc_async_read_barrier();
    }
    barrier(core);
}
#endif
#endif

#ifdef MOE
#include "moe_writer.hpp"
#endif

#ifdef TP_REDUCE
#include "collective_writer.hpp"
#endif
void kernel_main() {
    const uint32_t core = get_arg_val<uint32_t>(0);
    stamp(0);
#ifdef POST_ONLY
    constexpr uint32_t width = 84;
#else
    const uint32_t base = get_read_ptr(6);
    cb_reserve_back(7, 12);
    if (core < 12) {
        cb_wait_front(33, 1);
    }
    barrier(core);
    if (core < 12) {
#if defined(PROJECTION_ONLY) || defined(LM_HEAD) || BATCH_SIZE > 16
        constexpr uint32_t bytes = 4096;
#else
        constexpr uint32_t bytes = BATCH_SIZE * 64;
#endif
        for (uint32_t i = 0; i < 12; i++) {
            noc_async_read(peer_addr(i, get_read_ptr(33)), get_write_ptr(7) + i * 4096, bytes);
        }
        noc_async_read_barrier();
        cb_pop_front(33, 1);
    }
    cb_push_back(7, 12);
    stamp(1);
    collect<7>(core, 12, 2, base);
    stamp(2);
#ifdef MOE
    expert_exchange(core, base);
    constexpr uint32_t width = 84;
#else
#if !defined(PROJECTION_ONLY) && !defined(LM_HEAD)
#ifdef MAMBA
    mamba_collect(core, base);
#else
    collect<1>(core, WIDTH, 4, base);
#endif
    stamp(3);
    mixer(core);
    stamp(4);
    constexpr uint32_t width = 84;
#else
    constexpr uint32_t width = WIDTH;
#endif
#endif
#endif
#ifndef LM_HEAD
    if (core < width) {
        cb_wait_front(6, 1);
        stamp(7);
    }
#endif
#ifdef TP_REDUCE
    collective_write(core);
    stamp(8);
#endif
    for (uint32_t col = core; col < width; col += 100) {
        const InterleavedAddrGen<true> dst = {.bank_base_address = get_arg_val<uint32_t>(5), .page_size = 2048};
        cb_wait_front(6, 1);
        noc_async_write_page(col, dst, get_read_ptr(6));
        noc_async_write_barrier();
        cb_pop_front(6, 1);
    }
    stamp(9);
    flush_stamps(core);
}

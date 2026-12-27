// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#if TP_OWNER_STEP
#include "prompt_admission.hpp"
#endif

// Each rank owns one result row. Slots 0/1/2 in x10 stage our
// inputs for the next, previous and opposite rank. Slot 3 stages
// our FP32 output, also using released slot 0 for BF16 input.
inline void owner_exchange(uint32_t core, uint32_t group) {
#ifdef TP_FP32
    constexpr uint32_t tile_bytes = 4096;
#else
    constexpr uint32_t tile_bytes = 2048;
#endif
    constexpr uint32_t payload = 42 * tile_bytes;

    const uint32_t link = core / 42;
    const uint32_t col = core % 42;
    const uint32_t rank = get_arg_val<uint32_t>(13);
    const uint32_t base = get_arg_val<uint32_t>(10);
    const uint32_t sender = get_arg_val<uint32_t>(29 + link);
#if TP_OWNER_STEP
    const uint32_t permit = prompt_admission::ticket(col / 2);
#else
    constexpr uint32_t lead = TP_OWNER > 1 ? 16 : 42;
    const uint32_t permit = col < lead ? 64 : 1;
#endif
    auto* done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(7 + link));
#ifdef TP_FP32
    // The sender publishes its private CB address before this group.
    // It cannot increment the ticket until every column has deposited.
    noc_semaphore_wait_min(done, 1);
    const uint32_t ticket = *done - 2 * group;
    const uint32_t stage = ticket;
#else
    constexpr uint32_t ticket = 0;
    const uint32_t stage = base;
#endif
#if TP_FP32_PRIME
    static_assert(TP_FP32 && TP_FP32_PRIME <= 8);
    const auto stage_inputs = [&]() {
        cb_wait_front(6, 4);
        for (uint32_t step = 0; step < 3; ++step) {
            const uint32_t delta = step == 0 ? 1 : step == 1 ? 3 : 2;
            const uint32_t source = get_read_ptr(6) + ((rank + delta) % 4) * tile_bytes;
            noc_async_write(source, helper(sender, stage + step * payload + col * tile_bytes), tile_bytes);
        }
    };
    if (!group) {
        stage_inputs();
        noc_async_write_barrier();
    }
#ifndef EXPERT_TP
    stamp(6);
#endif
#else
#if TP_OWNER_EARLY && (defined(EXPERT_TP) || POST_GRANULE == 1)
    // The producer emits one tile at a time. Keep the read pointer
    // at row zero until all three remote inputs have been staged.
#ifndef EXPERT_TP
    stamp(6);
#endif
    for (uint32_t row = 0; row < 4; ++row) {
        cb_wait_front(6, row + 1);
        if (row != rank) {
            const uint32_t delta = (row - rank) & 3;
            const uint32_t step = delta == 1 ? 0 : delta == 3 ? 1 : 2;
            noc_async_write(get_read_ptr(6) + row * 2048, helper(sender, base + step * payload + col * 2048), 2048);
        }
    }
#else
    cb_wait_front(6, 4);
#ifndef EXPERT_TP
    stamp(6);
#endif
    for (uint32_t step = 0; step < 3; ++step) {
        const uint32_t delta = step == 0 ? 1 : step == 1 ? 3 : 2;
        const uint32_t source = get_read_ptr(6) + ((rank + delta) % 4) * tile_bytes;
        noc_async_write(source, helper(sender, stage + step * payload + col * tile_bytes), tile_bytes);
    }
#endif
    noc_async_write_barrier();
#endif
    noc_semaphore_inc(helper(sender, get_semaphore(6)), permit);

#ifdef TP_FP32
    // Each worker receives a full tile from each peer directly.
    auto* arrivals = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(35));
    noc_semaphore_wait(arrivals, 3);
    noc_semaphore_set(arrivals, 0);
#else
    // Three incoming packets terminate at the even worker of
    // each pair. Release its neighbor after the last transfer.
    if (!(core & 1)) {
        auto* gate = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(35));
        noc_semaphore_wait(gate, 3);
        noc_semaphore_set(gate, 0);
        noc_semaphore_inc(peer_addr(core + 1, get_semaphore(6)), 1);
    } else {
        auto* gate = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6));
        noc_semaphore_wait_min(gate, group + 1);
    }
#endif
#ifndef EXPERT_TP
    stamp(8);
#endif
    cb_reserve_back(34, 4);
    for (uint32_t peer = 0; peer < 4; ++peer) {
#ifdef TP_FP32
        const uint64_t src = get_noc_addr(peer == rank ? get_read_ptr(6) + rank * 4096 : base + peer * 4096);
#else
        const uint64_t src = peer == rank ? get_noc_addr(get_read_ptr(6) + rank * 2048)
                                          : peer_addr(core & ~1u, base + peer * 4096 + (core & 1) * 2048);
#endif
        noc_async_read(src, get_write_ptr(34) + peer * tile_bytes, tile_bytes);
    }
    noc_async_read_barrier();
    cb_pop_front(6, 4);
    cb_push_back(34, 4);
    cb_wait_front(52, 1);
    const InterleavedAddrGen<true> out = {.bank_base_address = get_arg_val<uint32_t>(5), .page_size = 4096};
    noc_async_write_page((group * 4 + rank) * 84 + core, out, get_read_ptr(52));
#ifdef TP_FP32
    const uint32_t output = stage + 3 * payload + col * 4096;
#else
    // The second half aliases slot zero after its final packet.
    if (col >= 21) {
        noc_semaphore_wait_min(done, 2 * group + 1);
    }
    const uint32_t output = base + (col < 21 ? 3 * payload + col * 4096 : (col - 21) * 4096);
#endif
    noc_async_write(get_read_ptr(52), helper(sender, output), 4096);
    noc_async_write_barrier();
    cb_pop_front(52, 1);
    noc_semaphore_inc(helper(sender, get_semaphore(2)), permit);
#ifndef EXPERT_TP
    stamp(10);
#endif
#if TP_FP32_PRIME
    if (group + 1 < TP_FP32_PRIME) {
        // Every input packet has left slots 0..2 on our link, and
        // slot 3 independently holds the current outgoing broadcast.
        // Stage the next group now. Keep its permit until the store
        // barrier below has retired these writes and all peer replies.
        noc_semaphore_wait_min(done, ticket + 2 * group + 1);
        stage_inputs();
    }
#endif
    // The next group can only be issued after this rank's
    // broadcast arrived. Its FP32 reply then proves the peer has
    // received our own next deposit. The two inboxes alternate.
    auto* gate = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(38));
    noc_semaphore_wait(gate, 3);
    noc_semaphore_set(gate, 0);
#ifndef EXPERT_TP
    stamp(11);
#endif
    for (uint32_t peer = 0; peer < 4; ++peer) {
        if (peer != rank) {
            noc_async_write_page((group * 4 + peer) * 84 + core, out, base + 49152 + peer * 4096);
        }
    }
    noc_async_write_barrier();
    noc_semaphore_wait_min(done, ticket + 2 * group + 2);
#if defined(STAGE_TIMES) && !defined(EXPERT_TP)
    stamp(12);
    const InterleavedAddrGen<true> timer = {.bank_base_address = get_arg_val<uint32_t>(4), .page_size = 128};
    noc_async_write_page(core, timer, get_write_ptr(36));
    noc_async_write_barrier();
#endif
}

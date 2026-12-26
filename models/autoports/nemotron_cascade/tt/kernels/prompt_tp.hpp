// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#if TP_CHUNK
#include "prompt_admission.hpp"
#endif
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
#if TP_CHUNK
    const uint32_t arrival = prompt_admission::ticket((core % 42) / 2);
#elif TP_LEAD
    // A packet belongs to the same pair on every chip and every row.
    // Encode early contributions in units larger than the 42 senders.
    const uint32_t arrival = (core % 42) < 2 * TP_LEAD ? 64 : 1;
#else
    constexpr uint32_t arrival = 1;
#endif
#ifdef OVERLAP_ROWS
    // All four outgoing rows fit exactly in the sender. The local CB6
    // read pointer is four-tile aligned even when it also carries output.
    if (pair == 0) {
#ifdef TP_PRIME
#if !defined(PIPE_POST) || !defined(EARLY_ROWS) || !defined(WORKER_PAIRS) || ((TP_LEAD || TP_CHUNK) && !TP_ALT_GATE)
#error "Primed rows require paired workers and separate gates when publishing early."
#endif
        const uint32_t first = group ? 1 : 0;
#else
        constexpr uint32_t first = 0;
#endif
        for (uint32_t r = first; r < 4; ++r) {
#ifdef POST_GRANULE
            // Preserve the address of row zero through all four sends.
            // Incremental waits cover exactly the prefix now available.
            if (r && !(r % POST_GRANULE)) {
                cb_wait_front(6, r + POST_GRANULE);
            }
#endif
            noc_async_write(get_read_ptr(6) + r * 2048, helper(sender, slots + r * payload), 2048);
#ifdef EARLY_ROWS
            // Publish the first two rows independently. Rows 2 and 3
            // remain protected by this barrier and the later read ACKs.
            if (r < 2) {
                noc_async_write_barrier();
                noc_semaphore_inc(helper(sender, get_semaphore(r ? 2 : 6)), arrival);
            }
#endif
        }
        noc_async_write_barrier();
#if TP_ROTATE
        // The first group requires explicit row 0/1 ACKs. Later
        // groups use the alternate worker's independent inbox.
        if (group) {
            noc_semaphore_inc(helper(sender, get_semaphore(4)), arrival);
            noc_semaphore_inc(helper(sender, get_semaphore(3)), arrival);
        }
#endif
#ifndef EARLY_ROWS
        noc_semaphore_inc(helper(sender, get_semaphore(6)), 1);
#endif
#ifdef TP_DEFER_STORE
        // CB52 holds four complete FP32 tiles. The current BF16
        // partials are in a separate queue, so the writer can start
        // their transfer before it drains the preceding output group.
        if (group) {
            const InterleavedAddrGen<true> dst = {.bank_base_address = get_arg_val<uint32_t>(5), .page_size = 4096};
            cb_wait_front(52, 4);
            for (uint32_t i = 0; i < 4; ++i) {
                noc_async_write_page(((group - 1) * 4 + i) * 84 + core, dst, get_read_ptr(52) + i * 4096);
            }
            noc_async_write_barrier();
            cb_pop_front(52, 4);
        }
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
        // A worker releases its partner after all three remote
        // ranks have published to the selected worker's local slot.
        const uint32_t row = 2 * pair + r;
#if TP_ROTATE
        const uint32_t receiver = (core & ~1u) | (group & 1);
        const uint32_t notices = (group / 2) * 4 + row + 1;
#else
        const uint32_t receiver = core & ~1u;
        const uint32_t notices = group * 4 + row + 1;
#endif
        if (core == receiver) {
            auto* gate = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(35 + row));
            noc_semaphore_wait(gate, 3);
            noc_semaphore_set(gate, 0);
            noc_semaphore_inc(peer_addr(core ^ 1, get_semaphore(6)), 1);
        } else {
            auto* gate = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6));
            noc_semaphore_wait_min(gate, notices);
        }
        const uint32_t inbox = get_arg_val<uint32_t>(10) + row * 16384 + (core & 1) * 2048;
#else
        auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore((r ? 2 : 7) + link));
        noc_semaphore_wait(ready, 1);
        noc_semaphore_set(ready, 0);
#ifdef EXPERT_TP
        // 15 and 16 carry the timing and up-projection pointers.
        const uint32_t even = pair ? 31 : 11;
#else
        const uint32_t even = 11 + pair * 4;
#endif
        const uint32_t worker = r ? 25 + pair * 2 : even;
        const uint32_t receiver = get_arg_val<uint32_t>(worker + link);
#ifdef STRIPE_PAIRS
        const uint32_t alternate = get_arg_val<uint32_t>((r ? even : 25 + pair * 2) + link);
#endif
#endif
        cb_reserve_back(34, 4);
        for (uint32_t peer = 0; peer < 4; ++peer) {
#ifdef WORKER_PAIRS
            const auto source = peer == rank ? get_noc_addr(get_read_ptr(6)) : peer_addr(receiver, inbox + peer * 4096);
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
#if TP_ROTATE
            if (!group)
#endif
            {
                noc_semaphore_inc(helper(sender, get_semaphore(r == 0 ? 4 : 3)), arrival);
            }
#ifdef TP_PRIME
        } else if (r == 0 && group + 1 < GROUPS) {
            // Every peer's row two ACKs its receipt of row zero.
            // Row zero's permit is clear, and both source and remote
            // row-zero slots are safe to reuse. PIPE_POST publishes
            // the next four tiles together. CB6 has two four-tile
            // groups and the current read pointer is at row three.
            cb_wait_front(6, 4);
            const uint32_t here = get_read_ptr(6);
            const uint32_t next = group & 1 ? here - 7 * 2048 : here + 2048;
            noc_async_write(next, helper(sender, slots), 2048);
            noc_async_write_barrier();
#if TP_ALT_GATE
            const uint32_t next_gate = group & 1 ? 6 : 1;
#else
            constexpr uint32_t next_gate = 6;
#endif
            noc_semaphore_inc(helper(sender, get_semaphore(next_gate)), arrival);
#endif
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

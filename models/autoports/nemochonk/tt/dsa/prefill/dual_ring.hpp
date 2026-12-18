// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ring.hpp"

namespace pf::ring {
// Each data mover loads and broadcasts every other group. The shared
// tilizer still sees groups in logical order. Both queues of each lane
// fit two full groups, including the one being read by its consumer.
template <bool Odd, typename Stream, typename Accessor, typename Send>
inline void alternate(
    uint32_t pairs, uint32_t shard, const Stream& stream, const Accessor& ik, uint32_t pt, Send send) {
    static_assert(DEPTH >= 3 && READERS == 16 && ARRIVED - DEPTH > METADATA_READY);
    constexpr uint32_t input = Odd ? ODD_RM : EVEN_RM;
    constexpr uint32_t output = Odd ? ODD_TILES : EVEN_TILES;
    constexpr uint32_t stride = RING_PAIRS * 2;
    constexpr uint32_t initial = Odd ? RING_PAIRS : 0;
    if (initial >= pairs) {
        return;
    }
    const auto target = get_write_ptr(TEMP);
    // Slot 4 on the loader is below metadata and all credit counters.
    const auto signal = get_semaphore(Odd ? 4 : ARRIVED);
    const auto dest = get_semaphore(arrival(Odd));
    auto width = [&](uint32_t first) { return pairs - first < RING_PAIRS ? pairs - first : RING_PAIRS; };
    auto prefetch = [&](uint32_t first) {
        const auto n = width(first);
        cb_reserve_back(input, n * 8);
        const auto dst = get_write_ptr(input);
        for (uint32_t page = 0; page < n * 2; ++page) {
            const auto logical = stream.logical(64 * first + 32 * page);
            const auto index = words(pt)[logical / BLOCK] * BLOCK + logical % BLOCK;
            for (uint32_t j = 0; j < 8; ++j) {
                const auto bank = (j + shard) & 7;
                noc_async_read(ik.get_noc_addr(index + bank), dst + page * 8192 + bank * 1024, 1024);
            }
        }
    };
    auto finish = [&](uint32_t first) {
        noc_async_read_barrier();
        cb_push_back(input, width(first) * 8);
    };
    prefetch(initial);
    finish(initial);
    if (initial + stride < pairs) {
        prefetch(initial + stride);
    }
    // Both registrations and the final table restorations use this
    // counter, including schedules with just one active sender.
    noc_semaphore_wait_min(words(get_semaphore(REGISTER)), READERS);
#ifdef SCAN_EVENTS
    const auto debug = words(get_write_ptr(INFO) + (Odd ? SCAN_EVENTS + 256 : PROFILE_OFFSET));
    uint32_t tiles = 0, credits = 0, payload = 0, signals = 0;
#endif
    for (uint32_t first = initial; first < pairs; first += stride) {
        const auto n = width(first);
        const auto group = first / RING_PAIRS;
        const auto next = first + stride;
#ifdef SCAN_EVENTS
        const auto start = now();
#endif
        cb_wait_front(output, 8 * n);
        // This group's inputs have already been popped. The next
        // group can enter the tilizer while the current one is sent.
        if (next < pairs) {
            finish(next);
            if (next + stride < pairs) {
                prefetch(next + stride);
            }
        }
#ifdef SCAN_EVENTS
        const auto ready = now();
#endif
        if (group >= DEPTH) {
            noc_semaphore_wait(words(get_semaphore(ack(group))), group / DEPTH * READERS);
        }
#ifdef SCAN_EVENTS
        const auto released = now();
#endif
        send(get_read_ptr(output), target + group % DEPTH * BYTES, false, n * PAIR_BYTES);
        noc_async_write_barrier();
        cb_pop_front(output, 8 * n);
#ifdef SCAN_EVENTS
        const auto posted = now();
        tiles += ready - start;
        credits += released - ready;
        payload += posted - released;
        if (next >= pairs) {
            debug[0] = (pairs + RING_PAIRS - 1) / RING_PAIRS;
            debug[1] = tiles;
            debug[2] = credits;
            debug[3] = payload;
            debug[4] = signals;
            debug[5] = 0;
            debug[6] = 0;
            debug[7] = 0;
        }
#endif
        // Each ready counter has just one writer. Its nonposted
        // notification drains at the next same-lane payload barrier.
        noc_semaphore_set(words(signal), group + 1);
        send(signal, dest, true, 4);
        if (next >= pairs) {
            noc_async_write_barrier();
        }
#ifdef SCAN_EVENTS
        signals += now() - posted;
#endif
    }
    noc_semaphore_wait(words(get_semaphore(REGISTER)), 2 * READERS);
}
}  // namespace pf::ring

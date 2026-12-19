// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ring.hpp"

// Each of the six loaders sends six pages to reader 0. Readers 0..14
// forward those same bytes to the next reader, overlapping the send
// with their own scoring and consumption. Every transfer is unicast.
namespace pf::chain {
constexpr uint32_t DEPTH = NEMO_CHAIN_RELAY, LEAD = DEPTH == 3 ? 2 : 5;
constexpr uint32_t CREDIT_SLOT = ARRIVED - 1;
static_assert(CREDIT_SLOT == 10 && REGISTER == 12 && READERS == 16 && SHARDS == 6);
static_assert(ring::PAGES == 6 && ring::BYTES == 49152);
#if NEMO_CHAIN_RELAY == 3
// Adjacent origins differ by at most one page. Across each
// neighboring pair, two groups cover this skew, two pages of
// lookahead and the five-page rounding of a cutoff to a group.
static_assert(DEPTH == ring::DEPTH && (DEPTH - LEAD) * ring::PAGES == 6);
static_assert(LEAD * ring::PAGES >= 1 + 2 + ring::PAGES - 1);
#else
static_assert(DEPTH == 8);
// All starts and cutoffs are ordered by query group. Even allowing
// the full skew and a rounded group at each end, no reader needs an
// acknowledgement from beyond the next common cutoff.
static_assert(LEAD * ring::PAGES > READERS - 1 + 2 + 2 * ring::PAGES);
static_assert((DEPTH - LEAD) * ring::PAGES == 18);
#endif
#if defined(NEMO_PILOT_BURST) || defined(RELAY_PILOT) || defined(NEMO_QUICK_PULL) || defined(NEMO_RELAY_DEPTH)
#error "Chain transport uses the ordinary private pilot and its own credits"
#endif

inline uint64_t remote(uint32_t xy, uint32_t addr) { return get_noc_addr(xy >> 16, xy & 65535, addr); }

// A single producer increments each monotonically increasing counter.
// The completion of every payload precedes its ARRIVED increment.
inline void wait_credit(uint32_t group) {
    if (group >= LEAD) {
        noc_semaphore_wait_min(words(get_semaphore(CREDIT_SLOT)), group - LEAD + 1);
    }
}

inline void publish(uint32_t pages, uint32_t peer_arg) {
    // Registration has released every page table. The matching TEMP
    // allocation starts at the same address on loaders and readers.
    const auto xy = get_arg_val<uint32_t>(peer_arg);
    const auto dst = get_write_ptr(TEMP);
    const auto ready = remote(xy, get_semaphore(ARRIVED));
#ifdef SCAN_EVENTS
    auto debug = words(get_write_ptr(INFO) + ring::PROFILE_OFFSET);
    uint32_t tiles = 0, credits = 0, payload = 0, signals = 0;
#endif
    for (uint32_t page = 0; page < pages; page += ring::PAGES) {
        const auto group = page / ring::PAGES;
        const auto n = ring::page_count(page, pages);
#ifdef DSA_TAIL_SIX
        // Release W1 at the same remaining-page watermark, rounded
        // down to the first complete six-page transfer after it.
        const auto left = pages - page;
        if (page && left <= DSA_TAIL_SIX * READERS && left + ring::PAGES > DSA_TAIL_SIX * READERS) {
            const auto gate = get_arg_val<uint32_t>(peer_arg + READERS);
            noc_semaphore_inc(remote(gate, get_semaphore(REGISTER)), 1);
            noc_async_atomic_barrier();
        }
#endif
#ifdef SCAN_EVENTS
        const auto start = ring::now();
#endif
        // SOURCE_TILES holds 192 tiles or eight groups of 24.
        cb_wait_front(SOURCE_TILES, n * 4);
#ifdef SCAN_EVENTS
        const auto have = ring::now();
#endif
        wait_credit(group);
#ifdef SCAN_EVENTS
        const auto released = ring::now();
#endif
        noc_async_write(get_read_ptr(SOURCE_TILES), remote(xy, dst + group % DEPTH * ring::BYTES), n * 8192);
        noc_async_write_barrier();
        cb_pop_front(SOURCE_TILES, n * 4);
#ifdef SCAN_EVENTS
        const auto posted = ring::now();
        tiles += have - start;
        credits += released - have;
        payload += posted - released;
        if (page + n == pages) {
            debug[0] = group + 1;
            debug[1] = tiles;
            debug[2] = credits;
            debug[3] = payload;
            debug[4] = signals;
            debug[5] = 0;
            debug[6] = 0;
            debug[7] = 0;
        }
#endif
        noc_semaphore_inc(ready, 1);
#ifdef SCAN_EVENTS
        signals += ring::now() - posted;
#endif
    }
    noc_async_atomic_barrier();
    noc_semaphore_wait(words(get_semaphore(REGISTER)), 2 * READERS);
}

#if NEMO_CHAIN_RELAY == 3
inline void issue(uint32_t id, uint32_t delta, uint32_t pages, uint32_t loader, bool& pending) {
#else
inline void issue(uint32_t id, uint32_t delta, uint32_t pages, uint32_t loader) {
    if (delta % ring::KEYS) {
        return;
    }
#endif
    const auto page = delta / 32;
    const auto group = page / ring::PAGES;
    const auto n = ring::page_count(page, pages);
    const bool forward = id + SHARDS < WORKERS;
    const auto next = forward ? get_arg_val<uint32_t>(9 + id + SHARDS) : 0u;
    auto retire = [&]() {
        noc_async_write_barrier();
        noc_semaphore_inc(remote(next, get_semaphore(ARRIVED)), 1);
    };
#if NEMO_CHAIN_RELAY == 3
    // A scalar iteration consumes either one or two older score
    // pages. Forward after two or three of them instead of waiting
    // for all six. Never carry an unannounced DMA into a new wait.
    const auto offset = delta % ring::KEYS;
    if (pending && (!offset || offset >= 64)) {
        retire();
        pending = false;
    }
    if (offset) {
        return;
    }
#else
    // Fence the preceding payload before any wait for this group.
    if (forward && group) {
        retire();
    }
#endif
    cb_reserve_back(RING_INPUT, n * 4);
    noc_semaphore_wait_min(words(get_semaphore(ARRIVED)), group + 1);
    if (forward) {
        wait_credit(group);
        const auto block = get_write_ptr(RING_INPUT);
        noc_async_write(block, remote(next, block), n * 8192);
    }
    cb_push_back(RING_INPUT, n * 4);

    if (page + LEAD * ring::PAGES < pages) {
        // At depth three reserve two slots after publishing g.
        // The previous group, including a possible last page used
        // by the first pair in g, has drained when g+2 is granted.
        // At depth eight the analogous grant g+5 retires g-3.
        // Each older outgoing write was fenced before this group.
        cb_reserve_back(RING_INPUT, 4 * LEAD * ring::PAGES);
        const auto prev = id < SHARDS ? loader : get_arg_val<uint32_t>(9 + id - SHARDS);
        noc_semaphore_inc(remote(prev, get_semaphore(CREDIT_SLOT)), 1);
    }
#if NEMO_CHAIN_RELAY == 3
    pending = forward && page + n < pages;
#endif
    if (page + n == pages) {
        if (forward) {
            retire();
        }
        // No peer can touch this reader's TEMP after the final arrival.
        // Drain all of our outgoing work before restoring the table.
        noc_async_atomic_barrier();
    }
}
}  // namespace pf::chain

// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ring.hpp"

namespace pf::relay {

// The common SUMS allocation starts with 8 KiB of IQ and a small
// table of suffix addresses at 16 KiB. Its top 40 KiB are unused from
// registration until the first attention row. Each reader hosts one
// key page in every generation. All readers keep their own RING_INPUT.
constexpr uint32_t PAGE = 8192, OFFSET = 3 * PAGE, SLOTS = 5;
static_assert(RING_PAIRS == 3 && READERS == 16 && SHARDS == 6);
#ifdef NEMO_RELAY_DEPTH
constexpr uint32_t BLOCKS_PER_CREDIT = NEMO_RELAY_DEPTH;
static_assert(BLOCKS_PER_CREDIT == 3);
#else
constexpr uint32_t BLOCKS_PER_CREDIT = 1;
#endif
// Keep one generation counter per group of consecutive blocks.
// The payload remains one 8192-byte page on each of 16 readers.
constexpr uint32_t CAPACITY = SLOTS * BLOCKS_PER_CREDIT;
constexpr uint32_t INTERVAL = READERS * BLOCKS_PER_CREDIT;
static_assert(OFFSET + SLOTS * PAGE == 16 * 4096);
static_assert(OFFSET + CAPACITY * PAGE == (BLOCKS_PER_CREDIT == 1 ? 8 : 18) * PAGE);
static_assert(OFFSET + CAPACITY * PAGE <= 16 * 4096 * BLOCKS_PER_CREDIT);
static_assert(ring::SUFFIX + (TOKENS / ring::BLOCK + 4) * 4 <= OFFSET);
// A six-page read can cross one watermark, by at most four pages
// because both extents are even. The 64-page lead covers this skew,
// 15 pages between query groups and two pages of score lookahead.
static_assert((SLOTS - 1) * READERS >= 15 + 2 + 2 * ring::PAGES);
constexpr uint32_t slot(uint32_t block) { return block % CAPACITY; }
constexpr uint32_t credit(uint32_t block) { return ARRIVED - SLOTS + slot(block) / BLOCKS_PER_CREDIT; }
constexpr uint32_t blocks(uint32_t pages) { return (pages + READERS - 1) / READERS; }
static_assert(credit(0) > METADATA_READY && ARRIVED < REGISTER);
#ifdef NEMO_RELAY_WORKSPACE
// Decode staging is idle for this entire prefill program. Both
// readers and loaders map the same BF16 pages on every worker.
// Do not touch SUMS above the ordinary suffix in this layout.
static_assert(CAPACITY == 15 && CAPACITY * PAGE == 60 * 2048);
inline uint32_t staging(uint32_t block) { return get_read_ptr(58) + PAGE * slot(block); }
#else
inline uint32_t staging(uint32_t block) { return get_read_ptr(SUMS) + OFFSET + PAGE * slot(block); }
#endif

#ifdef NEMO_SPLIT_FEED
template <class Send, class Feed>
inline void publish(uint32_t total, uint32_t peer_arg, Send send, Feed feed) {
#else
template <class Send>
inline void publish(uint32_t total, uint32_t peer_arg, Send send) {
#endif
    const auto ready = get_semaphore(ARRIVED);
    const auto groups = blocks(total);
    auto notify = [&](uint32_t value) {
        noc_semaphore_set(words(ready), value);
        send(ready, ready, true, 4);
    };
#ifdef SCAN_EVENTS
    const auto debug = words(get_write_ptr(INFO) + ring::PROFILE_OFFSET);
    uint32_t tiles = 0, credits = 0, payload = 0, signals = 0;
#endif
    for (uint32_t block = 0; block < groups; ++block) {
#ifdef DSA_TAIL_SIX
        // Streams of at most DSA_TAIL_SIX groups already signalled on entry.
        if (block && block + DSA_TAIL_SIX == groups) {
            const auto xy = get_arg_val<uint32_t>(peer_arg + READERS);
            noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(REGISTER)), 1);
            noc_async_atomic_barrier();
        }
#endif
        const auto left = total - block * READERS;
        const auto n = left < READERS ? left : READERS;
#ifdef SCAN_EVENTS
        const auto start = ring::now();
#endif
#ifdef NEMO_SPLIT_FEED
        // Bootstrap the first helper group before waiting for output.
        // Two slots fit in SUMS. Before posting i+1, output i-1 has
        // already been published and its helper slot retired.
        if (!block) {
            feed(0, false);
            feed(0, true);
        }
        feed(block + 1, false);
#endif
        // SOURCE_TILES holds exactly three blocks of sixteen pages.
        cb_wait_front(SOURCE_TILES, n * 4);
#ifdef SCAN_EVENTS
        const auto have = ring::now();
#endif
        if (block >= CAPACITY && !(block % BLOCKS_PER_CREDIT)) {
            // One vote per reader proves all reads of every block
            // sharing this counter completed in the prior generation.
            noc_semaphore_wait(words(get_semaphore(credit(block))), block / CAPACITY * READERS);
        }
#ifdef SCAN_EVENTS
        const auto released = ring::now();
#endif
        const auto src = get_read_ptr(SOURCE_TILES);
        const auto dst = staging(block);
        for (uint32_t j = 0; j < n; ++j) {
            const auto xy = get_arg_val<uint32_t>(peer_arg + j);
            noc_async_write(src + j * PAGE, get_noc_addr(xy >> 16, xy & 65535, dst), PAGE);
        }
#ifdef NEMO_SPLIT_FEED
        // Commit the next four input pages while this block's
        // peer writes are in flight. The write fence still follows.
        feed(block + 1, true);
#endif
        // This barrier also drains the preceding notification before
        // changing the source word. No payload is visible early.
        noc_async_write_barrier();
        cb_pop_front(SOURCE_TILES, n * 4);
#ifdef SCAN_EVENTS
        const auto posted = ring::now();
        tiles += have - start;
        credits += released - have;
        payload += posted - released;
        if (block + 1 == groups) {
            debug[0] = groups;
            debug[1] = tiles;
            debug[2] = credits;
            debug[3] = payload;
            debug[4] = signals;
            // ring::restore reads all eight words. It fills the table
            // restore time in word 5 and leaves both reserved words.
            debug[5] = 0;
            debug[6] = 0;
            debug[7] = 0;
        }
#endif
        notify(block + 1);
#ifdef SCAN_EVENTS
        signals += ring::now() - posted;
#endif
    }
    noc_async_write_barrier();
    // The last credit proves all sixteen readers completed every read,
    // including the partial block. Release SUMS independently of table
    // restoration. No reader needs this signal to finish its scan.
    const auto last = groups - 1;
    noc_semaphore_wait(words(get_semaphore(credit(last))), (last / CAPACITY + 1) * READERS);
    notify(groups + 1);
    noc_async_write_barrier();
    noc_semaphore_wait(words(get_semaphore(REGISTER)), 2 * READERS);
}

#ifdef RELAY_PREFETCH
// Only NCRISC on a reader issues these transfers. At most two
// groups are pending and the oldest is always published first.
static_assert(ring::PAGES == 6 && ring::DEPTH == 3);
static_assert((SLOTS - 1) * READERS >= 15 + 2 + 3 * ring::PAGES);
constexpr uint32_t tag(uint32_t page) { return 1 + (page / ring::PAGES) % 2; }
#endif

#ifdef NEMO_QUICK_PULL
namespace quick {
// The placement repeats every 80 or 240 pages. Restore the
// six-page request rotation as well in 240 pages. The source route
// remains a full NoC address for the reader's configured network.
constexpr uint32_t START = 20 * 1024;
constexpr uint32_t PERIOD = 240;
constexpr uint32_t WIDTH = 3;
constexpr uint32_t MINIMUM = 4 * PERIOD;
static_assert(ring::PAGES == 6 && READERS == 16 && SLOTS == 5);
static_assert(PERIOD % (READERS * SLOTS) == 0 && PERIOD % ring::PAGES == 0);
static_assert(PERIOD % (READERS * CAPACITY) == 0 && PERIOD % ring::PAGES == 0);
static_assert(ring::SUFFIX + (TOKENS / ring::BLOCK + 4) * 4 <= START);
static_assert(START + PERIOD * WIDTH * sizeof(uint32_t) <= OFFSET);
static_assert(PAGE <= NOC_MAX_BURST_SIZE);
#if defined(RELAY_PREFETCH) || defined(RELAY_PILOT)
#error "Quick pull needs the untagged six-page stream starting at zero"
#endif

inline auto table() { return words(get_read_ptr(SUMS) + START); }

// NCRISC is the sole writer and reader of these 2880 bytes between
// suffix save and final ring consumption. No new mailbox or address.
inline void prepare(uint32_t id) {
    auto p = table();
    for (uint32_t first = 0; first < PERIOD; first += ring::PAGES) {
        uint32_t offset = id / SHARDS % ring::PAGES;
#pragma GCC unroll 1
        for (uint32_t j = 0; j < ring::PAGES; ++j) {
            const auto page = first + offset;
            const auto xy = get_arg_val<uint32_t>(9 + (page % READERS) * SHARDS + id % SHARDS);
            const auto src = get_noc_addr(xy >> 16, xy & 65535, staging(page / READERS));
            p[0] = static_cast<uint32_t>(src);
            p[1] = static_cast<uint32_t>(src >> 32);
            p[2] = offset * PAGE;
            p += WIDTH;
            if (++offset == ring::PAGES) {
                offset = 0;
            }
        }
    }
}

inline void read(uint32_t first, uint32_t dst) {
    const auto p = table() + (first % PERIOD) * WIDTH;
#pragma GCC unroll 6
    for (uint32_t j = 0; j < ring::PAGES; ++j) {
        const uint64_t lo = p[WIDTH * j];
        const uint64_t hi = p[WIDTH * j + 1];
        const uint32_t target = dst + p[WIDTH * j + 2];
        noc_async_read_one_packet((hi << 32) | lo, target, PAGE);
    }
}
}  // namespace quick
#endif

inline void fetch(uint32_t id, uint32_t first, uint32_t n, uint32_t pending = 0, [[maybe_unused]] uint32_t total = 0) {
    const auto block = (first + n - 1) / READERS;
    cb_reserve_back(RING_INPUT, 4 * (pending + n));
#ifdef NEMO_QUICK_PULL
    // Precompute only on long streams. Always retain the original
    // request order, barrier, partial-group fallback and credits.
    if (!first && total >= quick::MINIMUM) {
        quick::prepare(id);
    }
#endif
    noc_semaphore_wait_min(words(get_semaphore(ARRIVED)), block + 1);
    auto target = get_write_ptr(RING_INPUT);
#ifdef NEMO_QUICK_PULL
    if (total >= quick::MINIMUM && n == ring::PAGES) {
        quick::read(first, target);
        return;
    }
#endif
#ifdef RELAY_PREFETCH
    // Reserve cumulatively. A nonzero pending count is exactly one
    // earlier full group. Wrap the address, never an individual group.
    if (pending) {
        target += pending * PAGE;
        if (!(first % (ring::DEPTH * ring::PAGES))) {
            target -= ring::DEPTH * ring::PAGES * PAGE;
        }
    }
    noc_async_read_set_trid(tag(first));
#endif
    // Mix the first request across source ports. DMA completion still
    // exposes a contiguous group of tiles to the original score kernel.
    uint32_t offset = id / SHARDS % ring::PAGES;
    if (offset >= n) {
        offset = 0;
    }
    for (uint32_t j = 0; j < n; ++j) {
        const auto page = first + offset;
        const auto xy = get_arg_val<uint32_t>(9 + (page % READERS) * SHARDS + id % SHARDS);
        noc_async_read(get_noc_addr(xy >> 16, xy & 65535, staging(page / READERS)), target + offset * PAGE, PAGE);
        if (++offset == n) {
            offset = 0;
        }
    }
#ifdef RELAY_PREFETCH
    noc_async_read_set_trid(0);
#endif
}

#ifdef NEMO_PILOT_BURST
// Exact pilot rows already common to all 16 readers. Pack two groups
// per ARRIVED block into a private 16-page ring. All pages belonging
// to one block reside at the same byte offset on different peers.
namespace burst {
constexpr uint32_t GROUP = 8;
static_assert(GROUP * 2 == READERS && SLOTS == 5 && PAGE <= NOC_MAX_BURST_SIZE);
static_assert(2 * GROUP * PAGE == 64 * 2048 && TOKENS == EPOCH);
static_assert((8192 - TOKENS) % (32 * READERS) == 0 && SAMPLE_THRESHOLD == 4);
static_assert((8192 - TOKENS) % (32 * INTERVAL) == 0 && SAMPLE_THRESHOLD == 4);

template <class Fetch, class Credit>
inline void feed(uint32_t id, SharedStream stream, uint32_t k, bool publish, Fetch& fetch, Credit& acknowledge) {
    const auto offset = k - stream.sample;
    if (offset >= stream.width) {
        // No common span, or one of the private origin and end pages.
        if (!publish) {
            cb_reserve_back(IK_RM, 4);
            fetch(k, get_write_ptr(IK_RM));
        } else {
            noc_async_read_barrier();
            cb_push_back(IK_RM, 4);
        }
        return;
    }
    const auto first = offset / 32;
    if (first % GROUP) {
        return;
    }
    const auto block = first / READERS;
    if (publish) {
        noc_async_read_barrier();
        cb_push_back(PILOT_RING, GROUP * 4);
        if ((first + GROUP) % INTERVAL == 0) {
            acknowledge(credit(block));
        }
        return;
    }
    cb_reserve_back(PILOT_RING, GROUP * 4);
    noc_semaphore_wait_min(words(get_semaphore(ARRIVED)), block + 1);
    const auto dst = get_write_ptr(PILOT_RING);
    const auto src = staging(block);
    for (uint32_t j = 0; j < GROUP; ++j) {
        const auto rel = (j + id / SHARDS) % GROUP;
        const auto xy = get_arg_val<uint32_t>(9 + ((first + rel) % READERS) * SHARDS + id % SHARDS);
        noc_async_read_one_packet(get_noc_addr(xy >> 16, xy & 65535, src), dst + rel * PAGE, PAGE);
    }
}
}  // namespace burst
#endif

#ifdef RELAY_PILOT
// The pilot cannot use RING_INPUT. Its private endpoints and the
// initial scan still need the original page table. Read the already
// tiled page into the regular IK_RM queue, which has a two-page lead.
inline void sample(uint32_t id, uint32_t offset, uint32_t dst) {
    const auto page = offset / 32;
    const auto block = page / READERS;
    if (!(page % READERS)) {
        noc_semaphore_wait_min(words(get_semaphore(ARRIVED)), block + 1);
    }
    const auto xy = get_arg_val<uint32_t>(9 + (page % READERS) * SHARDS + id % SHARDS);
    noc_async_read(get_noc_addr(xy >> 16, xy & 65535, staging(block)), dst, PAGE);
}
#endif

template <class Credit>
inline void issue(uint32_t id, uint32_t delta, uint32_t total, Credit acknowledge, uint32_t first_page = 0) {
#ifdef RELAY_PREFETCH
    // At the third page of group g, the two-page lookahead has
    // consumed all scores through g-1, so g+2 can reuse its slot.
    // Group g+1 was already requested and has not been published.
    if (delta % ring::KEYS == 64) {
        const auto first = (delta - 64) / 32 + 2 * ring::PAGES;
        if (first < total) {
            fetch(id, first, ring::page_count(first, total), ring::PAGES);
        }
        return;
    }
#endif
    if (delta % ring::KEYS) {
        return;
    }
    const auto page = delta / 32;
    const auto n = ring::page_count(page, total);
    if (page == first_page) {
#ifdef RELAY_PREFETCH
        reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
#endif
#if defined(NEMO_PILOT_BURST) && defined(NEMO_QUICK_PULL)
        if (first_page && total >= quick::MINIMUM) {
            quick::prepare(id);
        }
#endif
        fetch(id, first_page, n, 0, total);
    }
#ifdef RELAY_PREFETCH
    noc_async_read_barrier_with_trid(tag(page));
#else
    noc_async_read_barrier();
#endif
    cb_push_back(RING_INPUT, 4 * n);
    const auto next = page + n;
    const auto epoch = page / INTERVAL;
    if (next / INTERVAL != epoch || next == total) {
        acknowledge(credit(epoch * BLOCKS_PER_CREDIT));
    }
    if (next == total) {
        // A final read straddling a credit boundary retires both.
        if ((next - 1) / INTERVAL != epoch) {
            acknowledge(credit((epoch + 1) * BLOCKS_PER_CREDIT));
        }
    }
#ifdef RELAY_PREFETCH
    // Bootstrap the second group. All later requests use the third
    // page branch above, and all acknowledgements follow publication.
    else if (!page) {
#else
    else {
#endif
        fetch(id, next, ring::page_count(next, total), 0, total);
    }
}

inline void finish(uint32_t pages) { noc_semaphore_wait_min(words(get_semaphore(ARRIVED)), blocks(pages) + 1); }

}  // namespace pf::relay

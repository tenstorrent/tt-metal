// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "io.hpp"
#ifdef FLOW_RING
#include "striped_reader.hpp"
#endif
#ifdef SCAN_EVENTS
#include "ckernel.h"
#include "ckernel_defs.h"
#endif

namespace pf::ring {
// The receiver uses the page table allocation as a circular input to
// TRISC. Each slot holds two or three pairs of 32-key BF16 pages.
static_assert(RING_PAIRS == 2 || RING_PAIRS == 3);
constexpr uint32_t DEPTH = RING_PAIRS == 3 ? 3 : 5;
constexpr uint32_t KEYS = 64 * RING_PAIRS, BYTES = PAIR_BYTES * RING_PAIRS;
constexpr uint32_t BLOCK = get_compile_time_arg_val(5);
constexpr uint32_t SUFFIX = 16384;
static_assert(DEPTH * BYTES >= TABLE_BYTES + 8192);
static_assert(SHARDS == 6 && READERS == 16 && BLOCK % 32 == 0 && TOKENS == 512);
static_assert(ARRIVED - DEPTH > METADATA_READY);
#ifdef WINDOW_STREAM
// At one checkpoint on a rank the 16 query groups span 15 pages.
// The largest boundary slope of shards 0..4 is 101/144, so starts
// differ by at most ceil(15*101/144) = 11 pages. Before requesting
// its next group a reader can owe two page retirements. Even after
// rounding a credit down to a group, all readers can reach the same
// logical cutoff without waiting for a later retirement. The striped
// shard has 224 pages of slack and uses separate credits.
static_assert((DEPTH - 1) * (KEYS / 32) + 1 >= 11 + 2);
#endif
constexpr uint32_t arrival([[maybe_unused]] uint32_t group) {
#ifdef DUAL_RING
    // Slots 8..12 on each reader are private to the scan. Its
    // acknowledgement counters live on the separate loader core.
    return ARRIVED - (group & 1u);
#else
    return ARRIVED;
#endif
}
constexpr uint32_t ack(uint32_t group) { return ARRIVED - DEPTH + group % DEPTH; }

#ifdef SCAN_EVENTS
constexpr uint32_t PROFILE_OFFSET = SCAN_EVENTS + 24 * 4;
inline uint32_t now() { return *reinterpret_cast<volatile uint32_t tt_reg_ptr*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
#endif

template <typename Send>
inline void publish(uint32_t pairs, Send send) {
    const auto target = get_write_ptr(TEMP);
    const auto signal = get_semaphore(ARRIVED);
#ifdef SCAN_EVENTS
    const auto debug = words(get_write_ptr(INFO) + PROFILE_OFFSET);
    uint32_t tiles = 0, credits = 0, payload = 0, signals = 0;
#endif
    for (uint32_t first = 0; first < pairs; first += RING_PAIRS) {
        const auto n = pairs - first < RING_PAIRS ? pairs - first : RING_PAIRS;
        const auto group = first / RING_PAIRS;
#ifdef SCAN_EVENTS
        const auto start = now();
#endif
        // The source stores 24 pairs. Every full group is contiguous,
        // including the last group before wrap. Only the final group
        // of the entire dispatch may have fewer than RING_PAIRS pairs.
        cb_wait_front(SOURCE_TILES, 8 * n);
#ifdef SCAN_EVENTS
        const auto ready = now();
#endif
        if (group >= DEPTH) {
            noc_semaphore_wait(words(get_semaphore(ack(group))), group / DEPTH * READERS);
        }
#ifdef SCAN_EVENTS
        const auto released = now();
#endif
        send(get_read_ptr(SOURCE_TILES), target + group % DEPTH * BYTES, false, n * PAIR_BYTES);
        noc_async_write_barrier();
        cb_pop_front(SOURCE_TILES, 8 * n);
#ifdef SCAN_EVENTS
        const auto posted = now();
        tiles += ready - start;
        credits += released - ready;
        payload += posted - released;
        if (first + n == pairs) {
            debug[0] = group + 1;
            debug[1] = tiles;
            debug[2] = credits;
            debug[3] = payload;
            debug[4] = signals;  // Excludes this last ready signal.
            debug[5] = 0;
            debug[6] = 0;
            debug[7] = 0;
        }
#endif
        noc_semaphore_set(words(signal), group + 1);
        send(signal, signal, true, 4);
#ifdef FLOW_RING
        // The next payload barrier also drains this nonposted signal.
        // The semaphore source is separate from both payload slots
        // and remains untouched until after that barrier.
        if (first + n == pairs) {
            noc_async_write_barrier();
        }
#else
        noc_async_write_barrier();
#endif
#ifdef SCAN_EVENTS
        signals += now() - posted;
#endif
    }
    // The reader releases this reference only after restoring its
    // original table from this loader, including the final partial slot.
    noc_semaphore_wait(words(get_semaphore(REGISTER)), 2 * READERS);
}

#if defined(NEMO_RELAY_WORKSPACE) && defined(NEMO_SCORE_AHEAD)
// SUMS holds 32 short LOGITS pages. OUT is idle until attention,
// except for one four-tile IQ at its base. The suffix table fits
// immediately above IQ even with a block crossing at each end.
static_assert(NEMO_SCORE_AHEAD == 24 && NEMO_RELAY_DEPTH == 3);
static_assert(8192 + 4 * (TOKENS / 32 + 2) <= 8 * 2048);
inline auto suffix() { return words(get_read_ptr(OUT) + 8192); }
#else
// IQ occupies the first 8 KiB of SUMS. On any ring reader,
// the unused space above IQ holds addresses for the ragged suffix.
// Any shift of the endpoint is bounded by TOKENS plus pair rounding.
inline auto suffix() { return words(get_read_ptr(SUMS) + SUFFIX); }
#endif
inline void save_suffix(uint32_t pt, uint32_t end_shared, uint32_t hi) {
    const auto dst = suffix();
    const auto src = words(pt);
    for (uint32_t i = end_shared / BLOCK; i < (hi + BLOCK - 1) / BLOCK; ++i) {
        dst[i - end_shared / BLOCK] = src[i];
    }
}

template <typename Credit>
inline void enter(uint32_t pt, uint32_t end_shared, uint32_t hi, Credit credit) {
    save_suffix(pt, end_shared, hi);
    credit(REGISTER);
}

#ifdef FLOW_RING
// One complete group at a time. On ordinary shards, the multicast
// has written the next contiguous span. The last shard has no merge
// or attention rows. It can use the same TEMP range as a DMA ring
// once both the pilot and all private prefix reads have drained.
// Its only remaining table accesses use the saved suffix.
static_assert(ALL_HEADS && OWNER_SHARDS < SHARDS && TOKENS == EPOCH);
constexpr uint32_t PAGES = KEYS / 32;
static_assert(DEPTH * PAGES >= 2 * PAGES + 2 && stripe::SLOT > PAGES);
constexpr uint32_t page_count(uint32_t page, uint32_t total) { return total - page < PAGES ? total - page : PAGES; }
inline void fetch_group(uint32_t page, uint32_t n) {
    cb_reserve_back(RING_INPUT, 4 * n);
    const auto dst = get_write_ptr(RING_INPUT);
    for (uint32_t j = 0; j < n; ++j) {
        stripe::fetch(page + j, dst + j * stripe::PAGE);
    }
}

inline void issue_group(uint32_t delta, uint32_t total, bool striped) {
    if (delta % KEYS) {
        return;
    }
    const auto page = delta / 32;
    const auto n = page_count(page, total);
    if (!striped) {
        cb_reserve_back(RING_INPUT, 4 * n);
        const auto group = page / PAGES;
        noc_semaphore_wait_min(words(get_semaphore(arrival(group))), group + 1);
        cb_push_back(RING_INPUT, 4 * n);
        return;
    }
    // Make one group available and issue the next. Release each
    // per-port group after the local reads complete. A transfer may
    // cross a stripe boundary but cannot cross two.
    if (!page) {
        fetch_group(0, n);
    }
    noc_async_read_barrier();
    cb_push_back(RING_INPUT, 4 * n);
    for (uint32_t j = 0; j < n; ++j) {
        stripe::leave(page + j, total);
    }
    if (page + n < total) {
        fetch_group(page + n, page_count(page + n, total));
    }
}
#else
inline void issue(uint32_t delta) {
    if (!(delta % KEYS)) {
        noc_semaphore_wait_min(words(get_semaphore(ARRIVED)), delta / KEYS + 1);
    }
    // The loader has already written all four tiles at the next CB
    // pointer. We still publish one page per score to preserve ordering.
    cb_push_back(RING_INPUT, 4);
}
#endif

template <typename Credit>
inline void retire(uint32_t delta, uint32_t length, Credit credit) {
    // Called after the final score of the group has been packed. Every
    // read of the group's inputs is complete before the next generation.
    if ((delta + 32) % KEYS == 0 && delta / KEYS * KEYS + DEPTH * KEYS < length) {
        credit(ack(delta / KEYS));
    }
}

template <typename Credit>
inline void restore(uint32_t loader, uint32_t pt, uint32_t needed, Credit credit) {
    // The matching prefix of all descriptors gives TEMP and INFO the
    // same address on readers and loaders. No late writes to the ring
    // are possible once all SECOND_LOGITS pages have been consumed.
    auto remote = [&](uint32_t addr) { return get_noc_addr(loader >> 16, loader & 65535, addr); };
#ifdef SCAN_EVENTS
    const auto start = now();
    const auto buffer = get_read_ptr(INFO) + PROFILE_OFFSET;
    noc_async_read(remote(buffer), buffer, 32);
#ifdef DUAL_RING
    // Keep the four ordinary profile records live at 1536..1791.
    const auto odd = get_read_ptr(INFO) + SCAN_EVENTS + 256;
    noc_async_read(remote(odd), odd, 32);
#endif
#endif
    noc_async_read(remote(pt), pt, needed < TABLE_BYTES ? needed : TABLE_BYTES);
    noc_async_read_barrier();
    invalidate_l1_cache();
    credit(REGISTER);
#ifdef SCAN_EVENTS
    words(buffer)[5] = now() - start;
#ifdef DUAL_RING
    if (words(buffer)[0] > 1) {
        // Report the busier sender, since the two lanes overlap.
        uint32_t a = 0, b = 0;
        for (uint32_t j = 1; j <= 4; ++j) {
            a += words(buffer)[j];
            b += words(odd)[j];
        }
        if (b > a) {
            for (uint32_t j = 1; j <= 4; ++j) {
                words(buffer)[j] = words(odd)[j];
            }
        }
    }
#endif
#endif
}
}  // namespace pf::ring

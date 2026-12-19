// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "resident_four.hpp"

namespace pf::resident_four {
inline uint64_t address(uint32_t id, uint32_t dst) {
    const auto xy = get_arg_val<uint32_t>(9 + id);
    return get_noc_addr(xy >> 16, xy & 65535, dst);
}
inline uint32_t box(uint32_t g) {
    const auto b = g % SLOTS;
    return b == 4 ? get_read_ptr(Q_RM) : get_read_ptr(TEMP) + TILE * (BOX_BASE + (b == 3 ? BANK : b * PAGES));
}
inline uint32_t signal(uint32_t g) {
    const auto b = g % SLOTS;
    return get_semaphore(b < 3 ? b + 8 : b + 10);
}
inline void notify(uint32_t id, uint32_t dst) {
    for (uint32_t i = 0; i < LANES; ++i) {
        noc_semaphore_inc(address(peer(id, target(id, i)), dst), 1);
    }
    noc_async_atomic_barrier();
}

// Each transfer is independent of the local candidate and histogram
// buffers. Start one bounded piece of counting before the DMA barrier.
// The checkpoint is in one of the last two groups (at most three pages
// of origin skew). All pulls and publications precede both receives.
template <uint32_t Input>
inline auto during_transfer(
    [[maybe_unused]] const Plan& p,
    [[maybe_unused]] uint32_t phase,
    [[maybe_unused]] const uint32_t* sizes,
    [[maybe_unused]] Counters& perf) {
#ifdef NEMO_RESIDENT_BINS
    static_assert(READ_LEAD >= 1 && WRITE_LEAD >= 1);
    const auto checkpoint = phase + 1 < p.phases() ? Plan::cut(phase + 1) : 0;
    return [checkpoint, sizes, &perf]() {
        if (checkpoint) {
            idle_bins::advance<Input>(checkpoint, sizes, perf.bins);
        }
    };
#else
    return []() {};
#endif
}

// Every group publication must precede every response reader's reuse.
// BRISC sends g only after all peers sent g-2. A peer sending g-2
// already consumed g-4 on BRISC, and its NCRISC consumed g-5 before
// publishing the two keys for g-2. Therefore the five-slot destination
// is free even if the two halves of selection progress at different rates.
template <class Pending>
inline void publish(const Plan& p, uint32_t g, const Pending& pending) {
    const auto dst = box(g) + lane(p.id) * PAIR;
    // First two packets can leave while PACK is filling the second two.
    for (uint32_t base = 0; base < LANES; base += 2) {
        cb_wait_front(PACKETS, 2 * (base + 2));
        for (uint32_t j = base; j < base + 2; ++j) {
            const auto q = target(p.id, j);
            noc_async_write(get_read_ptr(PACKETS) + j * PAIR, address(peer(p.id, q), dst), PAIR);
        }
    }
    pending();
    noc_async_write_barrier();
    cb_pop_front(PACKETS, PAGES);
    notify(p.id, signal(g));
}

#ifdef NEMO_RESIDENT_INPUT
// The common phase vote includes both local score consumers. The first
// vote follows the private reads. Subsequent ones follow the complete
// cutoff and both halves of the next metadata tile on every peer.
inline void prepare(const Plan& p, uint32_t phase) {
    if (!phase) {
        // The optional pilot pool has drained all fifteen increments.
        noc_semaphore_set(words(get_semaphore(8)), 0);
        noc_semaphore_set(words(get_semaphore(9)), 0);
    }
    notify(p.id, get_semaphore(GATE));
    noc_semaphore_wait_min(words(get_semaphore(GATE)), (phase + 1) * 2 * LANES);
    cb_reserve_back(RING_INPUT, 2 * BANK);
    const auto base = get_write_ptr(RING_INPUT);
    for (uint32_t j = 0; j < LANES; ++j) {
        const auto q = target(p.id, j);
        const auto worker = peer(p.id, q);
        if (!phase) {
            noc_async_read(address(worker, get_read_ptr(IQ)), base + 4 * TILE * q, 4 * TILE);
        }
        const auto src = get_read_ptr(key_filter::FIRST) + TILE * (phase & 1);
        noc_async_read(address(worker, src), base + TILE * (masks(phase) + q), TILE);
    }
    noc_async_read_barrier();
    cb_push_back(RING_INPUT, 2 * BANK);
}

template <class Credit, class Pending>
inline void pull(const Plan& p, uint32_t g, Credit& credit, const Pending& pending) {
    const auto page = p.page(g);
    const auto block = page / READERS;
    cb_reserve_back(KEY, BANK);
    noc_semaphore_wait_min(words(get_semaphore(ARRIVED)), block + 1);
    const auto dst = get_write_ptr(KEY) + KEY_BASE * TILE;
    for (uint32_t j = 0; j < 2; ++j) {
        const auto src = (page % READERS + j) * SHARDS + p.id % SHARDS;
        noc_async_read(address(src, relay::staging(block)), dst + j * relay::PAGE, relay::PAGE);
    }
    pending();
    noc_async_read_barrier();
    cb_push_back(KEY, BANK);
    if ((g + 1) * PAGES % relay::INTERVAL == 0 || g + 1 == p.rounds()) {
        credit(relay::credit(block));
    }
}
#endif

struct ScanCost {
    uint32_t issue = 0, stall = 0, consume = 0, cutoff = 0;
};

template <uint32_t Half>
inline void receive(
    const Plan& p,
    uint32_t g,
    uint32_t first,
    uint32_t end,
    uint32_t* sizes,
    uint32_t* threshold,
    Counters& perf,
    ScanCost& cost) {
    const auto wait = stamp();
    noc_semaphore_wait(words(signal(g)), (g / SLOTS + 1) * LANES);
    invalidate_l1_cache();
    const auto began = stamp();
    cost.stall += began - wait;
    const auto hist = get_read_ptr(CUTOFF) + 65536 * Half;
    const auto base = Half ? hist + 65536 : get_read_ptr(SORT);
    const auto first_page = p.first(g);
    const auto n = p.hi - first_page < KEYS ? (p.hi - first_page) / 32 : PAGES;
    const auto start = first_page - p.origin(lane(p.id));
    const auto inbox = box(g);
#ifdef NEMO_RESIDENT_APPEND
    static_assert(PAGES == 8 && TILE == 2048 && KEYS == 256);
    // The last page begins after at most 224 new hits per row.
    // 3808 + 224 = 4032, still in the ordinary non-compacting path.
    // Keep every 2048-key boundary and the terminal page on that path's
    // original caller, even if no mask bit is set.
    constexpr uint32_t limit = 4096 - KEYS - 32;
    if (n == PAGES && start + KEYS < end && (start & 2047u) + KEYS < 2048 && sizes[0] <= limit && sizes[1] <= limit &&
        sizes[2] <= limit && sizes[3] <= limit) {
        mask_pairs::full_group<Half>(inbox, start, base, sizes, threshold);
        cost.consume += stamp() - began;
        return;
    }
#endif
    for (uint32_t j = 0; j < n; ++j) {
        const auto k = start + j * 32;
        const auto tile = inbox + TILE * j;
        if (k + 32 == end) {
            // A shard ending at shared_hi must still perform the final
            // ordered selection, even with no set bits on its last page.
            for (uint32_t r = 0; r < 4; ++r) {
                consume(
                    4 * Half + r,
                    k,
                    first,
                    end,
                    base + r * 32768,
                    hist + (r + 1) * 8192,
                    hist,
                    hist + 40960,
                    tile,
                    sizes[r],
                    threshold[r],
                    perf);
            }
        } else {
            mask_pairs::page<Half>(tile, k, first, end, base, hist, sizes, threshold, perf);
        }
        if (!((k + 32) & 2047u)) {
            const auto at = stamp();
            const auto total = p.start + group_start(0, p.id) + (p.rank + 1) * QUERIES;
#ifdef NEMO_RESIDENT_BINS
            share_cutoff<Half>(p.id, k + 32, total, QUERIES, sizes, threshold, &perf.bins);
#else
            share_cutoff<Half>(p.id, k + 32, total, QUERIES, sizes, threshold);
#endif
            cost.cutoff += stamp() - at;
        }
    }
    cost.consume += stamp() - began;
}

#ifdef NEMO_RESIDENT_INPUT
template <class Credit>
inline ScanCost read(
    const Plan& p, uint32_t first, uint32_t end, uint32_t* sizes, uint32_t* threshold, Counters& perf, Credit credit) {
    ScanCost cost;
    uint32_t begin = 0;
    for (uint32_t phase = 0; phase < p.phases(); ++phase) {
        const auto before = stamp();
        prepare(p, phase);
        cost.issue += stamp() - before;
        const auto stop = p.limit(phase);
        const auto pending = during_transfer<SECOND_LOGITS>(p, phase, sizes, perf);
        for (uint32_t g = begin; g < stop + READ_LEAD; ++g) {
            if (g < stop) {
                const auto issue = stamp();
                pull(p, g, credit, pending);
                cost.issue += stamp() - issue;
            }
            if (g >= begin + READ_LEAD) {
                receive<1>(p, g - READ_LEAD, first, end, sizes, threshold, perf, cost);
            }
        }
        begin = stop;
    }
    // No key or packet slot may be reused for a private suffix until
    // the local BRISC has consumed the last packet.
    const auto finish = stamp();
    noc_semaphore_wait(words(get_semaphore(GATE)), 2 * p.phases() * LANES + 1);
    cost.stall += stamp() - finish;
    cost.consume -= cost.cutoff;
    return cost;
}
#else
inline void write(const Plan& p, uint32_t first, uint32_t end, uint32_t* sizes, uint32_t* threshold, Counters& perf) {
    ScanCost cost;
    uint32_t begin = 0;
    for (uint32_t phase = 0; phase < p.phases(); ++phase) {
        notify(p.id, get_semaphore(GATE));
        const auto stop = p.limit(phase);
        const auto pending = during_transfer<LOGITS>(p, phase, sizes, perf);
        for (uint32_t g = begin; g < stop + WRITE_LEAD; ++g) {
            if (g < stop) {
                publish(p, g, pending);
            }
            if (g >= begin + WRITE_LEAD) {
                receive<0>(p, g - WRITE_LEAD, first, end, sizes, threshold, perf, cost);
            }
        }
        begin = stop;
    }
    noc_semaphore_inc(address(p.id, get_semaphore(GATE)), 1);
    noc_async_atomic_barrier();
}
#endif
}  // namespace pf::resident_four

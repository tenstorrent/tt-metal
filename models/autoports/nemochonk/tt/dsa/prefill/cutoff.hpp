// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "selection.hpp"
#ifdef PILOT_CARRY
#include "pilot_carry.hpp"
#endif

namespace pf {
#ifdef FINE_CUTOFF
// Sign plus 32 exponents and five mantissa bits per exponent. Saturate
// each sign's tails but keep the low edge conservative for every bucket.
inline uint32_t cutoff_anchor(uint32_t sign) { return sign ? 11872 : 3488; }
inline uint32_t cutoff_bin(uint32_t key) {
    const auto sign = key >> 31;
    const auto high = key >> 18;
    const auto low = cutoff_anchor(sign);
    return (sign << 10) + (high < low ? 0 : high - low > 1023 ? 1023 : high - low);
}
inline uint32_t cutoff_edge(uint32_t bin) {
    const auto digit = bin & 1023;
    const auto sign = bin >> 10;
    return digit ? (cutoff_anchor(sign) + digit) << 18 : sign << 31;
}
#endif
#ifdef GLOBAL_CUTOFF
#ifdef FAST_CUTOFF
// Each 8 KiB row holds a fine histogram with 16-bit counts and
// 32 coarse totals. The last 32 KiB of the scratch is the inbox.
constexpr uint32_t FINE_BYTES = 4096;
constexpr uint32_t SUMMARY_BYTES = 128;
static_assert(CHUNK + TOP == 8192);
inline auto narrow_counts(uint32_t addr) { return reinterpret_cast<volatile tt_l1_ptr uint16_t*>(words(addr)); }
template <bool Split>
inline void histogram_summary(uint32_t row) {
    for (uint32_t group = 0; group < 32; ++group) {
        uint32_t a = 0, b = 0;
        // Even the largest pilot has <=24576 scores for the entire
        // row. Adjacent halfwords can be added without a carry.
#pragma GCC unroll 8
        for (uint32_t i = 0; i < 32; i += 2) {
            const auto address = row + (group * 32 + i) * 4;
            auto x = words(address)[0], y = words(address)[1];
            if constexpr (Split) {
                x += words(address + FINE_BYTES)[0];
                y += words(address + FINE_BYTES)[1];
                words(address)[0] = x;
                words(address)[1] = y;
            }
            a += x;
            b += y;
        }
        // Summary overlaps the upper histogram. All columns touched
        // here have been consumed by the end of the first group.
        const auto sum = a + b;
        words(row + FINE_BYTES)[group] = (sum & 65535) + (sum >> 16);
    }
}
inline void packed_histogram(uint32_t row, uint32_t input, uint32_t n) {
    const auto keys = words(input);
    auto counts = narrow_counts(row);
    for (uint32_t j = 0; j < FINE_BYTES / 4; j += 16) {
#pragma GCC unroll 16
        for (uint32_t i = 0; i < 16; ++i) {
            words(row)[j + i] = 0;
        }
    }
    // The tails saturate in their original buckets. Consecutive
    // keys can collide, so keep every increment ordered.
    auto add_key = [&](uint32_t key) {
        const auto sign = key >> 31;
        const auto value = (key >> 18) - cutoff_anchor(sign);
        const auto bin = (sign << 10) + (__builtin_expect(value < 1024, 1) ? value : (value >> 31 ? 0 : 1023));
        counts[bin] = counts[bin] + 1;
    };
    uint32_t j = 0;
    for (; j + 3 < n; j += 4) {
        const auto a = keys[j], b = keys[j + 1], c = keys[j + 2], d = keys[j + 3];
        add_key(a);
        add_key(b);
        add_key(c);
        add_key(d);
    }
    for (; j < n; ++j) {
        add_key(keys[j]);
    }
    histogram_summary<false>(row);
}

#ifdef NEMO_IDLE_BINS
#include "idle_bins.hpp"
#endif
#if defined(LANE_CUTOFF) || defined(NEMO_BAND_CUTOFF)
#include "lane_histogram.hpp"
#endif
#ifdef NEMO_BAND_CUTOFF
#include "band_cutoff.hpp"
#endif

template <uint32_t Half, bool Pilot, typename Peer>
inline uint32_t packed_quantile(uint32_t hist, uint32_t shard, Peer peer, [[maybe_unused]] uint32_t disjoint) {
    uint32_t width = SUMMARY_BYTES;
    const auto inbox = hist + 32768;
    auto fetch = [&](uint32_t offset) {
        for (uint32_t j = 0; j < SHARDS; ++j) {
            noc_async_read(peer(j, hist + shard * 8192 + offset), inbox + width * j, width);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
    };
    fetch(FINE_BYTES);
#ifdef PILOT_CARRY
    static_assert(carry::step == SUMMARY_BYTES);
    const auto saved = get_read_ptr(MASK) + Half * 1024;
    if constexpr (Pilot) {
        carry::save<false>(saved, inbox, width);
    } else if (disjoint) {
        carry::restore<false>(saved, inbox, disjoint);
    }
#endif
    uint32_t seen[SHARDS] = {};
    auto crosses = [&](uint32_t column, bool fine) {
        uint32_t next[SHARDS];
        uint32_t total = 0;
#pragma GCC unroll 6
        for (uint32_t j = 0; j < SHARDS; ++j) {
            const auto local = inbox + j * width;
            const auto count = fine ? narrow_counts(local)[column] : words(local)[column];
            const auto n = seen[j] + count;
            next[j] = n < TOP ? n : TOP;
            total += next[j];
        }
        if (total >= TOP + 96 && (!Pilot || next[0] >= 96)) {
            return true;
        }
#pragma GCC unroll 6
        for (uint32_t j = 0; j < SHARDS; ++j) {
            seen[j] = next[j];
        }
        return false;
    };
    uint32_t group = 31;
    while (group && !crosses(group, false)) {
        --group;
    }
#ifdef PILOT_CARRY
    if constexpr (Pilot) {
        // Save the crossing group and up to two finer groups above it.
        width *= group + carry::groups <= 32 ? carry::groups : 32 - group;
    }
#endif
    fetch(group * SUMMARY_BYTES);
#ifdef PILOT_CARRY
    const auto fine = saved + 4 * carry::fine_offset;
    if constexpr (Pilot) {
        words(saved)[carry::group_word] = group;
        carry::save<true>(fine, inbox, width);
    } else if (disjoint) {
        const auto offset = group - words(saved)[carry::group_word];
        // Unrecorded groups use just the live entries within the group.
        // Reaching digit zero then uses the conservative coarse edge.
        if (offset < carry::groups) {
            carry::restore<true>(fine + 256 * offset, inbox, disjoint);
        }
    }
#endif
    uint32_t digit = 63;
    while (digit && !crosses(digit, true)) {
        --digit;
    }
    return group * 64 + digit;
}
#endif
// Four 8 KiB histograms and six 4 KiB half-histograms fit in each
// processor's 64 KiB CUTOFF scratch. During this exchange the keys and
// their position lists remain live elsewhere, unchanged and in order.
template <uint32_t Half, bool Pilot = false>
inline void global_cutoff(
    uint32_t id,
    uint32_t round,
    uint32_t hist,
    uint32_t base,
    uint32_t inbox_addr,
    uint32_t* sizes,
    [[maybe_unused]] uint32_t disjoint = 0,
#ifdef NEMO_IDLE_BINS
    [[maybe_unused]] BinProgress* progress = nullptr,
#endif
    [[maybe_unused]] bool defer = false) {
    static_assert(SHARDS == 6 && TOP == 2048);
    const auto shard = id % SHARDS;
    auto peer = [&](uint32_t j, uint32_t addr) {
        const auto xy = get_arg_val<uint32_t>(9 + id - shard + j);
        return get_noc_addr(xy >> 16, xy & 65535, addr);
    };
#ifdef FIFTH_CUTOFF
    constexpr uint32_t bits = 30;
#else
    constexpr uint32_t bits = 24;
#endif
    // Two base-eight digits per round, highest first. Next-phase
    // releases cannot satisfy a missing arrival in a higher digit.
    auto barrier = [&](uint32_t inc) {
        const auto sem = get_semaphore(6 + Half);
        for (uint32_t j = 0; j < SHARDS; ++j) {
            if (j != shard) {
                noc_semaphore_inc(peer(j, sem), inc);
            }
        }
        noc_async_atomic_barrier();
#ifdef DEFER_TAIL
        if (defer) {
            return;
        }
#endif
        noc_semaphore_wait_min(words(sem), (((1u << bits) - inc) / 7) * (SHARDS - 1));
        invalidate_l1_cache();
    };
#ifdef SCAN_EVENTS
    auto events = words(get_read_ptr(INFO) + SCAN_EVENTS + (2 + Half) * 64);
    const auto start = stamp();
#endif
#if defined(LANE_CUTOFF) || defined(NEMO_BAND_CUTOFF)
    if constexpr (!Pilot) {
        clear_cutoff_rows(hist);
    }
#endif
    for (uint32_t r = 0; r < 4; ++r) {
        const auto row = hist + r * 8192;
#ifdef FAST_CUTOFF
#if defined(PILOT_HISTOGRAM) || defined(PILOT_BINS)
        if constexpr (Pilot) {
            histogram_summary<true>(row);
        } else
#endif
        {
#ifdef NEMO_BAND_CUTOFF
            band_histogram(row, base + 32768 * r, sizes[r]);
#elif defined(LANE_CUTOFF)
            lane_histogram(row, base + 32768 * r, sizes[r]);
#elif defined(NEMO_IDLE_BINS)
            idle_bins::finish(row, base + 32768 * r, sizes[r], r, progress);
#else
            packed_histogram(row, base + 32768 * r, sizes[r]);
#endif
        }
#else
        const auto keys = words(base + r * 32768);
        clear(row);
        auto counts = words(row);
        for (uint32_t i = 0; i < sizes[r]; ++i) {
            const auto bin = cutoff_bin(keys[i]);
            counts[bin] = counts[bin] + 1;
        }
#endif
    }
    const auto inc = 1u << (bits - 6 * round);
#ifdef SCAN_EVENTS
    const auto built = stamp();
#endif
#ifdef DEFER_TAIL
    if (defer) {
        // Shard five publishes histograms but never reads its peers'
        // counts. Post its arrival and release together. As before,
        // all later digits sum to less than one missing earlier vote.
        barrier(inc * 9);
#ifdef SCAN_EVENTS
        events[4 * (round - 1)] = built - start;
        events[4 * (round - 1) + 1] = stamp() - built;
#endif
        return;
    }
#endif
    barrier(inc * 8);
#ifdef SCAN_EVENTS
    const auto arrived = stamp();
#endif
    if (shard < 4) {
#ifdef FAST_CUTOFF
        const auto bucket = packed_quantile<Half, Pilot>(hist, shard, peer, disjoint);
#else
        const auto incoming = hist + 32768;
        auto fetch = [&](uint32_t offset) {
            for (uint32_t j = 0; j < SHARDS; ++j) {
                const auto row = hist + shard * 8192 + offset;
                noc_async_read(peer(j, row), incoming + 4096 * j, 4096);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
        };
        uint32_t seen[SHARDS] = {};
        uint32_t bucket = 2047;
        fetch(4096);
        for (; bucket; --bucket) {
            if (bucket == 1023) {
                fetch(0);
            }
            uint32_t eligible = 0;
            const auto counts = words(incoming) + (bucket & 1023);
#pragma GCC unroll 6
            for (uint32_t j = 0; j < SHARDS; ++j) {
                const auto next = seen[j] + counts[j * 1024];
                // A later local top-k can leave only TOP of these keys.
                seen[j] = next < TOP ? next : TOP;
                eligible += seen[j];
            }
            // Retain replacements even if all 96 re-evaluated keys move.
            // The pilot takes block zero from the penultimate shard
            // and five from the last. Clamp the five jointly to TOP:
            // min(TOP, eligible - seen[0]) + seen[0] >= TOP + 96.
            if (eligible >= TOP + 96 && (!Pilot || seen[0] >= 96)) {
                break;
            }
        }
#endif
        const auto packet = inbox_addr + 32 * shard;
        words(packet)[0] = cutoff_edge(bucket);
#ifdef LOCAL_PILOT
        if constexpr (Pilot) {
            const auto saved = get_read_ptr(MASK) + Half * 1024;
            // Keep the entire first radix bucket touching a possible
            // local winner, including all ties. The message is 16 bytes.
            const auto edge = cutoff_edge(carry::local_bucket(saved)) & 0xffe00000u;
            words(packet)[1] = edge ? edge - 1 : 0;
        }
#endif
        for (uint32_t j = 0; j < SHARDS; ++j) {
            if (j != shard) {
                noc_async_write(packet, peer(j, packet), 16);
            }
        }
        noc_async_write_barrier();
    }
    // Both the incoming lists and all six original histograms may be
    // reused only after every reducer has completed its broadcast.
#ifdef SCAN_EVENTS
    const auto reduced = stamp();
#endif
    barrier(inc);
#ifdef SCAN_EVENTS
    const auto released = stamp();
    events[4 * (round - 1)] = built - start;
    events[4 * (round - 1) + 1] = arrived - built;
    events[4 * (round - 1) + 2] = reduced - arrived;
    events[4 * (round - 1) + 3] = released - reduced;
#endif
}
#endif
#ifdef DEFER_TAIL
// The pending histogram occupies the ordinary CUTOFF scratch. Allow
// ordered appends to the four independent candidate lists until even
// the densest continuation could fill one of them. Before compaction,
// stop and apply the original bound to all candidates in place.
struct DeferredBound {
    uint32_t checkpoint = 0, poll = 0;

    template <uint32_t Half>
    inline bool ready(uint32_t round, uint32_t at, uint32_t current, const uint32_t* sizes) {
        constexpr uint32_t bits = 24;
        const auto inc = 1u << (bits - 6 * round);
        const auto target = (((1u << bits) - inc) / 7) * (SHARDS - 1);
        auto sem = words(get_semaphore(6 + Half));
        invalidate_l1_cache();
        if (sem[0] < target) {
            uint32_t largest = 0;
            for (uint32_t r = 0; r < 4; ++r) {
                largest = largest < sizes[r] ? sizes[r] : largest;
            }
            constexpr uint32_t limit = (CHUNK + TOP) / 2 - 32;
            const auto room = largest < limit ? (limit - largest) & ~31u : 0u;
            const auto left = at + DEFER_TAIL - 512 - current;
            const auto span = room < left ? room : left;
            if (span) {
                checkpoint = at;
                poll = current + (span < 1024 ? span : 1024);
                return false;
            }
#ifdef SCAN_EVENTS
            const auto begin = stamp();
#endif
            noc_semaphore_wait_min(sem, target);
#ifdef SCAN_EVENTS
            auto events = words(get_read_ptr(INFO) + SCAN_EVENTS + (2 + Half) * 64);
            auto& cycles = events[4 * (round - 1) + 1];
            cycles = cycles + stamp() - begin;
#endif
        }
        poll = 0;
        invalidate_l1_cache();
#ifdef SCAN_EVENTS
        words(get_read_ptr(INFO) + SCAN_EVENTS)[25 + 3 * Half + round - 2] = current - at;
#endif
        return true;
    }
};
#else
struct DeferredBound;
#endif
// If every shard has at least ceil(TOP/SHARDS) keys in or above a bucket,
// the global top-k can only use that bucket and higher ones. An earlier
// cutoff stays safe as additional keys arrive. Each processor handles
// four rows independently and uses a private monotone counter.
template <uint32_t Half>
inline void share_cutoff(
    uint32_t id,
    uint32_t processed,
    uint32_t total,
    uint32_t rows,
    uint32_t* sizes,
    uint32_t* threshold,
#ifdef NEMO_IDLE_BINS
    [[maybe_unused]] BinProgress* progress = nullptr,
#endif
    [[maybe_unused]] DeferredBound* pending = nullptr) {
#ifdef DEFER_TAIL
    const auto current = processed;
    const auto resume = pending && pending->poll;
    if (resume) {
        if (processed != pending->poll) {
            return;
        }
        processed = pending->checkpoint;
    }
#endif
    static_assert(QUERIES == 8 && (SHARDS == 4 || SHARDS == 6) && SPLIT_INDEX_ROWS && ALL_HEADS);
    if (processed % 2048 || rows != 8 || total <= SHARDS * (processed + 32)) {
        return;
    }
#ifdef SAMPLE_THRESHOLD
    // The first pair of semaphore digits was used by the sample.
    if (processed == TOP && sample_keys(total, rows)) {
        return;
    }
#endif
    const uint32_t round = processed == 2048            ? 1
                           : processed == SECOND_CUTOFF ? 2
                           : processed == THIRD_CUTOFF  ? 3
#ifdef FIFTH_CUTOFF
                           : processed == 65536        ? 4
                           : processed == FINAL_CUTOFF ? 5
#else
                           : processed == FINAL_CUTOFF ? 4
#endif
                                                       : 0;
    if (!round) {
        return;
    }
    const auto hist = get_read_ptr(CUTOFF) + Half * 65536;
    const auto base = Half ? get_read_ptr(CUTOFF) + 131072 : get_read_ptr(SORT);
    // The sender's Q packets use the inbox beyond the final IDs.
    // Until selection finishes, ID slots are free for the small bounds.
#ifdef FIFTH_CUTOFF
    // Four payloads per data mover. Five rounds occupy only 1280
    // bytes, disjoint from the deferred score tiles starting at 2048.
    const auto inbox_addr = get_read_ptr(IDS) + 256 * (round - 1) + 128 * Half;
#else
    const auto inbox_addr = get_read_ptr(IDS) + 512 * (round - 1) + 256 * Half;
#endif
#ifdef GLOBAL_CUTOFF
#ifdef PILOT_CARRY
    const auto disjoint = carry::disjoint(total, processed);
#else
    constexpr uint32_t disjoint = 0;
#endif
#ifdef DEFER_TAIL
    const bool later = pending && id % SHARDS == SHARDS - 1 && defer_bound(total, processed);
    if (!resume) {
        global_cutoff<Half>(id, round, hist, base, inbox_addr, sizes, disjoint, later);
    }
    if (later && !pending->ready<Half>(round, processed, current, sizes)) {
        return;
    }
#elif defined(NEMO_IDLE_BINS)
    if (progress && progress->checkpoint != processed) {
        progress = nullptr;
    }
    global_cutoff<Half>(id, round, hist, base, inbox_addr, sizes, disjoint, progress);
    if (progress) {
        progress->checkpoint = 0;
    }
#else
    global_cutoff<Half>(id, round, hist, base, inbox_addr, sizes, disjoint);
#endif
#else
    const auto own = inbox_addr + 32 * (id % SHARDS);
    for (uint32_t r = 0; r < 4; ++r) {
        const auto keys = words(base + r * 32768);
        clear(hist);
        for (uint32_t i = 0; i < sizes[r]; ++i) {
#ifdef FINE_CUTOFF
            auto& count = words(hist)[cutoff_bin(keys[i])];
            count = count + 1;
#else
            add(hist, keys[i]);
#endif
        }
        uint32_t bucket = 2047, take = (TOP + SHARDS - 1) / SHARDS;
        while (bucket && words(hist)[bucket] < take) {
            take -= words(hist)[bucket];
            --bucket;
        }
#ifdef FINE_CUTOFF
        words(own)[r] = cutoff_edge(bucket);
#else
        words(own)[r] = bucket << 21;
#endif
    }
    auto peer = [&](uint32_t j, uint32_t addr) {
        const auto xy = get_arg_val<uint32_t>(9 + id - id % SHARDS + j);
        return get_noc_addr(xy >> 16, xy & 65535, addr);
    };
    for (uint32_t j = 0; j < SHARDS; ++j) {
        if (j != id % SHARDS) {
            noc_async_write(own, peer(j, own), 16);
        }
    }
    noc_async_write_barrier();
    // One base-eight digit per round, oldest most significant. A fast
    // peer's next update cannot hide a late update from another peer.
    const auto increment = 1u << (12 - 3 * round);
    const auto sem = get_semaphore(6 + Half);
    for (uint32_t j = 0; j < SHARDS; ++j) {
        if (j != id % SHARDS) {
            noc_semaphore_inc(peer(j, sem), increment);
        }
    }
    noc_async_atomic_barrier();
    noc_semaphore_wait_min(words(sem), ((4096u - increment) / 7) * (SHARDS - 1));
    invalidate_l1_cache();
#endif
    for (uint32_t r = 0; r < 4; ++r) {
#ifdef GLOBAL_CUTOFF
        const auto bound = words(inbox_addr + 32 * r)[0];
#else
        uint32_t bound = 0xffffffffu;
        for (uint32_t j = 0; j < SHARDS; ++j) {
            const auto b = words(inbox_addr + 32 * j)[r];
            bound = bound < b ? bound : b;
        }
#endif
        // Keep a margin for the higher-precision cutoff check.
        if (!bound || bound - 8193 <= threshold[r]) {
            continue;
        }
        threshold[r] = bound - 8193;
        auto keys = words(base + r * 32768);
        auto ids = keys + 4096;
        uint32_t kept = 0;
        uint32_t i = 0;
#ifdef FAST_CUTOFF
        auto keep = [&](uint32_t at, uint32_t key) {
            if (key > threshold[r]) {
                keys[kept] = key;
                ids[kept++] = ids[at];
            }
        };
        for (; i + 3 < sizes[r]; i += 4) {
            const auto a = keys[i], b = keys[i + 1], c = keys[i + 2], d = keys[i + 3];
            keep(i, a);
            keep(i + 1, b);
            keep(i + 2, c);
            keep(i + 3, d);
        }
#endif
        for (; i < sizes[r]; ++i) {
            const auto v = keys[i];
            if (v > threshold[r]) {
                keys[kept] = v;
                ids[kept++] = ids[i];
            }
        }
        sizes[r] = kept;
    }
#ifdef KEY_MASKS
    key_filter::send<Half>(total, rows, processed, threshold);
#endif
}
#ifdef ALIGN_CUTOFF
// Only the first 2048 bytes of the two final ID slots are live. Store
// the 14 pages after the cutoff in the remaining 14 KiB. Both processors
// can write at once. Two pages, each split into four-row halves, share a
// 2 KiB region. Keep the two faces 1024 bytes apart as in a score tile.
static_assert(ID_SLOTS == 2 && SHARDS == 6 && CHUNK == 6144);
inline uint32_t saved_tile(uint32_t delta) {
    return get_read_ptr(IDS) + 2048 + (delta / 64) * 2048 + ((delta / 32) & 1) * 512;
}
template <uint32_t Half>
inline bool defer_tile(uint32_t k, CutoffSchedule schedule, uint32_t input) {
    const auto lag = schedule.delay(k);
    const auto delta = k - CutoffSchedule::checkpoint(k);
    if (delta >= lag) {
        return false;
    }
    const auto saved = saved_tile(delta);
    for (uint32_t face = 0; face < 2; ++face) {
        const auto offset = Half * 256 + face * 1024;
        auto dst = words(saved + offset);
        auto src = words(input + offset);
#pragma GCC unroll 8
        for (uint32_t j = 0; j < 64; ++j) {
            dst[j] = src[j];
        }
    }
    return true;
}
template <uint32_t Half>
inline void aligned_cutoff(
    uint32_t id,
    uint32_t processed,
    uint32_t total,
    uint32_t nr,
    uint32_t* sizes,
    uint32_t* threshold,
    CutoffSchedule schedule,
    Counters& perf) {
    const auto lag = schedule.delay(processed);
    const auto checkpoint = CutoffSchedule::checkpoint(processed);
    if (processed != checkpoint + lag) {
        if (processed != checkpoint) {
            share_cutoff<Half>(id, processed, total, nr, sizes, threshold);
        }
        return;
    }
    share_cutoff<Half>(id, checkpoint, total, nr, sizes, threshold);
    // Selection on every deferred page uses all 32 keys, with no
    // causal or final masks this far inside the shard.
    const auto hist = get_read_ptr(CUTOFF) + Half * 65536;
    const auto base = Half ? get_read_ptr(CUTOFF) + 131072 : get_read_ptr(SORT);
    for (uint32_t delta = 0; delta < lag; delta += 32) {
        for (uint32_t j = 0; j < 4; ++j) {
            consume(
                4 * Half + j,
                checkpoint + delta,
                total,
                total,
                base + j * 32768,
                hist + (j + 1) * 8192,
                hist,
                hist + 40960,
                saved_tile(delta),
                sizes[j],
                threshold[j],
                perf);
        }
    }
}
#endif
}  // namespace pf

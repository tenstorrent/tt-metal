// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "selection.hpp"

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
// If every shard has at least ceil(TOP/SHARDS) keys in or above a bucket,
// the global top-k can only use that bucket and higher ones. An earlier
// cutoff stays safe as additional keys arrive. Each processor handles
// four rows independently and uses a private monotone counter.
template <uint32_t Half>
inline void share_cutoff(
    uint32_t id, uint32_t processed, uint32_t total, uint32_t rows, uint32_t* sizes, uint32_t* threshold) {
    static_assert(QUERIES == 8 && (SHARDS == 4 || SHARDS == 6) && SPLIT_INDEX_ROWS && ALL_HEADS);
    if (processed % 2048 || rows != 8 || total <= SHARDS * (processed + 32)) {
        return;
    }
    const uint32_t round = processed == 2048     ? 1
                           : processed == 8192   ? 2
                           : processed == 32768  ? 3
                           : processed == 131072 ? 4
                                                 : 0;
    if (!round) {
        return;
    }
    const auto hist = get_read_ptr(CUTOFF) + Half * 65536;
    const auto base = Half ? get_read_ptr(CUTOFF) + 131072 : get_read_ptr(SORT);
    // The sender's Q packets use the inbox beyond the final IDs.
    // Until selection finishes, ID slots are free for the small bounds.
    const auto inbox_addr = get_read_ptr(IDS) + 512 * (round - 1) + 256 * Half;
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
    for (uint32_t r = 0; r < 4; ++r) {
        uint32_t bound = 0xffffffffu;
        for (uint32_t j = 0; j < SHARDS; ++j) {
            const auto b = words(inbox_addr + 32 * j)[r];
            bound = bound < b ? bound : b;
        }
        // Keep a margin for the higher-precision cutoff check.
        if (!bound || bound - 8193 <= threshold[r]) {
            continue;
        }
        threshold[r] = bound - 8193;
        auto keys = words(base + r * 32768);
        auto ids = keys + 4096;
        uint32_t kept = 0;
        for (uint32_t i = 0; i < sizes[r]; ++i) {
            const auto v = keys[i];
            if (v > threshold[r]) {
                keys[kept] = v;
                ids[kept++] = ids[i];
            }
        }
        sizes[r] = kept;
    }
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
inline bool defer_tile(uint32_t k, uint32_t lag, uint32_t input) {
    const auto delta = k - FINAL_CUTOFF;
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
    uint32_t lag,
    Counters& perf) {
    if (processed != FINAL_CUTOFF + lag) {
        if (processed != FINAL_CUTOFF) {
            share_cutoff<Half>(id, processed, total, nr, sizes, threshold);
        }
        return;
    }
    share_cutoff<Half>(id, FINAL_CUTOFF, total, nr, sizes, threshold);
    // Selection on every deferred page uses all 32 keys, with no
    // causal or final masks this far inside the shard.
    const auto hist = get_read_ptr(CUTOFF) + Half * 65536;
    const auto base = Half ? get_read_ptr(CUTOFF) + 131072 : get_read_ptr(SORT);
    for (uint32_t delta = 0; delta < lag; delta += 32) {
        for (uint32_t j = 0; j < 4; ++j) {
            consume(
                4 * Half + j,
                FINAL_CUTOFF + delta,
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

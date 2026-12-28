// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Ranks rows, one RISC-V to a row (see scan_select_common.hpp).
//
// A worker scans its row once. Keys above the running threshold join the candidates; when those fill up, they are
// trimmed to the best k and the threshold rises to the k-th of them. The order is total: value descending, then index
// ascending. Candidates are always held in index order, so a key equal to the threshold that comes later can never
// belong to the top k, and the strict compare is exact.
//
// Keys stay raw bf16 bits throughout. Positive ones rank above negative ones; positive bits rank by themselves and
// negative ones in reverse. Counts live in local memory: an L1 access takes several times as long.

#pragma once

#include <cstdint>

#include "ttnn/operations/experimental/topk_large_indices/device/kernels/scan_select_common.hpp"

namespace scan_select {

constexpr uint32_t neg_inf = 0xFF80;

struct Worker {
    uint32_t* cand;
    uint32_t* sorted;
    uint32_t* bucket_end;
    uint32_t* block_end;  // candidates in each index block of the row and the blocks before it
    uint16_t* hist;       // local memory, 256 counts
    uint32_t count;
    uint32_t blocks;     // index blocks begun
    uint32_t threshold;  // raw bits; only keys that rank above it become candidates
};

inline __attribute__((always_inline)) void clear(uint16_t* hist) {
    uint32_t* words = reinterpret_cast<uint32_t*>(hist);
    for (uint32_t i = 0; i < 128; i += 8) {
        words[i] = 0;
        words[i + 1] = 0;
        words[i + 2] = 0;
        words[i + 3] = 0;
        words[i + 4] = 0;
        words[i + 5] = 0;
        words[i + 6] = 0;
        words[i + 7] = 0;
    }
}

// The high byte at a rank: 0x7F down to 0x00, then 0x80 up to 0xFF.
inline uint32_t high_byte_at(uint32_t rank) { return rank < 128 ? 127 - rank : rank; }

// Walks counts by low byte, best first, to the key that holds place `needed`; leaves in `needed` its place among
// equals.
inline uint32_t find_low_byte(const uint16_t* hist, bool negative, uint32_t& needed) {
    const int32_t step = negative ? 1 : -1;
    int32_t low = negative ? 0 : 255;
    while (hist[low] < needed) {
        needed -= hist[low];
        low += step;
    }
    return static_cast<uint32_t>(low);
}

// Whether the key in the top half of word ranks above a threshold of the given sign, in the top half of limit. For a
// positive threshold, limit's low half must be at least word's, or an equal key would pass.
template <bool negative>
inline __attribute__((always_inline)) bool above(uint32_t word, uint32_t limit) {
    if constexpr (negative) {
        return word < limit;  // every positive key, and the negative ones of smaller magnitude
    } else {
        return static_cast<int32_t>(word) > static_cast<int32_t>(limit);
    }
}

// Keeps the best k candidates, in index order, and raises the threshold to the k-th.
template <uint32_t k>
__attribute__((noinline)) void trim(Worker& s) {
    uint16_t* hist = s.hist;
    uint32_t* cand = s.cand;
    const uint32_t n = s.count;

    clear(hist);
    for (uint32_t i = 0; i < n; ++i) {
        ++hist[cand[i] >> 24];
    }
    uint32_t needed = k;
    uint32_t rank = 0;
    while (hist[high_byte_at(rank)] < needed) {
        needed -= hist[high_byte_at(rank)];
        ++rank;
    }
    const uint32_t high = high_byte_at(rank);
    const bool negative = high >= 128;
    clear(hist);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t w = cand[i];
        if (w >> 24 == high) {
            ++hist[(w >> 16) & 0xFF];
        }
    }
    const uint32_t threshold = high << 8 | find_low_byte(hist, negative, needed);

    uint32_t kept = 0;
    uint32_t i = 0;
    s.block_end[s.blocks - 1] = n;
    for (uint32_t b = 0; b < s.blocks; ++b) {
        for (const uint32_t end = s.block_end[b]; i < end; ++i) {
            const uint32_t w = cand[i];
            const uint32_t key = w >> 16;
            if (key == threshold) {
                if (needed == 0) {
                    continue;
                }
                --needed;
            } else if (negative ? key > threshold : static_cast<int32_t>(w) < static_cast<int32_t>(threshold << 16)) {
                continue;
            }
            cand[kept++] = w;
        }
        s.block_end[b] = kept;
    }
    s.count = kept;
    s.threshold = threshold;
}

// Scans n keys whose first has index `first`; all of them are in one index block.
template <uint32_t k, bool negative>
__attribute__((noinline)) uint32_t scan(Worker& s, const uint32_t* words, uint32_t i, uint32_t n, uint32_t first) {
    // A word's upper key is compared with the lower one still below it, hence its own limit.
    uint32_t low_limit = s.threshold << 16;
    uint32_t high_limit = negative ? low_limit : low_limit | 0xFFFF;
    uint32_t* cand = s.cand + s.count;
    uint32_t* const full = s.cand + cand_capacity;
    const uint32_t base = first & (index_block - 1);

    // Returns false when a trim has changed the threshold's sign.
    const auto take = [&](uint32_t word) __attribute__((always_inline)) {
        *cand++ = word;
        if (__builtin_expect(cand == full, 0)) {
            s.count = cand_capacity;
            trim<k>(s);
            cand = s.cand + s.count;
            low_limit = s.threshold << 16;
            high_limit = negative ? low_limit : low_limit | 0xFFFF;
            return (s.threshold >= 0x8000) == negative;
        }
        return true;
    };
    const auto both = [&](uint32_t w, uint32_t at) __attribute__((always_inline)) {
        if (above<negative>(w << 16, low_limit)) {
            if (!take(w << 16 | (base + at))) {
                // The threshold only rises, so it is now positive. Rank the word's other key here, to leave at a word.
                if (above<!negative>(w, s.threshold << 16 | 0xFFFF)) {
                    *cand++ = (w & 0xFFFF0000) | (base + at + 1);
                }
                return false;
            }
        }
        if (above<negative>(w, high_limit)) {
            return take((w & 0xFFFF0000) | (base + at + 1));
        }
        return true;
    };

    for (; i + 8 <= n; i += 8) {
        const uint32_t* p = words + i / 2;
        const uint32_t w0 = p[0];
        const uint32_t w1 = p[1];
        const uint32_t w2 = p[2];
        const uint32_t w3 = p[3];
        if (!both(w0, i)) {
            i += 2;
            goto done;
        }
        if (!both(w1, i + 2)) {
            i += 4;
            goto done;
        }
        if (!both(w2, i + 4)) {
            i += 6;
            goto done;
        }
        if (!both(w3, i + 6)) {
            i += 8;
            goto done;
        }
    }
    for (; i + 2 <= n; i += 2) {
        if (!both(words[i / 2], i)) {
            i += 2;
            goto done;
        }
    }
    if (i < n) {
        const uint32_t w = words[i / 2];
        if (above<negative>(w << 16, low_limit)) {
            take(w << 16 | (base + i));
        }
        ++i;
    }
done:
    s.count = cand - s.cand;
    return i;
}

template <uint32_t k>
inline void scan_chunk(Worker& s, const uint32_t* words, uint32_t n, uint32_t first) {
    if (first % index_block == 0) {
        if (first != 0) {
            s.block_end[s.blocks - 1] = s.count;
        }
        ++s.blocks;
    }
    for (uint32_t i = 0; i < n;) {
        i = s.threshold >= 0x8000 ? scan<k, true>(s, words, i, n, first) : scan<k, false>(s, words, i, n, first);
    }
}

// Sets the threshold just below the k-th best of the sampled chunks, so that keys equal to it still count.
template <uint32_t k>
__attribute__((noinline)) void sample(Worker& s, const uint32_t* const* chunks, uint32_t keys) {
    uint16_t* hist = s.hist;
    s.threshold = neg_inf;
    if (keys < k) {
        return;
    }
    clear(hist);
    for (uint32_t c = 0; c < sample_chunks; ++c) {
        const uint32_t left = (keys - c * chunk_keys) / 2;
        const uint32_t* p = chunks[c];
        for (const uint32_t* end = p + (left < chunk_keys / 2 ? left : chunk_keys / 2); p < end; ++p) {
            const uint32_t w = *p;
            ++hist[w >> 24];
            ++hist[(w >> 8) & 0xFF];
        }
    }
    uint32_t needed = k;
    uint32_t rank = 0;
    while (hist[high_byte_at(rank)] < needed) {
        needed -= hist[high_byte_at(rank)];
        if (++rank == 256) {
            return;  // an odd key is left out, so one can be missing
        }
    }
    const uint32_t high = high_byte_at(rank);
    const bool negative = high >= 128;
    clear(hist);
    for (uint32_t c = 0; c < sample_chunks; ++c) {
        const uint32_t left = (keys - c * chunk_keys) / 2;
        const uint32_t* p = chunks[c];
        for (const uint32_t* end = p + (left < chunk_keys / 2 ? left : chunk_keys / 2); p < end; ++p) {
            const uint32_t w = *p;
            if (w >> 24 == high) {
                ++hist[(w >> 16) & 0xFF];
            }
            if (((w >> 8) & 0xFF) == high) {
                ++hist[w & 0xFF];
            }
        }
    }
    const uint32_t kth = high << 8 | find_low_byte(hist, negative, needed);
    const uint32_t below = negative ? kth + 1 : kth == 0 ? 0x8000 : kth - 1;
    s.threshold = below < neg_inf ? below : neg_inf;
}

// Sorts the candidates by value descending, equal values by index ascending, and writes the best k indices to out:
// a stable split by high byte, then a stable sort of each part by low byte.
template <uint32_t k>
__attribute__((noinline)) void emit(Worker& s, uint32_t* out) {
    uint16_t* hist = s.hist;
    const uint32_t* cand = s.cand;
    uint32_t* sorted = s.sorted;
    const uint32_t n = s.count;

    clear(hist);
    for (uint32_t i = 0; i < n; ++i) {
        ++hist[cand[i] >> 24];
    }
    uint32_t buckets = 0;
    uint32_t sum = 0;
    for (uint32_t rank = 0; rank < 256; ++rank) {
        const uint32_t high = high_byte_at(rank);
        const uint32_t size = hist[high];
        if (size != 0) {
            // Parts that start past the best k are dropped. The high byte's sign is all a part's sort needs.
            hist[high] = sum < k ? sum : 0xFFFF;
            if (sum < k) {
                s.bucket_end[buckets++] = (sum + size) << 1 | (high >> 7);
            }
            sum += size;
        }
    }
    uint32_t i = 0;
    s.block_end[s.blocks - 1] = n;
    for (uint32_t b = 0; b < s.blocks; ++b) {
        const uint32_t block_first = b * index_block;
        for (const uint32_t end = s.block_end[b]; i < end; ++i) {
            const uint32_t w = cand[i];
            uint16_t* slot = hist + (w >> 24);
            const uint32_t at = *slot;
            if (at != 0xFFFF) {
                *slot = at + 1;
                sorted[at] = ((w << 8) & 0xFF000000) | block_first | (w & 0xFFFF);
            }
        }
    }

    uint32_t begin = 0;
    for (uint32_t b = 0; b < buckets; ++b) {
        const uint32_t end = s.bucket_end[b] >> 1;
        const bool negative = s.bucket_end[b] & 1;
        if (end - begin == 1) {
            out[begin] = sorted[begin] & 0xFFFFFF;
        } else {
            clear(hist);
            for (uint32_t j = begin; j < end; ++j) {
                ++hist[sorted[j] >> 24];
            }
            uint32_t at = begin;
            if (negative) {
                for (uint16_t *h = hist, *stop = hist + 256; h < stop; ++h) {
                    const uint32_t size = *h;
                    *h = at;
                    at += size;
                }
            } else {
                for (uint16_t* h = hist + 256; h > hist;) {
                    const uint32_t size = *--h;
                    *h = at;
                    at += size;
                }
            }
            for (uint32_t j = begin; j < end; ++j) {
                const uint32_t w = sorted[j];
                uint16_t* slot = hist + (w >> 24);
                const uint32_t to = *slot;
                *slot = to + 1;
                if (to < k) {
                    out[to] = w & 0xFFFFFF;
                }
            }
        }
        begin = end;
    }
    for (uint32_t j = n; j < k; ++j) {
        out[j] = sentinel;
    }
}

// poll() runs at least once a chunk and whenever the worker waits.
template <uint32_t k, typename Poll>
inline __attribute__((always_inline)) void run_worker(uint32_t base, uint32_t worker, uint32_t num_rows, Poll&& poll) {
    volatile uint32_t* hdr = reinterpret_cast<volatile uint32_t*>(base);
    const uint32_t mine = worker_base(base, worker);
    alignas(4) uint16_t hist[256];
    Worker s{
        .cand = reinterpret_cast<uint32_t*>(mine + cand_offset),
        .sorted = reinterpret_cast<uint32_t*>(mine + sorted_offset),
        .bucket_end = reinterpret_cast<uint32_t*>(mine + bucket_end_offset),
        .block_end = reinterpret_cast<uint32_t*>(mine + block_end_offset),
        .hist = hist,
        .count = 0,
        .blocks = 0,
        .threshold = neg_inf};
    uint32_t* out = reinterpret_cast<uint32_t*>(mine + out_offset);
    const uint32_t search_len = hdr[hdr_search_len];

    const uint32_t num_chunks = (search_len + chunk_keys - 1) / chunk_keys;
    const uint32_t sampled = num_sampled(num_chunks);

    const auto chunk_in_ring = [&](uint32_t n) {
        return reinterpret_cast<const uint32_t*>(mine + ring_offset + (n % ring_slots) * chunk_bytes);
    };
    uint32_t consumed = 0;
    uint32_t finished = 0;
    for (uint32_t row = worker; row < num_rows; row += num_workers) {
        s.count = 0;
        s.blocks = 0;
        s.threshold = neg_inf;  // -inf keys are never candidates, so they come out as sentinels
        if (sampled != 0) {
            while (hdr[hdr_produced + worker] - consumed < sampled) {
                poll();
            }
            asm volatile("" ::: "memory");
            const uint32_t* chunks[sample_chunks];
            for (uint32_t c = 0; c < sample_chunks; ++c) {
                chunks[c] = chunk_in_ring(consumed + c);
            }
            sample<k>(s, chunks, search_len - (num_chunks - sampled) * chunk_keys);
            asm volatile("" ::: "memory");
            consumed += sampled;
            hdr[hdr_consumed + worker] = consumed;
        }
        for (uint32_t chunk = 0; chunk < num_chunks; ++chunk) {
            const uint32_t first = chunk * chunk_keys;
            while (hdr[hdr_produced + worker] == consumed) {
                poll();
            }
            asm volatile("" ::: "memory");
            const uint32_t left = search_len - first;
            scan_chunk<k>(s, chunk_in_ring(consumed), left < chunk_keys ? left : chunk_keys, first);
            asm volatile("" ::: "memory");
            hdr[hdr_consumed + worker] = ++consumed;
            poll();
        }
        while (hdr[hdr_out_taken + worker] != finished) {
            poll();
        }
        emit<k>(s, out);
        asm volatile("" ::: "memory");
        hdr[hdr_out_ready + worker] = ++finished;
    }
    // The block outlives this kernel only until the writer has sent the last row, which it does before it returns.
}

}  // namespace scan_select

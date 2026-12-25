// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Ranks rows on the three compute RISC-Vs, one row each (see scan_select_common.hpp). No Tensix instruction is issued.
//
// A worker scans its row once. Keys above the running threshold join the candidates; when those fill up, they are
// trimmed to the best k and the threshold rises to the k-th of them. The order is total: value descending, then index
// ascending. Candidates are always held in index order, so a key equal to the threshold that comes later can never
// belong to the top k, and the strict compare is exact.

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "ttnn/operations/experimental/topk_large_indices/device/kernels/scan_select_common.hpp"

namespace {

using namespace scan_select;

// bf16 bits as a signed 16-bit integer to one whose signed order is the float order.
inline __attribute__((always_inline)) int32_t order_key(int32_t s) { return s ^ ((s >> 15) & 0x7FFF); }

constexpr int32_t neg_inf_key = -32641;  // order_key of 0xFF80, sign-extended

struct Worker {
    uint32_t* idx;
    int16_t* key;
    uint32_t* tmp_idx;
    int16_t* tmp_key;
    uint32_t* hist;
    uint32_t count;
    int32_t threshold;
};

inline uint32_t high_digit(int32_t key) { return static_cast<uint32_t>(key + 32768) >> 8; }
inline uint32_t low_digit(int32_t key) { return static_cast<uint32_t>(key) & 0xFF; }

// Keeps the best k candidates, in index order, and raises the threshold to the k-th.
template <uint32_t k>
__attribute__((noinline)) void trim(Worker& s) {
    uint32_t* __restrict hist = s.hist;
    int16_t* key = s.key;
    uint32_t* idx = s.idx;
    const uint32_t n = s.count;

    for (uint32_t b = 0; b < hist_bins; ++b) {
        hist[b] = 0;
    }
    for (uint32_t i = 0; i < n; ++i) {
        ++hist[high_digit(key[i])];
    }
    uint32_t needed = k;
    uint32_t high = hist_bins - 1;
    while (hist[high] < needed) {
        needed -= hist[high];
        --high;
    }

    for (uint32_t b = 0; b < hist_bins; ++b) {
        hist[b] = 0;
    }
    const int32_t bin_first = static_cast<int32_t>(high << 8) - 32768;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t d = static_cast<uint32_t>(key[i] - bin_first);
        if (d < hist_bins) {
            ++hist[d];
        }
    }
    uint32_t low = hist_bins - 1;
    while (hist[low] < needed) {
        needed -= hist[low];
        --low;
    }

    const int32_t threshold = bin_first + static_cast<int32_t>(low);
    uint32_t kept = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const int32_t v = key[i];
        if (v < threshold) {
            continue;
        }
        if (v == threshold) {
            if (needed == 0) {
                continue;
            }
            --needed;
        }
        key[kept] = static_cast<int16_t>(v);
        idx[kept] = idx[i];
        ++kept;
    }
    s.count = kept;
    s.threshold = threshold;
}

template <uint32_t k>
inline __attribute__((always_inline)) void take(Worker& s, uint32_t index, int32_t key) {
    s.idx[s.count] = index;
    s.key[s.count] = static_cast<int16_t>(key);
    if (++s.count == cand_capacity) {
        trim<k>(s);
    }
}

// With a threshold of zero or more, raw bits compare like the order keys: negative floats are negative integers.
template <uint32_t k>
__attribute__((noinline)) void scan(Worker& s, const uint32_t* words, uint32_t n, uint32_t first) {
    uint32_t i = 0;
    for (; i + 1 < n && s.threshold < 0; i += 2) {
        const int32_t w = static_cast<int32_t>(words[i / 2]);
        const int32_t a = order_key(static_cast<int16_t>(w));
        const int32_t b = order_key(w >> 16);
        if (a > s.threshold) {
            take<k>(s, first + i, a);
        }
        if (b > s.threshold) {
            take<k>(s, first + i + 1, b);
        }
    }
    int32_t threshold = s.threshold;
    for (; i + 1 < n; i += 2) {
        const int32_t w = static_cast<int32_t>(words[i / 2]);
        const int32_t a = static_cast<int16_t>(w);
        const int32_t b = w >> 16;
        if (a > threshold) {
            take<k>(s, first + i, a);
            threshold = s.threshold;
        }
        if (b > threshold) {
            take<k>(s, first + i + 1, b);
            threshold = s.threshold;
        }
    }
    if (i < n) {
        const int32_t a = order_key(static_cast<int16_t>(words[i / 2]));
        if (a > s.threshold) {
            take<k>(s, first + i, a);
        }
    }
}

// Sorts the candidates by value descending, equal values by index ascending, into out: a stable two-digit radix sort.
template <uint32_t k>
__attribute__((noinline)) void emit(Worker& s, uint32_t* out) {
    if (s.count > k) {
        trim<k>(s);
    }
    const uint32_t n = s.count;
    uint32_t* __restrict low = s.hist;
    uint32_t* __restrict high = s.hist + hist_bins;
    for (uint32_t b = 0; b < 2 * hist_bins; ++b) {
        s.hist[b] = 0;
    }
    for (uint32_t i = 0; i < n; ++i) {
        const int32_t v = s.key[i];
        ++low[low_digit(v)];
        ++high[high_digit(v)];
    }
    uint32_t low_sum = 0;
    uint32_t high_sum = 0;
    for (uint32_t b = hist_bins; b-- > 0;) {
        const uint32_t l = low[b];
        const uint32_t h = high[b];
        low[b] = low_sum;
        high[b] = high_sum;
        low_sum += l;
        high_sum += h;
    }
    for (uint32_t i = 0; i < n; ++i) {
        const int32_t v = s.key[i];
        const uint32_t at = low[low_digit(v)]++;
        s.tmp_key[at] = static_cast<int16_t>(v);
        s.tmp_idx[at] = s.idx[i];
    }
    for (uint32_t i = 0; i < n; ++i) {
        out[high[high_digit(s.tmp_key[i])]++] = s.tmp_idx[i];
    }
    for (uint32_t i = n; i < k; ++i) {
        out[i] = sentinel;
    }
}

template <uint32_t k>
void run_worker(uint32_t base, uint32_t worker, uint32_t num_rows) {
    volatile uint32_t* hdr = reinterpret_cast<volatile uint32_t*>(base);
    const uint32_t mine = worker_base(base, worker);
    Worker s{
        .idx = reinterpret_cast<uint32_t*>(mine + cand_idx_offset),
        .key = reinterpret_cast<int16_t*>(mine + cand_key_offset),
        .tmp_idx = reinterpret_cast<uint32_t*>(mine + tmp_idx_offset),
        .tmp_key = reinterpret_cast<int16_t*>(mine + tmp_key_offset),
        .hist = reinterpret_cast<uint32_t*>(mine + hist_offset),
        .count = 0,
        .threshold = neg_inf_key};
    uint32_t* out = reinterpret_cast<uint32_t*>(mine + out_offset);
    const uint32_t search_len = hdr[hdr_search_len];

    const uint32_t num_chunks = (search_len + chunk_keys - 1) / chunk_keys;
    const uint32_t sampled = num_sampled(num_chunks);

    uint32_t consumed = 0;
    uint32_t finished = 0;
    for (uint32_t row = worker; row < num_rows; row += num_workers) {
        s.count = 0;
        s.threshold = neg_inf_key;  // -inf keys are never candidates, so they come out as sentinels
        for (uint32_t step = 0; step < num_chunks + sampled; ++step) {
            if (sampled != 0 && step == sampled) {
                // The sample only sets the threshold, one below its k-th key so that keys equal to it still count.
                if (s.count >= k) {
                    trim<k>(s);
                    --s.threshold;
                } else {
                    s.threshold = neg_inf_key;
                }
                s.count = 0;
            }
            const uint32_t first = chunk_at(step, num_chunks, sampled) * chunk_keys;
            while (hdr[hdr_produced + worker] == consumed) {
            }
            asm volatile("" ::: "memory");
            const uint32_t left = search_len - first;
            scan<k>(
                s,
                reinterpret_cast<const uint32_t*>(mine + ring_offset + (consumed % ring_slots) * chunk_bytes),
                left < chunk_keys ? left : chunk_keys,
                first);
            asm volatile("" ::: "memory");
            hdr[hdr_consumed + worker] = ++consumed;
        }
        while (hdr[hdr_out_taken + worker] != finished) {
        }
        emit<k>(s, out);
        asm volatile("" ::: "memory");
        hdr[hdr_out_ready + worker] = ++finished;
    }
    // The block outlives this kernel only until the writer has sent the last row, which it does before it returns.
}

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_block = get_compile_time_arg_val(0);
    constexpr uint32_t k = get_compile_time_arg_val(1);
    static_assert(k <= max_k && 2 * k <= cand_capacity);
    const uint32_t num_rows = get_arg_val<uint32_t>(0);

    cb_wait_front(cb_block, 1);
    // Unpack reads the address from its CB interface and mails it to the other two, which also starts them.
    const uint32_t base = get_tile_address(cb_block, 0);

    UNPACK((run_worker<k>(base, 0, num_rows)));
    MATH((run_worker<k>(base, 1, num_rows)));
    PACK((run_worker<k>(base, 2, num_rows)));
}

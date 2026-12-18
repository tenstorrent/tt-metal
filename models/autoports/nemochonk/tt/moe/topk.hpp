// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "quotient.hpp"
#ifdef NEMO_MOE_SCHEDULE
#define NEMO_RANK_MODE ((NEMO_MOE_SCHEDULE >> 22) & 7)
#else
#define NEMO_RANK_MODE 0
#endif
// Convert a sigmoid in [0,1] to Q25. Compare in signed Q25 after applying
// the load-balancing offset, but use the original sigmoid for weighting.
uint32_t fixed(uint32_t fp) {
    uint32_t exponent = (fp >> 23) & 255;
    if (exponent < 102) {
        return 0;
    }
    return ((fp & 0x7fffff) | 0x800000) << 2 >> (127 - exponent);
}

// Integer fraction to FP32 without a software FP runtime on the reader RISC.
inline uint32_t probability(uint32_t x, uint32_t sum, const ExpertQuotient* divider = nullptr) {
    if (!x || !sum) {
        return 0;
    }
    // x/sum * 3.16, scaling both operands to leave space for the remainder.
    uint32_t a = x * 79;
    uint32_t b = (sum >> 2) * 25;
    if (!b) {
        return 0;
    }
    uint32_t exponent = 125;
    while (a < b) {
        a <<= 1;
        --exponent;
    }
    while (a >= b && a - b >= b) {
        a >>= 1;
        ++exponent;
    }
    a -= b;
    if (divider) {
        return (exponent << 23) | divider->fraction(a);
    }
    uint32_t mantissa = 0;
    for (uint32_t bit = 0; bit < 23; ++bit) {
        a <<= 1;
        mantissa <<= 1;
        if (a >= b) {
            a -= b;
            mantissa += 1;
        }
    }
    return (exponent << 23) | mantissa;
}

template <typename F>
inline void select_experts(uint32_t buffer, F on_selected) {
    invalidate_l1_cache();
    auto offsets = reinterpret_cast<volatile tt_l1_ptr int32_t*>(buffer);
    auto scores = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buffer + 2048);
    auto ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buffer + 4096);
    int32_t best[10];
    uint32_t top[10] = {};
    for (uint32_t i = 0; i < 10; ++i) {
        best[i] = -2147483647;
    }
    // Only the first ten admit a new score. Keep the last accepted
    // threshold live across gaps, and preserve the ascending ID tie rule.
    constexpr bool cached_min = (NEMO_RANK_MODE & 1) != 0;
    int32_t threshold = best[9];
#if NEMO_RANK_MODE & 2
#pragma GCC unroll 4
#endif
    for (uint32_t i = 0; i < 512; ++i) {
        int32_t value = static_cast<int32_t>(fixed(scores[i])) + offsets[i];
        if (value <= (cached_min ? threshold : best[9])) {
            continue;
        }
        uint32_t j = 9;
#if NEMO_RANK_MODE & 4
#pragma GCC unroll 9
#endif
        while (j && best[j - 1] < value) {
            best[j] = best[j - 1];
            top[j] = top[j - 1];
            --j;
        }
        best[j] = value;
        top[j] = i;
        if constexpr (cached_min) {
            threshold = best[9];
        }
    }
    uint32_t sum = 0;
    for (uint32_t i = 0; i < 10; ++i) {
        ids[i] = top[i];
        sum += fixed(scores[top[i]]);
    }
    on_selected();
#if defined(NEMO_MOE_SCHEDULE) && (NEMO_MOE_SCHEDULE & (1 << 21))
    const ExpertQuotient quotient(sum);
    const auto* divider = &quotient;
#else
    constexpr const ExpertQuotient* divider = nullptr;
#endif
    for (uint32_t i = 0; i < 10; ++i) {
        ids[i + 16] = probability(fixed(scores[top[i]]), sum, divider);
    }
    asm volatile("fence" ::: "memory");
}

struct BestTen {
    int32_t best[10];
    uint32_t top[10] = {};

    BestTen() {
        for (uint32_t i = 0; i < 10; ++i) {
            best[i] = -2147483647;
        }
    }

    // Each producer scans in increasing ID order. At the coordinator,
    // all equal keys from a lower-numbered producer arrive first too.
    inline bool insert(uint32_t i, int32_t value) {
        if (value <= best[9]) {
            return false;
        }
        uint32_t j = 9;
#if NEMO_RANK_MODE & 4
#pragma GCC unroll 9
#endif
        while (j && best[j - 1] < value) {
            best[j] = best[j - 1];
            top[j] = top[j - 1];
            --j;
        }
        best[j] = value;
        top[j] = i;
        return true;
    }
};

#ifdef NEMO_BISECT
template <uint32_t prepared, uint32_t lo>
inline void scan_half(uint32_t buffer, BestTen& list) {
    static_assert(prepared < 2);
    invalidate_l1_cache();
    auto offsets = reinterpret_cast<volatile tt_l1_ptr int32_t*>(buffer);
    auto scores = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buffer + 2048);
#if NEMO_RANK_MODE & 2
#pragma GCC unroll 4
#endif
    for (uint32_t i = lo; i < lo + 256; ++i) {
        auto score = scores[i];
        const int32_t key = static_cast<int32_t>(prepared ? score : fixed(score) + offsets[i]);
        list.insert(i, key);
    }
}
#endif

template <uint32_t prepared, typename F>
inline void select_experts(uint32_t buffer, F on_selected) {
    invalidate_l1_cache();
    auto offsets = reinterpret_cast<volatile tt_l1_ptr int32_t*>(buffer);
    auto scores = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buffer + 2048);
    auto ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buffer + 4096);
#ifdef NEMO_BISECT
    BestTen list;
    cb_reserve_back(15, 1);
    cb_push_back(15, 1);
    scan_half<prepared, 0>(buffer, list);
    cb_wait_front(16, 1);
    invalidate_l1_cache();
    const auto upper = reinterpret_cast<volatile tt_l1_ptr int32_t*>(get_read_ptr(16));
    // Strict comparison favors all lower IDs on ties, including a
    // complete tie at the boundary. Both lists arrive in stable order.
    for (uint32_t j = 0; j < 10; ++j) {
        if (!list.insert(upper[16 + j], upper[j])) {
            break;
        }
    }
    cb_pop_front(16, 1);
#else
    if constexpr (!prepared) {
        select_experts(buffer, on_selected);
        return;
    }
    BestTen list;
    if constexpr (prepared == 2) {
        for (uint32_t base = 0; base < 512; base += 32) {
            for (uint32_t j = 0; j < 10; ++j) {
                if (!list.insert(scores[base + 16 + j], static_cast<int32_t>(scores[base + j]))) {
                    break;
                }
            }
        }
    } else {
#if NEMO_RANK_MODE & 2
#pragma GCC unroll 4
#endif
        for (uint32_t i = 0; i < 512; ++i) {
            int32_t value = static_cast<int32_t>(scores[i]);
            list.insert(i, value);
        }
    }
#endif
    auto original = [&](uint32_t i) { return static_cast<uint32_t>(list.best[i] - offsets[list.top[i]]); };
    uint32_t sum = 0;
    for (uint32_t i = 0; i < 10; ++i) {
        ids[i] = list.top[i];
        sum += original(i);
    }
    on_selected();
    // A prepared score includes the bias. Subtract it before computing
    // the mixture, using exactly the same corrected quotient as direct Q25.
#if defined(NEMO_MOE_SCHEDULE) && (NEMO_MOE_SCHEDULE & (1 << 21))
    const ExpertQuotient quotient(sum);
    const auto* divider = &quotient;
#else
    constexpr const ExpertQuotient* divider = nullptr;
#endif
    for (uint32_t i = 0; i < 10; ++i) {
        ids[i + 16] = probability(original(i), sum, divider);
    }
    asm volatile("fence" ::: "memory");
}

inline void select_experts(uint32_t buffer) {
    select_experts(buffer, []() {});
}

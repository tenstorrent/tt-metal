// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "selection.hpp"

namespace pf::mask_pairs {
static_assert(SHARDS == 6 && QUERIES == PITCH && PITCH == 8 && SPLIT_INDEX_ROWS);
static_assert((CHUNK + TOP) == 8192 && TOKENS <= EPOCH);
static_assert(cutoff_lag(0, 0, 0, 0).lag == 0);

// A full pair never straddles a checkpoint. The result tiles start
// on an even slot after the pilot and each scores 32 consecutive keys.
constexpr uint32_t limit(uint32_t total, uint32_t nr, uint32_t first, uint32_t end) {
    if (!key_filter::enabled(total, nr) || !end) {
        return 0;
    }
    return (first < end - 1 ? first + 1 : end - 1) & ~63u;
}

template <uint32_t Half>
inline void page(
    uint32_t input,
    uint32_t k,
    uint32_t first,
    uint32_t end,
    uint32_t base,
    uint32_t hist,
    uint32_t* sizes,
    uint32_t* threshold,
    Counters& perf) {
    const auto scores = words(input);
    const auto masks = scores + (PITCH + 4 * Half) * 16;
    // Only the low halves of these eight FP32 words contain mask bits.
    // Do the L1 loads together, before any score-dependent branches.
    const auto a = masks[0], b = masks[1], c = masks[16], d = masks[17];
    const auto e = masks[32], f = masks[33], g = masks[48], h = masks[49];
    if (!((a | b | c | d | e | f | g | h) & 65535u)) {
        return;
    }
    const uint32_t bits[] = {
        key_filter::combine(a, b), key_filter::combine(c, d), key_filter::combine(e, f), key_filter::combine(g, h)};
    for (uint32_t j = 0; j < 4; ++j) {
        auto mask = bits[j];
        if (!mask) {
            continue;
        }
        const auto row = 4 * Half + j;
        const auto keys = base + j * 32768;
        auto size = sizes[j];
        if (size > 4096 - 64) {
            // At this occupancy the page could trigger compaction.
            // The caller has already excluded causal and terminal pages.
            consume(
                row,
                k,
                first,
                end,
                keys,
                hist + (j + 1) * 8192,
                hist,
                hist + 40960,
                input,
                sizes[j],
                threshold[j],
                perf,
                mask,
                true);
            continue;
        }
        const auto floor = threshold[j];
        do {
            const auto col = __builtin_ctz(mask);
            const auto key = ordered(scores[score_offset(row, col)]);
            if (key > floor) {
                words(keys)[size] = key;
                words(keys + 16384)[size++] = k + col;
            }
            mask &= mask - 1;
        } while (mask);
        sizes[j] = size;
    }
}

template <uint32_t Half>
inline void consume_pair(
    uint32_t k,
    uint32_t first,
    uint32_t end,
    uint32_t base,
    uint32_t hist,
    uint32_t* sizes,
    uint32_t* threshold,
    Counters& perf) {
    constexpr auto cb = Half ? SECOND_LOGITS : LOGITS;
    invalidate_l1_cache();
    const auto input = get_read_ptr(cb);
    page<Half>(input, k, first, end, base, hist, sizes, threshold, perf);
#ifdef NEMO_SHORT_PACKET
    constexpr uint32_t stride = 2048;
#else
    constexpr uint32_t stride = 4096;
#endif
    page<Half>(input + stride, k + 32, first, end, base, hist, sizes, threshold, perf);
    cb_pop_front(cb, 2);
}
}  // namespace pf::mask_pairs

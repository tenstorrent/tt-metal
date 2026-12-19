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

#ifdef NEMO_HIT_PATH
// Logical column -> packed score tile byte offset. Logical order is
// essential when a retained score ties the selection boundary.
constexpr auto offsets = []() {
    struct Map {
        uint16_t bytes[32];
    };
    Map result{};
    for (uint32_t i = 0; i < 32; ++i) {
        result.bytes[i] = 4 * score_offset(0, i);
    }
    return result;
}();

template <bool Positive, bool Pipeline = false>
inline uint32_t append(uint32_t mask, uint32_t k, uint32_t row, uint32_t keys, uint32_t size, uint32_t floor) {
    // size <= 4096 - 64. Even rejecting the last hit only touches
    // the next free entry. Unconsumed slots never enter the shortlist.
    auto out = keys + 4 * size;
    auto consume_hit = [&](uint32_t col, uint32_t bits) {
        constexpr auto sign = 0x80000000u;
        if constexpr (Positive) {
            words(out)[0] = bits ^ sign;
            words(out + 16384)[0] = k + col;
            out += 4 * (static_cast<int32_t>(bits) > static_cast<int32_t>(floor ^ sign));
        } else {
            // The ordered transform maps both zero signs to sign.
            const auto ordered_key = (bits ^ ((0u - (bits >> 31)) | sign)) + (bits == sign);
            words(out)[0] = ordered_key;
            words(out + 16384)[0] = k + col;
            out += 4 * (ordered_key > floor);
        }
    };
    auto pop = [&]() {
        const auto col = static_cast<uint32_t>(__builtin_ctz(mask));
        mask &= mask - 1;
        return col;
    };
    auto load = [&](uint32_t j) { return words(row + offsets.bytes[j])[0]; };
    if constexpr (Pipeline) {
        // Start the next offset lookup before storing this candidate.
        // The header is nonzero and pop() visits bits in source order.
        auto i = pop();
        auto score = load(i);
        while (mask) {
            const auto j = pop();
            const auto offset = offsets.bytes[j];
            consume_hit(i, score);
            score = words(row + offset)[0];
            i = j;
        }
        consume_hit(i, score);
    } else {
        do {
            const auto i = pop();
            consume_hit(i, load(i));
        } while (mask);
    }
    return (out - keys) >> 2;
}

#ifdef NEMO_RESIDENT_APPEND
// All eight pages are complete. No page can cross the shard end or
// require a cutoff or compaction. Keep the same score, row and bit
// traversal as page(), including the exact comparison after masking.
template <uint32_t Half>
__attribute__((noinline)) inline void full_group(
    uint32_t input, uint32_t start, uint32_t base, uint32_t* sizes, const uint32_t* threshold) {
    auto join = [](uint32_t a, uint32_t b) { return (a & 65535u) | (b << 16); };
    const auto first = input + 256 * Half;
    for (uint32_t p = 0; p < 8; ++p) {
        const auto k = start + 32 * p;
        const auto masks = words(first + 2048 * p + 512);
        const auto a = masks[0], b = masks[1], c = masks[16], d = masks[17];
        const auto e = masks[32], f = masks[33], g = masks[48], h = masks[49];
        // Issue all eight independent loads before any dependent pack.
        asm volatile("" : : "r"(a), "r"(b), "r"(c), "r"(d), "r"(e), "r"(f), "r"(g), "r"(h));
        const uint32_t chunks[] = {join(a, b), join(c, d), join(e, f), join(g, h)};
        if (!(chunks[0] | chunks[1] | chunks[2] | chunks[3])) {
            continue;
        }
#pragma GCC unroll 4
        for (uint32_t j = 0; j < 4; ++j) {
            const auto raw = chunks[j];
            if (!raw) {
                continue;
            }
            const auto size = sizes[j];
            const auto floor = threshold[j];
            const auto keys = base + 32768 * j;
            const auto src = first + 2048 * p + 64 * j;
            const auto change = (raw ^ (raw >> 8)) & 0xff00u;
            const auto mask = raw ^ change ^ (change << 8);
            sizes[j] = floor >= 0x80000000u ? append<true, true>(mask, k, src, keys, size, floor)
                                            : append<false, true>(mask, k, src, keys, size, floor);
        }
    }
}
#endif
#endif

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
#ifdef NEMO_HIT_PATH
    // Pack two low halves, then exchange the middle bytes of
    // each nonempty row to recover the chronological mask.
    auto join = [](uint32_t lo, uint32_t hi) { return (lo & 65535u) | (hi << 16); };
    const uint32_t chunks[] = {join(a, b), join(c, d), join(e, f), join(g, h)};
    for (uint32_t j = 0; j < 4; ++j) {
        const auto raw = chunks[j];
        if (!raw) {
            continue;
        }
        const auto change = (raw ^ (raw >> 8)) & 0xff00u;
        const auto mask = raw ^ change ^ (change << 8);
#else
    const uint32_t bits[] = {
        key_filter::combine(a, b), key_filter::combine(c, d), key_filter::combine(e, f), key_filter::combine(g, h)};
    for (uint32_t j = 0; j < 4; ++j) {
        auto mask = bits[j];
        if (!mask) {
            continue;
        }
#endif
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
#ifdef NEMO_HIT_PATH
        const auto src = input + row * 64;
        size = floor >= 0x80000000u ? append<true>(mask, k, src, keys, size, floor)
                                    : append<false>(mask, k, src, keys, size, floor);
#else
        do {
            const auto col = __builtin_ctz(mask);
            const auto key = ordered(scores[score_offset(row, col)]);
            if (key > floor) {
                words(keys)[size] = key;
                words(keys + 16384)[size++] = k + col;
            }
            mask &= mask - 1;
        } while (mask);
#endif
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

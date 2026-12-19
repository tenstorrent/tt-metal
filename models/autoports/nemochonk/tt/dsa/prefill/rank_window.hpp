// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "selection.hpp"

namespace pf::refine {
struct Window {
    uint32_t threshold = 0xffffffffu;
    uint32_t kept = 0;
    uint32_t count = 0;
};
#ifdef NEMO_RANK_WINDOW
// The 2048th ordered score fixes the rescore interval. Keep its entire
// radix bucket plus one 8192-wide digit on each side in both passes.
// This includes every possible close key, even at a coarse boundary.
inline Window rank_window(
    uint32_t scores, uint32_t picked, uint32_t n, uint32_t hist, uint32_t scratch, uint32_t near) {
    static_assert(SHARDS == 6 && TOP == 2048);
    static_assert(2 * SHARDS * TOP * 4 + 8192 + SHARDS * TOP * 2 <= 131072);
    if (n <= TOP) {
        return {};
    }
    auto keys = words(scores);
    auto selected = words(picked);
    auto bins = words(hist);
    auto candidates = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch);
    clear(hist);
    for (uint32_t i = 0; i < n; ++i) {
        add(hist, keys[i]);
    }
    uint32_t take = TOP, high = 2047;
    while (high && bins[high] < take) {
        take -= bins[high--];
    }
    const auto start = high << 8;
    clear(hist, 258);
    uint32_t kept = 0, count = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const auto value = keys[i] >> 13;
        // Unsigned wrap rejects digits more than one below this bucket.
        const auto slot = value + 1 - start;
        if (slot < 258) {
            candidates[count++] = i;
            bins[slot] = bins[slot] + 1;
        } else if (value > start) {
            selected[kept++] = i;
        }
    }
    uint32_t bin = 256;
    while (bin > 1 && bins[bin] < take) {
        take -= bins[bin--];
    }
    // Limit the small insertion sort. A large or tied bucket instead
    // uses the original ranker, which still owns both immutable inputs.
    if (bins[bin] > 48 || bins[bin - 1] + bins[bin] + bins[bin + 1] > 256) {
        return {};
    }
    const auto middle = start + bin - 1;
    auto close = words(hist + 2048);
    auto crossing = words(hist + 4096);
    uint32_t possible = 0, length = 0;
    for (uint32_t j = 0; j < count; ++j) {
        const auto index = candidates[j];
        const auto key = keys[index];
        const auto digit = key >> 13;
        if (digit + 1 - middle <= 2) {
            close[possible++] = index;
            if (digit == middle) {
                auto i = length++;
                while (i && crossing[i - 1] < key) {
                    crossing[i] = crossing[i - 1];
                    --i;
                }
                crossing[i] = key;
            }
        } else if (digit > middle) {
            selected[kept++] = index;
        }
    }
    const auto threshold = crossing[take - 1];
    uint32_t size = 0;
    // This is still source order. Stable repair therefore breaks ties
    // exactly as a full merge. The fixed winners get sorted by position.
    for (uint32_t j = 0; j < possible; ++j) {
        const auto index = close[j];
        const auto key = keys[index];
        if ((key < threshold ? threshold - key : key - threshold) <= 8192) {
            if (size == 96) {
                return {};
            }
            words(near)[size++] = index;
        } else if (key > threshold) {
            selected[kept++] = index;
        }
    }
    return {threshold, kept, size};
}
#endif
}  // namespace pf::refine

// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "math.hpp"

namespace sample {

// Member 0 owns every row in the one-processor path. On a split worker
// member 1 owns even rows and member 2 owns odd rows, including penalties.
template <uint32_t member>
struct ScanRows {
    static_assert(member <= 2);
    static constexpr bool helper = member == 2;
    static constexpr bool dual = member != 0;
    static constexpr uint32_t first = helper ? 1 : 0, step = dual ? 2 : 1;
};

struct Peak {
    uint32_t score;
    uint32_t id;
};

// Signed FP32 words have opposite order below zero. At a tie between
// +0 and -0 the earlier ID wins, just as with the common key mapping.
template <uint32_t n, typename Row>
inline Peak peak(Row row, uint32_t first) {
    static_assert(n % 4 == 0);
    int32_t low = INT32_MAX, high = INT32_MIN;
    uint32_t left = 0, right = 0;
    auto add = [&](int32_t word, uint32_t id) {
        if (word < low) {
            low = word;
            left = id;
        }
        if (word > high) {
            high = word;
            right = id;
        }
    };
    for (uint32_t i = 0; i < n; i += 4) {
        const int32_t a = row[i], b = row[i + 1], c = row[i + 2], d = row[i + 3];
        add(a, i);
        add(b, i + 1);
        add(c, i + 2);
        add(d, i + 3);
    }
    const bool use_low = high < 0 || (high == 0 && low == INT32_MIN && left < right);
    const uint32_t score = key(use_low ? low : high);
    return {score, score ? first + (use_low ? left : right) : 0xffffffffU};
}

template <bool positive, uint32_t n, typename Row, typename Table>
inline Peak filtered(
    Row row,
    uint32_t first,
    uint32_t threshold,
    uint32_t pos,
    uint32_t lo,
    uint32_t hi,
    float temperature,
    Table table) {
    Peak result{0, 0xffffffffU};
    const int32_t cutoff = threshold ^ 0x80000000U;
    for (uint32_t j = 0; j < n; ++j) {
        const uint32_t value = row[j];
        if (positive ? static_cast<int32_t>(value) < cutoff : key(value) < threshold) {
            continue;
        }
        const uint32_t score = draw_key(value, first + j, pos, lo, hi, temperature, table);
        if (score > result.score) {
            result = {score, first + j};
        }
    }
    return result;
}

// Preserve the existing signed-word order without updating an ID on
// every comparison. Blackhole has single-instruction signed min and max.
// Neither extremum distinguishes which zero wins. Recover the first ID
// from the winning region in vocabulary order, folding both zero signs.
template <uint32_t n, typename Row>
inline uint32_t region_score(Row row) {
    static_assert(n % 8 == 0);
    int32_t low = INT32_MAX, high = INT32_MIN;
    auto add = [&](int32_t word) {
        low = word < low ? word : low;
        high = word > high ? word : high;
    };
    for (uint32_t i = 0; i < n; i += 8) {
        const int32_t a = row[i], b = row[i + 1], c = row[i + 2], d = row[i + 3];
        const int32_t e = row[i + 4], f = row[i + 5], g = row[i + 6], h = row[i + 7];
        add(a);
        add(b);
        add(c);
        add(d);
        add(e);
        add(f);
        add(g);
        add(h);
    }
    return key(high < 0 ? low : high);
}

template <uint32_t n, uint32_t region, typename Row, typename Bounds>
inline Peak score_first_peak(Row row, uint32_t first, Bounds bounds) {
    static_assert(n % region == 0);
    uint32_t best = 0, start = 0;
    for (uint32_t i = 0; i < n; i += region) {
        const uint32_t score = region_score<region>(row + i);
        if constexpr (n != region) {
            bounds[i / region] = score;
        }
        if (score > best) {
            best = score;
            start = i;
        }
    }
    if (best) {
        const uint32_t word = (best >> 31) ? best ^ 0x80000000U : ~best;
        const uint32_t mask = word ? 0xffffffffU : 0x7fffffffU;
        for (uint32_t j = start; j < start + region; j += 4) {
            const uint32_t a = row[j], b = row[j + 1], c = row[j + 2], d = row[j + 3];
            if ((a & mask) == word) {
                return {best, first + j};
            }
            if ((b & mask) == word) {
                return {best, first + j + 1};
            }
            if ((c & mask) == word) {
                return {best, first + j + 2};
            }
            if ((d & mask) == word) {
                return {best, first + j + 3};
            }
        }
    }
    return {0, 0xffffffffU};
}

// One ordered maximum per region lets the second pass skip contiguous
// parts of a row. Compare in ascending token order to preserve exact ties.
template <uint32_t n, uint32_t region, typename Row, typename Bounds>
inline Peak region_peak(Row row, uint32_t first, Bounds bounds) {
    static_assert(n % region == 0);
    if constexpr (n == region) {
        return peak<n>(row, first);
    } else {
        Peak best{0, 0xffffffffU};
        for (uint32_t i = 0; i < n; i += region) {
            const Peak item = peak<region>(row + i, first + i);
            bounds[i / region] = item.score;
            if (item.score > best.score) {
                best = item;
            }
        }
        return best;
    }
}

template <bool positive, uint32_t n, uint32_t region, typename Row, typename Table, typename Bounds>
inline Peak region_filtered(
    Row row,
    uint32_t first,
    uint32_t threshold,
    uint32_t pos,
    uint32_t lo,
    uint32_t hi,
    float temperature,
    Table table,
    Bounds bounds) {
    if constexpr (n == region) {
        return filtered<positive, n>(row, first, threshold, pos, lo, hi, temperature, table);
    } else {
        Peak best{0, 0xffffffffU};
        for (uint32_t i = 0; i < n; i += region) {
            if (bounds[i / region] < threshold) {
                continue;
            }
            const auto item =
                filtered<positive, region>(row + i, first + i, threshold, pos, lo, hi, temperature, table);
            if (item.score > best.score) {
                best = item;
            }
        }
        return best;
    }
}

}  // namespace sample

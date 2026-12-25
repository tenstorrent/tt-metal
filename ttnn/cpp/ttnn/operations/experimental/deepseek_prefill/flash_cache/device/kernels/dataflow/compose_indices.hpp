// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdint.h>

#include "history_layout.hpp"

namespace flash_history {
constexpr uint32_t limit = 512;
constexpr uint32_t candidates = 2 * limit;
constexpr uint32_t invalid = 0xffffffffu;

// Stable byte passes on the selected positions only. The cache has fewer
// than 2^24 pairs. After three passes the sorted positions are in scratch.
template <typename IDs>
inline void by_position(IDs ids, IDs scratch, IDs bins, uint32_t size) {
    for (uint32_t pass = 0; pass < 3; ++pass) {
        const uint32_t shift = 8 * pass;
        auto src = pass == 1 ? scratch : ids;
        auto dst = pass == 1 ? ids : scratch;
        for (uint32_t i = 0; i < 256; ++i) {
            bins[i] = 0;
        }
        for (uint32_t i = 0; i < size; ++i) {
            const uint32_t key = (src[i] >> shift) & 255;
            bins[key] = bins[key] + 1;
        }
        uint32_t first = 0;
        for (uint32_t i = 0; i < 256; ++i) {
            const uint32_t n = bins[i];
            bins[i] = first;
            first += n;
        }
        for (uint32_t i = 0; i < size; ++i) {
            const uint32_t key = (src[i] >> shift) & 255;
            dst[bins[key]] = src[i];
            bins[key] = bins[key] + 1;
        }
    }
}

template <uint32_t stride = 0, uint32_t ranks = candidates, bool native_ties = false, typename IDs, typename ReadScore>
inline void compose_pairs(
    IDs ranked, IDs output, IDs scratch, IDs bins, uint32_t visible, uint32_t base, ReadScore score) {
    // Only translate the final winners. Ranking and tie resolution always use absolute pair positions.
    auto address = [base](uint32_t pair) { return base + (stride ? flash_pairs::gathered_row(pair, stride) : pair); };
    if (visible <= limit) {
        for (uint32_t i = 0; i < limit; ++i) {
            output[i] = i < visible ? address(i) : invalid;
        }
        return;
    }
    if constexpr (native_ties) {
        // Keep the native top-k set on cutoff ties. Masked rows have already returned above.
        uint32_t count = 0;
        for (uint32_t i = 0; i < limit; ++i) {
            if (ranked[i] < visible) {
                ranked[count++] = ranked[i];
            }
        }
        by_position(ranked, scratch, bins, count);
        for (uint32_t i = 0; i < limit; ++i) {
            output[i] = i < count ? address(scratch[i]) : invalid;
        }
        return;
    }
    // The ranker emits invalid for -infinity. Keep its mask even when slot or stripe
    // translation would wrap UINT_MAX. All finite winners precede the sentinels.
    if (ranked[limit - 1] >= visible) {
        uint32_t count = 0;
        while (count < limit && ranked[count] < visible) {
            ++count;
        }
        by_position(ranked, scratch, bins, count);
        for (uint32_t i = 0; i < limit; ++i) {
            output[i] = i < count ? address(scratch[i]) : invalid;
        }
        return;
    }
    // Shared top-k returns descending scores, with no tie-order guarantee.
    // Only a tie that straddles rank 512 can change the selected set.
    const uint32_t n = visible < ranks ? visible : ranks;
    const auto cutoff = score(ranked[limit - 1]);
    if (ranks == limit || score(ranked[limit]) == cutoff) {
        uint32_t first = 0, last = limit - 1;
        while (first < last) {
            const uint32_t mid = (first + last) / 2;
            if (score(ranked[mid]) == cutoff) {
                last = mid;
            } else {
                first = mid + 1;
            }
        }
        if (ranks == limit || (visible > ranks && score(ranked[n - 1]) == cutoff)) {
            // The tie fills the overfetch. Recover only its earliest members,
            // stopping once the last required tie has been found.
            for (uint32_t i = 0; i < visible && first < limit; ++i) {
                if (score(i) == cutoff) {
                    ranked[first++] = i;
                }
            }
        } else {
            uint32_t end = limit + 1;
            last = n;
            while (end < last) {
                const uint32_t mid = (end + last) / 2;
                if (score(ranked[mid]) == cutoff) {
                    end = mid + 1;
                } else {
                    last = mid;
                }
            }
            by_position(ranked + first, scratch, bins, end - first);
            for (uint32_t i = first; i < limit; ++i) {
                ranked[i] = scratch[i - first];
            }
        }
    }
    by_position(ranked, scratch, bins, limit);
    for (uint32_t i = 0; i < limit; ++i) {
        output[i] = address(scratch[i]);
    }
}

// Oldest key first. Padding queries get one safe key from this chunk.
template <typename IDs>
inline uint32_t window_prefix(IDs ids, uint32_t slot, uint32_t start, uint32_t pos, uint32_t end) {
    constexpr uint32_t depth = 5120 + 128;
    const uint32_t count = pos < end ? (pos < 128 ? pos + 1 : 128) : 1;
    const uint32_t begin = pos < end ? pos + 1 - count : start;
    for (uint32_t i = 0; i < count; ++i) {
        ids[i] = slot * depth + (begin + i) % depth;
    }
    return count;
}

template <uint32_t stride = 0, uint32_t ranks = candidates, bool native_ties = false, typename IDs, typename ReadScore>
inline void attention_indices(
    IDs ranked,
    IDs ids,
    IDs scratch,
    IDs bins,
    ReadScore score,
    uint32_t visible,
    uint32_t offset,
    uint32_t slot,
    uint32_t start,
    uint32_t pos,
    uint32_t end) {
    const uint32_t count = window_prefix(ids, slot, start, pos, end);
    compose_pairs<stride, ranks, native_ties>(ranked, ids + count, scratch, bins, visible, offset, score);
    for (uint32_t i = count + limit; i < 640; ++i) {
        ids[i] = invalid;
    }
}
}  // namespace flash_history

// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdint.h>

namespace flash_history {

constexpr uint32_t limit = 512;
constexpr uint32_t invalid = 0xffffffffu;

// A larger unsigned key means a larger finite BF16 score. Treat both zeros
// alike. This also makes the earliest occurrence win ties across signed zero.
inline uint32_t ordered(uint32_t bits) {
    if ((bits & 0x7fff) == 0) {
        return 0x8000;
    }
    return (bits & 0x8000) ? bits ^ 0xffff : bits ^ 0x8000;
}

template <typename Scores, typename Output, typename Histogram>
inline void select_pairs(Scores scores, Output output, Histogram bins, uint32_t visible, uint32_t base) {
    if (visible <= limit) {
        for (uint32_t i = 0; i < limit; ++i) {
            output[i] = i < visible ? base + i : invalid;
        }
        return;
    }
    // Locate the score at rank 512. The second histogram only counts
    // candidates from the winning high-byte bucket.
    uint32_t rank = limit;
    uint32_t threshold = 0;
    for (uint32_t pass = 0; pass < 2; ++pass) {
        for (uint32_t i = 0; i < 256; ++i) {
            bins[i] = 0;
        }
        const uint32_t shift = pass == 0 ? 8 : 0;
        for (uint32_t i = 0; i < visible; ++i) {
            const uint32_t key = ordered(scores[i]);
            if (pass == 0 || (key & 0xff00) == threshold) {
                const uint32_t bin = (key >> shift) & 255;
                bins[bin] = bins[bin] + 1;
            }
        }
        for (uint32_t b = 256; b > 0; --b) {
            const uint32_t count = bins[b - 1];
            if (count >= rank) {
                threshold |= (b - 1) << shift;
                break;
            }
            rank -= count;
        }
    }
    // Write in position order, using only the earliest ties at the threshold.
    uint32_t n = 0;
    for (uint32_t i = 0; i < visible && n < limit; ++i) {
        const uint32_t key = ordered(scores[i]);
        if (key > threshold || (key == threshold && rank)) {
            output[n++] = base + i;
            if (key == threshold) {
                --rank;
            }
        }
    }
}

template <typename Scores, typename Output, typename Histogram>
inline void attention_indices(
    Scores scores,
    Output ids,
    Histogram bins,
    uint32_t visible,
    uint32_t offset,
    uint32_t slot,
    uint32_t start,
    uint32_t pos,
    uint32_t end) {
    // sparse_sdpa requires one contiguous sentinel tail. A short
    // window must be followed immediately by the selected pairs.
    constexpr uint32_t depth = 5120 + 128;
    const uint32_t count = pos < end ? (pos < 128 ? pos + 1 : 128) : 1;
    const uint32_t begin = pos < end ? pos + 1 - count : start;
    for (uint32_t i = 0; i < count; ++i) {
        ids[i] = slot * depth + (begin + i) % depth;
    }
    flash_history::select_pairs(scores, ids + count, bins, visible, offset);
    for (uint32_t i = count + 512; i < 640; ++i) {
        ids[i] = flash_history::invalid;
    }
}

}  // namespace flash_history

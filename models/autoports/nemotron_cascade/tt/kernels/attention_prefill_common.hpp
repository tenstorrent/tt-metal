// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace cascade_prefill {
constexpr uint32_t heads = Q_HEADS;
constexpr uint32_t lanes = KV_LANES;
static_assert(lanes <= 12 && (lanes == 1 || heads == 1));
// The first page of each stripe must have a valid key for every query.
// Otherwise a row with all scores masked starts its max at -infinity.
constexpr uint32_t active(uint32_t first) { return first / 128 + 1 < lanes ? first / 128 + 1 : lanes; }
constexpr uint32_t groups = 8 / heads;
// A traced single tile can be partially filled. Preserve the static
// length for larger chunks and for untraced partial dispatches.
constexpr uint32_t valid_length(uint32_t length, uint32_t valid) {
    return length == 32 && valid > 0 && valid < 32 ? valid : length;
}
constexpr uint32_t count(uint32_t length) { return ((length + 31) / 32) * groups; }
// Pair long traversals with short ones, putting the last, partial wave
// on the shortest queries to minimize tail imbalance.
constexpr uint32_t task(uint32_t i, uint32_t total) {
    const uint32_t pairs = total / 200;
    const uint32_t p = i / 200;
    const uint32_t j = i % 200;
    if (p >= pairs) {
        return total - pairs * 100 - 1 - j;
    }
    return j < 100 ? total - 1 - 100 * p - j : p * 100 + j - 100;
}
constexpr uint32_t half_row(uint32_t row, uint32_t half) { return (row / 16) * 1024 + half * 512 + (row % 16) * 32; }
constexpr uint32_t minimum(uint32_t x, uint32_t y) { return x < y ? x : y; }
}  // namespace cascade_prefill

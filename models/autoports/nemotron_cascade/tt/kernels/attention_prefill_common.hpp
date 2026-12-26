// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace cascade_prefill {
constexpr uint32_t heads = Q_HEADS;
constexpr uint32_t lanes = KV_LANES;
static_assert(lanes <= 12 && (lanes == 1 || heads <= 4));
// The first page of each stripe must have a valid key for every query.
// Otherwise a row with all scores masked starts its max at -infinity.
constexpr uint32_t active(uint32_t first) { return first / 128 + 1 < lanes ? first / 128 + 1 : lanes; }
constexpr uint32_t worker_count = PREFILL_WORKERS;
// Every stripe group occupies a contiguous interval within a wave.
// Keep the same rank within a group when a worker advances a wave.
constexpr uint32_t wave = lanes > 1 ? 96 : worker_count;
static_assert(wave % lanes == 0);
// A traced T32 uses metadata[2] directly. A traced T128 opts in
// with metadata[6] so existing call sites keep their static extent.
constexpr uint32_t valid_length(uint32_t length, uint32_t valid, uint32_t dynamic) {
    const bool tail = length == 32 || (length == 128 && dynamic == 1);
    return tail && valid > 0 && valid <= length ? valid : length;
}
// Use one independent worker for each of up to 32 head tiles when
// every valid input belongs to page zero. Keep the striped schedule
// for longer histories to exploit KV reuse.
constexpr bool single_page(uint32_t start, uint32_t length) {
#if (GQA_SUM_PROBE & 32)
    return heads == 4 && lanes == 12 && start + length <= 128 && start + ((length - 1) / 32) * 32 < 127;
#else
    return false;
#endif
}
constexpr uint32_t count(uint32_t length) { return (((length + 31) / 32) * 8 + heads - 1) / heads; }
constexpr uint32_t first_row(uint32_t item) { return item * heads / 8 * 32; }
constexpr uint32_t end_row(uint32_t item) { return ((item + 1) * heads + 7) / 8 * 32; }
// Pair descending and ascending waves of traversal lengths. The final
// partial wave uses the shortest of the remaining queries.
constexpr uint32_t task(uint32_t i, uint32_t total) {
    const uint32_t p = i / (2 * worker_count);
    const uint32_t j = i % (2 * worker_count);
    return j < worker_count ? total - 1 - worker_count * p - j : p * worker_count + j - worker_count;
}
constexpr uint32_t half_row(uint32_t row, uint32_t half) { return (row / 16) * 1024 + half * 512 + (row % 16) * 32; }
constexpr uint32_t minimum(uint32_t x, uint32_t y) { return x < y ? x : y; }
}  // namespace cascade_prefill

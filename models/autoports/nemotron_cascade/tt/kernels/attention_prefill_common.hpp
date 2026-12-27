// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "attention_query.hpp"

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
// With 110 workers, a T1024 dispatch has seven waves of nine
// groups. Two additional workers handle the last four heads on
// their own, using the same logical lanes and a local reduction.
constexpr bool extra = worker_count == 110 && lanes > 1;
constexpr bool serial = extra && heads == 2;
constexpr uint32_t wave = extra ? 108 : lanes > 1 ? 96 : worker_count;
constexpr uint32_t first_work(uint32_t core) { return serial ? 0 : core; }
constexpr uint32_t next_work = serial ? 1 : wave;
constexpr uint32_t work_limit(uint32_t total, uint32_t groups) {
    return serial ? lanes : (total - static_cast<uint32_t>(extra)) * groups;
}
static_assert(wave % lanes == 0);
// A traced T32 uses metadata[2] directly. A traced T128 opts in
// with metadata[6] so existing call sites keep their static extent.
constexpr uint32_t valid_length(uint32_t length, uint32_t valid, uint32_t dynamic) {
#ifdef CASCADE_LONG_TAILS
    // At least two pages ensure the helper workers and main groups
    // agree on a striped traversal independently of the query count.
    if ((length == 256 || length == 512 || length == 1024) && dynamic == 1 && valid > 128 && valid <= length) {
        return valid;
    }
#endif
    const bool tail = length == 32 || (length == 128 && dynamic == 1);
    return tail && valid > 0 && valid <= length ? valid : length;
}
// Use one independent worker for each of up to 32 head tiles when
// every valid input belongs to page zero. Keep the striped schedule
// for longer histories to exploit KV reuse.
constexpr bool single_page(uint32_t start, uint32_t length) {
    return heads == 4 && lanes == 12 && start + length <= 128 && start + ((length - 1) / 32) * 32 < 127;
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
#ifdef GQA_SHARE
static_assert(lanes == 12 && (heads == 4 || serial));
// Keep the same neighboring pair through all waves. On the 110-worker
// grid, the ninth group and any final singleton take unpaired low
// indices. The serial workers retain the halves of group zero.
constexpr bool paired(uint32_t i, uint32_t total) {
    return !serial && (!extra || (i % 9 < 8 && (i / 9 * 9 + ((i % 9) ^ 1)) < total - 1));
}
#endif
constexpr uint32_t work_item(uint32_t core, uint32_t i, uint32_t total) {
#ifdef GQA_SHARE
    if (serial) {
        return core - wave;
    }
    if (!extra) {
        return total - 1 - i;
    }
    return paired(i, total) ? total - 1 - (8 * (i / 9) + i % 9) : 1 + i / 9;
#else
    return serial ? core - wave : task(i, total);
#endif
}
constexpr uint32_t half_row(uint32_t row, uint32_t half) { return (row / 16) * 1024 + half * 512 + (row % 16) * 32; }
constexpr uint32_t minimum(uint32_t x, uint32_t y) { return x < y ? x : y; }
}  // namespace cascade_prefill

// SPDX-License-Identifier: Apache-2.0
#pragma once
// Included inside pf by cutoff.hpp.
namespace idle_bins {
static_assert(SHARDS == 6 && QUERIES == 8 && TOKENS == EPOCH && EPOCH == 512);
static_assert(SECOND_CUTOFF == 8192 && THIRD_CUTOFF == 32768 && FINAL_CUTOFF == 81920);
static_assert(FINE_BYTES == 4096 && SUMMARY_BYTES == 128 && RING_PAIRS == 3);
static_assert(CHUNK + TOP == 8192 && SPLIT_INDEX_ROWS);

constexpr uint32_t checkpoint(uint32_t processed) {
    // Work on the last 32768 keys before a collective. A matching
    // epoch is essential even if an edge used the ordinary cutoff.
    return processed < SECOND_CUTOFF                                       ? SECOND_CUTOFF
           : processed < THIRD_CUTOFF                                      ? THIRD_CUTOFF
           : processed >= FINAL_CUTOFF - 32768 && processed < FINAL_CUTOFF ? FINAL_CUTOFF
                                                                           : 0u;
}

inline void extend(uint32_t row, uint32_t base, uint32_t first, uint32_t n) {
    const auto keys = words(base);
    const auto fine = narrow_counts(row);
    const auto summary = words(row + FINE_BYTES);
    // A compaction invalidates all progress before touching the
    // histogram workspace. Thus these are append-only, ordered keys.
    // Either count is bounded by 4096, including a full tie.
    for (uint32_t i = first; i < n; ++i) {
        const auto bin = cutoff_bin(keys[i]);
        const auto group = bin >> 6;
        const auto a = fine[bin];
        const auto b = summary[group];
        fine[bin] = a + 1;
        summary[group] = b + 1;
    }
}

template <uint32_t Input>
inline __attribute__((always_inline)) void advance(uint32_t target, const uint32_t* sizes, BinProgress& progress) {
    if (progress.checkpoint != target) {
        progress.checkpoint = target;
        progress.turn = 0;
        for (auto& cursor : progress.cursor) {
            cursor = ~0u;
        }
    }
    const auto r = progress.turn++ & 3u;
    auto& cursor = progress.cursor[r];
    const auto n = sizes[r];
    const auto row = get_read_ptr(CUTOFF) + (Input == LOGITS ? 0 : 65536) + 8192 * r;
    if (cursor == ~0u) {
        if (n >= 8) {
            // Separate clearing from counting to bound work per poll.
            for (uint32_t j = 0; j < (FINE_BYTES + SUMMARY_BYTES) / 4; j += 16) {
#pragma GCC unroll 16
                for (uint32_t i = 0; i < 16; ++i) {
                    words(row)[j + i] = 0;
                }
            }
            cursor = 0;
        }
    } else if (cursor < n) {
        const auto base = Input == LOGITS ? get_read_ptr(SORT) : get_read_ptr(CUTOFF) + 131072;
        const auto limit = cursor + (Input == RING_INPUT ? 64 : 32);
        const auto next = n < limit ? n : limit;
        extend(row, base + 32768 * r, cursor, next);
        cursor = next;
    }
}

template <uint32_t Input>
inline void prepare(uint32_t processed, uint32_t total, const uint32_t* sizes, BinProgress& progress) {
    const auto target = checkpoint(processed);
    if (!target || total <= SHARDS * (target + 32)) {
        return;
    }
    static_assert(Input == LOGITS || Input == SECOND_LOGITS || Input == RING_INPUT);
    if constexpr (Input == RING_INPUT) {
        // A six-page group is pending and six more pages follow it.
        // Poll only. The normal read barrier and reserve still run.
        if (cb_pages_reservable_at_back(Input, 2 * 6 * 4)) {
            return;
        }
    } else if (cb_pages_available_at_front(Input, 2)) {
        return;
    }
    advance<Input>(target, sizes, progress);
}

inline void finish(uint32_t row, uint32_t input, uint32_t n, uint32_t r, const BinProgress* progress) {
    const auto cursor = progress ? progress->cursor[r] : ~0u;
    // A long untouched suffix is cheaper to build in one full pass.
    if (cursor > n || (n - cursor > 256 && n - cursor > 2 * cursor)) {
        packed_histogram(row, input, n);
    } else {
        extend(row, input, cursor, n);
    }
}
}  // namespace idle_bins

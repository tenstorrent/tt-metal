// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "mask_pairs.hpp"

namespace pf::score_ahead {
// Process a whole six-page key delivery in one reader iteration.
// The next DMA starts before we drain an older batch of scores.
constexpr uint32_t lead = NEMO_SCORE_AHEAD;
constexpr uint32_t depth = lead + 8;
static_assert(lead == 24 || lead == 48 || lead == 96);
static_assert(SHARDS == 6 && QUERIES == 8 && EPOCH == 512 && TOKENS == EPOCH);
static_assert(ring::PAGES == 6 && ring::DEPTH == 3 && key_filter::DELAY == 512);
static_assert(SAMPLE_THRESHOLD == 4 && sample_keys(262144, QUERIES) == 8192);
static_assert(SECOND_CUTOFF == 8192 && THIRD_CUTOFF == 32768 && FINAL_CUTOFF == 81920);

// Distances are keys from this reader's first key. Stop two pages
// behind the final group, restoring the normal private-page pipeline.
// Earlier groups keep at most lead + 1 pages outstanding. Adding six
// more before the next drain still fits both LOGITS aliases.
constexpr uint32_t target(uint32_t sent, bool last) {
    const auto ready = sent - 64;
    if (last) {
        return ready;
    }
    // Cross every cutoff in the first group publishing two pages
    // beyond it. At most seven pages are then visible beyond the
    // cutoff, plus six pending. TRISC waits for new masks at page 16.
    const auto checkpoint = ready >= FINAL_CUTOFF    ? FINAL_CUTOFF
                            : ready >= THIRD_CUTOFF  ? THIRD_CUTOFF
                            : ready >= SECOND_CUTOFF ? SECOND_CUTOFF
                                                     : 0u;
    const auto normal = sent > 32 * lead ? (sent - 32 * lead) & ~63u : 0u;
    return normal > checkpoint ? normal : checkpoint;
}

// Both the pilot and the input cursor are in full 32-key pages.
// Never cross an alias wrap or a possible 2048-key checkpoint.
constexpr uint32_t batch(uint32_t processed, uint32_t limit) {
    const auto page = processed / 32;
    const auto room = depth - (8192 / 32 + page) % depth;
    const auto boundary = 64 - (page & 63u);
    const auto available = (limit - processed) / 32;
    const auto n = available < 8 ? available : 8u;
    const auto contiguous = n < room ? n : room;
    return contiguous < boundary ? contiguous : boundary;
}
}  // namespace pf::score_ahead

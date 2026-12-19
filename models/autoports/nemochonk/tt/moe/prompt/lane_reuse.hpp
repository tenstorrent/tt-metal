// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "assignment.hpp"
#include "lane_plan.hpp"

// Each lane has a private list on every worker. Reorder that list only,
// so the planner does no extra work and its three transfers stay compact.
// Up and down readers see identical expert IDs and slot parity on a lane.
namespace lane_reuse {
constexpr uint32_t slots = lane_plan::words / lane_plan::stride - lane_plan::header;
constexpr uint32_t panels = lane_plan::marks - 1;
static_assert(lane_plan::rows == prompt_rows::local && lane_plan::header == 1 && assignment::lanes == 3);
static_assert((2 * slots + 512) * sizeof(uint32_t) <= 8192);

// 'order' contains halfword offsets relative to the start of the local
// list. Build a forward chain for each expert. A zero link marks a consumed
// record; unconsumed links are always strictly positive, including the end.
template <uint32_t lookahead, uint32_t drain = 0, typename List, typename Scratch>
inline void plan(uint32_t lane, uint32_t groups, List records, Scratch order) {
    constexpr uint32_t stride = lane_plan::stride;
    static_assert(drain == 0 || drain == 4 || drain == 5 || drain == 6);
    constexpr uint32_t tail = drain ? 8 : 64;
    constexpr uint32_t cap = drain == 6 ? 40 : 32;
    constexpr uint32_t slope = drain == 4 ? 4 : 5;
    auto next = order + slots;
    auto head = next + slots;
    for (uint32_t e = 0; e < 512; ++e) {
        head[e] = groups;
    }
    for (uint32_t i = groups; i; --i) {
        const uint32_t e = records[i * stride];
        next[i - 1] = head[e];
        head[e] = i - 1;
    }
#ifdef NEMO_TRIPLE_QUEUE
    uint32_t last[3] = {512, 512, 512};
#else
    uint32_t last[2] = {512, 512};
#endif
    uint32_t first = 0, p = 1;
    const uint32_t stop = groups > tail ? groups - tail : 0;
    for (uint32_t i = 0; i < groups; ++i) {
        const uint32_t remaining = first < stop ? stop - first : 0;
        const uint32_t window = remaining < lookahead ? remaining : lookahead;
#ifdef NEMO_TRIPLE_QUEUE
        const uint32_t slot = i % 3;
#else
        const uint32_t slot = i & 1;
#endif
        const uint32_t prev = last[slot];
        const uint32_t candidate = prev < 512 ? head[prev] : groups;
        // A cache hit may pull a much later result ahead of the next
        // weighted sum. Contract this displacement independently of
        // the search radius as the lane approaches its final panels.
        const uint32_t budget = remaining / slope;
        const uint32_t limit = drain ? (budget < cap ? budget : cap) : window / 2;
        const uint32_t pick =
            candidate < groups && candidate <= first + window && i - first <= limit ? candidate : first;
        const uint32_t offset = (pick + 1) * stride;
        const uint32_t expert = records[offset];
        order[i] = offset;
        last[slot] = expert;
        head[expert] = next[pick];
        next[pick] = 0;
        if (pick == first) {
            while (first < groups && !next[first]) {
                ++first;
            }
            // size(lane, M) is the required prefix, either converted
            // from the global mark or already in local units. Use the
            // matching index space when sending completions to ready().
            while (p <= panels && assignment::size(lane, records[p]) <= first) {
                records[p++] = assignment::index(lane, i) + 1;
            }
        }
    }
}
}  // namespace lane_reuse

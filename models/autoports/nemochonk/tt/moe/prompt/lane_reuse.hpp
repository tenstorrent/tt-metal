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
static_assert(lane_plan::rows == 4096 && lane_plan::header == 1 && assignment::lanes == 3);
static_assert((2 * slots + 512) * sizeof(uint32_t) <= 8192);

// 'order' contains halfword offsets relative to the start of the local
// list. Build a forward chain for each expert. A zero link marks a consumed
// record; unconsumed links are always strictly positive, including the end.
template <uint32_t lookahead, typename List, typename Scratch>
inline void plan(uint32_t lane, uint32_t groups, List records, Scratch order) {
    constexpr uint32_t stride = lane_plan::stride;
    constexpr uint32_t tail = 64;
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
    uint32_t last[2] = {512, 512};
    uint32_t first = 0, p = 1;
    const uint32_t stop = groups > tail ? groups - tail : 0;
    for (uint32_t i = 0; i < groups; ++i) {
        const uint32_t remaining = first < stop ? stop - first : 0;
        const uint32_t window = remaining < lookahead ? remaining : lookahead;
        const uint32_t prev = last[i & 1];
        const uint32_t candidate = prev < 512 ? head[prev] : groups;
        const uint32_t pick =
            candidate < groups && candidate <= first + window && i - first <= window / 2 ? candidate : first;
        const uint32_t offset = (pick + 1) * stride;
        const uint32_t expert = records[offset];
        order[i] = offset;
        last[i & 1] = expert;
        head[expert] = next[pick];
        next[pick] = 0;
        if (pick == first) {
            while (first < groups && !next[first]) {
                ++first;
            }
            // A global mark M requires the original lane prefix of
            // length size(lane, M). Keep the existing global comparison
            // in ready(): the last required ID + 1 releases at exactly
            // this new local iteration, even on a biased lane.
            while (p <= panels && assignment::size(lane, records[p]) <= first) {
                records[p++] = assignment::index(lane, i) + 1;
            }
        }
    }
}
}  // namespace lane_reuse

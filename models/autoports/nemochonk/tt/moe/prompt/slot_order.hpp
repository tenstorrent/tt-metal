// SPDX-License-Identifier: Apache-2.0
#pragma once

// One global slot per pair of (lane, weight buffer parity). A project's
// 96-tile half becomes writable on the next wrap around its 192-tile CB.
// If its expert is unchanged we still reserve and publish, omitting only
// the DMA. The up and down projections use the same logical order.
namespace slot_order {
constexpr uint32_t capacity = (4096 * 10 + 31 * 512) / 32;
constexpr uint32_t stride = 34;
static_assert(capacity * stride < 65536);

template <uint32_t extra, typename List>
inline auto offsets(List list) {
    return list + (capacity + 1) * stride + extra / 2;
}

// Use the scratch containing the now-retired route chunks as a forward
// chain. Each link is a higher index or 'groups'. Zero marks consumed
// entries. A selection advances exactly one chain. A panel becomes ready
// once the first unconsumed original record reaches its former watermark.
template <uint32_t lookahead, uint32_t tail, uint32_t balance, typename List, typename Scratch>
inline void plan(uint32_t groups, List records, List order, List marks, uint32_t panels, Scratch next, Scratch head) {
    for (uint32_t j = 0; j < 512; ++j) {
        head[j] = groups;
    }
    for (uint32_t j = groups; j; --j) {
        const uint32_t e = records[j * stride];
        next[j - 1] = head[e];
        head[e] = j - 1;
    }
    uint32_t last[6] = {512, 512, 512, 512, 512, 512};
    uint32_t first = 0, panel = 0;
    const uint32_t stop = groups > tail ? groups - tail : 0;
    for (uint32_t i = 0; i < groups; ++i) {
        // Balance 5 gives 6,5,5 groups on lanes 0,1,2 in every period.
        const uint32_t r = i & 15, lane = r % 3;
        // With equal assignment, the next visit to the same lane and
        // parity comes exactly six groups later on both weight planes.
        static_assert(balance == 0 || balance == 5);
        const uint32_t slot = balance ? 2 * lane + (((r / 3) + (lane ? i >> 4 : 0)) & 1) : i % 6;
        const uint32_t remaining = first < stop ? stop - first : 0;
        const uint32_t window = remaining < lookahead ? remaining : lookahead;
        const uint32_t prev = last[slot];
        const uint32_t candidate = prev < 512 ? head[prev] : groups;
        const uint32_t pick =
            candidate < groups && candidate <= first + window && i - first <= window / 2 ? candidate : first;
        const uint32_t offset = (pick + 1) * stride;
        const uint32_t expert = records[offset];
        order[i] = offset;
        last[slot] = expert;
        head[expert] = next[pick];
        next[pick] = 0;
        if (pick == first) {
            while (first < groups && next[first] == 0) {
                ++first;
            }
            while (panel < panels && marks[panel] <= first) {
                marks[panel++] = i + 1;
            }
        }
    }
}
}  // namespace slot_order

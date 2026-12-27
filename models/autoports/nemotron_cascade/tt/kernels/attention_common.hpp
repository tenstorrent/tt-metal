// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "attention_query.hpp"

namespace cascade_attention {
static_assert(BATCH_SIZE > 0 && BATCH_SIZE <= 16);
// Keep the same logical reduction tree for all continuous batch sizes.
// Each physical worker owns a power of two contiguous logical leaves.
constexpr uint32_t group = BATCH_SIZE == 1   ? 96
                           : BATCH_SIZE == 2 ? 48
                           : BATCH_SIZE <= 4 ? 24
                           : BATCH_SIZE <= 8 ? 12
                                             : 6;
// Each live sequence owns a contiguous group of 6, 12, 24, 48 or 96
// physical workers. Their leaves are still the same 96 ordered stripes.
// The 97th worker is a common zero source for all inactive rows.
#ifndef CASCADE_ADAPTIVE_GQA
#define CASCADE_ADAPTIVE_GQA 1
#endif
constexpr bool adaptive = CASCADE_ADAPTIVE_GQA && BATCH_SIZE > 1;
struct Assignment {
    uint32_t row;
    uint32_t lane;
    uint32_t slots;
};

template <typename Positions, typename Roots>
inline Assignment distribute(uint32_t core, Positions words, Roots roots) {
    // An allocation unit is six cores. Give each live row one unit, then
    // double the busiest row whose next expansion fits. A fixed-point
    // weight with four fractional bits retains exact order at 16 units.
    uint32_t load[BATCH_SIZE];
    uint32_t units[BATCH_SIZE];
    uint32_t free = 16;
    uint32_t smallest = 1u << 25, largest = 0;
    for (uint32_t row = 0; row < BATCH_SIZE; ++row) {
        load[row] = (words[2 * row + 1] + 1u) << 4;
        units[row] = (load[row] != 0);
        free -= units[row];
        if (load[row]) {
            smallest = load[row] < smallest ? load[row] : smallest;
            largest = load[row] > largest ? load[row] : largest;
        }
    }
    // With similar request lengths extra workers only increase DRAM
    // contention. Keep equal groups when the spread is at most 25%.
    if (free && 4 * largest <= 5 * smallest) {
        const uint32_t live = 16 - free;
        const uint32_t equal = live <= 1 ? 16 : live <= 2 ? 8 : live <= 4 ? 4 : live <= 8 ? 2 : 1;
        for (uint32_t row = 0; row < BATCH_SIZE; ++row) {
            units[row] *= equal;
        }
        free = 0;
    }
    while (free) {
        uint32_t peak = 0, owner = 0;
        for (uint32_t row = 0; row < BATCH_SIZE; ++row) {
            if (units[row] <= free && load[row] > peak) {
                owner = row;
                peak = load[row];
            }
        }
        if (!peak) {
            break;
        }
        free -= units[owner];
        units[owner] *= 2;
        load[owner] >>= 1;
    }

    Assignment result{BATCH_SIZE, core == 96 ? 0u : 1u, 6};
    uint32_t base = 0;
    for (uint32_t row = 0; row < BATCH_SIZE; ++row) {
        const uint32_t slots = 6 * units[row];
        roots[row] = slots ? base : 96;
        if (core - base < slots) {
            result = {row, core - base, slots};
        }
        base += slots;
    }
    return result;
}

constexpr uint32_t pages_for(uint32_t position) { return position == 0xffffffffu ? 0 : position / 128 + 1; }
constexpr uint32_t leaves(uint32_t pages) { return pages < 96 ? pages : 96; }
constexpr uint32_t span(uint32_t pages, uint32_t slots) {
    uint32_t s = 1;
    while (slots * s < leaves(pages)) {
        s *= 2;
    }
    return s;
}
constexpr uint32_t workers(uint32_t pages, uint32_t slots) {
    return (leaves(pages) + span(pages, slots) - 1) / span(pages, slots);
}
constexpr uint32_t stop(uint32_t pages, uint32_t lane, uint32_t slots) {
    const uint32_t limit = (lane + 1) * span(pages, slots);
    return limit < leaves(pages) ? limit : leaves(pages);
}
// Byte offset into a 32x32 bfloat16 tile of one 16-element half-row.
constexpr uint32_t half_row(uint32_t row, uint32_t half) { return (row / 16) * 1024 + half * 512 + (row % 16) * 32; }
}  // namespace cascade_attention

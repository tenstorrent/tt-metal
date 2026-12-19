// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

// All numbers name semaphores on the extra worker, never on a
// projection core. W2 banks return one independent credit per four
// completed W1 reads. A fast bank cannot release another bank's slot.
namespace lane_tiler {
constexpr uint32_t tiles = 0, records = 1, counter = 2, length = 3, credits = 4;
constexpr uint32_t step = 4;
template <uint32_t window>
constexpr bool release(uint32_t done, uint32_t groups) {
    static_assert(window == 8 || window == 16 || window == 24);
    // No final credit unless a subsequent group needs it.
    return done % step == 0 && done + window - step < groups;
}
template <uint32_t window>
constexpr uint32_t acquire(uint32_t g) {
    static_assert(window == 8 || window == 16 || window == 24);
    return g < window ? 0 : (g - window) / step + 1;
}
}  // namespace lane_tiler

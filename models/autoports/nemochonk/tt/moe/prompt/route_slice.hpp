// SPDX-License-Identifier: Apache-2.0
#pragma once

// The gate has 16 producers, and the planner has 56. A six-bit field
// holds every arrival without carrying into the preceding panel. Wait
// for a full prefix of fields, so later arrivals cannot mask a miss.
namespace route_slice {
#ifdef NEMO_ROUTE_ROWS
constexpr uint32_t rows = NEMO_ROUTE_ROWS;
#else
constexpr uint32_t rows = 224;
#endif
constexpr uint32_t slots = rows == 224 ? 4 : 5;
constexpr uint32_t digits = rows == 224 ? 8 : 6;
static_assert(rows % 56 == 0 && rows * 4 * slots >= 2048);

constexpr uint32_t shift(uint32_t panel) { return digits * (slots - 1 - panel % slots); }

constexpr uint32_t prefix(uint32_t panel) {
    constexpr uint32_t all = slots == 4 ? 0x01010101u : 0x01041041u;
    return all & (~0u << shift(panel));
}
}  // namespace route_slice

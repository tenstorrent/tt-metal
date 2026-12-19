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

#ifdef NEMO_SHORT_GATE
// Keep the standard four-byte counters. At T128 each of the 56
// workers can retire its first row as soon as two gate tiles finish.
static_assert(rows == 224 && slots == 4);
constexpr uint32_t release = 56;
#elif defined(NEMO_FRONT_GATE)
// Four complete 56-row waves fit in seven gate tiles. Nineteen
// releases use the existing twenty six-bit fields at T4096.
static_assert(rows == 280 && slots == 5 && digits == 6);
constexpr uint32_t release = 224;
static_assert(4096 <= release * slots * 4 && release % 56 == 0);
#else
constexpr uint32_t release = rows;
#endif

constexpr uint32_t shift(uint32_t panel) { return digits * (slots - 1 - panel % slots); }

constexpr uint32_t prefix(uint32_t panel) {
    constexpr uint32_t all = slots == 4 ? 0x01010101u : 0x01041041u;
    return all & (~0u << shift(panel));
}
}  // namespace route_slice

// SPDX-License-Identifier: Apache-2.0
#pragma once

// The gate has 16 producers and the ordinary planner has 56. Wait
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
#elif defined(NEMO_ROUTE_TEAM)
// Keep five six-bit gate counts per word. The planner needs a
// separate byte per release for the larger selector team.
constexpr uint32_t selectors = 72;
constexpr uint32_t release = NEMO_ROUTE_TEAM;
static_assert(rows == 280 && slots == 5 && (release == 216 || release == 288));
static_assert(release % selectors == 0 && 4096 <= release * slots * 4);
constexpr uint32_t ready_word(uint32_t p) { return 8 + p / 4; }
constexpr uint32_t ready_bit(uint32_t p) { return 1u << (8 * (3 - p % 4)); }
constexpr uint32_t ready_count(uint32_t p) { return selectors * (0x01010101u & ~(ready_bit(p) - 1u)); }
static_assert(ready_word((4096 - 1) / release) <= 12);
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
#ifdef NEMO_ROUTE_L1
// The planner is the only producer of address 6 on the 56 projection
// workers and 16 shortcut workers. A selector writes one private row
// of CB22. Its existing write fence covers both this copy and DRAM.
constexpr uint32_t inbox = 6;
inline void deliver(uint32_t planner, uint32_t row, uint32_t src) {
    auto base = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(inbox));
    noc_semaphore_wait_min(base, 1);
    noc_async_write_one_packet(src, get_noc_addr(planner >> 16, planner & 65535, *base + row * 128), 128);
}
#endif
#ifdef NEMO_SCORE_L1
// Projection arguments put the 16 tilers first, the 16 gate workers
// second, then all W2 and shortcut owners. The 56 selectors use W1
// bank order followed by W2. Rows 56..111 use a second scratch row.
constexpr uint32_t score_peer(uint32_t row) {
    const auto owner = row >= 56 ? row - 56 : row;
    return owner < 32 ? (owner / 4) * 2 + owner % 2 + (owner % 4 < 2 ? 16 : 0) : owner;
}
inline uint32_t score_base(uint32_t row) { return get_write_ptr(22) + (row >= 56 && row < 112 ? 4224 : 0); }
#endif
}  // namespace route_slice

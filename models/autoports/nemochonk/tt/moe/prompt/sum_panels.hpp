// SPDX-License-Identifier: Apache-2.0
#pragma once
// Record timestamps at equal intervals for both readiness granularities.
namespace sum_panels {
#ifdef NEMO_SHORT_EIGHT
// The two links pull four rows each. The final cutoff is the
// group count itself, leaving the five-slot preview untouched.
static_assert(NEMO_QUARTER_SUM == 3);
constexpr uint32_t rows = 8;
constexpr uint32_t cutoff(uint32_t panel) { return (panel + 1) & 15; }
static_assert(cutoff(0) == 1 && cutoff(14) == 15 && cutoff(15) == 0);
#elif defined(NEMO_QUARTER_SUM)
// The T128 header has space for four or eight marks. Each link
// pulls eight rows per burst, so no burst crosses a release.
constexpr uint32_t rows = NEMO_QUARTER_SUM == 3 ? 16 : 32;
static_assert(128 / rows <= 8);
#elif defined(NEMO_HALF_SUM) || defined(NEMO_SUM_SUBPANELS)
constexpr uint32_t rows = 64;
#else
constexpr uint32_t rows = 128;
#endif
#if NEMO_QUARTER_SUM >= 2
constexpr uint32_t stamp(uint32_t p) { return 8 + p / (32 / rows); }
#elif defined(NEMO_MOE_LARGE) && !defined(NEMO_MEDIUM_PLAN)
constexpr uint32_t stamp(uint32_t p) { return 8 + p / (256 / rows); }
#else
constexpr uint32_t stamp(uint32_t p) { return 8 + p / (128 / rows); }
#endif
#ifdef NEMO_WIDE_PLAN
constexpr uint32_t mark(uint32_t) { return 1; }
constexpr uint32_t extra = 0, counters = 16;
constexpr uint32_t credit(uint32_t p) { return p / 8 + (p >= 32 ? 4 : 0); }
static_assert(rows == 128 && credit(31) == 3 && credit(32) == 8 && credit(63) == 11);
#elif defined(NEMO_SUM_SUBPANELS)
// Leave the compact group records in place, including the first count.
// Their maximum uses one partial group per expert and full groups otherwise.
constexpr uint32_t mark(uint32_t n) { return (1 + (10 * n + 31 * 512) / 32) * 34; }
constexpr uint32_t extra = 128, counters = 16;
constexpr uint32_t credit(uint32_t p) { return p / 8 + (p >= 32 ? 4 : 0); }
static_assert(credit(31) == 3 && credit(32) == 8 && credit(63) == 11);
#else
constexpr uint32_t mark(uint32_t) { return 1; }
constexpr uint32_t extra = 0, counters = 8;
constexpr uint32_t credit(uint32_t p) { return p / 8; }
#endif
}  // namespace sum_panels

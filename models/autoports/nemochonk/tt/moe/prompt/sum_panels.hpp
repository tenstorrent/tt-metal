// SPDX-License-Identifier: Apache-2.0
#pragma once
// Record timestamps at equal intervals for both readiness granularities.
namespace sum_panels {
#if defined(NEMO_HALF_SUM) || defined(NEMO_SUM_SUBPANELS)
constexpr uint32_t rows = 64;
#else
constexpr uint32_t rows = 128;
#endif
#ifdef NEMO_MOE_LARGE
constexpr uint32_t stamp(uint32_t p) { return 8 + p / (256 / rows); }
#else
constexpr uint32_t stamp(uint32_t p) { return 8 + p / (128 / rows); }
#endif
#ifdef NEMO_SUM_SUBPANELS
// Leave the compact group records in place, including the first count.
// Their maximum uses one partial group per expert and full groups otherwise.
constexpr uint32_t mark(uint32_t n) { return (1 + (10 * n + 31 * 512) / 32) * 34; }
constexpr uint32_t extra = 128, counters = 16, credit = 8;
#else
constexpr uint32_t mark(uint32_t n) { return 1; }
constexpr uint32_t extra = 0, counters = 8, credit = 0;
#endif
}  // namespace sum_panels

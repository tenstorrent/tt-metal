// SPDX-License-Identifier: Apache-2.0
#pragma once
// The readiness metadata fits in the spare first record. The first
// sixteen pairs of timestamps still denote 128-row boundaries.
namespace sum_panels {
#ifdef NEMO_HALF_SUM
constexpr uint32_t rows = 64;
#else
constexpr uint32_t rows = 128;
#endif
#ifdef NEMO_MOE_LARGE
constexpr uint32_t stamp(uint32_t p) { return 8 + p / 2; }
#else
constexpr uint32_t stamp(uint32_t p) { return 8 + p / (128 / rows); }
#endif
}  // namespace sum_panels

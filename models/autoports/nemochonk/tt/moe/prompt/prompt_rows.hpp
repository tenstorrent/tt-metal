// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

// Shape of the local activation and preferred-lane schedule. Other
// prompt shapes retain their separate guards, panel and plan layouts.
namespace prompt_rows {
#ifdef NEMO_MEDIUM_PLAN
static_assert(NEMO_MEDIUM_PLAN == 1024 || NEMO_MEDIUM_PLAN == 2048);
constexpr uint32_t local = NEMO_MEDIUM_PLAN;
#else
constexpr uint32_t local = 4096;
#endif
constexpr uint32_t groups = (10 * local + 31 * 512) / 32;
constexpr uint32_t slots = (groups + 2) / 3;
static_assert(slots == (local == 1024 ? 272 : local == 2048 ? 379 : 592));
}  // namespace prompt_rows

// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Profiler buffer words the counter captures hold back until they are written after the kernel; the accumulate flush
// threshold keeps the same room free.

#pragma once

#include <cstdint>

#include "hostdev/profiler_common.h"

namespace kernel_profiler {

// One TS_DATA marker: the timer marker plus two payload words.
constexpr uint32_t TS_DATA_MARKER_WORDS = PROFILER_L1_MARKER_UINT32_SIZE + 2;

#if defined(PROFILE_RISCV_PMC)
// Up to five markers: counts, cycles and events, plus the upper pair on the Quasar data-movement cores.
constexpr uint32_t RISCV_PMC_HOLD_BACK_WORDS = 5 * TS_DATA_MARKER_WORDS;
#else
constexpr uint32_t RISCV_PMC_HOLD_BACK_WORDS = 0;
#endif

// Each capture family adds its words here.
constexpr uint32_t CAPTURE_HOLD_BACK_WORDS = RISCV_PMC_HOLD_BACK_WORDS;

}  // namespace kernel_profiler

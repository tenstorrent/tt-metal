// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Profiler buffer words the counter captures hold back until they are written after the kernel; the accumulate flush
// threshold keeps the same room free.

#pragma once

#include <cstdint>

#include "hostdev/profiler_common.h"

#if defined(PROFILE_NOC_COUNTERS) && !defined(PROFILE_STREAMING) && \
    (defined(ARCH_BLACKHOLE) || defined(ARCH_WORMHOLE) || defined(ARCH_WORMHOLE_B0) || defined(ARCH_QUASAR))
#include "perf_counters/noc_counters_inventory.h"
#endif

#if defined(PROFILE_ROUTER_COUNTERS) && !defined(PROFILE_STREAMING) && (defined(ARCH_BLACKHOLE) || defined(ARCH_QUASAR))
#include "perf_counters/router_counters_inventory.h"
#endif

namespace kernel_profiler {

// One TS_DATA marker: the timer marker plus two payload words.
constexpr uint32_t TS_DATA_MARKER_WORDS = PROFILER_L1_MARKER_UINT32_SIZE + 2;

#if defined(PROFILE_RISCV_PMC)
// Up to five markers: counts, cycles and events, plus the upper pair on the Quasar data-movement cores.
constexpr uint32_t RISCV_PMC_HOLD_BACK_WORDS = 5 * TS_DATA_MARKER_WORDS;
#else
constexpr uint32_t RISCV_PMC_HOLD_BACK_WORDS = 0;
#endif

#if defined(PROFILE_NOC_COUNTERS) && !defined(PROFILE_STREAMING) && \
    (defined(ARCH_BLACKHOLE) || defined(ARCH_WORMHOLE) || defined(ARCH_WORMHOLE_B0) || defined(ARCH_QUASAR))
// A header marker and one marker per pair of counters.
constexpr uint32_t NOC_COUNTERS_HOLD_BACK_WORDS =
    (1 + llk::perf::noc::selected_regs<PROFILE_NOC_COUNTERS>().size() * llk::perf::noc::NIU_NOCS / 2) *
    TS_DATA_MARKER_WORDS;
#else
constexpr uint32_t NOC_COUNTERS_HOLD_BACK_WORDS = 0;
#endif

#if defined(PROFILE_ROUTER_COUNTERS) && !defined(PROFILE_STREAMING) && (defined(ARCH_BLACKHOLE) || defined(ARCH_QUASAR))
// A header marker and one marker per pair of values.
constexpr uint32_t ROUTER_COUNTERS_HOLD_BACK_WORDS =
    (1 + (llk::perf::router::value_count(PROFILE_ROUTER_COUNTERS) + 1) / 2) * TS_DATA_MARKER_WORDS;
#else
constexpr uint32_t ROUTER_COUNTERS_HOLD_BACK_WORDS = 0;
#endif

// Each capture family adds its words here.
constexpr uint32_t CAPTURE_HOLD_BACK_WORDS =
    RISCV_PMC_HOLD_BACK_WORDS + NOC_COUNTERS_HOLD_BACK_WORDS + ROUTER_COUNTERS_HOLD_BACK_WORDS;

}  // namespace kernel_profiler

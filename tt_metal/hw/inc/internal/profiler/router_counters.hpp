// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Per-launch capture of the NoC router counters (tables in tt-llk perf_counters/router_counters_*.h): the BRISC
// firmware opens the window before it starts the other cores, the kernel entry closes it; on Quasar DM0 does both.

#pragma once

#if defined(ARCH_BLACKHOLE) && defined(COMPILE_FOR_BRISC) && defined(FW_BUILD)
#define ROUTER_COUNTERS_OPEN 1
#elif defined(ARCH_BLACKHOLE) && defined(COMPILE_FOR_BRISC) && !defined(DISPATCH_KERNEL)
#define ROUTER_COUNTERS_CLOSE 1
#elif defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM) && defined(FW_BUILD)
#define ROUTER_COUNTERS_OPEN 1
#define ROUTER_COUNTERS_CLOSE 1
#endif

// The streaming profiler has no TS_DATA path.
#if defined(PROFILE_ROUTER_COUNTERS) && defined(PROFILE_KERNEL) && !defined(PROFILE_STREAMING) && \
    (defined(ROUTER_COUNTERS_OPEN) || defined(ROUTER_COUNTERS_CLOSE))
#define ROUTER_COUNTERS_CAPTURE 1

#include "internal/profiler/tile_counter_markers.hpp"
#include "perf_counters/router_counters_hw.h"

namespace kernel_profiler {
namespace router_counters {

constexpr uint32_t kOption = PROFILE_ROUTER_COUNTERS;
constexpr auto kBanks = llk::perf::router::selected_bank_offsets<kOption>();
constexpr auto kVcs = llk::perf::router::selected_vcs<kOption>();
constexpr uint32_t kVcMask = kOption & llk::perf::router::VC_MASK_ALL;
constexpr bool kPerVc = (kOption & llk::perf::router::PER_VC) != 0;
constexpr uint32_t kTotal = llk::perf::router::value_count(kOption);
constexpr uint32_t kPairs = (kTotal + 1) / 2;
constexpr uint32_t kReservedWords = ROUTER_COUNTERS_HOLD_BACK_WORDS;
static_assert(kReservedWords == (1 + kPairs) * TS_DATA_MARKER_WORDS, "one header marker and one marker per pair");
static_assert((kOption & ~llk::perf::router::OPTION_VALID) == 0, "unknown bits in the router counter option");
static_assert(kBanks.size() != 0, "the router counter option selects no bank this architecture has");
static_assert(kVcMask != 0, "the router counter option selects no virtual channel");
static_assert(
    kTotal <= llk::perf::router::MAX_VALUES, "too many router counter values: select fewer banks or channels");

// The tt-llk table keeps its own copy of the register map; this build checks it against the metal header.
#define ROUTER_BANK_MATCHES(i, reg)                                                 \
    (llk::perf::router::router_banks[i].offset == (reg(0) - NOC_REGS_START_ADDR) && \
     (reg(1) - reg(0)) == llk::perf::router::ROUTER_VC_STRIDE)
static_assert(
    llk::perf::router::ROUTER_REGS_BASE == NOC_REGS_START_ADDR &&
        llk::perf::router::ROUTER_NOC_STRIDE == NOC_INSTANCE_OFFSET,
    "router counter registers do not start where the NoC registers do");
#if defined(ARCH_BLACKHOLE)
static_assert(
    ROUTER_BANK_MATCHES(0, PORT1_FLIT_COUNTER_LOWER) && ROUTER_BANK_MATCHES(1, PORT2_FLIT_COUNTER_LOWER),
    "router_banks disagrees with the PORT_FLIT_COUNTER registers");
#else
static_assert(
    ROUTER_BANK_MATCHES(0, PORT1_OUT_FLIT_COUNTER) && ROUTER_BANK_MATCHES(1, PORT2_OUT_FLIT_COUNTER) &&
        ROUTER_BANK_MATCHES(2, PORT3_OUT_FLIT_COUNTER) && ROUTER_BANK_MATCHES(3, PORT4_OUT_FLIT_COUNTER) &&
        ROUTER_BANK_MATCHES(4, PORT1_IN_FLIT_COUNTER) && ROUTER_BANK_MATCHES(5, PORT2_IN_FLIT_COUNTER) &&
        ROUTER_BANK_MATCHES(6, PORT3_IN_FLIT_COUNTER) && ROUTER_BANK_MATCHES(7, PORT4_IN_FLIT_COUNTER),
    "router_banks disagrees with the PORT_FLIT_COUNTER registers");
#endif
#undef ROUTER_BANK_MATCHES

}  // namespace router_counters
}  // namespace kernel_profiler

// The start values live in the firmware, which the BRISC kernel links against; end() turns them into the deltas.
#if defined(FW_BUILD)
uint32_t router_counters_values[kernel_profiler::router_counters::kTotal] __attribute__((used));
#else
extern uint32_t router_counters_values[kernel_profiler::router_counters::kTotal];
#endif

namespace kernel_profiler {
namespace router_counters {

// The first call stores the readings, the second turns them into deltas.
__attribute__((noinline)) void scan(bool delta) {
    uint32_t i = 0;
    for (uint32_t noc = 0; noc < llk::perf::router::ROUTER_NOCS; noc++) {
        for (uint32_t b = 0; b < kBanks.size(); b++) {
            uint32_t sum = 0;
            for (uint32_t k = 0; k < kVcs.size(); k++) {
                const uint32_t v = llk::perf::router::read(noc, kBanks[b], kVcs[k]);
                if (kPerVc) {
                    router_counters_values[i] = delta ? v - router_counters_values[i] : v;
                    i++;
                } else {
                    sum += v;
                }
            }
            if (!kPerVc) {
                router_counters_values[i] = delta ? sum - router_counters_values[i] : sum;
                i++;
            }
        }
    }
}

#if defined(ROUTER_COUNTERS_OPEN)
inline __attribute__((always_inline)) void begin() { scan(false); }
#endif

#if defined(ROUTER_COUNTERS_CLOSE)
// Holds back room for the markers so a kernel that fills the buffer does not drop them.
inline __attribute__((always_inline)) void reserve() { stackSize += kReservedWords; }

__attribute__((noinline)) void end() {
    stackSize -= kReservedWords;
    scan(true);
    emit_tile_counter_markers(
        kReservedWords,
        llk::perf::router::HEADER_MARKER_ID,
        llk::perf::router::PAIR_MARKER_ID_BASE,
        llk::perf::router::ROUTER_NOCS,
        kOption,
        kTotal,
        [](uint32_t i) { return router_counters_values[i]; });
}
#endif

}  // namespace router_counters
}  // namespace kernel_profiler

#endif

#if defined(ROUTER_COUNTERS_CAPTURE) && defined(ROUTER_COUNTERS_OPEN)
#define RouterCountersBegin() kernel_profiler::router_counters::begin()
#else
#define RouterCountersBegin()
#endif

#if defined(ROUTER_COUNTERS_CAPTURE) && defined(ROUTER_COUNTERS_CLOSE)
#define RouterCountersReserve() kernel_profiler::router_counters::reserve()
#define RouterCountersEnd() kernel_profiler::router_counters::end()
#else
#define RouterCountersReserve()
#define RouterCountersEnd()
#endif

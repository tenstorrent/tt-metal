// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <chrono>
#include <thread>

#include <client/TracyProfiler.hpp>
#include <gtest/gtest.h>

#include "impl/streaming_profiler/sync/clock_map.hpp"

namespace tt::tt_metal::streaming_profiler {
namespace {

TEST(StreamingProfilerTracyClock, PlacesHostCyclesOnTracyTimeline) {
    const int64_t anchor = tracy::Profiler::GetTime();
    TracyClock& clock = tracy_clock();

    // Put a TSC reading between two readings of Tracy's clock. Sample again afterwards
    // so that a late-delivered timestamp uses an interpolation between old samples.
    const int64_t before = tracy::Profiler::GetTime();
    const int64_t tsc = tsc_now();
    const int64_t after = tracy::Profiler::GetTime();
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    clock.sample();

    constexpr double tolerance_ns = 10'000;
    const double ns_per_tick = tracy::Profiler::GetTimerMul();
    const int64_t mapped = clock.to_tracy_time(tsc);
    EXPECT_GE(static_cast<double>(mapped - before) * ns_per_tick, -tolerance_ns);
    EXPECT_LE(static_cast<double>(mapped - after) * ns_per_tick, tolerance_ns);
    const double elapsed_ns = static_cast<double>(before - anchor) * ns_per_tick;
    const double bracket_ns = static_cast<double>(after - before) * ns_per_tick;
    EXPECT_NEAR(clock.timeline_ns(tsc, anchor), elapsed_ns, tolerance_ns + bracket_ns);
    EXPECT_EQ(clock.timeline_ns(tsc, mapped + 1), 0);
}

}  // namespace
}  // namespace tt::tt_metal::streaming_profiler

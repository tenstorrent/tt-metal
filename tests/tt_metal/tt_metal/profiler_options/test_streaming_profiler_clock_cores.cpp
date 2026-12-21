// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Host-only: the streaming profiler takes its wall-clock and check cores only from idle Ethernet cores that hold no
// application L1, and reserves them in the mesh's idle Ethernet L1 arena so no application lands there afterwards.

#include <gtest/gtest.h>

#include <memory>
#include <optional>
#include <vector>

#include "impl/buffers/idle_eth_l1_arena.hpp"
#include "impl/streaming_profiler/device_programs.hpp"

namespace tt::tt_metal::streaming_profiler {
namespace {

constexpr DeviceAddr kArenaBase = 0x20000;
constexpr uint32_t kArenaBytes = 0x10000;
constexpr uint32_t kChip = 3;
constexpr uint32_t kAppBytes = 64;
constexpr uint32_t kAppAlignment = 16;

// Four idle eth cores, one hop apart.
std::vector<CoreCoords> idle_row() {
    std::vector<CoreCoords> cores;
    for (uint32_t x = 0; x < 4; x++) {
        cores.push_back({.logical = {x, 0}, .virt = {20 + x, 25}, .phys = {20 + x, 1}});
    }
    return cores;
}

IdleEthCore at(const CoreCoords& core) { return {.chip = kChip, .core = core.logical}; }

class StreamingProfilerClockCores : public ::testing::Test {
protected:
    std::shared_ptr<IdleEthL1Arena> arena = std::make_shared<IdleEthL1Arena>(kArenaBase, kArenaBytes);
    std::vector<CoreCoords> idle = idle_row();
    std::vector<std::shared_ptr<IdleEthL1Allocation>> holds;
};

TEST_F(StreamingProfilerClockCores, SkipTheCoreAnApplicationHolds) {
    const auto app = arena->allocate({at(idle[0])}, kAppBytes, kAppAlignment);
    const auto [wall_clock, check] = reserve_clock_cores(*arena, kChip, idle, /*sync_check=*/true, holds);
    EXPECT_EQ(wall_clock.logical, idle[1].logical);
    ASSERT_TRUE(check.has_value());
    EXPECT_EQ(check->logical, idle[2].logical);
    EXPECT_FALSE(arena->is_reserved(at(idle[0])));
    EXPECT_TRUE(arena->is_reserved(at(idle[1])));
    EXPECT_TRUE(arena->is_reserved(at(idle[2])));
    EXPECT_FALSE(arena->is_reserved(at(idle[3])));
}

TEST_F(StreamingProfilerClockCores, KeepApplicationsOffTheirCores) {
    const auto [wall_clock, check] = reserve_clock_cores(*arena, kChip, idle, /*sync_check=*/true, holds);
    EXPECT_EQ(wall_clock.logical, idle[0].logical);
    ASSERT_TRUE(check.has_value());
    EXPECT_EQ(check->logical, idle[1].logical);
    EXPECT_ANY_THROW(arena->allocate({at(wall_clock)}, kAppBytes, kAppAlignment));
    EXPECT_ANY_THROW(arena->allocate({at(*check)}, kAppBytes, kAppAlignment));
    EXPECT_NO_THROW(arena->allocate({at(idle[2]), at(idle[3])}, kAppBytes, kAppAlignment));
}

TEST_F(StreamingProfilerClockCores, ReleaseTheirCoresWithTheHolds) {
    const auto [wall_clock, check] = reserve_clock_cores(*arena, kChip, idle, /*sync_check=*/false, holds);
    EXPECT_FALSE(check.has_value());
    EXPECT_EQ(holds.size(), 1u);
    holds.clear();
    EXPECT_TRUE(arena->is_free(at(wall_clock)));
}

TEST_F(StreamingProfilerClockCores, NeedAFreeCoreForEachClockCore) {
    std::vector<std::shared_ptr<IdleEthL1Allocation>> apps;
    for (const uint32_t i : {0u, 1u, 3u}) {
        apps.push_back(arena->allocate({at(idle[i])}, kAppBytes, kAppAlignment));
    }
    EXPECT_ANY_THROW(reserve_clock_cores(*arena, kChip, idle, /*sync_check=*/true, holds));
    holds.clear();
    const auto [wall_clock, check] = reserve_clock_cores(*arena, kChip, idle, /*sync_check=*/false, holds);
    EXPECT_EQ(wall_clock.logical, idle[2].logical);
    holds.clear();
    apps.push_back(arena->allocate({at(idle[2])}, kAppBytes, kAppAlignment));
    EXPECT_ANY_THROW(reserve_clock_cores(*arena, kChip, idle, /*sync_check=*/false, holds));
}

}  // namespace
}  // namespace tt::tt_metal::streaming_profiler

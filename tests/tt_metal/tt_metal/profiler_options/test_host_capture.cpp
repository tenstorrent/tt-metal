// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include "impl/profiler/host_capture.hpp"

namespace tt::tt_metal::host_capture {
namespace {

int program_a;
int program_b;
int internal_program;

Launch launch(uint64_t seq, uint64_t program_id = 0) { return Launch{seq, program_id, 0u}; }

TEST(LaunchTracker, ProgramsWithTheSameRuntimeIdAreToldApartByToken) {
    LaunchTracker t;
    t.begin(launch(0), &program_a);
    EXPECT_FALSE(t.take(&program_b).has_value());
    ASSERT_TRUE(t.pending().has_value());
    const auto open = t.take(&program_a);
    ASSERT_TRUE(open.has_value());
    EXPECT_EQ(open->launch.seq, 0u);
    EXPECT_FALSE(t.pending().has_value());
}

TEST(LaunchTracker, NoTokenTakesWhateverIsInFlight) {
    LaunchTracker t;
    EXPECT_FALSE(t.take().has_value());
    t.begin(launch(3, 42), &program_a);
    const auto open = t.take();
    ASSERT_TRUE(open.has_value());
    EXPECT_EQ(open->launch.program_id, 42u);
}

TEST(LaunchTracker, WaitingForAnInternalProgramLeavesTheUserLaunchOpen) {
    LaunchTracker t;
    t.begin(launch(0), &program_a);
    t.internal_started(&internal_program);
    t.internal_done(&internal_program);
    EXPECT_FALSE(t.take(&internal_program).has_value());
    EXPECT_TRUE(t.pending().has_value());
}

TEST(LaunchTracker, AnInternalProgramInTheWindowFlagsIt) {
    LaunchTracker t;
    t.begin(launch(0), &program_a);
    EXPECT_EQ(t.window_flags(*t.pending()), 0u);
    t.internal_started(&internal_program);
    EXPECT_EQ(t.window_flags(*t.pending()), FLAG_SERVICE_ACTIVE);
    t.internal_done(&internal_program);
    // It is gone again but ran inside the window.
    EXPECT_EQ(t.window_flags(*t.pending()), FLAG_SERVICE_ACTIVE);
}

TEST(LaunchTracker, AnInternalProgramThatStaysRunningFlagsTheNextLaunchFromItsStart) {
    LaunchTracker t;
    t.internal_started(&internal_program);
    EXPECT_TRUE(t.internal_active());
    t.begin(launch(0), &program_a);
    EXPECT_EQ(t.window_flags(*t.pending()), FLAG_SERVICE_ACTIVE);
    t.internal_done(&internal_program);
    EXPECT_FALSE(t.internal_active());
    t.take();
    t.begin(launch(1), &program_b);
    EXPECT_EQ(t.window_flags(*t.pending()), 0u);
}

}  // namespace
}  // namespace tt::tt_metal::host_capture

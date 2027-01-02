// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// SHM allocation tracking is off unless TT_METAL_SHM_TRACKING_DISABLED=0.

#include <gtest/gtest.h>

#include <chrono>
#include <cstdlib>
#include <optional>
#include <string>

#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include "impl/memory_tracking/memory_stats_shm.hpp"
#include "llrt/rtoptions.hpp"

namespace {

// Set (or clear) TT_METAL_SHM_TRACKING_DISABLED for the test's life and put the old value back.
class ScopedShmTrackingEnv {
public:
    explicit ScopedShmTrackingEnv(const std::optional<std::string>& value) {
        if (const char* old = std::getenv(name_)) {
            old_ = old;
        }
        apply(value);
    }
    ~ScopedShmTrackingEnv() { apply(old_); }

private:
    void apply(const std::optional<std::string>& value) {
        if (value.has_value()) {
            setenv(name_, value->c_str(), 1);
        } else {
            unsetenv(name_);
        }
    }
    static constexpr const char* name_ = "TT_METAL_SHM_TRACKING_DISABLED";
    std::optional<std::string> old_;
};

bool is_tracking_enabled(const std::optional<std::string>& disabled) {
    ScopedShmTrackingEnv disabled_env(disabled);
    tt::llrt::RunTimeOptions opts;
    return !opts.get_shm_tracking_disabled();
}

}  // namespace

TEST(RunTimeOptionsShmTracking, CPU_OffByDefault) { EXPECT_FALSE(is_tracking_enabled(std::nullopt)); }

TEST(RunTimeOptionsShmTracking, CPU_OneKeepsItOff) { EXPECT_FALSE(is_tracking_enabled("1")); }

TEST(RunTimeOptionsShmTracking, CPU_ZeroTurnsItOn) { EXPECT_TRUE(is_tracking_enabled("0")); }

// The old parser turned tracking on for these values.
TEST(RunTimeOptionsShmTracking, CPU_OtherValuesKeepItOff) {
    for (const char* value : {"", "false", "true"}) {
        EXPECT_FALSE(is_tracking_enabled(value)) << "value=\"" << value << "\"";
    }
}

class SharedMemoryStatsProviderTest : public ::testing::TestWithParam<bool> {};

INSTANTIATE_TEST_SUITE_P(TrackingDisabled, SharedMemoryStatsProviderTest, ::testing::Bool());

TEST_P(SharedMemoryStatsProviderTest, CPU_PerChipStatsAfterProcessExit) {
    using namespace tt::tt_metal;

    const auto asic_id = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    struct ShmCleanup {
        std::string name;
        ~ShmCleanup() { shm_unlink(name.c_str()); }
    } cleanup{"/tt_device_" + std::to_string(asic_id) + "_memory"};

    constexpr uint32_t local_chip = 0;
    constexpr uint32_t remote_chip = 1;
    SharedMemoryStatsProvider observer(asic_id, local_chip, false, false);
    ASSERT_TRUE(observer.is_initialized());
    observer.register_chip(remote_chip, true);
    observer.record_allocation(getpid(), 512, ShmBufferType::DRAM, local_chip);
    observer.record_allocation(getpid(), 256, ShmBufferType::DRAM, remote_chip);
    observer.record_allocation(getpid(), 32, ShmBufferType::CB, local_chip);

    const pid_t child = fork();
    ASSERT_NE(child, -1);
    if (child == 0) {
        {
            SharedMemoryStatsProvider departing(asic_id, local_chip, GetParam(), false);
            if (!departing.is_initialized()) {
                _exit(1);
            }
            departing.record_allocation(getpid(), 64, ShmBufferType::DRAM, local_chip);
            departing.record_allocation(getpid(), 128, ShmBufferType::DRAM, remote_chip);
            departing.record_deallocation(getpid(), 32, ShmBufferType::DRAM, remote_chip);
            departing.record_allocation(getpid(), 16, ShmBufferType::CB, local_chip);
        }
        // Keep the inherited observer alive in the parent.
        _exit(0);
    }

    int status = 0;
    ASSERT_EQ(waitpid(child, &status, 0), child);
    ASSERT_TRUE(WIFEXITED(status));
    ASSERT_EQ(WEXITSTATUS(status), 0);
    EXPECT_EQ(observer.get_device_stats().dram_allocated, 768u);
    EXPECT_EQ(observer.get_device_stats().cb_allocated, 32u);
    const auto chips = observer.get_chip_stats();
    ASSERT_EQ(chips.size(), 2u);
    EXPECT_EQ(chips[0].chip_id, local_chip);
    EXPECT_EQ(chips[0].dram_allocated, 512u);
    EXPECT_EQ(chips[0].cb_allocated, 32u);
    EXPECT_EQ(chips[1].chip_id, remote_chip);
    EXPECT_EQ(chips[1].dram_allocated, 256u);
}

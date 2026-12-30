// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <sys/wait.h>
#include <unistd.h>
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-logger/tt-logger.hpp>
#include "tt_metal/test_utils/env_vars.hpp"
#include "impl/context/metal_context.hpp"
#include "llrt/rtoptions.hpp"
#include "llrt/tt_cluster.hpp"
#include <tt-umd/firmware/firmware_info_provider.hpp>
#include <tt-umd/tt_device/tt_device.hpp>
#include <tt-umd/tt_device/tt_device_error.hpp>
#include <tt-umd/types/arch.hpp>

using namespace tt::tt_metal;

namespace tt::tt_metal {

// Helper function to create and close a device
static void open_and_close_device() {
    std::vector<ChipId> ids;
    for (ChipId id : tt::tt_metal::MetalContext::instance().get_cluster().mmio_chip_ids()) {
        ids.push_back(id);
    }
    ASSERT_GT(ids.size(), 0);
    const auto& dispatch_core_config = tt::tt_metal::MetalContext::instance().resolve_dispatch_core_config();

    // Open one unit mesh per MMIO chip. Multi-chip boards (e.g. P300) expose more than one
    // MMIO chip, so assert against the number of chips opened rather than hardcoding a single device.
    auto devices = distributed::MeshDevice::create_unit_meshes(
        ids, DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE, 1, dispatch_core_config);

    ASSERT_EQ(devices.size(), ids.size());
    for (auto& [id, device] : devices) {
        (void)id;
        device->close();
    }
}

TEST(TensixReleaseOwnership, BasicReleaseOwnership) {
    // Open and close a device
    open_and_close_device();

    // Release ownership of the MetalContext
    detail::ReleaseOwnership();

    // Verify context can be re-created by opening a device again
    open_and_close_device();
}

TEST(TensixReleaseOwnership, ReleaseOwnershipWithSubprocess) {
    // Open and close a device in the parent process
    open_and_close_device();

    // Release ownership of the MetalContext
    detail::ReleaseOwnership();

    // Find the test_clean_init executable
    std::filesystem::path current_exe = std::filesystem::canonical("/proc/self/exe");
    std::filesystem::path test_dir = current_exe.parent_path();
    std::filesystem::path test_clean_init_path = test_dir / "test_clean_init";

    ASSERT_TRUE(std::filesystem::exists(test_clean_init_path))
        << "Could not find test_clean_init executable at: " << test_clean_init_path;

    log_info(tt::LogTest, "Spawning subprocess: {}", test_clean_init_path.string());

    // Spawn a subprocess that runs test_clean_init
    pid_t pid = fork();

    if (pid == -1) {
        FAIL() << "Failed to fork subprocess";
    }

    if (pid == 0) {
        // Child process
        const char* args[] = {test_clean_init_path.c_str(), nullptr};
        execv(test_clean_init_path.c_str(), const_cast<char* const*>(args));

        // If execv returns, it failed
        log_error(tt::LogTest, "Failed to execute subprocess: {}", strerror(errno));
        _exit(1);
    }

    // Parent process - wait for child to complete
    int status;
    pid_t result = waitpid(pid, &status, 0);

    ASSERT_EQ(result, pid) << "waitpid failed";

    if (WIFEXITED(status)) {
        int exit_code = WEXITSTATUS(status);
        log_info(tt::LogTest, "Subprocess exited with code: {}", exit_code);
        ASSERT_EQ(exit_code, 0) << "Subprocess failed with exit code: " << exit_code;
    } else if (WIFSIGNALED(status)) {
        int signal = WTERMSIG(status);
        FAIL() << "Subprocess terminated by signal: " << signal;
    } else {
        FAIL() << "Subprocess terminated abnormally";
    }

    log_info(tt::LogTest, "Subprocess completed successfully, verifying parent can still open device");

    // Verify the parent process can still open a device after subprocess completes
    open_and_close_device();

    log_info(tt::LogTest, "Test passed: parent process successfully opened device after subprocess");
}

namespace {

constexpr const char* kTdpLimitEnvVar = "TT_METAL_TDP_LIMIT_WATTS";

// Firmware caps a limit request at the board's max_tdp_limit, which only Galaxy populates;
// elsewhere the cap collapses onto the board default, so the limit can only be lowered. Boards
// differ in their default, e.g. a harvested Galaxy defaults to and caps at 75 W, so the limit under
// test is set this far below the lowest default on the cluster.
constexpr uint32_t kTestTdpLimitMarginWatts = 5;

// The lowest limit firmware accepts.
constexpr uint32_t kFirmwareMinTdpLimitWatts = 50;

// Mirrors TDP_LIMIT_MIN_FIRMWARE_VERSION in UMD's firmware_utils.cpp, which is file-local there.
const umd::FirmwareBundleVersion kMinTdpLimitFirmware(19, 11, 0);

// Rebuilds the cluster with TT_METAL_TDP_LIMIT_WATTS set to `value`. The knob is read while a context builds its
// RunTimeOptions, so any existing context has to go first.
const Cluster& open_cluster_with_tdp_limit(const std::optional<std::string>& value) {
    if (value.has_value()) {
        setenv(kTdpLimitEnvVar, value->c_str(), /*overwrite=*/1);
    } else {
        unsetenv(kTdpLimitEnvVar);
    }
    if (MetalContext::instance_exists()) {
        detail::ReleaseOwnership();
    }
    return MetalContext::instance().get_cluster();
}

// Whether the chips of `cluster` have firmware that can be asked for a TDP limit. UMD has no query for this: it
// throws UninitializedDeviceError when the device has no firmware info provider.
bool has_firmware_info(const Cluster& cluster) {
    try {
        for (const ChipId chip_id : cluster.mmio_chip_ids()) {
            cluster.get_driver()->get_chip(chip_id)->get_tt_device()->get_firmware_info_provider();
        }
    } catch (const umd::error::UmdException<umd::error::UninitializedDeviceError>&) {
        return false;
    }
    return true;
}

// The limit firmware is enforcing on every PCIe-attached chip of `cluster`, since the limit is applied per ASIC.
std::map<ChipId, std::optional<uint32_t>> read_tdp_limits(const Cluster& cluster) {
    std::map<ChipId, std::optional<uint32_t>> limits;
    for (const ChipId chip_id : cluster.mmio_chip_ids()) {
        limits[chip_id] =
            cluster.get_driver()->get_chip(chip_id)->get_tt_device()->get_firmware_info_provider()->get_tdp_limit();
    }
    return limits;
}

// Restores TT_METAL_TDP_LIMIT_WATTS and drops the context it configured, so the tests that follow
// in this binary start from the environment they expect. Parsing of the variable itself is covered
// by the TdpLimitEnv tests in test_device_init_and_teardown.cpp, which need no device.
class TdpLimitFixture : public ::testing::Test {
protected:
    void SetUp() override {
        const char* prev = getenv(kTdpLimitEnvVar);
        prev_ = prev != nullptr ? std::optional<std::string>(prev) : std::nullopt;
    }

    void TearDown() override {
        if (prev_.has_value()) {
            setenv(kTdpLimitEnvVar, prev_->c_str(), /*overwrite=*/1);
        } else {
            unsetenv(kTdpLimitEnvVar);
        }
        if (MetalContext::instance_exists()) {
            detail::ReleaseOwnership();
        }
    }

private:
    std::optional<std::string> prev_;
};

}  // namespace

// The knob is optional, so nothing it can be handed may take a run down. This holds on any
// architecture: Wormhole cannot set a limit at all, and Blackhole firmware rejects one below the
// range it accepts. Both have to come out as a warning rather than a failed cluster open.
TEST_F(TdpLimitFixture, RejectedLimitDoesNotFailClusterOpen) { EXPECT_NO_THROW(open_cluster_with_tdp_limit("1")); }

// Surviving the rejection is not enough: firmware must still be enforcing what it was before.
TEST_F(TdpLimitFixture, RejectedLimitLeavesFirmwareUntouched) {
    const Cluster& cluster = open_cluster_with_tdp_limit(std::nullopt);
    if (!has_firmware_info(cluster)) {
        GTEST_SKIP() << "This device has no firmware info provider to read a TDP limit from";
    }
    const std::map<ChipId, std::optional<uint32_t>> before = read_tdp_limits(cluster);

    // 1 W is below the [50, 500] W window firmware accepts, so the write is refused and warned about.
    for (const auto& [chip_id, limit] : read_tdp_limits(open_cluster_with_tdp_limit("1"))) {
        EXPECT_EQ(limit, before.at(chip_id)) << "chip " << chip_id << " moved after a refused limit";
    }
}

// The whole lifecycle: the limit is applied, it outlives the cluster that set it, an unset knob
// leaves it alone, and the 0 sentinel puts the board default back. The last step is also cleanup.
TEST_F(TdpLimitFixture, LimitOutlivesClusterAndSentinelRestoresIt) {
    // Metal requires one architecture across the cluster, so the first chip gates this for all.
    const Cluster& cluster = open_cluster_with_tdp_limit(std::nullopt);
    const ChipId first_chip_id = *cluster.mmio_chip_ids().begin();
    if (cluster.arch() != tt::ARCH::BLACKHOLE || cluster.get_driver()
                                                         ->get_chip(first_chip_id)
                                                         ->get_tt_device()
                                                         ->get_firmware_info_provider()
                                                         ->get_firmware_version() < kMinTdpLimitFirmware) {
        GTEST_SKIP() << "TDP limit needs Blackhole with firmware " << kMinTdpLimitFirmware.to_string() << " or newer";
    }
    const std::map<ChipId, std::optional<uint32_t>> board_defaults = read_tdp_limits(cluster);
    uint32_t lowest_default = std::numeric_limits<uint32_t>::max();
    for (const auto& [chip_id, limit] : board_defaults) {
        ASSERT_TRUE(limit.has_value()) << "chip " << chip_id << " reports no TDP limit";
        lowest_default = std::min(lowest_default, *limit);
    }
    if (lowest_default < kFirmwareMinTdpLimitWatts + kTestTdpLimitMarginWatts) {
        GTEST_SKIP() << "Board default of " << lowest_default << " W leaves no room above the "
                     << kFirmwareMinTdpLimitWatts << " W firmware floor to lower the limit";
    }
    const uint32_t test_limit = lowest_default - kTestTdpLimitMarginWatts;

    for (const auto& [chip_id, limit] : read_tdp_limits(open_cluster_with_tdp_limit(std::to_string(test_limit)))) {
        EXPECT_EQ(limit, test_limit) << "chip " << chip_id << " did not take the limit";
    }
    for (const auto& [chip_id, limit] : read_tdp_limits(open_cluster_with_tdp_limit(std::nullopt))) {
        EXPECT_EQ(limit, test_limit) << "chip " << chip_id << " lost the limit when its cluster closed";
    }
    for (const auto& [chip_id, limit] :
         read_tdp_limits(open_cluster_with_tdp_limit(std::to_string(llrt::TDP_LIMIT_RESTORE_DEFAULT_SENTINEL)))) {
        EXPECT_EQ(limit, board_defaults.at(chip_id)) << "chip " << chip_id << " was not put back to its default";
    }
}

}  // namespace tt::tt_metal

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <gtest/gtest.h>

#include <exception>
#include <functional>
#include <optional>
#include <string>
#include <string_view>

#include "tests/tt_metal/tt_metal/common/multi_device_fixture.hpp"

#include "seam.hpp"

namespace command_list_ladder {

// A rung is  TEST_P(CommandListLadder, <rung id>_<name>)  with the body
//
//     replay_X(cross_seam(record_X(*mesh_device_), GetParam(), allocation_log()))
//
// Each test opens its own single device, so every rung starts from the same allocator state.
class CommandListLadder : public tt::tt_metal::MeshDeviceFixtureBase, public ::testing::WithParamInterface<Transport> {
protected:
    // A trace region keeps the lists' command buffers out of the DRAM the tensors are allocated from.
    CommandListLadder() :
        CommandListLadder(Config{.mesh_shape = MeshShape{1, 1}, .num_cqs = 1, .trace_region_size = (64 << 20)}) {}

    // For a suite that needs another device configuration.
    explicit CommandListLadder(const Config& config) : MeshDeviceFixtureBase(config) {}

    void SetUp() override {
        // The second place, with cross_seam(), that the Disk transport touches: remove this skip when cross_seam() can
        // save and load. It is here, not in cross_seam(), so that a skipped test does not open the device and record.
        if (GetParam() == Transport::Disk) {
            GTEST_SKIP() << "Known gap: there is no API yet to save a command list to disk and load it back";
        }
        MeshDeviceFixtureBase::SetUp();
        if (IsSkipped()) {
            return;
        }
        // Only a Wormhole n150 has been run. The hazard rungs (M3 bystander, both M8) fail, and do not skip, if the
        // allocator does not hand out the freed intermediate first; whether it does on Blackhole is not known.
        const auto arch = mesh_device_->arch();
        if (arch != tt::ARCH::WORMHOLE_B0 && arch != tt::ARCH::BLACKHOLE) {
            GTEST_SKIP() << "The command-list ladder requires Wormhole B0 or Blackhole hardware";
        }
        // Started here, once the device is open, so that it holds everything the record half allocates.
        allocation_log_.emplace();
    }

    void TearDown() override {
        allocation_log_.reset();
        MeshDeviceFixtureBase::TearDown();
    }

    // What the record half allocated on the device; cross_seam() needs it for Transport::ScrubRestore.
    AllocationLog& allocation_log() { return *allocation_log_; }

private:
    std::optional<AllocationLog> allocation_log_;
};

// Probes a known gap. fn is expected to throw an error whose message contains `substring`: the test is then skipped
// with that message. Any other error fails the test, and so does fn returning, because the gap has closed and the
// wrapper must go. Call it as the last statement of a test.
inline void expect_known_gap(std::string_view substring, const std::function<void()>& fn) {
    try {
        fn();
    } catch (const std::exception& e) {
        if (std::string_view(e.what()).find(substring) == std::string_view::npos) {
            FAIL() << "Expected the known gap \"" << substring << "\", but got: " << e.what();
        }
        // The substring first: it names the gap, and the error's own text can start with a file and a line.
        GTEST_SKIP() << "Known gap [" << substring << "]: " << e.what();
    }
    FAIL() << "The known gap \"" << substring << "\" has closed: remove the expect_known_gap wrapper";
}

}  // namespace command_list_ladder

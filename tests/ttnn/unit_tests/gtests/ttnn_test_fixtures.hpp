// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <exception>
#include <functional>
#include <random>
#include <string>
#include <string_view>

#include "gtest/gtest.h"

#include <tt_stl/assert.hpp>
#include <tt_stl/cleanup.hpp>

#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/discovery/cluster.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/utils/program_cache.hpp>

#include "tests/tt_metal/test_utils/env_vars.hpp"

#include "ttnn/device.hpp"
#include "ttnn/types.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "hostdevcommon/common_values.hpp"
#include "common/tt_backend_api_types.hpp"

using namespace tt::tt_metal;  // For test
using ttnn::Tensor;

namespace ttnn {
class TTNNFixtureBase : public ::testing::Test {
protected:
    int trace_region_size_ = DEFAULT_TRACE_REGION_SIZE;
    int l1_small_size_ = DEFAULT_L1_SMALL_SIZE;
    tt::ARCH arch_ = tt::ARCH::Invalid;
    size_t num_devices_ = 0;

public:
    bool check_dispatch_mode() {
        auto* slow_dispatch = getenv("TT_METAL_SLOW_DISPATCH_MODE");
        return slow_dispatch == nullptr;
    }

    TTNNFixtureBase() : TTNNFixtureBase(DEFAULT_TRACE_REGION_SIZE, DEFAULT_L1_SMALL_SIZE) {}

    TTNNFixtureBase(int trace_region_size, int l1_small_size) :
        trace_region_size_(trace_region_size), l1_small_size_(l1_small_size), num_devices_(GetNumAvailableDevices()) {
        std::srand(0);
        arch_ = tt::get_arch_from_string(tt::test_utils::get_umd_arch_name());
    }
};

class TTNNFixtureWithDevice : public TTNNFixtureBase {
protected:
    tt::tt_metal::distributed::MeshDevice* device_ = nullptr;
    std::shared_ptr<tt::tt_metal::distributed::MeshDevice> device_holder_;

    void SetUp() override {
        device_holder_ = ttnn::open_mesh_device(/*device_id=*/0, l1_small_size_, trace_region_size_);
        device_ = device_holder_.get();
    }

    void TearDown() override {
        if (device_holder_) {
            device_holder_->close();
            device_holder_.reset();
        }
        device_ = nullptr;
    }

    TTNNFixtureWithDevice() = default;

    TTNNFixtureWithDevice(int trace_region_size, int l1_small_size) :
        TTNNFixtureBase(trace_region_size, l1_small_size) {}
};

// CRTP-based fixture that shares the device across all tests in a parameterized test suite.
// Each derived class gets its own static device instance, providing isolation between suites
// while avoiding repeated device init/teardown within a suite.
//
// Usage:
//   class MyTests : public TTNNFixtureWithSuiteDevice<MyTests>,
//                   public ::testing::WithParamInterface<MyParams> {};
//
template <typename Derived>
class TTNNFixtureWithSuiteDevice : public TTNNFixtureBase {
    friend Derived;

    TTNNFixtureWithSuiteDevice() = default;

protected:
    static tt::tt_metal::distributed::MeshDevice* device_;
    static std::shared_ptr<tt::tt_metal::distributed::MeshDevice> device_holder_;

public:
    static void SetUpTestSuite() {
        device_holder_ = ttnn::open_mesh_device(/*device_id=*/0, DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE);
        device_ = device_holder_.get();
    }

    static void TearDownTestSuite() {
        if (device_holder_) {
            device_holder_->close();
            device_holder_.reset();
            device_ = nullptr;
        }
    }
};

template <typename Derived>
tt::tt_metal::distributed::MeshDevice* TTNNFixtureWithSuiteDevice<Derived>::device_ = nullptr;

template <typename Derived>
std::shared_ptr<tt::tt_metal::distributed::MeshDevice> TTNNFixtureWithSuiteDevice<Derived>::device_holder_ = nullptr;

class MultiCommandQueueSingleDeviceFixture : public TTNNFixtureBase {
protected:
    tt::tt_metal::distributed::MeshDevice* device_ = nullptr;
    std::shared_ptr<tt::tt_metal::distributed::MeshDevice> device_holder_;

    void SetUp() override {
        if (!check_dispatch_mode()) {
            GTEST_SKIP() << "Skipping test, since it can only be run in Fast Dispatch Mode.";
        }

        DispatchCoreType dispatch_core_type = DispatchCoreType::WORKER;
        if (arch_ == tt::ARCH::WORMHOLE_B0 and num_devices_ != 1) {
            log_warning(tt::LogTest, "Ethernet Dispatch not being explicitly used. Set this configuration in Setup()");
            dispatch_core_type = DispatchCoreType::ETH;
        }
        device_holder_ = tt::tt_metal::distributed::MeshDevice::create_unit_mesh(
            0, DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE, 2, DispatchCoreConfig{dispatch_core_type});
        device_ = device_holder_.get();
    }

    void TearDown() override {
        if (device_holder_) {
            device_holder_->close();
            device_holder_.reset();
        }
        device_ = nullptr;
    }
};

class MultiCommandQueueT3KFixture : public TTNNFixtureBase {
protected:
    std::map<tt::ChipId, std::shared_ptr<tt::tt_metal::distributed::MeshDevice>> devs;

    void SetUp() override {
        if (!check_dispatch_mode()) {
            GTEST_SKIP() << "Skipping test, since it can only be run in Fast Dispatch Mode.";
        }

        if (num_devices_ < 8 or arch_ != tt::ARCH::WORMHOLE_B0) {
            GTEST_SKIP() << "Skipping T3K Multi CQ test suite on non T3K machine.";
        }

        // Enable Ethernet Dispatch for Multi-CQ tests.
        devs = tt::tt_metal::distributed::MeshDevice::create_unit_meshes(
            {0, 1, 2, 3, 4, 5, 6, 7},
            DEFAULT_L1_SMALL_SIZE,
            DEFAULT_TRACE_REGION_SIZE,
            2,
            DispatchCoreConfig{DispatchCoreType::ETH});
    }

    void TearDown() override {
        for (auto& [_, dev] : devs) {
            dev->close();
        }
    }
};

// Forbids program cache misses until the returned object goes out of scope: an op that misses throws and names
// itself. Use it around a call that must reuse a cached program. Restores the previous setting on exit, so it may
// nest. A disabled cache never misses, so it would make the check pass vacuously.
[[nodiscard]] inline auto forbid_program_cache_misses(MeshDevice& device) {
    TT_FATAL(device.get_program_cache().is_enabled(), "the program cache is disabled, so no call can miss it");
    const bool previous = device.get_program_cache().cache_misses_allowed();
    device.set_program_cache_misses_allowed(false);
    return ttsl::make_cleanup([&device, previous] { device.set_program_cache_misses_allowed(previous); });
}

// Requires run() to miss the program cache. It runs with misses forbidden, so the op that misses throws before its
// program is built; ops that run() calls before it still run. Call run() again afterwards to build the program and
// check its output. With a non-empty op_name (e.g. "UnaryDeviceOperation"), the miss must come from that op, not from
// a helper op inside run().
template <typename Run>
void expect_program_cache_miss(MeshDevice& device, Run&& run, std::string_view op_name = {}) {
    try {
        const auto forbid = forbid_program_cache_misses(device);
        run();
    } catch (const std::exception& e) {
        const std::string_view what = e.what();
        if (what.find("cache misses are forbidden") == std::string_view::npos) {
            throw;
        }
        if (!op_name.empty() &&
            what.find("Device operation \"" + std::string(op_name) + "\"") == std::string_view::npos) {
            ADD_FAILURE() << "expected " << op_name << " to miss the program cache, but another op did: " << what;
        }
        return;
    }
    ADD_FAILURE() << "expected a program cache miss, but every op hit the cache";
}

}  // namespace ttnn

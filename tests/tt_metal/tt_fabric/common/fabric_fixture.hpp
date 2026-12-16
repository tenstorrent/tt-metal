// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "gtest/gtest.h"
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include "tt_metal/fabric/fabric.hpp"
#include <tt-metalium/discovery/cluster.hpp>
#include <hostdevcommon/common_values.hpp>
#include "tt_metal/test_utils/env_vars.hpp"
#include "impl/context/metal_context.hpp"
#include "tt_metal/fabric/control_plane.hpp"
#include "common/tt_backend_api_types.hpp"
#include <llrt/tt_cluster.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include "impl/program/program_impl.hpp"

#include <unordered_map>

namespace tt::tt_fabric::fabric_router_tests {

class ControlPlaneFixture : public ::testing::Test {
   protected:
       tt::ARCH arch_{tt::ARCH::Invalid};
       void SetUp() override {
           auto* slow_dispatch = getenv("TT_METAL_SLOW_DISPATCH_MODE");
           if (not slow_dispatch) {
               log_info(
                   tt::LogTest,
                   "Control plane test suite can only be run with slow dispatch or TT_METAL_SLOW_DISPATCH_MODE set");
               GTEST_SKIP();
           }
           // reserve max available planes
           uint8_t num_routing_planes = std::numeric_limits<uint8_t>::max();
           tt::tt_metal::MetalContext::instance().get_cluster().configure_ethernet_cores_for_fabric_routers(
               tt::tt_fabric::FabricConfig::FABRIC_2D, num_routing_planes);
       }

       void TearDown() override {
           // Reset the process-wide fabric config to DISABLED so the next test starts clean. set_fabric_config is
           // one-shot per process (metal_env.cpp: non-DISABLED -> non-DISABLED is a TT_FATAL), and tearing down to
           // DISABLED is always allowed. Without this, a test that set e.g. FABRIC_2D would make a subsequent test
           // that sets a different config (TORUS_Y / MGD_DEFAULT / per-mesh heterogeneous) abort with
           // "Tried to override previous value of fabric config".
           tt::tt_metal::MetalContext::instance().set_fabric_config(tt::tt_fabric::FabricConfig::DISABLED);
           tt::tt_metal::MetalContext::instance().get_cluster().configure_ethernet_cores_for_fabric_routers(
               tt::tt_fabric::FabricConfig::DISABLED);
       }
};

struct WorkerMemMap {
    uint32_t source_l1_buffer_address;
    uint32_t packet_payload_size_bytes;
    uint32_t test_results_address;
    uint32_t target_address;
    uint32_t notification_mailbox_address;
    uint32_t test_results_size_bytes;
};

class BaseFabricFixture : public ::testing::Test {
public:
    inline static tt::ARCH arch_;
    inline static std::map<ChipId, std::shared_ptr<tt::tt_metal::distributed::MeshDevice>> devices_map_;
    inline static std::vector<std::shared_ptr<tt::tt_metal::distributed::MeshDevice>> devices_;
    inline static bool slow_dispatch_;

    std::unordered_map<tt::tt_metal::distributed::MeshDevice*, std::vector<tt::tt_metal::distributed::MeshWorkload>>
        pending_async_workloads_;

    const std::vector<std::shared_ptr<tt::tt_metal::distributed::MeshDevice>>& get_devices() const { return devices_; }
    const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& get_device(ChipId id) const {
        return devices_map_.at(id);
    }

    void SetUp() override {
        auto num_devices = tt::tt_metal::GetNumAvailableDevices();
        if (num_devices < 2) {
            log_info(tt::LogTest, "Skipping fabric tests as there are less than 2 devices available");
            GTEST_SKIP();
        }
    }

    static void DoSetUpTestSuite(
        tt_fabric::FabricConfig fabric_config,
        std::optional<uint8_t> num_routing_planes = std::nullopt,
        tt_fabric::FabricTensixConfig fabric_tensix_config = tt_fabric::FabricTensixConfig::DISABLED,
        tt_fabric::FabricUDMMode fabric_udm_mode = tt_fabric::FabricUDMMode::DISABLED,
        size_t worker_l1_size = DEFAULT_WORKER_L1_SIZE) {
        slow_dispatch_ = getenv("TT_METAL_SLOW_DISPATCH_MODE");
        if (slow_dispatch_) {
            log_info(tt::LogTest, "Running fabric api tests with slow dispatch");
        } else {
            log_info(tt::LogTest, "Running fabric api tests with fast dispatch");
        }

        // Fabric Reliability Mode
        // Default to STRICT_SYSTEM_HEALTH_SETUP_MODE
        // If runtime option RELIABILITY_MODE is set, use the value from the runtime option
        tt::tt_fabric::FabricReliabilityMode reliability_mode =
            tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE;
        // Query runtime options for an env-parsed override
        auto reliability_mode_override = tt::tt_metal::MetalContext::instance().rtoptions().get_reliability_mode();
        if (reliability_mode_override.has_value()) {
            reliability_mode = reliability_mode_override.value();
        }
        log_info(tt::LogTest, "Fabric Reliability Mode: {}", enchantum::to_string(reliability_mode));

        // Set up all available devices
        arch_ = tt::get_arch_from_string(tt::test_utils::get_umd_arch_name());
        auto num_devices = tt::tt_metal::GetNumAvailableDevices();
        // Fabric cannot be run if we have < 2 devices
        if (num_devices < 2) {
            log_info(tt::LogTest, "Skipping fabric tests as fabric requires > 2 devices, but only saw {} devices", num_devices);
            GTEST_SKIP();
        }

        std::vector<ChipId> ids;
        ids.reserve(num_devices);
        for (unsigned int id = 0; id < num_devices; id++) {
            ids.push_back(id);
        }
        tt::tt_fabric::SetFabricConfig(
            fabric_config, reliability_mode, num_routing_planes, fabric_tensix_config, fabric_udm_mode);
        const auto& dispatch_core_config = tt::tt_metal::MetalContext::instance().resolve_dispatch_core_config();
        devices_map_ = tt::tt_metal::distributed::MeshDevice::create_unit_meshes(
            ids, DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE, 1, dispatch_core_config, {}, worker_l1_size);
        for (auto& [id, device] : devices_map_) {
            devices_.push_back(device);
        }
    }

    static void DoTearDownTestSuite() {
        for (auto& [id, device] : devices_map_) {
            device->close();
        }
        devices_map_.clear();
        devices_.clear();
        tt::tt_fabric::SetFabricConfig(tt::tt_fabric::FabricConfig::DISABLED);
    }

    static void SetUpTestSuite() { TT_THROW("SetUpTestSuite not implemented in BaseFabricFixture"); }

    static void TearDownTestSuite() { TT_THROW("TearDownTestSuite not implemented in BaseFabricFixture"); }

    // NOLINTNEXTLINE(readability-make-member-function-const)
    void RunProgramNonblocking(
        const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& device, tt::tt_metal::Program&& program) {
        pending_async_workloads_[device.get()].push_back(tt_metal::LaunchProgramAsync(*device, std::move(program)));
    }

    // NOLINTNEXTLINE(readability-make-member-function-const)
    void WaitForSingleProgramDone(const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& device) {
        tt::tt_metal::distributed::Finish(device->mesh_command_queue(0));
        pending_async_workloads_.erase(device.get());
    }

    // Utility function reused across tests to get address params
    static WorkerMemMap generate_worker_mem_map(
        const std::shared_ptr<tt_metal::distributed::MeshDevice>& device, Topology /*topology*/) {
        constexpr uint32_t PACKET_HEADER_RESERVED_BYTES = 45056;
        constexpr uint32_t DATA_SPACE_RESERVED_BYTES = 851968;
        constexpr uint32_t TEST_RESULTS_SIZE_BYTES = 128;

        uint32_t base_addr = device->allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1);
        uint32_t source_l1_buffer_address = base_addr + PACKET_HEADER_RESERVED_BYTES;
        uint32_t test_results_address = source_l1_buffer_address + DATA_SPACE_RESERVED_BYTES;
        uint32_t target_address = source_l1_buffer_address;
        uint32_t notification_mailbox_address = test_results_address + TEST_RESULTS_SIZE_BYTES;

        uint32_t packet_payload_size_bytes = get_tt_fabric_max_payload_size_bytes();

        return {
            source_l1_buffer_address,
            packet_payload_size_bytes,
            test_results_address,
            target_address,
            notification_mailbox_address,
            TEST_RESULTS_SIZE_BYTES};
    }
};

class Fabric1DFixture : public BaseFabricFixture {
protected:
    static void SetUpTestSuite() { BaseFabricFixture::DoSetUpTestSuite(tt::tt_fabric::FabricConfig::FABRIC_1D); }
    static void TearDownTestSuite() { BaseFabricFixture::DoTearDownTestSuite(); }
};

class Fabric2DFixture : public BaseFabricFixture {
protected:
    static void SetUpTestSuite() { BaseFabricFixture::DoSetUpTestSuite(tt::tt_fabric::FabricConfig::FABRIC_2D); }
    static void TearDownTestSuite() { BaseFabricFixture::DoTearDownTestSuite(); }
};

}  // namespace tt::tt_fabric::fabric_router_tests

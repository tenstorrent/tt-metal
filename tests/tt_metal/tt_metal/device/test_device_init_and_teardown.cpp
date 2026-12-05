// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <cstdlib>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/discovery/cluster.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include "hostdevcommon/common_values.hpp"
#include <tt-metalium/workload/program.hpp>
#include "impl/context/metal_context.hpp"
#include <tt-metalium/data_formats/data_format.hpp>
#include "tt_metal/test_utils/env_vars.hpp"
#include "llrt/get_platform_architecture.hpp"
#include "llrt/rtoptions.hpp"
#include <tt-umd/types/arch.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include "common/tt_backend_api_types.hpp"
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <llrt/tt_cluster.hpp>

namespace tt::tt_metal {

using std::vector;
using namespace tt;
using namespace tt::test_utils;

class DeviceParamFixture : public ::testing::TestWithParam<int> {
protected:
    tt::ARCH arch = tt::get_arch_from_string(get_umd_arch_name());
};

namespace unit_tests_common::basic::test_device_init {

/// @brief load_blank_kernels into all cores and will launch
/// @param device
/// @return
bool load_all_blank_kernels(const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
    bool pass = true;
    namespace m2 = tt::tt_metal;
    auto mesh_workload = distributed::MeshWorkload();

    CoreCoord compute_grid_size = mesh_device->compute_with_storage_grid_size();
    CoreRange all_cores = CoreRange(CoreCoord(0, 0), CoreCoord(compute_grid_size.x - 1, compute_grid_size.y - 1));

    // Metal 2.0 program. config_1xx applies only on Wormhole/Blackhole and is ignored on Quasar, so the same spec runs
    // on both.
    const m2::KernelSpecName DM_RISCV_1{"blank_dm_riscv_1"};
    const m2::KernelSpecName DM_RISCV_0{"blank_dm_riscv_0"};
    const m2::KernelSpecName COMPUTE{"blank_compute"};

    m2::KernelSpec dm_riscv_1_spec{
        .unique_id = DM_RISCV_1,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
        .hw_config = m2::DataMovementHardwareConfig{
            .config_1xx = m2::DataMovementHardwareConfig::DataMovement1XXConfig{
                .processor = tt::tt_metal::DataMovementProcessor::RISCV_1, .noc = tt::tt_metal::NOC::RISCV_1_default}}};
    m2::KernelSpec dm_riscv_0_spec{
        .unique_id = DM_RISCV_0,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
        .hw_config = m2::DataMovementHardwareConfig{
            .config_1xx = m2::DataMovementHardwareConfig::DataMovement1XXConfig{
                .processor = tt::tt_metal::DataMovementProcessor::RISCV_0, .noc = tt::tt_metal::NOC::RISCV_0_default}}};
    m2::KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = "tests/tt_metal/tt_metal/test_kernels/compute/blank.cpp",
        .hw_config = m2::ComputeHardwareConfig{}};

    m2::ProgramSpec spec{
        .name = "load_all_blank_kernels",
        .kernels = {dm_riscv_1_spec, dm_riscv_0_spec, compute_spec},
        .work_units = {{.name = "main", .kernels = {DM_RISCV_1, DM_RISCV_0, COMPUTE}, .target_nodes = all_cores}},
    };
    tt_metal::Program program(*mesh_device, spec);
    program.set_program_run_args(m2::ProgramRunArgs{});
    mesh_workload.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
    distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(), mesh_workload, true);
    return pass;
}
}  // namespace unit_tests_common::basic::test_device_init

namespace {
// gtest evaluates INSTANTIATE_TEST_SUITE_P generators at test-registration time, before
// --gtest_filter is applied, so the generator must not touch the device. Querying the device
// count there creates a MetalContext/Cluster in every process that runs this binary: it throws
// on hosts without silicon, and blocks on the CHIP_IN_USE lock in a child process spawned
// (e.g. by DispatchTelemetryHostL1WaitTest) while the parent owns the device.
constexpr int kAllDevices = -1;

unsigned int resolve_num_devices(int param) {
    return param == kAllDevices ? tt::tt_metal::GetNumAvailableDevices() : static_cast<unsigned int>(param);
}
}  // namespace

INSTANTIATE_TEST_SUITE_P(DeviceInit, DeviceParamFixture, ::testing::Values(1, kAllDevices));

TEST_P(DeviceParamFixture, DeviceInitializeAndTeardown) {
    unsigned int num_devices = resolve_num_devices(GetParam());
    ASSERT_TRUE(num_devices > 0);
    vector<ChipId> ids;
    for (ChipId id : tt::tt_metal::MetalContext::instance().get_cluster().mmio_chip_ids()) {
        ids.push_back(id);
    }
    const auto& dispatch_core_config = tt::tt_metal::MetalContext::instance().resolve_dispatch_core_config();
    auto devices = distributed::MeshDevice::create_unit_meshes(
        ids, DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE, 1, dispatch_core_config);
    for (auto& [id, device] : devices) {
        device->close();
    }
}

TEST_P(DeviceParamFixture, TensixDeviceLoadBlankKernels) {
    if (this->arch == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Not ported to Quasar: creates DataMovement and Compute kernels, which Quasar rejects";
    }
    unsigned int num_devices = resolve_num_devices(GetParam());
    unsigned int num_pci_devices = tt::tt_metal::GetNumPCIeDevices();
    if (num_devices > num_pci_devices) {
        GTEST_SKIP();
    }
    ASSERT_TRUE(num_devices > 0);
    vector<ChipId> ids;
    for (ChipId id : tt::tt_metal::MetalContext::instance().get_cluster().mmio_chip_ids()) {
        ids.push_back(id);
    }
    const auto& dispatch_core_config = tt::tt_metal::MetalContext::instance().resolve_dispatch_core_config();
    auto devices = distributed::MeshDevice::create_unit_meshes(
        ids, DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE, 1, dispatch_core_config);
    for (auto& [id, device] : devices) {
        ASSERT_TRUE(unit_tests_common::basic::test_device_init::load_all_blank_kernels(device));
    }
    for (auto& [id, device] : devices) {
        device->close();
    }
}

namespace {

using ::testing::HasSubstr;
using ::testing::ThrowsMessage;

// Restores DISABLED for FabricConfig even if a mesh open throws an error, so later tests in this binary are not left with fabric on
// from another test.
struct ScopedFabricConfig {
    explicit ScopedFabricConfig(tt::tt_fabric::FabricConfig config) {
        tt::tt_fabric::SetFabricConfig(config);
    }
    ~ScopedFabricConfig() { tt::tt_fabric::SetFabricConfig(tt::tt_fabric::FabricConfig::DISABLED); }

    ScopedFabricConfig(const ScopedFabricConfig&) = delete;
    ScopedFabricConfig& operator=(const ScopedFabricConfig&) = delete;
};

}  // namespace

// A single-host 1x1 fabric open is rejected: by DeviceManager when other chips in the fabric mesh stay closed, and by
// FabricFirmwareInitializer on a 1-chip cluster.
TEST(DeviceInitFabric, RejectsSingleHost1ChipMesh) {
    if (get_physical_architecture() == tt::ARCH::Invalid) {
        GTEST_SKIP() << "No TT hardware detected";
    }

    const auto& cluster = MetalContext::instance().get_cluster();
    if (cluster.is_mock_or_emulated()) {
        GTEST_SKIP() << "Mock/emule skips the fabric launch-size guard";
    }
    if (*MetalContext::instance().global_distributed_context().size() > 1) {
        GTEST_SKIP() << "Multi-host 1-local-chip meshes are allowed to launch fabric";
    }
    if (cluster.mmio_chip_ids().size() != cluster.all_chip_ids().size()) {
        GTEST_SKIP() << "Fast dispatch opens every chip if the 1x1 mesh maps to a remote chip";
    }

    const char* expected_error =
        cluster.number_of_devices() > 1 ? "is not active" : "requires at least 2 participating chips";
    ScopedFabricConfig fabric(tt::tt_fabric::FabricConfig::FABRIC_1D);
    EXPECT_THAT(
        [] {
            auto mesh_device =
                distributed::MeshDevice::create(distributed::MeshDeviceConfig(distributed::MeshShape{1, 1}));
            mesh_device->close();
        },
        ThrowsMessage<std::runtime_error>(HasSubstr(expected_error)));
}

constexpr const char* kTdpLimitEnvVar = "TT_METAL_TDP_LIMIT_WATTS";

// Restores TT_METAL_TDP_LIMIT_WATTS, so the tests that follow in this binary start from the
// environment they expect. These tests only parse the variable; what the cluster then does with it
// is covered by the TdpLimit tests in test_release_ownership.cpp, which rebuild the cluster.
class TdpLimitEnvFixture : public ::testing::Test {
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
    }

private:
    std::optional<std::string> prev_;
};

TEST_F(TdpLimitEnvFixture, CPU_ParsesEnvVar) {
    unsetenv(kTdpLimitEnvVar);
    EXPECT_FALSE(llrt::RunTimeOptions().get_tdp_limit_watts().has_value());

    // Exporting the variable empty is how a shared profile disables the knob without unsetting it.
    setenv(kTdpLimitEnvVar, "", /*overwrite=*/1);
    EXPECT_FALSE(llrt::RunTimeOptions().get_tdp_limit_watts().has_value());

    setenv(kTdpLimitEnvVar, "300", /*overwrite=*/1);
    EXPECT_EQ(llrt::RunTimeOptions().get_tdp_limit_watts(), 300u);

    setenv(kTdpLimitEnvVar, "0", /*overwrite=*/1);
    EXPECT_EQ(llrt::RunTimeOptions().get_tdp_limit_watts(), llrt::TDP_LIMIT_RESTORE_DEFAULT_SENTINEL);

    // rtoptions only decides whether the value is a watt count it can hold; whether firmware accepts
    // it is UMD's call at cluster open, so 600 parses even though it is outside the accepted range.
    setenv(kTdpLimitEnvVar, "600", /*overwrite=*/1);
    EXPECT_EQ(llrt::RunTimeOptions().get_tdp_limit_watts(), 600u);
}

// A typo must not quietly leave the run at full power, so parsing is strict. Neither of these is
// usable as a watt count: one is not a number, the other does not fit the uint32_t that holds it.
TEST_F(TdpLimitEnvFixture, CPU_MalformedEnvVarThrows) {
    setenv(kTdpLimitEnvVar, "abc", /*overwrite=*/1);
    EXPECT_ANY_THROW(llrt::RunTimeOptions());

    setenv(kTdpLimitEnvVar, "99999999999999999999", /*overwrite=*/1);
    EXPECT_ANY_THROW(llrt::RunTimeOptions());
}

}  // namespace tt::tt_metal

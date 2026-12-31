// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <cstdlib>
#include <sys/wait.h>
#include <unistd.h>
#include <numeric>
#include <cstring>

// Prefer to use API rather than internals in this
// test as we are testing end to end functionality
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/discovery/metal_env.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/fabric/fabric_types.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/mesh/mesh_config.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/discovery/system_mesh.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/mesh/sub_device.hpp>
#include "impl/program/program_impl.hpp"
#include "impl/kernels/kernel.hpp"

#include <tt-umd/types/arch.hpp>

// Internal access
#include "llrt/hal_types.hpp"
#include "dispatch/host_cq.hpp"
#include "impl/context/context_types.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "context/metal_env_accessor.hpp"
#include "device/mock_device_util.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/profiler/profiler_state.hpp"
#include "impl/profiler/profiler_state_manager.hpp"
#include "llrt/get_platform_architecture.hpp"
#include "tt_metal/tools/profiler/tt_metal_tracy.hpp"

#include <ttnn/graph/graph_query_op_constraints.hpp>
#include <ttnn/operations/ccl/all_gather/all_gather.hpp>
#include <ttnn/tensor/layout/page_config.hpp>
#include <ttnn/tensor/layout/tensor_layout.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/tensor/tensor_spec.hpp>
#include <ttnn/tensor/types.hpp>
#include <ttnn/types.hpp>

#include <functional>
#include <thread>
#include <chrono>
#include <optional>
#include <string>

namespace tt::tt_metal {

namespace {

constexpr int kExitBadNumDevices = 2;
constexpr int kExitBadMeshSize = 3;
constexpr int kExitWorkFailed = 5;
constexpr int kExitBufferVerificationFailed = 10;

// The Coexisting* tests open a 1-chip and a 2-chip mock cluster of the silicon arch next to the real device. Only a
// 1-chip Quasar mock descriptor exists (quasar_Q1.yaml), so they cannot run on Quasar until a 2-chip one is added.
constexpr const char* kQuasarNoTwoChipMockSkipReason =
    "Skipped on Quasar: needs a 2-chip mock cluster of the silicon arch, and only a 1-chip Quasar mock descriptor "
    "(quasar_Q1.yaml) exists.";

// Early skip for simulator/emulator runs. The arch is read from the simulator's descriptor directly: going through
// MetalContext (e.g. test_utils::get_umd_arch_name) would create the default context and hold a simulator session
// for the rest of the process, which breaks the later tests that open their own MetalEnv on the same socket.
// On silicon the Coexisting* helpers skip after their own short-lived arch probe.
#define SKIP_ON_QUASAR_SIMULATOR_NO_TWO_CHIP_MOCK()                                         \
    do {                                                                                    \
        const char* simulator_path = std::getenv("TT_METAL_SIMULATOR");                     \
        if (simulator_path != nullptr &&                                                    \
            tt::tt_metal::get_simulator_architecture(simulator_path) == tt::ARCH::QUASAR) { \
            GTEST_SKIP() << kQuasarNoTwoChipMockSkipReason;                                 \
        }                                                                                   \
    } while (0)

// Minimal Metal 2.0 ProgramSpec: one no-op DM kernel on node (0, 0). The processor/noc go through config_1xx
// (Wormhole/Blackhole) and are ignored on Quasar.
ProgramSpec MakeMinimalNoOpProgramSpec(
    const std::string& source = "void kernel_main() {}",
    DataMovementProcessor processor = DataMovementProcessor::RISCV_0,
    NOC noc = NOC::NOC_0) {
    const KernelSpecName kernel_id{"dm_kernel"};
    KernelSpec dm_kernel{
        .unique_id = kernel_id,
        .source = KernelSpec::SourceCode{source},
        .num_threads = 1,
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = processor,
                        .noc = noc,
                    },
            },
    };

    return ProgramSpec{
        .name = "context_noop",
        .kernels = {std::move(dm_kernel)},
        .work_units = {WorkUnitSpec{
            .name = "work_unit_0",
            .kernels = {kernel_id},
            .target_nodes = NodeCoord{0, 0},
        }},
    };
}

// Helper function to perform buffer operations and kernel launch on a MeshDevice.
// Uses a sharded MeshBuffer so this works on both single- and multi-device meshes.
void PerformDeviceWork(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    uint32_t data_pattern,
    const std::string& process_name,
    const std::string& kernel_identifier) {
    constexpr uint32_t kElementsPerShard = 1024;
    constexpr uint32_t kShardSize = kElementsPerShard * sizeof(uint32_t);

    const size_t num_rows = mesh_device->num_rows();
    const size_t num_cols = mesh_device->num_cols();
    const size_t num_devices = mesh_device->num_devices();

    distributed::ShardedBufferConfig buffer_config{
        .global_size = kShardSize * num_devices,
        .global_buffer_shape = {kElementsPerShard * num_rows, num_cols},
        .shard_shape = {kElementsPerShard, 1},
        .shard_orientation = ShardOrientation::ROW_MAJOR,
    };
    distributed::DeviceLocalBufferConfig local_config{
        .page_size = kShardSize,
        .buffer_type = BufferType::DRAM,
    };
    auto mesh_buffer = distributed::MeshBuffer::create(buffer_config, local_config, mesh_device.get());

    std::vector<uint32_t> write_data(kElementsPerShard * num_devices);
    std::iota(write_data.begin(), write_data.end(), data_pattern);

    auto& mesh_cq = mesh_device->mesh_command_queue(0);
    distributed::EnqueueWriteMeshBuffer(mesh_cq, mesh_buffer, write_data, false);

    std::vector<uint32_t> read_data;
    distributed::EnqueueReadMeshBuffer(mesh_cq, read_data, mesh_buffer, true);

    if (read_data != write_data) {
        throw std::runtime_error("Buffer read/write verification failed");
    }

    distributed::MeshCoordinateRange device_range = distributed::MeshCoordinateRange(mesh_device->shape());
    // A no-op kernel only validates the create / JIT / dispatch pipeline,
    // so a single worker core is sufficient. (0, 0) is always a logical
    // compute core regardless of dispatch-core configuration.
    std::string kernel_src = "void kernel_main() {\n    // " + kernel_identifier + "\n}";

    Program program(
        *mesh_device, MakeMinimalNoOpProgramSpec(kernel_src, DataMovementProcessor::RISCV_1, NOC::RISCV_1_default));

    distributed::MeshWorkload workload;
    workload.add_program(device_range, std::move(program));
    distributed::EnqueueMeshWorkload(mesh_cq, workload, true);

    log_info(tt::LogTest, "{}: Successfully completed buffer ops and kernel launch", process_name);
}

[[noreturn]] void RunChildWithVisibleDevices(
    const std::string& visible_devices,
    size_t expected_num_chips,
    uint32_t data_pattern,
    const std::string& child_name) {
    setenv("TT_VISIBLE_DEVICES", visible_devices.c_str(), 1);

    MetalEnv child_env;

    auto child_num_devices = child_env.get_num_pcie_devices();
    log_info(tt::LogTest, "{}: TT_VISIBLE_DEVICES={}, num_devices={}", child_name, visible_devices, child_num_devices);
    if (child_num_devices != expected_num_chips) {
        _exit(kExitBadNumDevices);
    }

    auto child_mesh_shape = child_env.get_system_mesh().shape();
    auto child_mesh_device =
        distributed::MeshDevice::open_mesh_device(child_env, distributed::MeshDeviceConfig(child_mesh_shape));
    // The system mesh shape may be smaller than expected_num_chips when chips are not fabric-connected
    // (e.g. standalone PCIe cards without direct chip-to-chip links). Verify at least one device opened.
    if (child_mesh_device->num_devices() == 0) {
        _exit(kExitBadMeshSize);
    }
    log_info(
        tt::LogTest,
        "{}: opened MeshDevice with {} device(s) (expected up to {})",
        child_name,
        child_mesh_device->num_devices(),
        expected_num_chips);

    try {
        PerformDeviceWork(child_mesh_device, data_pattern, child_name, child_name + " kernel");
    } catch (const std::exception& e) {
        log_error(tt::LogTest, "{}: Work failed: {}", child_name, e.what());
        if (std::string(e.what()).find("Buffer read/write verification failed") != std::string::npos) {
            _exit(kExitBufferVerificationFailed);
        }
        _exit(kExitWorkFailed);
    }

    _exit(0);
}

tt::tt_metal::TensorSpec MakeAllGatherInputSpec() {
    return tt::tt_metal::TensorSpec(
        ttnn::Shape(ttnn::Array4D{4, 2, 5 * 32, 7 * 32}),
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::L1_MEMORY_CONFIG));
}

ttnn::graph::ConstraintQueryResponse RunAllGatherConstraintQuery(distributed::MeshDevice* device) {
    auto sharded_topology = TensorTopology::create_sharded_tensor_topology(device->shape(), /*shard_dim=*/0);
    ttnn::graph::DistributedTensorSpec dist_input{MakeAllGatherInputSpec(), sharded_topology};

    return ttnn::graph::query_op_constraints(
        [](auto&&... args) { return ttnn::all_gather(std::forward<decltype(args)>(args)...); },
        device,
        dist_input,
        /*dim=*/3,
        /*cluster_axis=*/std::optional<uint32_t>(1));
}

struct LegacyMockFabricCleanup {
    bool active = false;
    ~LegacyMockFabricCleanup() {
        if (active) {
            tt_fabric::SetFabricConfig(tt_fabric::FabricConfig::DISABLED);
            experimental::disable_mock_mode();
        }
    }
};

std::optional<std::string> SaveEnv(const char* name) {
    const char* value = getenv(name);
    if (value == nullptr) {
        return std::nullopt;
    }
    return std::string(value);
}

void RestoreEnv(const char* name, const std::optional<std::string>& value) {
    if (value.has_value()) {
        setenv(name, value->c_str(), /*overwrite=*/1);
    } else {
        unsetenv(name);
    }
}

// Enables the device profiler + host-device sync env flags for the object's lifetime, restoring
// them on destruction. The flags are read when a context's RunTimeOptions is constructed, so drop
// any existing context here and on teardown.
struct ScopedProfilerSyncEnv {
    ScopedProfilerSyncEnv() {
        prev_device_profiler_ = SaveEnv("TT_METAL_DEVICE_PROFILER");
        prev_profiler_sync_ = SaveEnv("TT_METAL_PROFILER_SYNC");
        setenv("TT_METAL_DEVICE_PROFILER", "1", /*overwrite=*/1);
        setenv("TT_METAL_PROFILER_SYNC", "1", /*overwrite=*/1);
        if (MetalContext::instance_exists()) {
            tt::tt_metal::detail::ReleaseOwnership();
        }
    }
    ~ScopedProfilerSyncEnv() {
        RestoreEnv("TT_METAL_PROFILER_SYNC", prev_profiler_sync_);
        RestoreEnv("TT_METAL_DEVICE_PROFILER", prev_device_profiler_);
        if (MetalContext::instance_exists()) {
            tt::tt_metal::detail::ReleaseOwnership();
        }
    }

    std::optional<std::string> prev_device_profiler_;
    std::optional<std::string> prev_profiler_sync_;
};

// Enqueues a single no-op kernel on one worker core of `target`, exercising the full
// create-program / create-kernel / JIT-compile / enqueue-workload pipeline for that context.
void RunNoOpProgram(distributed::MeshDevice& target, const std::string& label) {
    // Single worker core; see comment in PerformDeviceWork.
    Program program(target, MakeMinimalNoOpProgramSpec());
    // The program must be bound to the target's context, not the default (silicon) one. This matters
    // when a silicon context and mock contexts coexist.
    EXPECT_EQ(program.impl().get_context_id(), target.impl().get_context_id()) << label;
    distributed::MeshCoordinateRange device_range = distributed::MeshCoordinateRange(target.shape());

    distributed::MeshWorkload workload;
    workload.add_program(device_range, std::move(program));
    distributed::EnqueueMeshWorkload(target.mesh_command_queue(0), workload, true);
    log_info(tt::LogTest, "Successfully enqueued no-op program on {}", label);
}

// The real (silicon) device takes DEFAULT_CONTEXT_ID and must keep the device profiler active when
// profiling + host-device sync were requested.
void ExpectDeviceProfilerActiveOnSilicon(distributed::MeshDevice& silicon_mesh_device) {
    const ContextId silicon_context_id = silicon_mesh_device.impl().get_context_id();
    EXPECT_EQ(silicon_context_id, DEFAULT_CONTEXT_ID);
    EXPECT_TRUE(MetalContext::instance(silicon_context_id).rtoptions().get_profiler_enabled())
        << "Test expects device profiler option to be enabled.";
    EXPECT_TRUE(MetalContext::instance(silicon_context_id).rtoptions().get_profiler_sync_enabled())
        << "Test expects profiler host-device sync to be enabled.";
    EXPECT_TRUE(getDeviceProfilerState(silicon_mesh_device.impl().metal_env()))
        << "Device profiler must remain enabled on the real device";

    // The silicon context is the one attached to the process-wide profiler, which serves the handle-less APIs.
    const ProfilerStateManager* attached = nullptr;
    ProfilerRegistry::instance().with_sole_attached([&](const ProfilerStateManager* psm) { attached = psm; });
    EXPECT_EQ(attached, silicon_mesh_device.impl().metal_context().profiler_state_manager().get());
    EXPECT_NO_THROW(experimental::GetLatestProgramsPerfData());
    EXPECT_NO_THROW(experimental::GetAllProgramsPerfData());
}

// Even though profiling + sync were requested, the device profiler must never be started on a
// mock/emulated context.
void ExpectDeviceProfilerSkippedOnMock(distributed::MeshDevice& mock_mesh_device) {
    const ContextId mock_context_id = mock_mesh_device.impl().get_context_id();
    ASSERT_NE(mock_context_id, DEFAULT_CONTEXT_ID);
    ASSERT_TRUE(MetalContext::instance(mock_context_id).get_cluster().is_mock_or_emulated());
    EXPECT_FALSE(getDeviceProfilerState(mock_mesh_device.impl().metal_env()))
        << "getDeviceProfilerState() must be false for a mock context even when profiling is requested";
    const auto& profiler_state_manager = MetalContext::instance(mock_context_id).profiler_state_manager();
    ASSERT_NE(profiler_state_manager, nullptr);
    for (auto device_id : mock_mesh_device.get_device_ids()) {
        EXPECT_FALSE(profiler_state_manager->device_profiler_map.contains(device_id))
            << "Device profiler was started on mock device " << device_id
            << " -- it must be skipped for mock/emulated clusters";
    }
    EXPECT_FALSE(profiler_state_manager->attached_to_registry)
        << "A mock context must not attach to the process-wide profiler";

#if defined(TRACY_ENABLE)
    // The trace hooks must act on the mock mesh's own (empty) profiler state and never reach the silicon profiler's.
    // The chip id is one the silicon profiler cannot know, so a hook that wrongly used the silicon state would throw.
    const std::vector<ChipId> unknown_device_ids{100000};
    constexpr uint32_t trace_id = 0;
    EXPECT_NO_THROW({
        TracyTTMetalBeginMeshTrace(mock_mesh_device.impl(), unknown_device_ids, trace_id);
        TracyTTMetalReplayMeshTrace(mock_mesh_device.impl(), unknown_device_ids, trace_id);
        TracyTTMetalEndMeshTrace(mock_mesh_device.impl(), unknown_device_ids, trace_id);
    });
#endif
}

// Once the silicon env is destroyed, nothing is attached to the process-wide profiler and the handle-less getters
// return nothing.
void ExpectNoProfiledContext() {
    const ProfilerStateManager* attached = nullptr;
    ProfilerRegistry::instance().with_sole_attached([&](const ProfilerStateManager* psm) { attached = psm; });
    EXPECT_EQ(attached, nullptr);
    EXPECT_TRUE(experimental::GetLatestProgramsPerfData().empty());
    EXPECT_TRUE(experimental::GetAllProgramsPerfData().empty());
}

// Shared body: open a real silicon mesh first, then two mock meshes on the same arch. When
// `expect_profiler` is set, also check the profiler stays on for silicon but is skipped for mock.
void RunCoexistingMockAndSiliconDevice(bool expect_profiler) {
    // Create silicon mesh
    MetalEnv silicon_env;
    const tt::ARCH silicon_arch = silicon_env.get_device_properties().arch();
    if (silicon_arch == tt::ARCH::QUASAR) {
        GTEST_SKIP() << kQuasarNoTwoChipMockSkipReason;
    }

    auto mesh_shape = silicon_env.get_system_mesh().shape();
    auto mesh_device_config = distributed::MeshDeviceConfig(mesh_shape);
    auto mesh_device = distributed::MeshDevice::open_mesh_device(silicon_env, mesh_device_config);
    log_info(tt::LogTest, "Created silicon mesh device with shape {}", mesh_device->shape().dims());

    if (expect_profiler) {
        ExpectDeviceProfilerActiveOnSilicon(*mesh_device);
    }

    // Create mock mesh device with 1 chip on the silicon arch
    MetalEnv mock_env_1({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(silicon_arch, 1)});
    auto mock_mesh_shape_1 = mock_env_1.get_system_mesh().shape();
    auto mock_mesh_device_config_1 = distributed::MeshDeviceConfig(mock_mesh_shape_1);
    auto mock_mesh_device_1 = distributed::MeshDevice::open_mesh_device(mock_env_1, mock_mesh_device_config_1);
    log_info(tt::LogTest, "Created mock mesh device with shape {}", mock_mesh_device_1->shape().dims());

    // Create mock mesh device with 2 chips on the silicon arch
    MetalEnv mock_env_2({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(silicon_arch, 2)});
    auto mock_mesh_shape_2 = mock_env_2.get_system_mesh().shape();
    auto mock_mesh_device_config_2 = distributed::MeshDeviceConfig(mock_mesh_shape_2);
    auto mock_mesh_device_2 = distributed::MeshDevice::open_mesh_device(mock_env_2, mock_mesh_device_config_2);
    log_info(tt::LogTest, "Created mock mesh device with shape {}", mock_mesh_device_2->shape().dims());

    ASSERT_EQ(mock_mesh_device_1->impl().get_devices().size(), 1);
    ASSERT_EQ(mock_mesh_device_2->impl().get_devices().size(), 2);

    if (expect_profiler) {
        ExpectDeviceProfilerSkippedOnMock(*mock_mesh_device_1);
        ExpectDeviceProfilerSkippedOnMock(*mock_mesh_device_2);
    }

    // Run a no-op program on both the silicon and mock devices in this reversed-creation-order
    // case to confirm the JIT/compile/enqueue pipeline does not depend on which context was
    // opened first.
    RunNoOpProgram(*mesh_device, "silicon_mesh_device");
    RunNoOpProgram(*mock_mesh_device_1, "mock_mesh_device_1");
}

// Shared body: open two mock meshes first, then the real silicon mesh last. When `expect_profiler`
// is set, also check the profiler stays on for silicon but is skipped for mock.
void RunCoexistingSiliconAndMockDevice(bool expect_profiler) {
    // Forge's real flow is same-arch coexistence (mock used as a compile-time stand-in for the live
    // silicon), so probe the silicon arch and create the mock to match. Cross-arch coexistence
    // (e.g. mock-BH on a WH runner) is not covered by this test.
    tt::ARCH silicon_arch;
    {
        MetalEnv probe;
        silicon_arch = probe.get_device_properties().arch();
    }
    if (silicon_arch == tt::ARCH::QUASAR) {
        GTEST_SKIP() << kQuasarNoTwoChipMockSkipReason;
    }

    // Create mock mesh device with 1 chip on the silicon arch
    MetalEnv mock_env_1({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(silicon_arch, 1)});
    auto mock_mesh_shape_1 = mock_env_1.get_system_mesh().shape();
    auto mock_mesh_device_config_1 = distributed::MeshDeviceConfig(mock_mesh_shape_1);
    auto mock_mesh_device_1 = distributed::MeshDevice::open_mesh_device(mock_env_1, mock_mesh_device_config_1);
    log_info(tt::LogTest, "Created mock mesh device with shape {}", mock_mesh_device_1->shape().dims());

    // Create mock mesh device with 2 chips on the silicon arch
    MetalEnv mock_env_2({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(silicon_arch, 2)});
    auto mock_mesh_shape_2 = mock_env_2.get_system_mesh().shape();
    auto mock_mesh_device_config_2 = distributed::MeshDeviceConfig(mock_mesh_shape_2);
    auto mock_mesh_device_2 = distributed::MeshDevice::open_mesh_device(mock_env_2, mock_mesh_device_config_2);
    log_info(tt::LogTest, "Created mock mesh device with shape {}", mock_mesh_device_2->shape().dims());

    // Create silicon mesh
    MetalEnv env;
    auto mesh_shape = env.get_system_mesh().shape();
    auto mesh_device_config = distributed::MeshDeviceConfig(mesh_shape);
    auto mesh_device = distributed::MeshDevice::open_mesh_device(env, mesh_device_config);
    log_info(tt::LogTest, "Created silicon mesh device with shape {}", mesh_device->shape().dims());

    ASSERT_EQ(mock_mesh_device_1->impl().get_devices().size(), 1);
    ASSERT_EQ(mock_mesh_device_2->impl().get_devices().size(), 2);

    if (expect_profiler) {
        ExpectDeviceProfilerActiveOnSilicon(*mesh_device);
        ExpectDeviceProfilerSkippedOnMock(*mock_mesh_device_1);
        ExpectDeviceProfilerSkippedOnMock(*mock_mesh_device_2);
    }

    // Run a no-op program on both the mock and silicon devices side-by-side. This exercises the
    // full create-program / create-kernel / JIT-compile / enqueue-workload pipeline through both
    // contexts in the same process to validate mock+silicon coexistence (issue #38445).
    RunNoOpProgram(*mock_mesh_device_1, "mock_mesh_device_1");
    RunNoOpProgram(*mesh_device, "silicon_mesh_device");
}

// Why the power-release tests can't run here, or nullopt if they can.
std::optional<std::string> ReleasePowerSkipReason(const tt::Cluster& cluster, const llrt::RunTimeOptions& rtoptions) {
    if (cluster.get_target_device_type() != tt::TargetDevice::Silicon || cluster.arch() != tt::ARCH::BLACKHOLE ||
        cluster.is_ubb_galaxy()) {
        return "The power release is implemented for non-Galaxy Blackhole silicon only.";
    }
    if (rtoptions.get_watcher_enabled() || rtoptions.get_feature_enabled(tt::llrt::RunTimeDebugFeatureDprint) ||
        rtoptions.get_profiler_enabled() || rtoptions.get_experimental_noc_debug_dump_enabled()) {
        return "The power release is skipped while debug or profiling tools are on.";
    }
    return std::nullopt;
}

// Sets the TT_METAL_RELEASE_POWER_ON_CLOSE delay for one test (0: release at once, on the closing thread).
class ReleasePowerOnCloseScope {
public:
    explicit ReleasePowerOnCloseScope(llrt::RunTimeOptions& rtoptions, uint32_t delay_ms = 0) :
        rtoptions_(rtoptions), previous_(rtoptions.get_release_power_after_close_ms()) {
        rtoptions_.set_release_power_after_close_ms(delay_ms);
    }
    ~ReleasePowerOnCloseScope() { rtoptions_.set_release_power_after_close_ms(previous_); }
    ReleasePowerOnCloseScope(const ReleasePowerOnCloseScope&) = delete;
    ReleasePowerOnCloseScope& operator=(const ReleasePowerOnCloseScope&) = delete;

private:
    llrt::RunTimeOptions& rtoptions_;
    std::optional<uint32_t> previous_;
};

// Two cycles of open, DRAM write and read-back, program, close: each close must release the chips' power and each
// open claim it back, with DRAM trained again before the write. `context_survives_close` pins which flow ran.
void RunReleasePowerCycles(
    const tt::Cluster& cluster,
    const std::function<std::shared_ptr<distributed::MeshDevice>()>& open_mesh_device,
    bool context_survives_close) {
    for (uint32_t cycle = 0; cycle < 2; cycle++) {
        auto mesh_device = open_mesh_device();
        const ContextId context_id = mesh_device->impl().get_context_id();
        EXPECT_FALSE(cluster.is_device_power_released()) << "cycle " << cycle;
        PerformDeviceWork(mesh_device, 1000 * (cycle + 1), "release_power", "cycle " + std::to_string(cycle));
        mesh_device->close();
        EXPECT_TRUE(cluster.is_device_power_released()) << "cycle " << cycle;
        EXPECT_EQ(MetalContext::instance_exists(context_id), context_survives_close) << "cycle " << cycle;
    }
}

}  // namespace

TEST(MetalContextIntegrationTest, Legacy) {
    auto mesh_shape = tt_metal::distributed::SystemMesh::instance().shape();
    auto mesh_device_config = distributed::MeshDeviceConfig(mesh_shape);
    std::shared_ptr<distributed::MeshDevice> mesh_device = distributed::MeshDevice::create(mesh_device_config);
    EXPECT_EQ(mesh_device->num_devices(), mesh_shape.mesh_size());
    // Required for this unit test because legacy behaviour of MetalContext is not to close the cluster until atexit
    // Close it right now so remaining tests can proceed
    mesh_device->close();

    // It was found that during ~MeshDevice, some calls to MetalContext::instance() were made which caused
    // MetalContext to implicitly reinitialize thus undoing the effects of DestroyAllContexts().
    // Subsequent tests will hang if that happens.
    tt::tt_metal::detail::ReleaseOwnership();
}

TEST(MetalContextIntegrationTest, HelloWorld) {
    MetalEnv env;

    auto mesh_shape = env.get_system_mesh().shape();
    auto mesh_device_config = distributed::MeshDeviceConfig(mesh_shape);
    auto mesh_device = distributed::MeshDevice::open_mesh_device(env, mesh_device_config);

    mesh_device->close();
}

TEST(MetalContextIntegrationTest, HelloWorldQueryThenCreate) {
    ContextId context_id;
    {
        MetalEnv env;

        size_t node_local_mem_size = env.get_device_properties().node_local_mem_size();
        size_t trace_region_size = node_local_mem_size * 0.3;
        size_t l1_small_region_size = node_local_mem_size * 0.05;

        auto mesh_shape = env.get_system_mesh().shape();
        auto mesh_device_config = distributed::MeshDeviceConfig(mesh_shape);
        auto mesh_device = distributed::MeshDevice::open_mesh_device(
            env, mesh_device_config, {.l1_small_size = l1_small_region_size, .trace_region_size = trace_region_size});
        context_id = mesh_device->impl().get_context_id();
    }

    // We only support 1 MetalEnv <-> 1 MetalContext instance for the physical cluster right now
    ASSERT_EQ(context_id, DEFAULT_CONTEXT_ID);

    // Assert that the MetalContext instance was cleaned up after MeshDevice close
    ASSERT_FALSE(MetalContext::instance_exists(context_id));

    // Check if can create another env
    // If this hangs, it means there is a dangling cluster open somewhere
    {
        MetalEnv env;
        ASSERT_NO_THROW(env.get_num_pcie_devices());
    }
}

// The MetalEnv already holds its context (get_system_mesh() registers it), so the context survives each close.
TEST(MetalContextIntegrationTest, ReleasePowerOnCloseEnvHoldsContext) {
    MetalEnv env;
    auto& env_impl = MetalEnvAccessor(env).impl();
    if (auto reason = ReleasePowerSkipReason(env_impl.get_cluster(), env_impl.get_rtoptions())) {
        GTEST_SKIP() << *reason;
    }
    ReleasePowerOnCloseScope release_power(env_impl.get_rtoptions());
    const distributed::MeshDeviceConfig mesh_device_config(env.get_system_mesh().shape());
    RunReleasePowerCycles(
        env_impl.get_cluster(),
        [&] { return distributed::MeshDevice::open_mesh_device(env, mesh_device_config); },
        /*context_survives_close=*/true);
}

// A reopen within the delay keeps the power and the device state; with no reopen, the power goes once it passes.
TEST(MetalContextIntegrationTest, ReleasePowerOnCloseAfterDelay) {
    MetalEnv env;
    auto& env_impl = MetalEnvAccessor(env).impl();
    if (auto reason = ReleasePowerSkipReason(env_impl.get_cluster(), env_impl.get_rtoptions())) {
        GTEST_SKIP() << *reason;
    }
    const tt::Cluster& cluster = env_impl.get_cluster();
    ReleasePowerOnCloseScope release_power(env_impl.get_rtoptions(), /*delay_ms=*/2000);
    const distributed::MeshDeviceConfig mesh_device_config(env.get_system_mesh().shape());
    auto open = [&] { return distributed::MeshDevice::open_mesh_device(env, mesh_device_config); };

    auto mesh_device = open();
    PerformDeviceWork(mesh_device, 1000, "release_power_delay", "first open");
    mesh_device->close();
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    EXPECT_FALSE(cluster.is_device_power_released()) << "released before the delay";

    mesh_device = open();  // cancels the pending release
    PerformDeviceWork(mesh_device, 2000, "release_power_delay", "reopen within the delay");
    mesh_device->close();
    std::this_thread::sleep_for(std::chrono::milliseconds(4000));
    EXPECT_TRUE(cluster.is_device_power_released()) << "not released after the delay";

    mesh_device = open();
    EXPECT_FALSE(cluster.is_device_power_released());
    PerformDeviceWork(mesh_device, 3000, "release_power_delay", "reopen after a release");
    mesh_device->close();
}

// Each open creates the context and each close destroys it; the cluster, owned by the MetalEnv, carries the release.
TEST(MetalContextIntegrationTest, ReleasePowerOnCloseContextPerOpen) {
    MetalEnv env;
    auto& env_impl = MetalEnvAccessor(env).impl();
    if (auto reason = ReleasePowerSkipReason(env_impl.get_cluster(), env_impl.get_rtoptions())) {
        GTEST_SKIP() << *reason;
    }
    ReleasePowerOnCloseScope release_power(env_impl.get_rtoptions());
    const distributed::MeshDeviceConfig mesh_device_config(distributed::MeshShape(1, 1));
    RunReleasePowerCycles(
        env_impl.get_cluster(),
        [&] { return distributed::MeshDevice::open_mesh_device(env, mesh_device_config); },
        /*context_survives_close=*/false);
}

// The legacy default context (MeshDevice::create, as the Python API uses it) stays alive across the closes.
TEST(MetalContextIntegrationTest, ReleasePowerOnCloseLegacyContext) {
    {
        auto& context = MetalContext::instance();
        if (auto reason = ReleasePowerSkipReason(context.get_cluster(), context.rtoptions())) {
            tt::tt_metal::detail::ReleaseOwnership();
            GTEST_SKIP() << *reason;
        }
        ReleasePowerOnCloseScope release_power(context.rtoptions());
        const distributed::MeshDeviceConfig mesh_device_config(distributed::SystemMesh::instance().shape());
        RunReleasePowerCycles(
            context.get_cluster(),
            [&] { return distributed::MeshDevice::create(mesh_device_config); },
            /*context_survives_close=*/true);
    }
    // As in Legacy: release the implicit context so the remaining tests can open their own.
    tt::tt_metal::detail::ReleaseOwnership();
}

TEST(MetalContextIntegrationTest, MockDeviceOnly) {
    ContextId context_id;
    {
        MetalEnv mock_env_bh_1(
            {.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::BLACKHOLE, 1)});

        auto mesh_config_mock = distributed::MeshDeviceConfig(distributed::MeshShape(1));
        auto mock_device = distributed::MeshDevice::open_mesh_device(mock_env_bh_1, mesh_config_mock);
        context_id = mock_device->impl().get_context_id();

        // Test buffer allocation and deallocation
        constexpr size_t page_size = 4096;
        constexpr size_t buffer_size = page_size * 12;
        distributed::DeviceLocalBufferConfig local_config{.page_size = buffer_size, .buffer_type = BufferType::L1};
        distributed::ReplicatedBufferConfig buffer_config{.size = buffer_size};
        auto buffer = distributed::MeshBuffer::create(buffer_config, local_config, mock_device.get());
        ASSERT_GT(buffer->address(), 0);
        ASSERT_TRUE(buffer->is_allocated());

        // Test command queue operations. Source vector is sized to fill the entire buffer so
        // EnqueueWriteMeshBuffer's precondition (src bytes >= mesh buffer bytes, added in #43429)
        // is satisfied; the prior 16-element vector was a pre-#43429 leftover.
        auto& cq = mock_device->mesh_command_queue(0);
        constexpr size_t num_elements = buffer_size / sizeof(uint32_t);
        std::vector<uint32_t> write_data(num_elements);
        std::iota(write_data.begin(), write_data.end(), 0xDEADBEEFu);

        distributed::EnqueueWriteMeshBuffer(cq, buffer, write_data, true);

        std::vector<uint32_t> read_data;
        distributed::EnqueueReadMeshBuffer(cq, read_data, buffer, true);

        // Deallocate only after the transfers, since per-device buffer lookups on a deallocated MeshBuffer are fatal.
        buffer->deallocate();
        ASSERT_FALSE(buffer->is_allocated());

        auto program = CreateProgram(*mock_device);
        EXPECT_EQ(program.impl().get_context_id(), context_id);
        distributed::MeshCoordinateRange device_range = distributed::MeshCoordinateRange(mock_device->shape());
        // Single worker core; see comment in PerformDeviceWork.
        auto core_range = CoreRange({0, 0}, {0, 0});

        CreateKernelFromString(program, "void kernel_main() {}", core_range, DataMovementConfig{});

        distributed::MeshWorkload workload;
        workload.add_program(device_range, std::move(program));
        distributed::EnqueueMeshWorkload(cq, workload, true);
    }

    // Assert that we didn't implicitly create the physical metal context
    ASSERT_FALSE(MetalContext::instance_exists(DEFAULT_CONTEXT_ID));

    // Assert that the MetalContext instance was cleaned up after MeshDevice close
    ASSERT_FALSE(MetalContext::instance_exists(context_id));
}

// SubDevice construction must not reach any MetalContext; it is validated against the device it is applied to.
TEST(MetalContextIntegrationTest, MockDeviceSubDevice) {
    MetalEnv mock_env({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::BLACKHOLE, 1)});

    const SubDevice sub_device(std::array{CoreRangeSet(CoreRange({0, 0}, {1, 1}))});
    EXPECT_FALSE(MetalContext::instance_exists(DEFAULT_CONTEXT_ID));

    std::array<CoreRangeSet, NumHalProgrammableCoreTypes> unsupported_cores{};
    unsupported_cores[static_cast<uint32_t>(HalProgrammableCoreType::TENSIX)] = CoreRangeSet(CoreRange({2, 2}, {2, 2}));
    unsupported_cores[static_cast<uint32_t>(HalProgrammableCoreType::DISPATCH)] =
        CoreRangeSet(CoreRange({0, 0}, {0, 0}));
    const SubDevice unsupported_sub_device(unsupported_cores);

    auto mesh_device =
        distributed::MeshDevice::open_mesh_device(mock_env, distributed::MeshDeviceConfig(distributed::MeshShape(1)));
    const auto manager_id = mesh_device->create_sub_device_manager({sub_device}, /*local_l1_size=*/0);
    mesh_device->remove_sub_device_manager(manager_id);

    // Blackhole never registers the DISPATCH core type.
    EXPECT_THROW(mesh_device->create_sub_device_manager({unsupported_sub_device}, 0), std::runtime_error);

    EXPECT_FALSE(MetalContext::instance_exists(DEFAULT_CONTEXT_ID));
}

// Quasar's HAL registers DISPATCH but leaves the lower DRAM slot as an unregistered placeholder.
TEST(MetalContextIntegrationTest, MockQuasarSubDeviceRejectsPlaceholderCoreType) {
    MetalEnv mock_env({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::QUASAR, 1)});
    auto mesh_device =
        distributed::MeshDevice::open_mesh_device(mock_env, distributed::MeshDeviceConfig(distributed::MeshShape(1)));

    const SubDevice tensix_sub_device(std::array{CoreRangeSet(CoreRange({0, 0}, {0, 0}))});
    const auto manager_id = mesh_device->create_sub_device_manager({tensix_sub_device}, /*local_l1_size=*/0);
    mesh_device->remove_sub_device_manager(manager_id);

    std::array<CoreRangeSet, NumHalProgrammableCoreTypes> dram_cores{};
    dram_cores[static_cast<uint32_t>(HalProgrammableCoreType::TENSIX)] = CoreRangeSet(CoreRange({0, 0}, {0, 0}));
    dram_cores[static_cast<uint32_t>(HalProgrammableCoreType::DRAM)] = CoreRangeSet(CoreRange({0, 0}, {0, 0}));
    const SubDevice dram_sub_device(dram_cores);
    EXPECT_THROW(mesh_device->create_sub_device_manager({dram_sub_device}, 0), std::runtime_error);
}

TEST(MetalContextIntegrationTest, MockDeviceCreateUnitMeshes) {
    MetalEnv mock_env({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::BLACKHOLE, 2)});

    const std::array<ChipId, 2> device_ids{0, 1};
    auto meshes = distributed::MeshDevice::open_unit_meshes(mock_env, device_ids, {.l1_small_size = 1 << 15});
    ASSERT_EQ(meshes.size(), device_ids.size());
    for (ChipId device_id : device_ids) {
        ASSERT_TRUE(meshes.contains(device_id));
        EXPECT_EQ(meshes.at(device_id)->num_devices(), 1u);
    }
    EXPECT_FALSE(MetalContext::instance_exists(DEFAULT_CONTEXT_ID));

    // The parent mesh owns the context. Its devices must be closed before the context is destroyed; a failure
    // there is caught in ~ScopedDevices and only logged.
    testing::internal::CaptureStdout();
    meshes.clear();
    const std::string teardown_log = testing::internal::GetCapturedStdout();
    EXPECT_EQ(teardown_log.find("Exception during device close"), std::string::npos) << teardown_log;
}

// Changing env-wide options while a MeshDevice is open must fail rather than tear down the context underneath it.
TEST(MetalContextIntegrationTest, MockDeviceRejectsEnvWideOptionChangeWhileOpen) {
    MetalEnv mock_env({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::BLACKHOLE, 2)});
    // Querying the system mesh first makes the env own one context shared by every create_* call.
    mock_env.get_system_mesh();

    auto mesh_0 = distributed::MeshDevice::open_unit_mesh(mock_env, 0);
    EXPECT_THROW(distributed::MeshDevice::open_unit_mesh(mock_env, 1, {.num_command_queues = 2}), std::runtime_error);
}

// A Metal 2.0 program built from a mock MeshDevice can be enqueued on that same mesh.
TEST(MetalContextIntegrationTest, MockMetal2ProgramEnqueueOnOwningMesh) {
    MetalEnv mock_env({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::BLACKHOLE, 1)});
    auto mesh_device =
        distributed::MeshDevice::open_mesh_device(mock_env, distributed::MeshDeviceConfig(distributed::MeshShape(1)));
    const auto context_id = mesh_device->impl().get_context_id();

    EXPECT_EQ(
        MetalContext::instance(context_id).get_dispatch_core_config().get_dispatch_core_axis(), DispatchCoreAxis::COL);
    EXPECT_FALSE(MetalContext::instance_exists(DEFAULT_CONTEXT_ID));

    ProgramSpec spec = MakeMinimalNoOpProgramSpec();
    distributed::MeshWorkload workload(*mesh_device, spec);
    EXPECT_NO_THROW(distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), workload, /*blocking=*/true));
}

// A Metal 2.0 program built on one MeshDevice must not compile on a MeshDevice from a different
// MetalEnv.
TEST(MetalContextIntegrationTest, MockMetal2ProgramCompileOnForeignMeshFails) {
    MetalEnv env_a({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::BLACKHOLE, 1)});
    MetalEnv env_b({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::BLACKHOLE, 1)});

    auto mesh_a =
        distributed::MeshDevice::open_mesh_device(env_a, distributed::MeshDeviceConfig(distributed::MeshShape(1)));
    auto mesh_b =
        distributed::MeshDevice::open_mesh_device(env_b, distributed::MeshDeviceConfig(distributed::MeshShape(1)));

    Program program(*mesh_a, MakeMinimalNoOpProgramSpec());
    EXPECT_THROW(program.impl().compile(mesh_b.get()), std::runtime_error);
}

// CreateProgram(MeshDevice&) binds the program to the mesh device's context, never touching the default
// (silicon) context, and the program can be enqueued on that mesh.
TEST(MetalContextIntegrationTest, MockCreateProgramBindsToMeshDeviceContext) {
    MetalEnv mock_env({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::BLACKHOLE, 1)});
    auto mesh_device =
        distributed::MeshDevice::open_mesh_device(mock_env, distributed::MeshDeviceConfig(distributed::MeshShape(1)));
    const auto context_id = mesh_device->impl().get_context_id();
    ASSERT_NE(context_id, DEFAULT_CONTEXT_ID);

    {
        Program program = CreateProgram(*mesh_device);
        EXPECT_EQ(program.impl().get_context_id(), context_id);
        EXPECT_FALSE(MetalContext::instance_exists(DEFAULT_CONTEXT_ID));

        // Kernel creation resolves everything from the program's context; the kernel must inherit it.
        const KernelHandle kernel =
            CreateKernelFromString(program, "void kernel_main() {}", CoreRange({0, 0}, {0, 0}), DataMovementConfig{});
        EXPECT_EQ(program.impl().get_kernel(kernel)->get_context_id(), context_id);

        distributed::MeshWorkload workload;
        workload.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
        EXPECT_NO_THROW(
            distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), workload, /*blocking=*/true));
    }

    EXPECT_FALSE(MetalContext::instance_exists(DEFAULT_CONTEXT_ID));
}

// Two mock envs can each create their own programs without either one binding to the other's context.
TEST(MetalContextIntegrationTest, MockCreateProgramBindsPerEnv) {
    MetalEnv env_a({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::BLACKHOLE, 1)});
    MetalEnv env_b({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::BLACKHOLE, 1)});
    auto mesh_a =
        distributed::MeshDevice::open_mesh_device(env_a, distributed::MeshDeviceConfig(distributed::MeshShape(1)));
    auto mesh_b =
        distributed::MeshDevice::open_mesh_device(env_b, distributed::MeshDeviceConfig(distributed::MeshShape(1)));
    ASSERT_NE(mesh_a->impl().get_context_id(), mesh_b->impl().get_context_id());

    Program program_a = CreateProgram(*mesh_a);
    Program program_b = CreateProgram(*mesh_b);
    EXPECT_EQ(program_a.impl().get_context_id(), mesh_a->impl().get_context_id());
    EXPECT_EQ(program_b.impl().get_context_id(), mesh_b->impl().get_context_id());
}

// A program bound to one env's mesh must not compile on a mesh from a different MetalEnv.
TEST(MetalContextIntegrationTest, MockCreateProgramCompileOnForeignMeshFails) {
    MetalEnv env_a({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::BLACKHOLE, 1)});
    MetalEnv env_b({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::BLACKHOLE, 1)});
    auto mesh_a =
        distributed::MeshDevice::open_mesh_device(env_a, distributed::MeshDeviceConfig(distributed::MeshShape(1)));
    auto mesh_b =
        distributed::MeshDevice::open_mesh_device(env_b, distributed::MeshDeviceConfig(distributed::MeshShape(1)));

    Program program = CreateProgram(*mesh_a);
    CreateKernelFromString(program, "void kernel_main() {}", CoreRange({0, 0}, {0, 0}), DataMovementConfig{});
    EXPECT_THROW(program.impl().compile(mesh_b.get()), std::runtime_error);
}

namespace {

// One-kernel descriptor. Uses an explicit DataMovementConfigDescriptor: a ReaderConfigDescriptor or
// WriterConfigDescriptor goes through ReaderDataMovementConfig / WriterDataMovementConfig, which still
// query the default context.
ProgramDescriptor MakeNoOpProgramDescriptor() {
    KernelDescriptor kd;
    kd.kernel_source = "void kernel_main() {}";
    kd.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
    kd.core_ranges = CoreRangeSet{CoreRange{CoreCoord{0, 0}}};
    kd.config = DataMovementConfigDescriptor{};

    ProgramDescriptor desc;
    desc.kernels.push_back(std::move(kd));
    return desc;
}

}  // namespace

// Program(MeshDevice&, ProgramDescriptor) binds the program and its kernels to the mesh device's context,
// never touching the default (silicon) context, and the program can be enqueued on that mesh.
TEST(MetalContextIntegrationTest, MockProgramFromDescriptorBindsToMeshDeviceContext) {
    MetalEnv mock_env({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::BLACKHOLE, 1)});
    auto mesh_device =
        distributed::MeshDevice::open_mesh_device(mock_env, distributed::MeshDeviceConfig(distributed::MeshShape(1)));
    const auto context_id = mesh_device->impl().get_context_id();
    ASSERT_NE(context_id, DEFAULT_CONTEXT_ID);

    {
        Program program(*mesh_device, MakeNoOpProgramDescriptor());
        EXPECT_EQ(program.impl().get_context_id(), context_id);
        EXPECT_FALSE(MetalContext::instance_exists(DEFAULT_CONTEXT_ID));

        ASSERT_EQ(program.impl().num_kernels(), 1u);
        EXPECT_EQ(program.impl().get_kernel(0)->get_context_id(), context_id);

        distributed::MeshWorkload workload;
        workload.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
        EXPECT_NO_THROW(
            distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), workload, /*blocking=*/true));
    }

    EXPECT_FALSE(MetalContext::instance_exists(DEFAULT_CONTEXT_ID));
}

// A descriptor program bound to one env's mesh must not compile on a mesh from a different MetalEnv.
TEST(MetalContextIntegrationTest, MockProgramFromDescriptorCompileOnForeignMeshFails) {
    MetalEnv env_a({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::BLACKHOLE, 1)});
    MetalEnv env_b({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::BLACKHOLE, 1)});
    auto mesh_a =
        distributed::MeshDevice::open_mesh_device(env_a, distributed::MeshDeviceConfig(distributed::MeshShape(1)));
    auto mesh_b =
        distributed::MeshDevice::open_mesh_device(env_b, distributed::MeshDeviceConfig(distributed::MeshShape(1)));

    Program program(*mesh_a, MakeNoOpProgramDescriptor());
    EXPECT_EQ(program.impl().get_context_id(), mesh_a->impl().get_context_id());
    EXPECT_THROW(program.impl().compile(mesh_b.get()), std::runtime_error);
}

TEST(MetalContextIntegrationTest, CoexistingSiliconAndMockDevice) {
    SKIP_ON_QUASAR_SIMULATOR_NO_TWO_CHIP_MOCK();
    RunCoexistingSiliconAndMockDevice(/*expect_profiler=*/false);
}

// Same as CoexistingSiliconAndMockDevice, with the device profiler + host-device sync enabled
// (regression for #48564).
TEST(MetalContextIntegrationTest, CoexistingSiliconAndMockDeviceWithProfilerSync) {
    SKIP_ON_QUASAR_SIMULATOR_NO_TWO_CHIP_MOCK();
#if !defined(TRACY_ENABLE)
    GTEST_SKIP() << "Requires a Tracy-enabled build (ENABLE_TRACY=ON).";
#endif
    ScopedProfilerSyncEnv profiler_env;
    RunCoexistingSiliconAndMockDevice(/*expect_profiler=*/true);
    ExpectNoProfiledContext();
}

// Same test as above but reverse the order to ensure no hangs due to unexpected internal objects created for the
// incorrect context id. See `CoexistingSiliconAndMockDevice` for why mock arch is matched to silicon arch.
TEST(MetalContextIntegrationTest, CoexistingMockAndSiliconDevice) {
    SKIP_ON_QUASAR_SIMULATOR_NO_TWO_CHIP_MOCK();
    RunCoexistingMockAndSiliconDevice(/*expect_profiler=*/false);
}

// Same as CoexistingMockAndSiliconDevice, with the device profiler + host-device sync enabled
// (regression for #48564).
TEST(MetalContextIntegrationTest, CoexistingMockAndSiliconDeviceWithProfilerSync) {
    SKIP_ON_QUASAR_SIMULATOR_NO_TWO_CHIP_MOCK();
#if !defined(TRACY_ENABLE)
    GTEST_SKIP() << "Requires a Tracy-enabled build (ENABLE_TRACY=ON).";
#endif
    ScopedProfilerSyncEnv profiler_env;
    RunCoexistingMockAndSiliconDevice(/*expect_profiler=*/true);
    ExpectNoProfiledContext();
}

TEST(MetalContextIntegrationTest, ForkMockAndRealDevice) {
    // Query hardware state before forking
    {
        MetalEnv env;

        const auto props = env.get_device_properties();
        auto arch = props.arch();
        auto node_local_mem_size = props.node_local_mem_size();
        auto num_devices = env.get_num_available_devices();
        log_info(
            tt::LogTest,
            "Pre-fork: arch={}, node local mem size={}, num_devices={}",
            arch,
            node_local_mem_size,
            num_devices);
        EXPECT_GT(node_local_mem_size, 0u);
        EXPECT_GT(num_devices, 0u);
    }

    int pipe_fd[2];
    ASSERT_EQ(pipe(pipe_fd), 0) << "pipe() failed";

    pid_t pid = fork();
    if (pid == -1) {
        close(pipe_fd[0]);
        close(pipe_fd[1]);
        FAIL() << "Failed to fork";
    }

    if (pid == 0) {
        close(pipe_fd[1]);

        MetalEnv mock_env({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::BLACKHOLE, 2)});

        if (!MetalEnvAccessor(mock_env).impl().get_rtoptions().get_mock_enabled()) {
            _exit(1);
        }

        if (mock_env.get_device_properties().arch() != tt::ARCH::BLACKHOLE) {
            _exit(2);
        }

        auto mock_mesh_shape = mock_env.get_system_mesh().shape();
        auto mock_mesh_device =
            distributed::MeshDevice::open_mesh_device(mock_env, distributed::MeshDeviceConfig(mock_mesh_shape));
        if (mock_mesh_device->impl().get_devices().size() != 2) {
            _exit(3);
        }

        char byte = 0;
        if (read(pipe_fd[0], &byte, 1) != 1) {
            _exit(4);
        }
        close(pipe_fd[0]);

        _exit(0);
    }

    // Parent: real device work
    close(pipe_fd[0]);

    MetalEnv env;

    const auto real_props = env.get_device_properties();
    auto real_arch = real_props.arch();
    auto real_node_local_mem_size = real_props.node_local_mem_size();
    log_info(tt::LogTest, "Parent (real): arch={}, node local mem size={}", real_arch, real_node_local_mem_size);
    EXPECT_GT(real_node_local_mem_size, 0u);

    auto mesh_shape = env.get_system_mesh().shape();
    auto silicon_mesh_device =
        distributed::MeshDevice::open_mesh_device(env, distributed::MeshDeviceConfig(mesh_shape));
    EXPECT_GT(silicon_mesh_device->num_devices(), 0u);
    log_info(tt::LogTest, "Parent: created silicon mesh device with shape {}", silicon_mesh_device->shape().dims());

    // Signal child to exit
    char byte = 1;
    ASSERT_EQ(write(pipe_fd[1], &byte, 1), 1) << "write(pipe) failed";
    close(pipe_fd[1]);

    int status = 0;
    ASSERT_EQ(waitpid(pid, &status, 0), pid);
    ASSERT_TRUE(WIFEXITED(status));
    EXPECT_EQ(WEXITSTATUS(status), 0);

    silicon_mesh_device.reset();
}

TEST(MetalContextIntegrationTest, ForkWithDisjointDevices) {
    size_t num_mmio_devices = 0;
    size_t num_available_devices = 0;
    {
        MetalEnv env;
        num_mmio_devices = env.get_num_pcie_devices();
        num_available_devices = env.get_num_available_devices();
        log_info(tt::LogTest, "System has {} PCIe devices, {} total chips", num_mmio_devices, num_available_devices);
    }

    if (num_mmio_devices < 2) {
        GTEST_SKIP() << "ForkWithDisjointDevices requires at least 2 MMIO devices, found " << num_mmio_devices;
    }

    // Split PCIe devices into two halves
    size_t half = num_mmio_devices / 2;
    std::string first_half_devices;
    std::string second_half_devices;
    for (size_t i = 0; i < num_mmio_devices; i++) {
        auto& target = (i < half) ? first_half_devices : second_half_devices;
        if (!target.empty()) {
            target += ",";
        }
        target += std::to_string(i);
    }
    size_t chips_per_pcie_device = num_available_devices / num_mmio_devices;
    size_t expected_chips_first_half = half * chips_per_pcie_device;
    size_t expected_chips_second_half = (num_mmio_devices - half) * chips_per_pcie_device;
    log_info(
        tt::LogTest,
        "Splitting: child 1 gets PCIe devices [{}] ({} chips), child 2 gets [{}] ({} chips)",
        first_half_devices,
        expected_chips_first_half,
        second_half_devices,
        expected_chips_second_half);

    pid_t pid1 = fork();
    if (pid1 == -1) {
        FAIL() << "Failed to fork first child";
    }
    if (pid1 == 0) {
        RunChildWithVisibleDevices(first_half_devices, expected_chips_first_half, 0x12340000, "Child 1");
    }

    pid_t pid2 = fork();
    if (pid2 == -1) {
        FAIL() << "Failed to fork second child";
    }
    if (pid2 == 0) {
        RunChildWithVisibleDevices(second_half_devices, expected_chips_second_half, 0x56780000, "Child 2");
    }

    auto wait_for_child = [](pid_t pid, const std::string& name) {
        int status = 0;
        ASSERT_EQ(waitpid(pid, &status, 0), pid);
        ASSERT_TRUE(WIFEXITED(status));
        EXPECT_EQ(WEXITSTATUS(status), 0)
            << name << " exited with code " << WEXITSTATUS(status) << "(" << kExitBadNumDevices << "=num_devices"
            << ", " << kExitBadMeshSize << "=mesh_size"
            << ", " << kExitWorkFailed << "=work_failed"
            << ", " << kExitBufferVerificationFailed << "=buffer_verification)";
    };

    wait_for_child(pid1, "Child 1");
    wait_for_child(pid2, "Child 2");
}

TEST(MetalContextIntegrationTest, MeshDevicePropagatesContextId) {
    MetalEnv env({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 8)});
    auto mesh_shape = env.get_system_mesh().shape();
    auto mesh_device_config = distributed::MeshDeviceConfig(mesh_shape);
    auto mesh_device = distributed::MeshDevice::open_mesh_device(env, mesh_device_config);

    ContextId context_id = mesh_device->impl().get_context_id();

    EXPECT_NE(mesh_device->impl().get_context_id(), DEFAULT_CONTEXT_ID);

    auto submesh_0 = mesh_device->create_submesh(distributed::MeshShape(1, 1));
    EXPECT_EQ(submesh_0->impl().get_context_id(), context_id);

    auto submesh_1 = mesh_device->create_submesh(distributed::MeshShape(1, 2));
    EXPECT_EQ(submesh_1->impl().get_context_id(), context_id);

    CqBacking& backing = cq_backing(*mesh_device->impl().get_devices()[0]);
    EXPECT_EQ(&backing.context(), &mesh_device->impl().metal_context());
}

TEST(MetalEnvMockCCL, FabricConfiguredBeforeCreate_CreatesMeshAndQuerySucceeds) {
    MetalEnv env({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 2)});
    // num_routing_planes is left unset on purpose: configure_fabric must treat that as "every plane", or opening
    // the mesh fatals on a zero plane count.
    env.configure_fabric({
        .fabric_config = tt_fabric::FabricConfig::FABRIC_1D,
        .reliability_mode = tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE,
    });

    auto device =
        distributed::MeshDevice::open_mesh_device(env, distributed::MeshDeviceConfig{distributed::MeshShape{1u, 2u}});
    ASSERT_NE(device, nullptr);
    auto response = RunAllGatherConstraintQuery(device.get());
    EXPECT_EQ(response.status, ttnn::graph::ExecutionStatus::Success)
        << "query failed: " << response.error_message.value_or("(no message)");
}

TEST(MetalEnvMockCCL, FabricAfterDeviceCreation_QuerySucceeds) {
    MetalEnv env({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 2)});
    auto device =
        distributed::MeshDevice::open_mesh_device(env, distributed::MeshDeviceConfig{distributed::MeshShape{1u, 2u}});
    ASSERT_NE(device, nullptr);

    ASSERT_TRUE(MetalEnvAccessor{env}.impl().set_fabric_config(
        tt_fabric::FabricConfig::FABRIC_1D, tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE));

    auto response = RunAllGatherConstraintQuery(device.get());
    EXPECT_EQ(response.status, ttnn::graph::ExecutionStatus::Success)
        << "query failed: " << response.error_message.value_or("(no message)");
}

TEST(MetalEnvMockCCL, LegacyConfigureMockMode_QueryPasses) {
    LegacyMockFabricCleanup cleanup;
    experimental::configure_mock_mode(tt::ARCH::WORMHOLE_B0, /*num_chips=*/2);
    cleanup.active = true;

    // Fabric must be configured before opening devices; set_fabric_config rejects
    // non-DISABLED changes while devices are still open.
    tt_fabric::SetFabricConfig(
        tt_fabric::FabricConfig::FABRIC_1D, tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
    MetalContext::instance().initialize_fabric_config();

    ttnn::graph::ConstraintQueryResponse response;
    {
        auto device = distributed::MeshDevice::create(distributed::MeshDeviceConfig{distributed::MeshShape{1u, 2u}});
        ASSERT_NE(device, nullptr);
        response = RunAllGatherConstraintQuery(device.get());
    }

    EXPECT_EQ(response.status, ttnn::graph::ExecutionStatus::Success)
        << "query failed: " << response.error_message.value_or("(no message)");
}

}  // namespace tt::tt_metal

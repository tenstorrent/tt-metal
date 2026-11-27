// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The contract of a Metal context opened without chip access (impl/context/chip_access.hpp): its host state is the
// live board's, nothing reaches a chip, and the next normal open runs programs again.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/context/metal_env.hpp>
#include <tt-metalium/experimental/dry_run.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>

#include "context/metal_env_accessor.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "impl/context/chip_access.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/context/metal_env_impl.hpp"
#include "impl/kernels/kernel.hpp"
#include "impl/program/program_impl.hpp"
#include "jit_build/build_env_manager.hpp"
#include "llrt/hal.hpp"
#include "llrt/rtoptions.hpp"
#include "llrt/tt_cluster.hpp"

// A named namespace: these tests are compiled in one unit with the other device tests.
namespace tt::tt_metal::chip_access_test {

// One data-movement kernel that writes its second runtime arg to the L1 address in its first.
constexpr const char* MARKER_KERNEL = "tests/tt_metal/tt_metal/test_kernels/misc/write_l1_marker.cpp";
constexpr const char* BLANK_DATAFLOW_KERNEL = "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp";
constexpr const char* BLANK_COMPUTE_KERNEL = "tests/tt_metal/tt_metal/test_kernels/compute/blank.cpp";
const CoreCoord CORE{0, 0};

struct Opened {
    uint64_t build_key = 0;
    std::vector<std::string> kernels;  // "<name>/<hash>/" of every kernel of the corpus
    uint32_t marker_read_back = 0;     // only on a device with chip access
};

// A small corpus: a data-movement kernel with runtime args, one with compile-time args and defines, a compute kernel.
distributed::MeshWorkload make_corpus(distributed::MeshDevice& mesh, uint32_t marker_addr, uint32_t marker) {
    Program program = CreateProgram(mesh);
    KernelHandle marker_kernel = CreateKernel(
        program,
        MARKER_KERNEL,
        CORE,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});
    SetRuntimeArgs(program, marker_kernel, CORE, {marker_addr, marker});
    CreateKernel(
        program,
        BLANK_DATAFLOW_KERNEL,
        CORE,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_0,
            .noc = NOC::RISCV_0_default,
            .compile_args = {7, 11},
            .defines = {{"CHIP_ACCESS_TEST", "1"}}});
    CreateKernel(program, BLANK_COMPUTE_KERNEL, CORE, ComputeConfig{});
    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(mesh.shape()), std::move(program));
    return workload;
}

std::vector<std::string> kernel_names(distributed::MeshWorkload& workload, const Hal& hal) {
    std::vector<std::string> names;
    for (auto& [range, program] : workload.get_programs()) {
        for (uint32_t index = 0; index < hal.get_programmable_core_type_count(); index++) {
            for (const auto& [handle, kernel] : program.impl().get_kernels(index)) {
                names.push_back(kernel->get_full_kernel_name());
            }
        }
    }
    std::sort(names.begin(), names.end());
    return names;
}

uint32_t scratch_address(IDevice* device) {
    // Nothing is allocated in these tests, so the allocator's base is free scratch.
    return static_cast<uint32_t>(device->allocator()->get_base_allocator_addr(HalMemType::L1));
}

// Open device 0 with the access asked for, enqueue the corpus, close.
Opened open_enqueue_close(ChipAccess access, uint32_t marker) {
    MetalContext::request_default_chip_access(access);
    auto mesh = distributed::MeshDevice::create_unit_mesh(0);
    MetalContext& context = mesh->impl().metal_context();
    EXPECT_EQ(context.chip_access(), access);
    EXPECT_EQ(context.get_cluster().chip_io_enabled(), access == ChipAccess::Live);
    EXPECT_EQ(context.get_cluster().launches_firmware(), access == ChipAccess::Live);
    EXPECT_TRUE(mesh->is_initialized());

    Opened opened;
    auto* device = mesh->impl().get_devices().at(0);
    opened.build_key = context.build_env_manager().get_device_build_env(device->build_id()).build_key();
    const uint32_t addr = scratch_address(device);
    if (access == ChipAccess::Live) {
        std::vector<uint32_t> zero{0};
        detail::WriteToDeviceL1(device, CORE, addr, zero);
    }
    auto workload = make_corpus(*mesh, addr, marker);
    auto& cq = mesh->mesh_command_queue();
    distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/false);
    distributed::Finish(cq);
    opened.kernels = kernel_names(workload, context.hal());
    if (access == ChipAccess::Live) {
        std::vector<uint32_t> words;
        detail::ReadFromDeviceL1(device, CORE, addr, sizeof(uint32_t), words);
        opened.marker_read_back = words.at(0);
    }
    mesh->close();
    return opened;
}

class ChipAccessFixture : public ::testing::Test {
protected:
    void SetUp() override {
        if (std::getenv("TT_METAL_SLOW_DISPATCH_MODE") != nullptr) {
            GTEST_SKIP() << "A context without chip access is a fast-dispatch matter.";
        }
        if (MetalContext::instance().get_cluster().get_target_device_type() != tt::TargetDevice::Silicon) {
            GTEST_SKIP() << "Needs a board: the point is the live board's description without its chips.";
        }
    }

    void TearDown() override {
        MetalContext::request_default_chip_access(ChipAccess::Live);
        // The builds a context without chip access queued are of no use to the next test.
        experimental::dry_run::finish_queued_builds();
    }
};

TEST_F(ChipAccessFixture, BuildKeyAndKernelHashesEqualALiveOpen) {
    const Opened live = open_enqueue_close(ChipAccess::Live, 0xC0FFEE01);
    EXPECT_EQ(live.marker_read_back, 0xC0FFEE01u);
    const Opened none = open_enqueue_close(ChipAccess::None, 0xC0FFEE01);

    EXPECT_EQ(none.build_key, live.build_key);
    ASSERT_EQ(live.kernels.size(), 3u);
    // The names end in the kernel hash, which takes in the build key, the HAL's addresses and the compile options.
    EXPECT_EQ(none.kernels, live.kernels);
}

TEST_F(ChipAccessFixture, NoClusterIoIsAttemptedAndADirectAttemptThrows) {
    Cluster& cluster = MetalContext::instance().get_cluster();
    const size_t blocked_before = cluster.blocked_chip_io();

    MetalContext::request_default_chip_access(ChipAccess::None);
    auto mesh = distributed::MeshDevice::create_unit_mesh(0);
    ASSERT_EQ(mesh->impl().metal_context().chip_access(), ChipAccess::None);
    auto* device = mesh->impl().get_devices().at(0);
    auto workload = make_corpus(*mesh, scratch_address(device), 0xC0FFEE02);
    auto& cq = mesh->mesh_command_queue();
    distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/true);
    distributed::Finish(cq);
    // Every method of the cluster that reaches a chip throws and counts while the switch is off, so an unchanged
    // count means that the open and the enqueue did not try one.
    EXPECT_EQ(cluster.blocked_chip_io(), blocked_before);

    std::vector<uint32_t> words;
    EXPECT_ANY_THROW(detail::ReadFromDeviceL1(device, CORE, scratch_address(device), sizeof(uint32_t), words));
    const size_t blocked_by_the_read = cluster.blocked_chip_io();
    EXPECT_GT(blocked_by_the_read, blocked_before);

    mesh->close();
    EXPECT_EQ(cluster.blocked_chip_io(), blocked_by_the_read) << "the close tried to reach a chip";
}

TEST_F(ChipAccessFixture, ALiveOpenAfterItRunsAProgram) {
    open_enqueue_close(ChipAccess::None, 0xC0FFEE03);
    const Opened live = open_enqueue_close(ChipAccess::Live, 0xC0FFEE04);
    EXPECT_EQ(live.marker_read_back, 0xC0FFEE04u);
}

TEST_F(ChipAccessFixture, AskingForLiveWithSuchADeviceOpenIsFatal) {
    MetalContext::request_default_chip_access(ChipAccess::None);
    auto mesh = distributed::MeshDevice::create_unit_mesh(0);
    ASSERT_EQ(mesh->impl().metal_context().chip_access(), ChipAccess::None);
    EXPECT_ANY_THROW(MetalContext::request_default_chip_access(ChipAccess::Live));
    // The open context is as it was.
    EXPECT_EQ(mesh->impl().metal_context().chip_access(), ChipAccess::None);
    mesh->close();
    EXPECT_NO_THROW(MetalContext::request_default_chip_access(ChipAccess::Live));
}

// A normal initialize that throws after the context was marked initialized and before the launch phase. The context
// must be left as a Live one, so that its teardown takes the branch main takes (Cluster::launches_firmware()).
TEST_F(ChipAccessFixture, ALiveInitializeThatFailsEarlyIsTornDownAsLive) {
    open_enqueue_close(ChipAccess::Live, 0xC0FFEE05);
    MetalContext& context = MetalContext::instance();
    Cluster& cluster = context.get_cluster();
    auto& rtoptions = context.rtoptions();
    const bool watcher_was_on = rtoptions.get_watcher_enabled();
    const bool profiler_was_on = rtoptions.get_profiler_enabled();
    if (watcher_was_on || profiler_was_on) {
        GTEST_SKIP() << "The failure is injected with the watcher and the NOC debug dump options.";
    }
    const size_t blocked_before = cluster.blocked_chip_io();

    // MetalContext::initialize refuses this pair of options after it has set the context up to the debug servers.
    rtoptions.set_watcher_enabled(true);
    rtoptions.set_experimental_noc_debug_dump_enabled(true);
    EXPECT_ANY_THROW(context.initialize(context.resolve_dispatch_core_config(), 1, {}, DEFAULT_WORKER_L1_SIZE));
    rtoptions.set_experimental_noc_debug_dump_enabled(false);
    rtoptions.set_watcher_enabled(false);

    EXPECT_EQ(context.chip_access(), ChipAccess::Live);
    EXPECT_TRUE(cluster.chip_io_enabled());
    EXPECT_TRUE(cluster.launches_firmware());
    EXPECT_NO_THROW(context.teardown());
    EXPECT_EQ(cluster.blocked_chip_io(), blocked_before);

    const Opened live = open_enqueue_close(ChipAccess::Live, 0xC0FFEE06);
    EXPECT_EQ(live.marker_read_back, 0xC0FFEE06u);
}

// A second context, on a mock cluster, beside a board's context without chip access: each cluster has its own switch.
TEST_F(ChipAccessFixture, AMockContextBesideItIsNotAffected) {
    MetalContext::request_default_chip_access(ChipAccess::None);
    auto mesh = distributed::MeshDevice::create_unit_mesh(0);
    MetalContext& board_context = mesh->impl().metal_context();
    ASSERT_EQ(board_context.chip_access(), ChipAccess::None);

    {
        MetalEnv mock_env(MetalEnvDescriptor{
            .mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 1)});
        auto mock_mesh = distributed::MeshDevice::open_mesh_device(
            mock_env, distributed::MeshDeviceConfig(mock_env.get_system_mesh().shape()));
        MetalContext& mock_context = mock_mesh->impl().metal_context();
        EXPECT_NE(&mock_context, &board_context);
        EXPECT_EQ(mock_context.chip_access(), ChipAccess::Live);
        EXPECT_TRUE(mock_context.get_cluster().chip_io_enabled());
        EXPECT_FALSE(mock_context.get_cluster().launches_firmware());
        EXPECT_NO_THROW(mock_context.get_cluster().l1_barrier(0));
        // And the board's context is still without chip access.
        EXPECT_EQ(board_context.chip_access(), ChipAccess::None);
        EXPECT_FALSE(board_context.get_cluster().chip_io_enabled());
        mock_mesh->close();
    }

    mesh->close();
}

// No board needed: the predicate and the throw on a mock cluster, and a request for None that a mock does not get.
TEST(ChipAccessMock, CPU_PredicateThrowAndRefusedRequest) {
    MetalEnv mock_env(MetalEnvDescriptor{
        .mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 1)});
    const ContextId context_id{MetalEnvAccessor(mock_env).impl().ensure_context_registered(mock_env)};
    MetalContext& context = MetalContext::instance(context_id);
    context.request_chip_access(ChipAccess::None);
    auto mesh = distributed::MeshDevice::open_mesh_device(
        mock_env, distributed::MeshDeviceConfig(mock_env.get_system_mesh().shape()));
    ASSERT_EQ(&mesh->impl().metal_context(), &context);

    // A mock keeps its own way of reaching no chip: the request is not granted, and that is counted.
    EXPECT_EQ(context.chip_access(), ChipAccess::Live);
    ASSERT_EQ(context.chip_access_fallbacks().size(), 1u);
    EXPECT_GE(context.chip_access_fallbacks().begin()->second, 1u);
    Cluster& cluster = context.get_cluster();
    EXPECT_TRUE(cluster.chip_io_enabled());
    EXPECT_FALSE(cluster.launches_firmware());
    EXPECT_NO_THROW(cluster.l1_barrier(0));

    // The cluster's switch by itself: every chip access throws and is counted, and nothing else changes.
    const size_t blocked_before = cluster.blocked_chip_io();
    cluster.set_chip_io_enabled(false);
    EXPECT_FALSE(cluster.launches_firmware());
    EXPECT_ANY_THROW(cluster.l1_barrier(0));
    EXPECT_ANY_THROW(cluster.get_device_aiclk(0));
    EXPECT_EQ(cluster.blocked_chip_io(), blocked_before + 2);
    cluster.set_chip_io_enabled(true);
    EXPECT_NO_THROW(cluster.l1_barrier(0));
    EXPECT_EQ(cluster.blocked_chip_io(), blocked_before + 2);

    mesh->close();
}

}  // namespace tt::tt_metal::chip_access_test

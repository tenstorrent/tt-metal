// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <fmt/base.h>
#include <gtest/gtest.h>
#include <tt-metalium/mesh/allocator.hpp>
#include <cstdlib>
#include <unordered_map>
#include <memory>
#include <optional>
#include <vector>

#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/mesh/dispatch_core_config.hpp>
#include "gmock/gmock.h"
#include "hostdevcommon/common_values.hpp"
#include <tt-metalium/mesh/mesh_config.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/mesh/mesh_device_view.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/utils/program_cache.hpp>
#include <tt-metalium/discovery/system_mesh.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include "impl/context/metal_context.hpp"
#include "impl/context/metal_env_impl.hpp"
#include "tests/tt_metal/tt_metal/common/multi_device_fixture.hpp"
#include "tests/tt_metal/tt_metal/api/metal2_host_api/test_helpers/test_helpers.hpp"
#include "tt_metal/fabric/control_plane.hpp"
#include <distributed/mesh_device_impl.hpp>
#include <distributed/mesh_device_view_impl.hpp>

namespace tt::tt_metal::distributed {
namespace {

using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::SizeIs;
using ::testing::ThrowsMessage;

// Builds the expected bank id -> worker core map from a per-bank list (indexed by DRAM bank id).
std::unordered_map<uint32_t, CoreCoord> to_bank_map(const std::vector<CoreCoord>& per_bank) {
    std::unordered_map<uint32_t, CoreCoord> assignment;
    for (uint32_t bank_id = 0; bank_id < per_bank.size(); ++bank_id) {
        assignment.emplace(bank_id, per_bank[bank_id]);
    }
    return assignment;
}

TEST(MeshDeviceInitTest, Init1x1Mesh) {
    MeshDeviceConfig config(MeshShape(1, 1));

    EXPECT_NO_THROW({
        auto mesh = tt::tt_metal::distributed::MeshDevice::create(
            config, DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE, 1, tt::tt_metal::DispatchCoreType::WORKER);
        mesh->close();
    });
}

// A 2x2 shape over one device makes MeshDeviceView throw; that must surface as an exception rather
// than a segfault in ~MeshDevice, and must leave the devices reusable. Issue #51236.
TEST(MeshDeviceInitTest, CreateWithMismatchedShapeThrowsWithoutCrashing) {
    MeshDeviceConfig mismatched_config(MeshShape(2, 2), /*offset=*/std::nullopt, /*physical_device_ids=*/{0});

    EXPECT_THAT(
        [&] {
            MeshDevice::create(
                mismatched_config, DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE, 1, DispatchCoreType::WORKER);
        },
        ThrowsMessage<std::runtime_error>(HasSubstr("Shape and values size mismatch")));

    EXPECT_NO_THROW({
        auto mesh = MeshDevice::create(
            MeshDeviceConfig(MeshShape(1, 1)),
            DEFAULT_L1_SMALL_SIZE,
            DEFAULT_TRACE_REGION_SIZE,
            1,
            DispatchCoreType::WORKER);
        mesh->close();
    });
}

std::shared_ptr<MeshDevice> create_unit_mesh_for_close_tests() {
    return MeshDevice::create(
        MeshDeviceConfig(MeshShape(1, 1)),
        DEFAULT_L1_SMALL_SIZE,
        DEFAULT_TRACE_REGION_SIZE,
        1,
        DispatchCoreType::WORKER);
}

// Compile a dummy DFB program so ProgramImpl holds persistent-L1 seals and a kernel-binary
// MeshBuffer, then stash the MeshWorkload in the device program cache. Mirrors the TTNN
// cached-op lifetime that hangs on hybrid multihost if close_impl destroys the cache.
void compile_and_cache_dummy_workload(MeshDevice& mesh, const program_cache::detail::ProgramCacheKey& key) {
    using namespace tt::tt_metal::test_helpers;
    mesh.enable_program_cache();

    constexpr const char* kBlankKernel = "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp";
    KernelSpec producer = MakeMinimalGen1DMKernel("producer", DataMovementProcessor::RISCV_0);
    producer.source = kBlankKernel;
    producer.dfb_bindings.push_back(ProducerOf(DFBSpecName{"dfb"}, "out"));
    KernelSpec consumer = MakeMinimalGen1DMKernel("consumer", DataMovementProcessor::RISCV_1);
    consumer.source = kBlankKernel;
    consumer.dfb_bindings.push_back(ConsumerOf(DFBSpecName{"dfb"}, "in"));
    DataflowBufferSpec dfb = MakeMinimalDFB("dfb", /*entry_size=*/2048, /*num_entries=*/1);
    dfb.data_format_metadata = tt::DataFormat::Float16_b;
    const ProgramSpec spec{
        .name = "dummy_cached",
        .kernels = {producer, consumer},
        .dataflow_buffers = {dfb},
        .work_units = {MakeMinimalWorkUnit("main", NodeCoord{0, 0}, {"producer", "consumer"})},
    };

    MeshWorkload workload(mesh, spec);
    EnqueueMeshWorkload(mesh.mesh_command_queue(0), workload, false);
    Finish(mesh.mesh_command_queue(0));

    program_cache::detail::CachedMeshWorkload<int> cached(std::move(workload), /*shared_variables=*/0);
    mesh.impl().get_program_cache().insert(key, program_cache::detail::CachedProgramFactory(std::move(cached), 0));
}

TEST(MeshDeviceInitTest, CloseDoesNotClearProgramCache) {
    if (std::getenv("TT_METAL_SLOW_DISPATCH_MODE") != nullptr) {
        GTEST_SKIP() << "Requires fast dispatch to enqueue a MeshWorkload";
    }

    auto mesh = create_unit_mesh_for_close_tests();
    compile_and_cache_dummy_workload(
        *mesh, program_cache::detail::ProgramCacheKey{.hash = 0xC105E, .canonical = "close-does-not-clear-cache"});

    const auto entries_before_close = mesh->num_program_cache_entries();
    ASSERT_GT(entries_before_close, 0u);

    // close() must leave cached programs in place: destroying them here hangs hybrid
    // multihost teardown (RELEASE-13). Seal lifetime is handled by PersistentL1Arena.
    mesh->close();
    EXPECT_EQ(mesh->num_program_cache_entries(), entries_before_close);
}

TEST(MeshDeviceInitTest, DestroyAfterCloseDoesNotTerminateOnPersistentL1Seals) {
    if (std::getenv("TT_METAL_SLOW_DISPATCH_MODE") != nullptr) {
        GTEST_SKIP() << "Requires fast dispatch to enqueue a MeshWorkload";
    }

    auto mesh = create_unit_mesh_for_close_tests();
    compile_and_cache_dummy_workload(
        *mesh,
        program_cache::detail::ProgramCacheKey{.hash = 0x5EA1, .canonical = "destroy-after-close-persistent-l1-seals"});

    ASSERT_GT(mesh->num_program_cache_entries(), 0u);
    mesh->close();

    // Tracker/arena are already gone; dropping the MeshDevice destroys the cache and
    // ~Seal must no-op instead of TT_FATAL from a noexcept ProgramImpl destructor.
    EXPECT_NO_THROW(mesh.reset());
}

using MeshDevice2x4Test = MeshDevice2x4Fixture;
using MeshDeviceTest = GenericMeshDeviceFixture;

TEST_F(MeshDevice2x4Test, SystemMeshTearDownWithoutClose) {
    auto& sys = MetalContext::instance().get_system_mesh();

    const auto system_shape = sys.shape();
    ASSERT_EQ(system_shape.dims(), 2);
    EXPECT_GE(system_shape.mesh_size(), mesh_device_->shape().mesh_size());
}

TEST_F(MeshDevice2x4Test, MemoryAllocationStatistics) {
    auto stats = mesh_device_->allocator()->get_statistics(tt::tt_metal::BufferType::DRAM);
    for (auto* device : mesh_device_->impl().get_devices()) {
        auto device_stats = device->allocator()->get_statistics(tt::tt_metal::BufferType::DRAM);
        EXPECT_EQ(stats.total_allocatable_size_bytes, device_stats.total_allocatable_size_bytes);
    }
}

TEST_F(MeshDevice2x4Test, ViewIs2D) {
    std::vector<Device*> devices;
    std::vector<tt::tt_fabric::FabricNodeId> fabric_node_ids;
    for (const auto& coord : MeshCoordinateRange(mesh_device_->shape())) {
        devices.push_back(mesh_device_->get_view().impl().get_device(coord));
        fabric_node_ids.push_back(mesh_device_->get_view().get_fabric_node_id(coord));
    }

    MeshDeviceView view_1d(std::make_unique<MeshDeviceViewImpl>(MeshShape(8), devices, fabric_node_ids));
    EXPECT_FALSE(view_1d.is_mesh_2d());

    MeshDeviceView view_2d(std::make_unique<MeshDeviceViewImpl>(MeshShape(2, 4), devices, fabric_node_ids));
    EXPECT_TRUE(view_2d.is_mesh_2d());

    MeshDeviceView view_3d(std::make_unique<MeshDeviceViewImpl>(MeshShape(2, 2, 2), devices, fabric_node_ids));
    EXPECT_FALSE(view_3d.is_mesh_2d());
}

TEST_F(MeshDevice2x4Test, CreateSubmeshInvalidConfig) {
    EXPECT_EQ(mesh_device_->shape(), MeshShape(2, 4));

    EXPECT_ANY_THROW(mesh_device_->create_submesh(MeshShape{1, 3}, MeshCoordinate{1}));
    EXPECT_ANY_THROW(mesh_device_->create_submesh(MeshShape{0, 3}, MeshCoordinate{0, 0}));
    EXPECT_ANY_THROW(mesh_device_->create_submesh(MeshShape{2, 4}, MeshCoordinate{1, 1}));
    EXPECT_ANY_THROW(mesh_device_->create_submesh(MeshShape{2, 4, 1}, MeshCoordinate{0, 0}));
}

TEST_F(MeshDevice2x4Test, CreateSubmesh) {
    EXPECT_EQ(mesh_device_->shape(), MeshShape(2, 4));
    EXPECT_THAT(mesh_device_->impl().get_devices(), SizeIs(8));
    EXPECT_TRUE(mesh_device_->is_parent_mesh());
    EXPECT_THAT(mesh_device_->get_submeshes(), IsEmpty());

    auto submesh = mesh_device_->create_submesh(MeshShape{1, 2}, MeshCoordinate{1, 1});
    EXPECT_THAT(mesh_device_->get_submeshes(), SizeIs(1));
    EXPECT_EQ(submesh->shape(), MeshShape(1, 2));
    EXPECT_THAT(submesh->impl().get_devices(), SizeIs(2));
    EXPECT_FALSE(submesh->is_parent_mesh());
    EXPECT_THAT(submesh->get_submeshes(), IsEmpty());

    // Verify coordinates are correct.
    EXPECT_EQ(
        mesh_device_->impl().get_device(MeshCoordinate{1, 1})->id(),
        submesh->impl().get_device(MeshCoordinate{0, 0})->id());
    EXPECT_EQ(
        mesh_device_->impl().get_device(MeshCoordinate{1, 2})->id(),
        submesh->impl().get_device(MeshCoordinate{0, 1})->id());
    EXPECT_EQ(submesh->impl().get_device(MeshCoordinate{1, 1}), nullptr);
}

TEST_F(MeshDevice2x4Test, CreateSubmeshesNonDivisibleSubshape) {
    EXPECT_EQ(mesh_device_->shape(), MeshShape(2, 4));
    EXPECT_ANY_THROW(mesh_device_->create_submeshes(MeshShape{1, 3}));
}

TEST_F(MeshDevice2x4Test, CreateSubmeshes) {
    EXPECT_EQ(mesh_device_->shape(), MeshShape(2, 4));

    auto submeshes = mesh_device_->create_submeshes(MeshShape{1, 2});
    EXPECT_THAT(submeshes, SizeIs(4));
    for (const auto& submesh : submeshes) {
        EXPECT_EQ(submesh->shape(), MeshShape(1, 2));
        EXPECT_THAT(submesh->impl().get_devices(), SizeIs(2));
    }

    EXPECT_EQ(mesh_device_->get_submeshes(), submeshes);
}

TEST(GetOptimalDramBankToLogicalWorkerAssignmentAPI, UnitMeshes) {
    auto device_ids_set = tt::tt_metal::MetalContext::instance().get_cluster().user_exposed_chip_ids();
    std::vector<int> device_ids(device_ids_set.begin(), device_ids_set.end());
    auto devs = tt::tt_metal::distributed::MeshDevice::create_unit_meshes(device_ids);
    const MeshCoordinate coord(0, 0);
    for (auto& [_, dev] : devs) {
        for (auto noc : {NOC::NOC_0, NOC::NOC_1}) {
            std::unordered_map<uint32_t, CoreCoord> per_device;
            EXPECT_NO_THROW(per_device = dev->get_optimal_dram_bank_to_logical_worker_assignment(noc, coord));
            // On a 1x1 mesh the single local device is the queried device, so the per-coordinate overload
            // must match querying that device directly (bank id -> the same per-bank worker core).
            const auto expected =
                dev->impl().get_device(coord)->get_optimal_dram_bank_to_logical_worker_assignment(noc);
            EXPECT_EQ(per_device, to_bank_map(expected));
        }
    }
}

TEST_F(MeshDevice2x4Test, GetOptimalDramBankToLogicalWorkerAssignmentPerDevice) {
    for (auto noc : {NOC::NOC_0, NOC::NOC_1}) {
        for (const auto& coord : MeshCoordinateRange(mesh_device_->shape())) {
            std::unordered_map<uint32_t, CoreCoord> per_device;
            EXPECT_NO_THROW(per_device = mesh_device_->get_optimal_dram_bank_to_logical_worker_assignment(noc, coord));
            // The per-coordinate result must match querying that specific device directly.
            auto* device = mesh_device_->impl().get_device(coord);
            ASSERT_NE(device, nullptr);
            EXPECT_EQ(per_device, to_bank_map(device->get_optimal_dram_bank_to_logical_worker_assignment(noc)));
        }
    }
}

TEST(ThrowOnMultipleMeshDeviceInitialization, UnitMeshes) {
    auto device_ids_set = tt::tt_metal::MetalContext::instance().get_cluster().user_exposed_chip_ids();
    std::vector<int> device_ids(device_ids_set.begin(), device_ids_set.end());
    auto unit_meshes = tt::tt_metal::distributed::MeshDevice::create_unit_meshes(device_ids);
    for (auto& [_, unit_mesh] : unit_meshes) {
        EXPECT_EQ(unit_mesh->is_initialized(), true);
        EXPECT_ANY_THROW(unit_mesh->impl().initialize_impl(
            unit_mesh.get(),
            /*num_hw_cqs=*/1,
            /*l1_small_size=*/DEFAULT_L1_SMALL_SIZE,
            /*trace_region_size=*/DEFAULT_TRACE_REGION_SIZE,
            /*worker_l1_size=*/DEFAULT_WORKER_L1_SIZE,
            /*l1_bank_remap=*/{},
            /*minimal=*/false)
        );
    }
}

TEST_F(MeshDeviceTest, CheckFabricNodeIds) {
    // Check that the fabric node IDs are correctly assigned to the devices in the mesh. Only works for 2D meshes
    const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    EXPECT_EQ(mesh_device_->shape().dims(), 2);
    for (const auto& coord : MeshCoordinateRange(mesh_device_->shape())) {
        tt_fabric::FabricNodeId fabric_node_id = mesh_device_->get_fabric_node_id(coord);
        EXPECT_EQ(
            control_plane.get_fabric_node_id_from_physical_chip_id(mesh_device_->impl().get_device(coord)->id()),
            fabric_node_id);
    }
}

}  // namespace
}  // namespace tt::tt_metal::distributed

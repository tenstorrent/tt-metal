// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The fused distributed RMSNorm builds one program for all chips of its all-gather path, on rings and lines: the chips
// differ only in per-device run args, and a line end leaves its missing fabric side unconnected.

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <vector>

#include <tt-metalium/discovery/cluster.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>

#include "ttnn/distributed/distributed_tensor.hpp"
#include "ttnn/global_semaphore.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/experimental/ccl/dit_fused_distributed_rmsnorm/device/dit_fused_distributed_rmsnorm_device_operation.hpp"
#include "ttnn/operations/experimental/ccl/dit_fused_distributed_rmsnorm/device/dit_fused_distributed_rmsnorm_program_factory.hpp"
#include "ttnn/operations/experimental/ccl/dit_fused_distributed_rmsnorm/dit_fused_distributed_rmsnorm.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace {

using tt::tt_fabric::FabricConfig;
using tt::tt_metal::distributed::MeshDevice;
using tt::tt_metal::distributed::MeshDeviceConfig;
using ttnn::ccl::Topology;
using MeshMapperConfig = ttnn::distributed::MeshMapperConfig;

constexpr uint32_t kAxis = 1;

class DitFusedRmsnormProgramsTest : public ::testing::TestWithParam<FabricConfig> {
protected:
    void TearDown() override {
        if (mesh_device_) {
            mesh_device_->close();
            tt::tt_fabric::SetFabricConfig(FabricConfig::DISABLED);
        }
    }

    std::shared_ptr<MeshDevice> mesh_device_;
};

TEST_P(DitFusedRmsnormProgramsTest, AllChipsShareAProgram) {
    // A Galaxy runs 8x4: its 4-chip rows close into rings. A T3K runs 2x4 for lines and 1x8 for its 8-chip ring, which
    // turns through the boards, so its chips reach their neighbours in different directions.
    const size_t num_devices = tt::tt_metal::GetNumAvailableDevices();
    if (num_devices != 32 && num_devices != 8) {
        GTEST_SKIP() << "needs a Galaxy or a T3K";
    }
    if (num_devices == 8 && GetParam() == FabricConfig::FABRIC_2D_TORUS_XY) {
        GTEST_SKIP() << "a T3K has no torus";
    }
    const bool line = GetParam() == FabricConfig::FABRIC_1D || GetParam() == FabricConfig::FABRIC_2D;
    ttnn::MeshShape mesh_shape{8, 4};
    if (num_devices == 8) {
        mesh_shape = line ? ttnn::MeshShape{2, 4} : ttnn::MeshShape{1, 8};
    }
    const uint32_t chips = mesh_shape[kAxis];
    tt::tt_fabric::SetFabricConfig(GetParam());
    mesh_device_ = MeshDevice::create(MeshDeviceConfig(mesh_shape));
    const ttnn::MeshCoordinateRange range(mesh_device_->shape());

    const ttnn::Shape shape{1, 1, mesh_shape[0] * 256, chips * 256};
    const tt::tt_metal::TensorSpec spec(
        shape,
        tt::tt_metal::TensorLayout(
            tt::tt_metal::DataType::BFLOAT16,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
            ttnn::DRAM_MEMORY_CONFIG));
    const auto input = ttnn::distributed::distribute_tensor(
        ttnn::Tensor::from_vector(std::vector<float>(shape.volume()), spec),
        *ttnn::distributed::create_mesh_mapper(
            *mesh_device_, MeshMapperConfig{.placements = {MeshMapperConfig::Shard{2}, MeshMapperConfig::Shard{3}}}),
        *mesh_device_);
    const Topology topology = line ? Topology::Linear : Topology::Ring;
    if (ttnn::ccl::get_usable_topology(input, topology, kAxis) != topology) {
        GTEST_SKIP() << "the axis has no wrap links on this machine";
    }

    const auto grid = mesh_device_->compute_with_storage_grid_size();
    const tt::tt_metal::CoreRangeSet all_cores(tt::tt_metal::CoreRange({0, 0}, {grid.x - 1, grid.y - 1}));
    using Op = ttnn::experimental::prim::DitFusedDistributedRmsnormDeviceOperation;
    const Op::operation_attributes_t args(
        /*epsilon=*/1e-5f,
        /*num_heads_per_device=*/1,
        /*per_head_norm=*/false,
        /*dtype=*/std::nullopt,
        ttnn::DRAM_MEMORY_CONFIG,
        kAxis,
        /*num_links=*/1,
        /*ring_size=*/chips,
        topology,
        {ttnn::global_semaphore::create_global_semaphore(mesh_device_.get(), all_cores, 0)},
        /*sub_device_id=*/std::nullopt,
        ttnn::init_device_compute_kernel_config(
            mesh_device_->arch(), std::nullopt, tt::tt_metal::MathFidelity::HiFi3, false, true, false));
    const Op::tensor_args_t inputs{
        .input = input,
        .persistent_output_buffer = ttnn::experimental::dit_fused_distributed_rmsnorm_create_stats_buffer(
            input, kAxis, *mesh_device_, args.num_heads_per_device, args.per_head_norm, args.num_links)};
    Op::validate_on_program_cache_miss(args, inputs);
    auto outputs = Op::create_output_tensors(args, inputs);

    const auto artifacts =
        ttnn::experimental::prim::DitFusedDistributedRmsnormMeshWorkloadFactory::create_mesh_workload_artifacts(
            args, inputs, outputs, ttnn::MeshCoordinateRangeSet(range));
    ASSERT_EQ(artifacts.programs.size(), 1u);
    EXPECT_EQ(artifacts.programs.front().range, range);
    EXPECT_EQ(artifacts.programs.front().per_device_run_params.size(), range.shape().mesh_size() - 1);

    // The workload the adapter builds from them: one program, its fabric bindings resolved on every chip.
    if (tt::tt_metal::distributed::ArePerDeviceRuntimeArgsSupported(*mesh_device_, range)) {
        using Adapter = ttnn::device_operation::MeshDeviceOperationAdapter<Op>::MeshWorkloadSpecFactoryAdapter<
            ttnn::experimental::prim::DitFusedDistributedRmsnormMeshWorkloadFactory>;
        auto cached = Adapter::create_mesh_workload(args, ttnn::MeshCoordinateRangeSet(range), inputs, outputs);
        ASSERT_EQ(cached.workload.get_programs().size(), 1u);
        EXPECT_EQ(cached.workload.get_programs().begin()->first, range);
    }
}

INSTANTIATE_TEST_SUITE_P(
    Fabrics,
    DitFusedRmsnormProgramsTest,
    ::testing::Values(
        FabricConfig::FABRIC_1D,
        FabricConfig::FABRIC_1D_RING,
        FabricConfig::FABRIC_2D,
        FabricConfig::FABRIC_2D_TORUS_XY),
    [](const auto& info) {
        switch (info.param) {
            case FabricConfig::FABRIC_1D: return "Line1D";
            case FabricConfig::FABRIC_1D_RING: return "Ring1D";
            case FabricConfig::FABRIC_2D: return "Line2D";
            default: return "Torus2D";
        }
    });

}  // namespace

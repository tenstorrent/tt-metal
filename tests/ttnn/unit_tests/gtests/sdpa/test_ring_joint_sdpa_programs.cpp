// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The ring joint SDPA mesh workload built on a fabric mesh, as the nightly cache-hit tests run it: Ring merges the
// per-chip programs into one, Linear (whose end chips take different runtime-arg counts) keeps one program per chip.

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <tt-metalium/discovery/cluster.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>

#include "tt_metal/test_utils/env_vars.hpp"
#include "ttnn/distributed/distributed_tensor.hpp"
#include "ttnn/global_semaphore.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/transformer/sdpa/device/ring_joint_sdpa_device_operation.hpp"
#include "ttnn/operations/transformer/sdpa/device/ring_joint_sdpa_program_factory.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace {

using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;
using tt::tt_metal::GlobalSemaphore;
using tt::tt_metal::distributed::MeshDevice;
using tt::tt_metal::distributed::MeshDeviceConfig;
using ttnn::ccl::Topology;
using MeshMapperConfig = ttnn::distributed::MeshMapperConfig;

class RingJointSdpaProgramsTest : public ::testing::TestWithParam<Topology> {
protected:
    void TearDown() override {
        if (mesh_device_) {
            mesh_device_->close();
            tt::tt_fabric::SetFabricConfig(tt::tt_fabric::FabricConfig::DISABLED);
        }
    }

    std::shared_ptr<MeshDevice> mesh_device_;
};

TEST_P(RingJointSdpaProgramsTest, RingMergesLinearKeepsOneProgramPerChip) {
    const Topology topology = GetParam();
    const size_t num_devices = tt::tt_metal::GetNumAvailableDevices();
    if (tt::test_utils::get_umd_arch_name() != "blackhole" || num_devices < 4) {
        GTEST_SKIP() << "ring joint SDPA runs on Blackhole meshes of 4 or more chips";
    }
    // The nightly runtime: a Galaxy is 4 rings of 8 along axis 1, anything else one ring of every chip.
    const uint32_t tp = num_devices == 32 ? 4 : 1;
    const uint32_t sp = num_devices / tp;
    tt::tt_fabric::SetFabricConfig(
        topology == Topology::Ring ? tt::tt_fabric::FabricConfig::FABRIC_1D_RING
                                   : tt::tt_fabric::FabricConfig::FABRIC_1D);
    mesh_device_ = MeshDevice::create(MeshDeviceConfig(ttnn::MeshShape{tp, sp}));
    auto& mesh_device = mesh_device_;
    const ttnn::MeshCoordinateRange range(mesh_device->shape());
    if (!tt::tt_metal::distributed::ArePerDeviceRuntimeArgsSupported(*mesh_device, range)) {
        GTEST_SKIP() << "per-device runtime args are not supported on this mesh";
    }

    const uint32_t seq = 256 * sp;
    const auto tensor = [&](bool sequence_sharded) {
        const ttnn::Shape shape{1, 4 * tp, seq, 128};
        const tt::tt_metal::TensorSpec spec(
            shape,
            tt::tt_metal::TensorLayout(
                tt::tt_metal::DataType::BFLOAT16,
                tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
                ttnn::DRAM_MEMORY_CONFIG));
        const auto host = ttnn::Tensor::from_vector(std::vector<float>(shape.volume()), spec);
        const MeshMapperConfig::Placement heads =
            tp > 1 ? MeshMapperConfig::Placement{MeshMapperConfig::Shard{1}} : MeshMapperConfig::Replicate{};
        const MeshMapperConfig::Placement sequence =
            sequence_sharded ? MeshMapperConfig::Placement{MeshMapperConfig::Shard{2}} : MeshMapperConfig::Replicate{};
        return ttnn::distributed::distribute_tensor(
            host,
            *ttnn::distributed::create_mesh_mapper(*mesh_device, MeshMapperConfig{.placements = {heads, sequence}}),
            *mesh_device);
    };
    const auto q = tensor(true);
    const auto k = tensor(true);
    const auto v = tensor(true);
    const auto gathered_k = tensor(false);
    const auto gathered_v = tensor(false);

    const auto grid = mesh_device->compute_with_storage_grid_size();
    const CoreRangeSet all_cores(CoreRange({0, 0}, {grid.x - 1, grid.y - 1}));
    std::vector<GlobalSemaphore> semaphores;
    semaphores.reserve(3);
    for (int i = 0; i < 3; ++i) {
        semaphores.push_back(ttnn::global_semaphore::create_global_semaphore(mesh_device.get(), all_cores, 0));
    }
    const ttnn::prim::RingJointSDPAParams args(
        /*joint_strategy=*/"rear",
        /*scale=*/std::nullopt,
        /*is_causal=*/false,
        /*is_balanced=*/false,
        /*is_cross=*/false,
        /*logical_n=*/seq,
        /*logical_l=*/0,
        /*ring_size=*/sp,
        ttnn::DRAM_MEMORY_CONFIG,
        ttnn::operations::transformer::SDPAProgramConfig{
            .compute_with_storage_grid_size = {grid.x - 1, grid.y},
            .q_chunk_size = 128,
            .k_chunk_size = 128,
            .exp_approx_mode = false},
        ttnn::init_device_compute_kernel_config(
            mesh_device->arch(), std::nullopt, tt::tt_metal::MathFidelity::HiFi2, true, false, false),
        ttnn::experimental::prim::RingAttentionAllGatherAsyncParams(
            /*dim=*/2,
            /*num_links=*/2,
            /*ring_size=*/sp,
            ttnn::DRAM_MEMORY_CONFIG,
            topology,
            semaphores,
            tt::tt_metal::SubDeviceId{0},
            /*cluster_axis=*/1,
            ttnn::ccl::CoreAllocationStrategy::COL_MAJOR),
        ttnn::experimental::prim::RingAttentionAllGatherAsyncInputs{{k, v}, {gathered_k, gathered_v}},
        /*ccl_core_grid_offset=*/CoreCoord(grid.x - 1, 0));
    const ttnn::prim::RingJointSDPAInputs inputs{
        .input_q = q, .input_k = k, .input_v = v, .gathered_k = gathered_k, .gathered_v = gathered_v};
    ttnn::prim::RingJointSDPADeviceOperation::validate_on_program_cache_miss(args, inputs);
    auto outputs = ttnn::prim::RingJointSDPADeviceOperation::create_output_tensors(args, inputs);

    const auto cached = ttnn::prim::RingJointSDPAMeshWorkloadFactory::create_mesh_workload(
        args, ttnn::MeshCoordinateRangeSet(range), inputs, outputs);
    const auto& programs = cached.workload.get_programs();
    if (topology == Topology::Ring) {
        ASSERT_EQ(programs.size(), 1u);
        EXPECT_EQ(programs.begin()->first, range);
    } else {
        EXPECT_EQ(programs.size(), range.shape().mesh_size());
    }
}

INSTANTIATE_TEST_SUITE_P(
    Topologies, RingJointSdpaProgramsTest, ::testing::Values(Topology::Ring, Topology::Linear), [](const auto& info) {
        return info.param == Topology::Ring ? "Ring" : "Linear";
    });

}  // namespace

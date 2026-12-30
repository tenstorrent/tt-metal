// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The fused matmul + strided reduce-scatter mesh workload on a 4x8 Galaxy ring, as the nightly tg cache-hit tests run
// it: with caller-owned counters the per-chip programs merge into one per range; without them each chip's op-owned
// counter scratch is its own buffer, so they do not merge. A hit rewrites a counter slot only when its address changes.

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include <tt-metalium/discovery/cluster.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>

#include "ttnn/distributed/distributed_tensor.hpp"
#include "ttnn/global_semaphore.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/experimental/ccl/minimal_matmul_strided_reduce_scatter_async/device/minimal_matmul_strided_reduce_scatter_async_op.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace {

using tt::tt_metal::BufferType;
using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;
using tt::tt_metal::DataType;
using tt::tt_metal::GlobalSemaphore;
using tt::tt_metal::Layout;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::PageConfig;
using tt::tt_metal::ShardSpec;
using tt::tt_metal::TensorLayout;
using tt::tt_metal::TensorMemoryLayout;
using tt::tt_metal::TensorSpec;
using tt::tt_metal::distributed::MeshDevice;
using tt::tt_metal::distributed::MeshDeviceConfig;
using MeshMapperConfig = ttnn::distributed::MeshMapperConfig;
using Op = ttnn::experimental::prim::MinimalMatmulStridedReduceScatterAsync;
using MeshFactory = ttnn::experimental::prim::MinimalMatmulStridedReduceScatterAsyncMeshWorkloadFactory;
using Factory = ttnn::experimental::prim::MinimalMatmulStridedReduceScatterAsyncProgramFactory;

constexpr uint32_t kClusterAxis = 1;
constexpr uint32_t M = 512, K = 256, N = 512;

class MinimalMatmulStridedReduceScatterProgramsTest : public ::testing::Test {
protected:
    void SetUp() override {
        if (tt::tt_metal::GetNumAvailableDevices() != 32) {
            GTEST_SKIP() << "needs a 32-chip Galaxy (a 4x8 mesh)";
        }
        tt::tt_fabric::SetFabricConfig(tt::tt_fabric::FabricConfig::FABRIC_1D_RING);
        mesh_device_ = MeshDevice::create(MeshDeviceConfig(ttnn::MeshShape{4, 8}));
        if (!tt::tt_metal::distributed::ArePerDeviceRuntimeArgsSupported(
                *mesh_device_, ttnn::MeshCoordinateRange(mesh_device_->shape()))) {
            GTEST_SKIP() << "per-device runtime args are not supported on this mesh";
        }
        const auto grid = mesh_device_->compute_with_storage_grid_size();
        all_cores_ = CoreRangeSet(CoreRange({0, 0}, {grid.x - 1, grid.y - 1}));
        counter_slots_ = grid.x * grid.y;
    }

    void TearDown() override {
        if (mesh_device_) {
            mesh_device_->close();
            tt::tt_fabric::SetFabricConfig(tt::tt_fabric::FabricConfig::DISABLED);
        }
    }

    ttnn::Tensor tile_tensor(const ttnn::Shape& shape, const MeshMapperConfig& placement) {
        const TensorSpec spec(
            shape, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
        return ttnn::distributed::distribute_tensor(
            ttnn::Tensor::from_vector(std::vector<float>(shape.volume()), spec),
            *ttnn::distributed::create_mesh_mapper(*mesh_device_, placement),
            *mesh_device_);
    }

    // One uint32 slot per core, one row per core, height-sharded in L1, as CCLManager allocates them.
    ttnn::Tensor counters() {
        const TensorSpec spec(
            ttnn::Shape{counter_slots_, counter_slots_},
            TensorLayout(
                DataType::UINT32,
                PageConfig(Layout::ROW_MAJOR),
                MemoryConfig(
                    TensorMemoryLayout::HEIGHT_SHARDED, BufferType::L1, ShardSpec(all_cores_, {1, counter_slots_}))));
        return ttnn::create_device_tensor(spec, mesh_device_.get());
    }

    struct Call {
        Op::operation_attributes_t attributes;
        Op::tensor_args_t tensor_args;
    };

    Call call(const std::optional<ttnn::Tensor>& progress) {
        const MeshMapperConfig replicate{.placements = {MeshMapperConfig::Replicate{}, MeshMapperConfig::Replicate{}}};
        const MeshMapperConfig shard_ring{.placements = {MeshMapperConfig::Replicate{}, MeshMapperConfig::Shard{0}}};
        const uint32_t ring = mesh_device_->shape()[kClusterAxis];
        std::vector<GlobalSemaphore> semaphores;
        semaphores.reserve(3);
        for (int i = 0; i < 3; ++i) {
            semaphores.push_back(ttnn::global_semaphore::create_global_semaphore(mesh_device_.get(), all_cores_, 0));
        }
        const CoreCoord mm_grid{8, 2};
        return Call{
            .attributes =
                {.matmul_struct =
                     {.config =
                          ttnn::experimental::prim::MinimalMatmulConfig{
                              .M_block_size = 2,
                              .K_block_size = 2,
                              .N_block_size = 2,
                              .subblock_h = 1,
                              .subblock_w = 1,
                              .compute_with_storage_grid_size = mm_grid},
                      .output_mem_config = ttnn::DRAM_MEMORY_CONFIG,
                      .compute_kernel_config = ttnn::init_device_compute_kernel_config(
                          mesh_device_->arch(), std::nullopt, tt::tt_metal::MathFidelity::HiFi2, false, true, true)},
                 .dim = 3,
                 .num_links = 1,
                 .ring_size = ring,
                 .rs_output_mem_config = ttnn::DRAM_MEMORY_CONFIG,
                 .topology = ttnn::ccl::Topology::Ring,
                 .semaphore = semaphores,
                 .barrier_semaphore =
                     ttnn::global_semaphore::create_global_semaphore(mesh_device_.get(), all_cores_, 0),
                 .using_persistent_buffers = false,
                 .sub_device_id = tt::tt_metal::SubDeviceId{0},
                 .cluster_axis = kClusterAxis,
                 .chunk_width_in_mm_blocks = 1,
                 .reduce_scatter_core_grid_offset = CoreCoord(0, mm_grid.y)},
            .tensor_args = {
                .input_tensor = tile_tensor(ttnn::Shape{1, 1, M, K}, replicate),
                .weight_tensor = tile_tensor(ttnn::Shape{ring, 1, K, N}, shard_ring),
                .optional_rs_intermediate_tensor = std::nullopt,
                .optional_rs_output_tensor = std::nullopt,
                .mm_progress_counters = progress}};
    }

    std::shared_ptr<MeshDevice> mesh_device_;
    CoreRangeSet all_cores_;
    uint32_t counter_slots_ = 0;
};

MeshFactory::cached_mesh_workload_t build(
    const Op::operation_attributes_t& attributes,
    const Op::tensor_args_t& args,
    std::vector<ttnn::Tensor>& outputs,
    const ttnn::MeshShape& shape) {
    Op::validate_on_program_cache_miss(attributes, args);
    outputs = Op::create_output_tensors(attributes, args);
    return MeshFactory::create_mesh_workload(
        attributes, ttnn::MeshCoordinateRangeSet(ttnn::MeshCoordinateRange(shape)), args, outputs);
}

TEST_F(MinimalMatmulStridedReduceScatterProgramsTest, CallerCountersMergeOneProgram) {
    const auto [attributes, args] = call(counters());
    std::vector<ttnn::Tensor> outputs;
    const auto cached = build(attributes, args, outputs, mesh_device_->shape());
    ASSERT_EQ(cached.workload.get_programs().size(), 1u);
    EXPECT_EQ(cached.workload.get_programs().begin()->first, ttnn::MeshCoordinateRange(mesh_device_->shape()));
}

TEST_F(MinimalMatmulStridedReduceScatterProgramsTest, OpOwnedCountersKeepOneProgramPerChip) {
    const auto [attributes, args] = call(std::nullopt);
    std::vector<ttnn::Tensor> outputs;
    const auto cached = build(attributes, args, outputs, mesh_device_->shape());
    EXPECT_EQ(cached.workload.get_programs().size(), mesh_device_->shape().mesh_size());
}

// The reduce-scatter readers take the progress counter right after direction, worker id and worker count (the
// intermediate is interleaved, so no shard args come before it).
TEST_F(MinimalMatmulStridedReduceScatterProgramsTest, HitRewritesCounterSlotOnlyWhenItMoves) {
    constexpr uint32_t kReaderProgressArg = 3;
    constexpr uint32_t kPoison = 0xBAD0BAD0;
    const auto first_counters = counters();
    auto [attributes, args] = call(first_counters);
    std::vector<ttnn::Tensor> outputs;
    auto cached = build(attributes, args, outputs, mesh_device_->shape());
    MeshFactory::override_runtime_arguments(cached, attributes, args, outputs);  // records and writes the slots
    auto& program = cached.workload.get_programs().begin()->second;

    std::vector<uint32_t*> slots;
    for (auto& column : tt::tt_metal::GetRuntimeArgs(program, Factory::kReaderKernelIdx)) {
        for (auto& core_args : column) {
            if (core_args.size() > kReaderProgressArg) {
                ASSERT_EQ(core_args[kReaderProgressArg], first_counters.mesh_buffer().address());
                slots.push_back(&core_args[kReaderProgressArg]);
            }
        }
    }
    ASSERT_FALSE(slots.empty());
    for (auto* slot : slots) {
        *slot = kPoison;
    }

    MeshFactory::override_runtime_arguments(cached, attributes, args, outputs);
    for (auto* slot : slots) {
        EXPECT_EQ(*slot, kPoison) << "a hit with unchanged counters rewrote the slot";
    }

    const auto moved = counters();  // allocated while the first counters live: a new address
    ASSERT_NE(moved.mesh_buffer().address(), first_counters.mesh_buffer().address());
    const Op::tensor_args_t moved_args{
        .input_tensor = args.input_tensor,
        .weight_tensor = args.weight_tensor,
        .optional_rs_intermediate_tensor = std::nullopt,
        .optional_rs_output_tensor = std::nullopt,
        .mm_progress_counters = moved};
    MeshFactory::override_runtime_arguments(cached, attributes, moved_args, outputs);
    for (auto* slot : slots) {
        EXPECT_EQ(*slot, moved.mesh_buffer().address()) << "a hit with moved counters left the slot";
    }
}

}  // namespace

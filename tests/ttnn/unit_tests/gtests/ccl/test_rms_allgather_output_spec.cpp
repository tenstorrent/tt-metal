// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include <tt-metalium/discovery/system_mesh.hpp>
#include <tt-metalium/experimental/context/metal_env.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/experimental/tensor_layout_apis_with_custom_alignment.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-umd/types/arch.hpp>

#include "ttnn/operations/experimental/ccl/rms_allgather/device/rms_allgather_device_operation.hpp"
#include "ttnn/tensor/layout/tensor_layout.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::prim {
namespace {

using namespace tt::tt_metal;

struct OutputSpecCase {
    uint32_t logical_width;
    uint32_t padded_width;
    uint32_t input_shard_width;
    bool reshard;
};

class RMSAllGatherOutputSpec : public ::testing::TestWithParam<OutputSpecCase> {
protected:
    std::unique_ptr<MetalEnv> env_;
    std::shared_ptr<distributed::MeshDevice> device_;

    void SetUp() override {
        env_ = std::make_unique<MetalEnv>(MetalEnvDescriptor{
            .mock_cluster_desc_path =
                tt::tt_metal::experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 1)});
        device_ = distributed::MeshDevice::open_mesh_device(
            *env_, distributed::MeshDeviceConfig(env_->get_system_mesh().shape()));
        device_->disable_and_clear_program_cache();
    }

    void TearDown() override {
        device_.reset();
        env_.reset();
    }
};

TEST_P(RMSAllGatherOutputSpec, PreservesTensorExtent) {
    const auto& test_case = GetParam();
    const CoreRangeSet input_cores{CoreRange({0, 0}, {7, 1})};
    const MemoryConfig input_mem_config{
        TensorMemoryLayout::WIDTH_SHARDED,
        BufferType::L1,
        ShardSpec(input_cores, {32, test_case.input_shard_width}, ShardOrientation::ROW_MAJOR)};
    const MemoryConfig ring_mem_config{
        TensorMemoryLayout::WIDTH_SHARDED,
        BufferType::L1,
        ShardSpec(CoreRangeSet{CoreRange({0, 0}, {7, 2})}, {32, 96}, ShardOrientation::ROW_MAJOR)};
    const auto& output_mem_config = test_case.reshard ? ring_mem_config : input_mem_config;
    const Shape logical_shape{1, 1, 32, test_case.logical_width};
    const Shape padded_shape{1, 1, 32, test_case.padded_width};
    const TensorSpec input_spec(
        logical_shape,
        tt::tt_metal::experimental::tensor_layout_from_padded_shape(
            DataType::BFLOAT16, PageConfig(Layout::TILE), input_mem_config, logical_shape, padded_shape));
    const auto input = Tensor::from_vector(std::vector<bfloat16>(logical_shape.volume()), input_spec);
    const GlobalSemaphore semaphore(*device_, input_cores, 0);
    const RMSAllGatherParams attributes{
        1e-5f,
        output_mem_config,
        1,
        test_case.input_shard_width / 32,
        false,
        {8, 2},
        WormholeComputeKernelConfig{},
        DataType::BFLOAT8_B,
        ttnn::ccl::Topology::Linear,
        1,
        4,
        semaphore,
        std::nullopt,
        1,
        false};

    const auto output_spec = RMSAllGatherDeviceOperation::compute_output_specs(attributes, {.input = input});

    EXPECT_EQ(output_spec.logical_shape(), logical_shape);
    EXPECT_EQ(output_spec.padded_shape(), padded_shape);
    EXPECT_EQ(output_spec.memory_config(), output_mem_config);
    EXPECT_EQ(output_spec.data_type(), DataType::BFLOAT8_B);
}

INSTANTIATE_TEST_SUITE_P(
    Resharding,
    RMSAllGatherOutputSpec,
    ::testing::Values(
        OutputSpecCase{2048, 2048, 128, true},
        OutputSpecCase{2048, 2112, 160, true},
        OutputSpecCase{2048, 2048, 128, false}));

}  // namespace
}  // namespace ttnn::experimental::prim

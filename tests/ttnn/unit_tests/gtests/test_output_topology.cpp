// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The default topology an op gives its outputs (mesh_device_operation_utils.hpp, update_output_tensor_topologies).
// The suites keep the LaunchOperation names these tests had in test_launch_operation.cpp, which CI filters select.

#include <algorithm>
#include <array>
#include <memory>
#include <optional>
#include <set>
#include <variant>
#include <vector>

#include <gmock/gmock.h>

#include "ttnn/distributed/api.hpp"
#include "ttnn/distributed/distributed_tensor.hpp"
#include "ttnn/mesh_device_operation_utils.hpp"
#include "ttnn/operations/eltwise/binary/binary.hpp"
#include "ttnn/tensor/tensor.hpp"

#include "distributed_test_tensors.hpp"
#include "tt_metal/tt_metal/common/multi_device_fixture.hpp"

namespace ttnn {
namespace {

using ::testing::SizeIs;
using ::ttnn::test::make_tensor_with_num_shards;

// Returns a dummy device tensor distributed according to the `mapper_config`.
Tensor make_tensor_with_mapper_config(
    int num_device_shards, MeshDevice* mesh_device, const distributed::MeshMapperConfig& mapper_config) {
    auto mapper = distributed::create_mesh_mapper(*mesh_device, mapper_config);
    const auto global_shape = ttnn::Shape{num_device_shards, 1, 32, 32};
    auto buffer = std::make_shared<std::vector<float>>(global_shape.volume());
    return distributed::create_distributed_tensor(
        ttsl::make_span(*buffer),
        global_shape,
        tt::tt_metal::MemoryPin{buffer},
        tt::tt_metal::TensorLayout(DataType::FLOAT32, Layout::TILE, MemoryConfig{}),
        *mapper,
        *mesh_device);
}

using LaunchOperation2x4Test = tt::tt_metal::MeshDevice2x4Fixture;

TEST_F(LaunchOperation2x4Test, OutputTensorTopology) {
    auto input_tensor_1 = make_tensor_with_num_shards(8, mesh_device_.get());
    auto input_tensor_2 = make_tensor_with_num_shards(8, mesh_device_.get());

    auto sum = ttnn::add(input_tensor_1, input_tensor_2);

    EXPECT_EQ(sum.tensor_topology().distribution_shape(), MeshShape(8));
    EXPECT_EQ(
        sum.tensor_topology().placements(),
        (ttsl::SmallVector<distributed::MeshMapperConfig::Placement>{distributed::MeshMapperConfig::Shard{0}}));
}

TEST_F(LaunchOperation2x4Test, OutputTensorTopologyAugmentedDistribution) {
    auto config_1 = distributed::MeshMapperConfig{
        .placements = {distributed::MeshMapperConfig::Shard{0}, distributed::MeshMapperConfig::Replicate{}},
        .mesh_shape_override = MeshShape(2, 2),
    };
    auto input_tensor_1 = make_tensor_with_mapper_config(4, mesh_device_.get(), config_1);
    auto config_2 = distributed::MeshMapperConfig{
        .placements = {distributed::MeshMapperConfig::Replicate{}, distributed::MeshMapperConfig::Shard{0}},
        .mesh_shape_override = MeshShape(1, 4),
    };
    auto input_tensor_2 = make_tensor_with_mapper_config(8, mesh_device_.get(), config_2);
    auto config_3 = distributed::MeshMapperConfig{
        .placements = {distributed::MeshMapperConfig::Shard{0}},
        .mesh_shape_override = MeshShape(8),
    };
    auto input_tensor_3 = make_tensor_with_mapper_config(16, mesh_device_.get(), config_3);

    auto sum_1 = ttnn::add(input_tensor_1, input_tensor_2);
    auto sum_2 = ttnn::add(input_tensor_2, input_tensor_1);
    auto sum_3 = ttnn::add(input_tensor_3, input_tensor_2);

    EXPECT_EQ(sum_1.tensor_topology().distribution_shape(), MeshShape(2, 4));
    EXPECT_EQ(
        sum_1.tensor_topology().placements(),
        (ttsl::SmallVector<distributed::MeshMapperConfig::Placement>{
            distributed::MeshMapperConfig::Shard{0}, distributed::MeshMapperConfig::Replicate{}}));
    EXPECT_EQ(sum_2.tensor_topology().distribution_shape(), MeshShape(2, 4));
    EXPECT_EQ(
        sum_2.tensor_topology().placements(),
        (ttsl::SmallVector<distributed::MeshMapperConfig::Placement>{
            distributed::MeshMapperConfig::Replicate{}, distributed::MeshMapperConfig::Shard{0}}));
    EXPECT_EQ(sum_3.tensor_topology().distribution_shape(), MeshShape(1, 4));
    EXPECT_EQ(
        sum_3.tensor_topology().placements(),
        (ttsl::SmallVector<distributed::MeshMapperConfig::Placement>{
            distributed::MeshMapperConfig::Replicate{}, distributed::MeshMapperConfig::Shard{0}}));
}

TEST_F(LaunchOperation2x4Test, OutputTensorTopologyMultipleShardDims) {
    auto input_tensor_1 = make_tensor_with_num_shards(8, mesh_device_.get());
    auto input_tensor_2 = make_tensor_with_num_shards(8, mesh_device_.get(), /*shard_dim=*/1);

    auto sum = ttnn::add(input_tensor_1, input_tensor_2);

    EXPECT_EQ(sum.tensor_topology().distribution_shape(), MeshShape(8));
    EXPECT_EQ(
        sum.tensor_topology().placements(),
        (ttsl::SmallVector<distributed::MeshMapperConfig::Placement>{distributed::MeshMapperConfig::Shard{0}}));
}

// An output takes the devices of an input with its distribution shape, not every device of the mesh.
TEST_F(LaunchOperation2x4Test, OutputTensorTopologyTakesInputMeshCoords) {
    auto config = distributed::MeshMapperConfig{
        .placements = {distributed::MeshMapperConfig::Replicate{}, distributed::MeshMapperConfig::Shard{0}},
        .mesh_shape_override = MeshShape(1, 4),
    };
    auto input_tensor = make_tensor_with_mapper_config(4, mesh_device_.get(), config);
    ASSERT_THAT(input_tensor.tensor_topology().mesh_coords(), SizeIs(4));

    auto sum = ttnn::add(input_tensor, input_tensor);

    EXPECT_EQ(sum.tensor_topology().distribution_shape(), MeshShape(1, 4));
    EXPECT_EQ(sum.tensor_topology().mesh_coords(), input_tensor.tensor_topology().mesh_coords());
}

using LaunchOperation1x1Test = tt::tt_metal::MeshDevice1x1Fixture;

Tensor make_replicated_tensor(MeshDevice* mesh_device) {
    const auto shape = ttnn::Shape{1, 1, 32, 32};
    auto buffer = std::make_shared<std::vector<float>>(shape.volume());
    return distributed::create_distributed_tensor(
        ttsl::make_span(*buffer),
        shape,
        tt::tt_metal::MemoryPin{buffer},
        tt::tt_metal::TensorLayout(DataType::FLOAT32, Layout::TILE, MemoryConfig{}),
        *distributed::replicate_tensor_to_mesh_mapper(*mesh_device),
        *mesh_device);
}

bool is_sharded_topology(const Tensor& tensor) {
    const auto& placements = tensor.tensor_topology().placements();
    return std::any_of(placements.begin(), placements.end(), [](const auto& placement) {
        return std::holds_alternative<distributed::MeshMapperConfig::Shard>(placement);
    });
}

// The output takes its topology from the inputs, not from the topology the preallocated output was created with.
TEST_F(LaunchOperation1x1Test, OutputTopologyIgnoresPreallocatedOutput) {
    auto input_tensor_1 = make_replicated_tensor(mesh_device_.get());
    auto input_tensor_2 = make_replicated_tensor(mesh_device_.get());
    auto preallocated = make_tensor_with_num_shards(1, mesh_device_.get());
    ASSERT_TRUE(is_sharded_topology(preallocated));

    auto sum = ttnn::add(input_tensor_1, input_tensor_2, std::nullopt, std::nullopt, preallocated);

    EXPECT_FALSE(is_sharded_topology(sum));
}

// An in-place input is both an input and the output, and still decides the topology.
TEST_F(LaunchOperation1x1Test, OutputTopologyKeepsInPlaceInput) {
    auto input_tensor_1 = make_tensor_with_num_shards(1, mesh_device_.get());
    auto input_tensor_2 = make_replicated_tensor(mesh_device_.get());
    ASSERT_TRUE(is_sharded_topology(input_tensor_1));

    auto sum = ttnn::add_(input_tensor_1, input_tensor_2);

    EXPECT_TRUE(is_sharded_topology(sum));
}

// The second input can also be the preallocated output, as in `ttnn.add(a, b, output_tensor=b)`: it is still an input.
TEST_F(LaunchOperation1x1Test, OutputTopologyKeepsInputPassedAsOutput) {
    auto input_tensor_1 = make_replicated_tensor(mesh_device_.get());
    auto input_tensor_2 = make_tensor_with_num_shards(1, mesh_device_.get());
    ASSERT_TRUE(is_sharded_topology(input_tensor_2));

    auto sum = ttnn::add(input_tensor_1, input_tensor_2, std::nullopt, std::nullopt, input_tensor_2);

    EXPECT_TRUE(is_sharded_topology(sum));
}

struct OptionalTensorArgs {
    Tensor required;
    std::optional<const Tensor> optional_const;
    std::optional<std::array<Tensor, 2>> optional_array;
    std::vector<std::optional<Tensor>> optional_elements;
    std::optional<Tensor> absent;
};

// Every tensor under a std::optional counts as optional, whatever holds it; a required tensor doesn't.
TEST(LaunchOperationTest, ForEachOptionalTensorFindsTensorsUnderOptionals) {
    const tt::tt_metal::TensorSpec spec(
        ttnn::Shape{1, 1}, tt::tt_metal::TensorLayout(DataType::FLOAT32, Layout::ROW_MAJOR, MemoryConfig{}));
    const auto make = [&] { return Tensor::from_vector(std::vector<float>{0.0f}, spec); };
    const OptionalTensorArgs args{
        .required = make(),
        .optional_const = make(),
        .optional_array = std::array<Tensor, 2>{make(), make()},
        .optional_elements = {make(), std::nullopt},
        .absent = std::nullopt};

    std::set<const Tensor*> visited;
    device_operation::mesh_device_operation_utils::for_each_optional_tensor(
        args, [&](const Tensor& t) { visited.insert(&t); });

    EXPECT_EQ(
        visited,
        (std::set<const Tensor*>{
            &*args.optional_const,
            &(*args.optional_array)[0],
            &(*args.optional_array)[1],
            &*args.optional_elements[0]}));
}

}  // namespace
}  // namespace ttnn

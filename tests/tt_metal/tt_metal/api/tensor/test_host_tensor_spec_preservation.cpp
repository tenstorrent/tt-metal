// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <gmock/gmock.h>

#include <cstdint>
#include <utility>
#include <vector>

#include "tt_metal/impl/tensor/distributed_tensor_apis.hpp"
#include "tt_metal/impl/tensor/topology/tensor_topology.hpp"
#include <tt-metalium/memory/tensor/host_tensor.hpp>
#include <tt-metalium/memory/tensor/tensor_apis.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include <tt-metalium/memory/tensor/spec/layout/tensor_layout.hpp>
#include <tt-metalium/memory/tensor/spec/layout/page_config.hpp>
#include "tt_metal/impl/per_core_allocation/buffer.hpp"
#include "tt_metal/impl/per_core_allocation/memory_config.hpp"
#include <tt-metalium/memory/buffer/distributed_host_buffer.hpp>
#include <tt-metalium/memory/buffer/host_buffer.hpp>
#include <tt-metalium/vocabulary/shape.hpp>
#include <tt-metalium/data_formats/tile.hpp>
#include "tt_metal/impl/tensor/spec/layout/tensor_layout_apis_with_custom_alignment.hpp"

namespace tt::tt_metal {
namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

template <typename T>
std::vector<T> make_ramp(size_t count) {
    std::vector<T> data(count);
    for (size_t i = 0; i < count; ++i) {
        data[i] = static_cast<T>(static_cast<float>(i % 251));
    }
    return data;
}

bool exact_spec_match(const TensorSpec& a, const TensorSpec& b) {
    return a == b && experimental::per_core_allocation::is_per_core_allocation(a.memory_config()) ==
                         experimental::per_core_allocation::is_per_core_allocation(b.memory_config());
}

void expect_packed_sizes(const HostTensor& tensor) {
    const size_t expected = tensor.tensor_spec().compute_packed_buffer_size_bytes();
    for (const auto& coord : tensor.buffer().shard_coords()) {
        auto shard = tensor.buffer().get_shard(coord);
        ASSERT_TRUE(shard.has_value());
        EXPECT_EQ(shard->view_bytes().size(), expected);
    }
}

}  // namespace CMAKE_UNIQUE_NAMESPACE

TEST(HostTensorSpecPreservation, ToLayoutInterleavedRmTileRoundTrip) {
    const Shape shape{32, 32};
    auto data = CMAKE_UNIQUE_NAMESPACE::make_ramp<float>(shape.volume());
    // Interleaved cannot set per_core (requires sharded); exact_spec_match still checks the flag.
    auto memory_config = MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
    // Alignment coherent with TILE after initialize_alignment (multiples of tile H/W).
    auto alignment = Alignment({32, 32});
    auto tile = Tile({16, 16});

    auto tile_source_spec = TensorSpec(
        shape,
        tt::tt_metal::experimental::tensor_layout_with_custom_alignment(
            DataType::FLOAT32, PageConfig(Layout::TILE, tile), memory_config, alignment));
    auto tile_source = HostTensor::from_vector<float>(data, tile_source_spec);

    auto expected_rm_spec = TensorSpec(
        shape,
        tt::tt_metal::experimental::tensor_layout_with_custom_alignment(
            DataType::FLOAT32, PageConfig(Layout::ROW_MAJOR), memory_config, alignment));
    auto rm = to_tensor_spec<float>(tile_source, expected_rm_spec);
    EXPECT_TRUE(CMAKE_UNIQUE_NAMESPACE::exact_spec_match(rm.tensor_spec(), expected_rm_spec));
    EXPECT_EQ(rm.memory_config().buffer_type(), BufferType::DRAM);
    EXPECT_EQ(get_tensor_topology(rm), get_tensor_topology(tile_source));
    CMAKE_UNIQUE_NAMESPACE::expect_packed_sizes(rm);

    // RM PageConfig does not carry a non-default tile; restore TILE with explicit tile.
    auto expected_tile_spec = TensorSpec(
        shape,
        tt::tt_metal::experimental::tensor_layout_with_custom_alignment(
            DataType::FLOAT32, PageConfig(Layout::TILE, tile), memory_config, alignment));
    auto tiled_back = to_tensor_spec<float>(rm, expected_tile_spec);
    EXPECT_TRUE(CMAKE_UNIQUE_NAMESPACE::exact_spec_match(tiled_back.tensor_spec(), expected_tile_spec));
    EXPECT_EQ(tiled_back.memory_config().buffer_type(), BufferType::DRAM);
    EXPECT_EQ(get_tensor_topology(tiled_back), get_tensor_topology(tile_source));
    CMAKE_UNIQUE_NAMESPACE::expect_packed_sizes(tiled_back);

    auto round_trip = tiled_back.to_vector<float>();
    ASSERT_EQ(round_trip.size(), data.size());
    for (size_t i = 0; i < data.size(); ++i) {
        EXPECT_EQ(round_trip[i], data[i]);
    }
}

TEST(HostTensorSpecPreservation, ToLayoutShardedPreservesShardSpecAndPackedSizes) {
    const Shape shape{32, 64};
    auto memory_config = MemoryConfig{
        TensorMemoryLayout::HEIGHT_SHARDED,
        BufferType::L1,
        ShardSpec{CoreRangeSet({CoreRange({0, 0}, {0, 1})}), {16, 64}, ShardOrientation::ROW_MAJOR}};
    experimental::per_core_allocation::set_per_core_allocation(memory_config, true);
    auto alignment = Alignment({32, 64});
    auto tile = Tile({16, 16});

    auto source_spec = TensorSpec(
        shape,
        tt::tt_metal::experimental::tensor_layout_with_custom_alignment(
            DataType::FLOAT32, PageConfig(Layout::TILE, tile), memory_config, alignment));

    auto topology = TensorTopology::create_fully_replicated_tensor_topology(distributed::MeshShape(1, 2));
    auto distributed_buffer = DistributedHostBuffer::create(distributed::MeshShape(1, 2));
    auto data_0 = CMAKE_UNIQUE_NAMESPACE::make_ramp<float>(shape.volume());
    auto data_1 = CMAKE_UNIQUE_NAMESPACE::make_ramp<float>(shape.volume());
    for (auto& v : data_1) {
        v += 10.0f;
    }
    distributed_buffer.emplace_shard(
        distributed::MeshCoordinate(0, 0), [&]() { return HostBuffer(std::vector<float>(data_0)); });
    distributed_buffer.emplace_shard(
        distributed::MeshCoordinate(0, 1), [&]() { return HostBuffer(std::vector<float>(data_1)); });
    auto source = host_tensor_from_buffer_with_topology(std::move(distributed_buffer), source_spec, topology);

    auto expected_spec = TensorSpec(
        shape,
        tt::tt_metal::experimental::tensor_layout_with_custom_alignment(
            DataType::FLOAT32, PageConfig(Layout::ROW_MAJOR), memory_config, alignment));
    auto result = to_tensor_spec<float>(source, expected_spec);
    EXPECT_TRUE(CMAKE_UNIQUE_NAMESPACE::exact_spec_match(result.tensor_spec(), expected_spec));
    EXPECT_TRUE(result.memory_config().shard_spec().has_value());
    EXPECT_EQ(result.memory_config().shard_spec(), memory_config.shard_spec());
    EXPECT_TRUE(experimental::per_core_allocation::is_per_core_allocation(result.memory_config()));
    EXPECT_EQ(get_tensor_topology(result), topology);
    CMAKE_UNIQUE_NAMESPACE::expect_packed_sizes(result);

    auto coords = result.buffer().shard_coords();
    EXPECT_EQ(coords.size(), 2);
    EXPECT_TRUE(coords.contains(distributed::MeshCoordinate(0, 0)));
    EXPECT_TRUE(coords.contains(distributed::MeshCoordinate(0, 1)));
}

TEST(HostTensorSpecPreservation, ToLayoutPhysicalMismatchThrows) {
    const Shape shape{32, 24};
    auto data = CMAKE_UNIQUE_NAMESPACE::make_ramp<float>(shape.volume());
    auto memory_config = MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
    // Width alignment is not a multiple of tile width 16 → TILE initialize_alignment rounds up.
    auto alignment = Alignment({32, 24});
    auto tile = Tile({16, 16});

    auto source_spec = TensorSpec(
        shape,
        tt::tt_metal::experimental::tensor_layout_with_custom_alignment(
            DataType::FLOAT32, PageConfig(Layout::ROW_MAJOR), memory_config, alignment));
    auto source = HostTensor::from_vector<float>(data, source_spec);

    EXPECT_ANY_THROW(std::ignore = to_tile_layout(source, tile));
}

TEST(HostTensorSpecPreservation, ToTileLayoutTileMismatchThrows) {
    const Shape shape{32, 32};
    auto data = CMAKE_UNIQUE_NAMESPACE::make_ramp<float>(shape.volume());
    auto memory_config = MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
    auto source_spec =
        TensorSpec(shape, TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE, Tile({32, 32})), memory_config));
    auto source = HostTensor::from_vector<float>(data, source_spec);

    EXPECT_ANY_THROW(std::ignore = to_tile_layout(source, Tile({16, 16})));
}

TEST(HostTensorSpecPreservation, ToTileLayoutBfpTileMismatchThrows) {
    const Shape shape{32, 32};
    auto data = CMAKE_UNIQUE_NAMESPACE::make_ramp<float>(shape.volume());
    auto memory_config = MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
    auto source_spec =
        TensorSpec(shape, TensorLayout(DataType::BFLOAT8_B, PageConfig(Layout::TILE, Tile({32, 32})), memory_config));
    auto source = HostTensor::from_vector<float>(data, source_spec);

    EXPECT_ANY_THROW(std::ignore = to_tile_layout(source, Tile({16, 16})));
}

}  // namespace
}  // namespace tt::tt_metal

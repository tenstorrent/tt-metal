// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "ttnn/tensor/layout/page_config.hpp"
#include "ttnn/tensor/layout/tensor_layout.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/tensor/tensor_spec.hpp"
#include "ttnn/tensor/types.hpp"
#include "ttnn_test_fixtures.hpp"
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/vocabulary/node_coord.hpp>

using namespace tt::tt_metal;

// ---------------------------------------------------------------------------
// Device tests
// ---------------------------------------------------------------------------

class UncheckedReinterpretLayoutDeviceTest
    : public ttnn::TTNNFixtureWithSuiteDevice<UncheckedReinterpretLayoutDeviceTest> {};

// An interleaved reinterpretation must keep the page size: a row of 1024 BFLOAT16 values is as large as a tile.
const ttnn::Shape kSamePageSizeShape({1, 1, 32, 1024});

TEST_F(UncheckedReinterpretLayoutDeviceTest, TileToRowMajorPreservesShapeAndDtype) {
    MemoryConfig mem_cfg{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
    const ttnn::Shape& shape = kSamePageSizeShape;
    tt::tt_metal::TensorSpec spec(shape, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), mem_cfg));

    Tensor tile_tensor = ttnn::create_device_tensor(spec, device_);
    ASSERT_EQ(tile_tensor.layout(), Layout::TILE);

    Tensor rm_tensor = unchecked_reinterpret_layout(tile_tensor, Layout::ROW_MAJOR);

    EXPECT_EQ(rm_tensor.layout(), Layout::ROW_MAJOR);
    EXPECT_EQ(rm_tensor.logical_shape(), tile_tensor.logical_shape());
    EXPECT_EQ(rm_tensor.dtype(), tile_tensor.dtype());
    EXPECT_EQ(rm_tensor.tensor_spec().tile(), tile_tensor.tensor_spec().tile());
}

TEST_F(UncheckedReinterpretLayoutDeviceTest, RowMajorToTilePreservesShapeAndDtype) {
    MemoryConfig mem_cfg{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
    const ttnn::Shape& shape = kSamePageSizeShape;
    tt::tt_metal::TensorSpec spec(shape, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), mem_cfg));

    Tensor rm_tensor = ttnn::create_device_tensor(spec, device_);
    ASSERT_EQ(rm_tensor.layout(), Layout::ROW_MAJOR);

    Tensor tile_tensor = unchecked_reinterpret_layout(rm_tensor, Layout::TILE);

    EXPECT_EQ(tile_tensor.layout(), Layout::TILE);
    EXPECT_EQ(tile_tensor.logical_shape(), rm_tensor.logical_shape());
    EXPECT_EQ(tile_tensor.dtype(), rm_tensor.dtype());
    EXPECT_EQ(tile_tensor.tensor_spec().tile(), rm_tensor.tensor_spec().tile());
}

// Rows of 32 BFLOAT16 values are 64-byte pages spread over all banks, but the tile would be one 2048-byte page in
// bank 0, past the source's allocation there.
TEST_F(UncheckedReinterpretLayoutDeviceTest, InterleavedRejectsPageSizeChange) {
    MemoryConfig mem_cfg{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
    ttnn::Shape shape({1, 1, 32, 32});
    tt::tt_metal::TensorSpec spec(shape, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), mem_cfg));

    Tensor rm_tensor = ttnn::create_device_tensor(spec, device_);
    EXPECT_THAT(
        [&] { unchecked_reinterpret_layout(rm_tensor, Layout::TILE); },
        ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::HasSubstr("would change its page size from 64 to 2048 bytes")));
}

// A sharded view keeps each shard in place, so it takes the new layout's page size, as in moe_compute's tilized
// output, whose ROW_MAJOR row is larger than a tile.
TEST_F(UncheckedReinterpretLayoutDeviceTest, ShardedBufferPageSizeFollowsNewLayout) {
    MemoryConfig mem_cfg{
        TensorMemoryLayout::HEIGHT_SHARDED,
        BufferType::L1,
        ShardSpec{NodeRangeSet(NodeRange({0, 0}, {0, 0})), {32, 2048}, ShardOrientation::ROW_MAJOR}};
    ttnn::Shape shape({1, 1, 32, 2048});
    tt::tt_metal::TensorSpec spec(shape, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), mem_cfg));

    Tensor tile_tensor = ttnn::create_device_tensor(spec, device_);
    Tensor rm_tensor = unchecked_reinterpret_layout(tile_tensor, Layout::ROW_MAJOR);

    EXPECT_EQ(
        rm_tensor.device_storage().get_mesh_buffer().page_size(), rm_tensor.tensor_spec().compute_page_size_bytes());
    EXPECT_EQ(
        rm_tensor.device_storage().get_mesh_buffer().address(),
        tile_tensor.device_storage().get_mesh_buffer().address());
}

// A {32, 32} UINT8 tile takes 1024 bytes. As ROW_MAJOR its 32 rows take 32 bytes each, padded to the DRAM alignment,
// which on Blackhole (64 bytes) doubles the shard, so a ROW_MAJOR view would reach past the source's allocation.
TEST_F(UncheckedReinterpretLayoutDeviceTest, ShardedRejectsLargerShard) {
    MemoryConfig mem_cfg{
        TensorMemoryLayout::HEIGHT_SHARDED,
        BufferType::DRAM,
        ShardSpec{NodeRangeSet(NodeRange({0, 0}, {0, 0})), {32, 32}, ShardOrientation::ROW_MAJOR}};
    ttnn::Shape shape({1, 1, 32, 32});
    tt::tt_metal::TensorSpec spec(shape, TensorLayout(DataType::UINT8, PageConfig(Layout::TILE), mem_cfg));
    Tensor tile_tensor = ttnn::create_device_tensor(spec, device_);

    const auto row_major_shard_bytes =
        32 * tt::align(32u, static_cast<uint32_t>(device_->allocator()->get_alignment(BufferType::DRAM)));
    if (row_major_shard_bytes > 32 * 32) {
        EXPECT_THAT(
            [&] { unchecked_reinterpret_layout(tile_tensor, Layout::ROW_MAJOR); },
            ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr("bytes per bank, more than the")));
    } else {
        EXPECT_NO_THROW(unchecked_reinterpret_layout(tile_tensor, Layout::ROW_MAJOR));
    }
}

TEST_F(UncheckedReinterpretLayoutDeviceTest, AliasesTheSameDeviceAddress) {
    MemoryConfig mem_cfg{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
    const ttnn::Shape& shape = kSamePageSizeShape;
    tt::tt_metal::TensorSpec spec(shape, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), mem_cfg));

    Tensor original = ttnn::create_device_tensor(spec, device_);
    Tensor reinterpreted = unchecked_reinterpret_layout(original, Layout::ROW_MAJOR);

    EXPECT_EQ(
        original.device_storage().get_mesh_buffer().address(),
        reinterpreted.device_storage().get_mesh_buffer().address());
}

TEST_F(UncheckedReinterpretLayoutDeviceTest, SameLayoutIsIdentity) {
    MemoryConfig mem_cfg{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
    ttnn::Shape shape({1, 1, 32, 32});
    tt::tt_metal::TensorSpec spec(shape, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), mem_cfg));

    Tensor original = ttnn::create_device_tensor(spec, device_);
    Tensor reinterpreted = unchecked_reinterpret_layout(original, Layout::TILE);

    EXPECT_EQ(reinterpreted.layout(), Layout::TILE);
    EXPECT_EQ(reinterpreted.tensor_spec(), original.tensor_spec());
    EXPECT_EQ(
        original.device_storage().get_mesh_buffer().address(),
        reinterpreted.device_storage().get_mesh_buffer().address());
}

TEST_F(UncheckedReinterpretLayoutDeviceTest, OriginalTensorStaysAliveAfterReinterpretedDeallocated) {
    MemoryConfig mem_cfg{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
    const ttnn::Shape& shape = kSamePageSizeShape;
    tt::tt_metal::TensorSpec spec(shape, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), mem_cfg));

    Tensor original = ttnn::create_device_tensor(spec, device_);
    {
        Tensor reinterpreted = unchecked_reinterpret_layout(original, Layout::ROW_MAJOR);
        ASSERT_TRUE(reinterpreted.is_allocated());
    }
    EXPECT_TRUE(original.is_allocated());
}

// ---------------------------------------------------------------------------
// Host tests
// ---------------------------------------------------------------------------

class UncheckedReinterpretLayoutHostTest : public ::testing::Test {};

TEST_F(UncheckedReinterpretLayoutHostTest, TileToRowMajorOnHost) {
    ttnn::Shape shape({1, 1, 32, 32});
    tt::tt_metal::TensorSpec spec(shape, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), MemoryConfig{}));

    auto num_elements = shape.volume();
    std::vector<bfloat16> data(num_elements, bfloat16(1.0f));
    Tensor host_tensor(HostBuffer(data), spec);
    ASSERT_EQ(host_tensor.layout(), Layout::TILE);

    Tensor reinterpreted = unchecked_reinterpret_layout(host_tensor, Layout::ROW_MAJOR);

    EXPECT_EQ(reinterpreted.layout(), Layout::ROW_MAJOR);
    EXPECT_EQ(reinterpreted.logical_shape(), host_tensor.logical_shape());
    EXPECT_EQ(reinterpreted.dtype(), host_tensor.dtype());
    EXPECT_EQ(reinterpreted.tensor_spec().tile(), host_tensor.tensor_spec().tile());
}

TEST_F(UncheckedReinterpretLayoutHostTest, RowMajorToTileOnHost) {
    ttnn::Shape shape({1, 1, 32, 32});
    tt::tt_metal::TensorSpec spec(
        shape, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));

    auto num_elements = shape.volume();
    std::vector<bfloat16> data(num_elements, bfloat16(2.0f));
    Tensor host_tensor(HostBuffer(data), spec);
    ASSERT_EQ(host_tensor.layout(), Layout::ROW_MAJOR);

    Tensor reinterpreted = unchecked_reinterpret_layout(host_tensor, Layout::TILE);

    EXPECT_EQ(reinterpreted.layout(), Layout::TILE);
    EXPECT_EQ(reinterpreted.logical_shape(), host_tensor.logical_shape());
    EXPECT_EQ(reinterpreted.dtype(), host_tensor.dtype());
}

// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "gtest/gtest.h"

#include <tt_stl/reflection.hpp>
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/operations/eltwise/binary/binary.hpp"
#include "ttnn/operations/data_movement/pad/device/pad_device_operation.hpp"
#include "ttnn_test_fixtures.hpp"
#include <tt-metalium/distributed.hpp>

namespace {
struct NDShardingOpCompatParams {
    Shape shape;
    Shape shard_shape;
    CoreCoord grid_size;
};
}  // namespace

class NdShardingOpCompatTests : public ttnn::TTNNFixtureWithSuiteDevice<NdShardingOpCompatTests>,
                                public ::testing::WithParamInterface<NDShardingOpCompatParams> {};

TEST_P(NdShardingOpCompatTests, TestAdd) {
    const auto& params = GetParam();

    CoreRangeSet cores(CoreRange(CoreCoord{0, 0}, CoreCoord{params.grid_size.x - 1, params.grid_size.y - 1}));
    NdShardSpec nd_shard_spec{params.shard_shape, cores, ShardOrientation::ROW_MAJOR};
    MemoryConfig memory_config{BufferType::L1, nd_shard_spec};
    // NOTE: currently binary op does not support interger data types with uneven shard size, so we use float32
    TensorLayout tensor_layout(DataType::FLOAT32, PageConfig(Layout::TILE), memory_config);
    tt::tt_metal::TensorSpec tensor_spec(params.shape, tensor_layout);

    size_t volume = params.shape.volume();
    std::vector<float> data(volume);
    for (size_t i = 0; i < volume; i++) {
        data[i] = static_cast<float>(i);
    }
    auto tensor_a = Tensor::from_vector(data, tensor_spec, device_);
    for (auto& elem : data) {
        elem *= 2;
    }
    auto tensor_b = Tensor::from_vector(data, tensor_spec, device_);

    auto sum_tensor = ttnn::add(tensor_a, tensor_b);

    auto sum_vector = sum_tensor.to_vector<float>();
    for (size_t i = 0; i < volume; i++) {
        EXPECT_FLOAT_EQ(sum_vector[i], static_cast<float>(i * 3));
    }
}

INSTANTIATE_TEST_SUITE_P(
    TensorShardingTests,
    NdShardingOpCompatTests,
    ::testing::Values(
        NDShardingOpCompatParams{
            .shape = Shape({32 * 5, 32 * 5}),
            .shard_shape = Shape({32, 32}),
            .grid_size = CoreCoord{5, 5},
        },
        NDShardingOpCompatParams{
            .shape = Shape({32 * 5, 32 * 5}),
            .shard_shape = Shape({32 * 2, 32 * 2}),
            .grid_size = CoreCoord{3, 3},
        },
        NDShardingOpCompatParams{
            .shape = Shape({1, 32 * 5, 32 * 5}),
            .shard_shape = Shape({1, 32 * 2, 32 * 2}),
            .grid_size = CoreCoord{3, 3},
        },
        NDShardingOpCompatParams{
            .shape = Shape({1, 1, 32 * 5, 32 * 5}),
            .shard_shape = Shape({1, 1, 32 * 2, 32 * 2}),
            .grid_size = CoreCoord{3, 3},
        },
        NDShardingOpCompatParams{
            .shape = Shape({2, 32 * 4, 32 * 5}),
            .shard_shape = Shape({1, 32 * 2, 32 * 2}),
            .grid_size = CoreCoord{3, 4},
        },
        NDShardingOpCompatParams{
            .shape = Shape({1, 2, 32 * 4, 32 * 5}),
            .shard_shape = Shape({1, 1, 32 * 2, 32 * 2}),
            .grid_size = CoreCoord{3, 4},
        }));

class PadWidthShardPlacementTest : public ttnn::TTNNFixtureWithDevice {};

TEST_F(PadWidthShardPlacementTest, PrimitiveUsesLocalFastPathOnlyForMatchingShards) {
    using namespace ttnn::prim;
    const CoreRangeSet input_cores(CoreRange(CoreCoord{0, 0}, CoreCoord{1, 1}));
    const CoreRangeSet shifted_cores(CoreRange(CoreCoord{1, 0}, CoreCoord{2, 1}));
    const Shape input_shape{1, 1, 16, 32};
    const Shape output_shape{1, 1, 16, 64};
    const Shape offset{0, 0, 0, 0};
    const MemoryConfig input_config{
        TensorMemoryLayout::HEIGHT_SHARDED,
        BufferType::L1,
        ShardSpec(input_cores, {4, 32}, ShardOrientation::ROW_MAJOR)};
    const tt::tt_metal::TensorSpec input_spec{
        input_shape, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), input_config)};

    std::vector<bfloat16> input_values;
    std::vector<bfloat16> expected;
    for (uint32_t row = 0; row < 16; ++row) {
        for (uint32_t col = 0; col < 32; ++col) {
            const bfloat16 value(static_cast<float>(row * 4 + col));
            input_values.push_back(value);
            expected.push_back(value);
        }
        expected.insert(expected.end(), 32, bfloat16(-1.0f));
    }
    const auto input = Tensor::from_vector(input_values, input_spec, device_);
    const PadInputs args{.input = input, .preallocated_output = std::nullopt};
    const auto check = [&](const CoreRangeSet& grid, ShardOrientation orientation, bool matching) {
        const MemoryConfig output_config{
            TensorMemoryLayout::HEIGHT_SHARDED, BufferType::L1, ShardSpec(grid, {4, 64}, orientation)};
        const PadParams params{
            .output_logical_shape = output_shape,
            .output_padded_shape = output_shape,
            .input_tensor_start = offset,
            .pad_value = -1.0f,
            .output_mem_config = output_config,
            .use_multicore = true,
            .sub_core_grids = std::nullopt};
        const auto factory = PadDeviceOperation::select_program_factory(params, args);
        if (matching) {
            ASSERT_TRUE(std::holds_alternative<PadRmShardedWidthOnlyProgramFactory>(factory));
        } else {
            ASSERT_TRUE(std::holds_alternative<PadRmReaderWriterMultiCoreDefaultProgramFactory>(factory));
        }
        const auto output = ttnn::prim::pad(input, output_shape, output_shape, offset, -1.0f, output_config, true);
        EXPECT_EQ(output.to_vector<bfloat16>(), expected);
    };

    check(input_cores, ShardOrientation::ROW_MAJOR, true);
    check(input_cores, ShardOrientation::COL_MAJOR, false);
    check(shifted_cores, ShardOrientation::ROW_MAJOR, false);
}

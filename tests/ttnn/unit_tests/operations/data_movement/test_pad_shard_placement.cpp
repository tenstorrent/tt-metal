// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

#include "ttnn/operations/data_movement/pad/device/pad_device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/unit_tests/gtests/ttnn_test_fixtures.hpp"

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

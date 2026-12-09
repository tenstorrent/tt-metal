// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/operations/eltwise/binary_ng/device/binary_ng_device_operation.hpp"
#include "ttnn/operations/eltwise/binary_ng/device/binary_ng_utils.hpp"
#include "ttnn/tensor/types.hpp"
#include "ttnn/types.hpp"
#include "ttnn_test_fixtures.hpp"

namespace ttnn::operations::binary_ng::test {

using ::testing::HasSubstr;
using ::testing::ThrowsMessage;

constexpr uint32_t kHeight = 64;
constexpr uint32_t kWidth = 96;

struct LayoutCase {
    Layout a;
    std::optional<Layout> b;
    Layout output;
};

class BinaryNgOutputLayoutRejected : public TTNNFixtureWithSuiteDevice<BinaryNgOutputLayoutRejected>,
                                     public ::testing::WithParamInterface<LayoutCase> {};

TEST_P(BinaryNgOutputLayoutRejected, PrimBinaryNg) {
    const auto make = [&](Layout layout) {
        return ttnn::full(ttnn::Shape({1, 1, kHeight, kWidth}), 1.0f, DataType::BFLOAT16, layout, *device_);
    };
    const auto [layout_a, layout_b, layout_output] = GetParam();
    const auto a = make(layout_a);
    const auto output = make(layout_output);
    const auto run = [&] {
        if (layout_b.has_value()) {
            ttnn::prim::binary_ng(a, make(*layout_b), BinaryOpType::ADD, std::nullopt, std::nullopt, output);
        } else {
            ttnn::prim::binary_ng(
                a, operations::unary::ScalarVariant{2.0f}, BinaryOpType::ADD, std::nullopt, std::nullopt, output);
        }
    };
    EXPECT_THAT(run, ThrowsMessage<std::runtime_error>(HasSubstr("Preallocated output tensor layout")));
}

INSTANTIATE_TEST_SUITE_P(
    BinaryNgOutputLayout,
    BinaryNgOutputLayoutRejected,
    ::testing::Values(
        LayoutCase{Layout::ROW_MAJOR, Layout::TILE, Layout::ROW_MAJOR},
        LayoutCase{Layout::TILE, Layout::ROW_MAJOR, Layout::ROW_MAJOR},
        LayoutCase{Layout::ROW_MAJOR, Layout::ROW_MAJOR, Layout::TILE},
        LayoutCase{Layout::ROW_MAJOR, std::nullopt, Layout::TILE}));

class BinaryNgOutputLayoutAccepted : public TTNNFixtureWithSuiteDevice<BinaryNgOutputLayoutAccepted> {};

TEST_F(BinaryNgOutputLayoutAccepted, RowMajorShardedInputsAndOutput) {
    const MemoryConfig config(
        TensorMemoryLayout::HEIGHT_SHARDED,
        BufferType::L1,
        ShardSpec(CoreRangeSet(CoreRange({0, 0}, {0, 1})), {kHeight / 2, kWidth}, ShardOrientation::ROW_MAJOR));
    const auto make = [&](float first, float step) {
        std::vector<float> values(kHeight * kWidth);
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = first + step * static_cast<float>(i % (kWidth + 1));
        }
        const tt::tt_metal::TensorSpec spec(
            ttnn::Shape({1, 1, kHeight, kWidth}),
            tt::tt_metal::TensorLayout(DataType::BFLOAT16, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), config));
        return std::make_pair(Tensor::from_vector(values, spec).to_device(device_, config), values);
    };
    const auto a = make(1.0f, 1.0f).first;
    const auto b = make(2.0f, 1.0f).first;
    const auto output = make(0.0f, 0.0f).first;
    ASSERT_TRUE(is_native_L1_sharding(a.tensor_spec(), &b.tensor_spec(), output.memory_config()));
    ttnn::prim::binary_ng(a, b, BinaryOpType::ADD, std::nullopt, std::nullopt, output);
    EXPECT_EQ(output.cpu().to_vector<float>(), make(3.0f, 2.0f).second);
}

}  // namespace ttnn::operations::binary_ng::test

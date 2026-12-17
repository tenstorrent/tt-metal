// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <stdexcept>

#include <tt_stl/small_vector.hpp>
#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/operations/experimental/padded_slice/padded_slice.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"
#include "ttnn_test_fixtures.hpp"

namespace ttnn::operations::experimental::padded_slice::test {

class PaddedSliceRuntimeShapesFixture : public TTNNFixtureWithSuiteDevice<PaddedSliceRuntimeShapesFixture> {};

// With runtime_shapes, the reader fills the rows past a row-major input's end with zeros, so a non-zero pad_value is
// refused and a zero one runs.
TEST_F(PaddedSliceRuntimeShapesFixture, RefusesNonZeroPadValue) {
    using ::testing::HasSubstr;
    using ::testing::ThrowsMessage;
    const auto input = ttnn::ones(ttnn::Shape({1, 1, 64, 64}), DataType::BFLOAT16, Layout::ROW_MAJOR, *device_);
    const MemoryConfig output_memory_config(
        TensorMemoryLayout::HEIGHT_SHARDED,
        BufferType::L1,
        ShardSpec(CoreRangeSet(CoreRange({0, 0}, {7, 0})), {8, 48}, ShardOrientation::ROW_MAJOR));
    const ttsl::SmallVector<uint32_t> begins{0, 0, 0, 0};
    const ttsl::SmallVector<uint32_t> ends{1, 1, 64, 40};
    const ttsl::SmallVector<uint32_t> step{1, 1, 1, 1};
    const auto slice = [&](float pad_value) {
        return ttnn::experimental::padded_slice(
            input, begins, ends, step, output_memory_config, std::nullopt, pad_value, /*runtime_shapes=*/true);
    };

    EXPECT_THAT(
        [&] { slice(5.0f); },
        ThrowsMessage<std::runtime_error>(
            HasSubstr("padded_slice with runtime_shapes fills past the input's end with zeros, so pad_value 5 is not "
                      "supported")));
    EXPECT_NO_THROW(slice(0.0f));
}

}  // namespace ttnn::operations::experimental::padded_slice::test

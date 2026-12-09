// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <stdexcept>

#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/operations/experimental/ssm/repeat_and_interleave_eltwise_mul/device/repeat_and_interleave_eltwise_mul_device_operation.hpp"
#include "ttnn/types.hpp"
#include "ttnn_test_fixtures.hpp"

namespace ttnn::experimental::prim::test {

class RepeatAndInterleaveFixture : public TTNNFixtureWithSuiteDevice<RepeatAndInterleaveFixture> {};

TEST_F(RepeatAndInterleaveFixture, PreallocatedOutputRequiresLogicalHeight) {
    const auto tile_tensor = [](const ttnn::Shape& shape) {
        return ttnn::zeros(shape, ttnn::DataType::BFLOAT16, ttnn::TILE_LAYOUT, *device_);
    };
    const auto a = tile_tensor(ttnn::Shape{1, 1, 1, 32});
    const auto b = tile_tensor(ttnn::Shape{1, 1, 1, 5120});
    const auto output = tile_tensor(ttnn::Shape{1, 1, 1, 32 * 5120});
    const auto padded_output = tile_tensor(ttnn::Shape{1, 1, 32, 32 * 5120});

    using Op = RepeatAndInterleaveEltwiseMulDeviceOperation;
    const Op::operation_attributes_t attributes{
        .memory_config = a.memory_config(),
        .dtype = a.dtype(),
        .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
    };
    EXPECT_NO_THROW(Op::validate_on_program_cache_miss(attributes, {a, b, output}));
    EXPECT_THROW(Op::validate_on_program_cache_miss(attributes, {a, b, padded_output}), std::runtime_error);
}

}  // namespace ttnn::experimental::prim::test

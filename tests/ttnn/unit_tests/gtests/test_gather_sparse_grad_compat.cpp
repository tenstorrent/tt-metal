// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <cstdint>
#include <optional>
#include <vector>

#include <tt-metalium/memory/tensor/spec/layout/page_config.hpp>
#include <tt-metalium/memory/tensor/spec/layout/tensor_layout.hpp>
#include <tt-metalium/memory/tensor/spec/memory_config/memory_config.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/data_movement/gather/gather.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/types.hpp"
#include "ttnn/types.hpp"
#include "ttnn_test_fixtures.hpp"

namespace ttnn::operations::data_movement::test {

// The deprecated ttnn::gather overload that takes `bool sparse_grad` is called by tt-mlir (its runtime, and the code
// its EmitC conversion emits). This test calls that exact signature, so removing the overload breaks this build, and
// the overload cannot be dropped by accident before tt-mlir has moved off it. See
// https://github.com/tenstorrent/tt-metal/issues/64304.
class GatherSparseGradCompatFixture : public TTNNFixtureWithSuiteDevice<GatherSparseGradCompatFixture> {};

namespace {
template <typename T>
Tensor make_tile_tensor(ttnn::MeshDevice* device, const std::vector<T>& data, DataType dtype) {
    const TensorSpec spec(
        ttnn::Shape({32, 32}),
        tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(Layout::TILE), MemoryConfig{}));
    return Tensor::from_vector(data, spec, device);
}
}  // namespace

TEST_F(GatherSparseGradCompatFixture, DeprecatedOverloadMatchesNewOverload) {
    // Each row of the input is 0..31 and each row of the index is 31..0, so gathering along the last dim reverses it.
    std::vector<float> input_data(32 * 32);
    std::vector<uint32_t> index_data(32 * 32);
    std::vector<float> expected(32 * 32);
    for (uint32_t r = 0; r < 32; ++r) {
        for (uint32_t c = 0; c < 32; ++c) {
            input_data[r * 32 + c] = static_cast<float>(c);
            index_data[r * 32 + c] = 31 - c;
            expected[r * 32 + c] = static_cast<float>(31 - c);
        }
    }
    const auto input = make_tile_tensor(device_, input_data, DataType::BFLOAT16);
    const auto index = make_tile_tensor(device_, index_data, DataType::UINT32);

    // Same call shape as tt-mlir: sparse_grad is the fourth argument.
    const auto old_result =
        ttnn::gather(input, /*dim=*/-1, index, /*sparse_grad=*/false, std::nullopt, std::nullopt, std::nullopt);
    const auto new_result = ttnn::gather(input, /*dim=*/-1, index, std::nullopt);

    const auto old_host = ttnn::from_device(old_result).to_vector<float>();
    EXPECT_EQ(old_host, expected);
    EXPECT_EQ(old_host, ttnn::from_device(new_result).to_vector<float>());
}

TEST_F(GatherSparseGradCompatFixture, DeprecatedOverloadRejectsSparseGradTrue) {
    std::vector<float> input_data(32 * 32, 1.0f);
    std::vector<uint32_t> index_data(32 * 32, 0);
    const auto input = make_tile_tensor(device_, input_data, DataType::BFLOAT16);
    const auto index = make_tile_tensor(device_, index_data, DataType::UINT32);

    EXPECT_ANY_THROW(
        ttnn::gather(input, /*dim=*/-1, index, /*sparse_grad=*/true, std::nullopt, std::nullopt, std::nullopt));
}

}  // namespace ttnn::operations::data_movement::test

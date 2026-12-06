// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <algorithm>
#include <cstdint>
#include <exception>
#include <optional>
#include <vector>

#include "ttnn/device.hpp"
#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/operations/data_movement/sort/device/sort_device_operation.hpp"
#include "ttnn/tensor/shape/shape.hpp"
#include "ttnn/tensor/types.hpp"
#include "ttnn/types.hpp"
#include "ttnn_test_fixtures.hpp"

namespace ttnn::prim::test {

class SortPrimValidationFixture : public TTNNFixtureWithSuiteDevice<SortPrimValidationFixture> {};

// The bitonic sort engines require a power-of-two sort width: they have no
// j < Wt partner guard and truncate log2(Wt), so a non-power-of-two width
// that is still a multiple of 64 (e.g. 192) used to pass validation and
// silently produce garbage. The prim must reject it loudly; the public
// ttnn.sort composite always pads to the next power of two, so no legal
// caller is affected.
TEST_F(SortPrimValidationFixture, RejectsNonPowerOfTwoWidth) {
    auto& device = *device_;
    const auto input = ttnn::zeros(ttnn::Shape({1, 1, 32, 192}), DataType::BFLOAT16, ttnn::TILE_LAYOUT, device);
    EXPECT_THROW(
        ttnn::prim::sort(
            input,
            /*dim=*/-1,
            /*descending=*/false,
            /*stable=*/false,
            input.memory_config(),
            std::vector<std::optional<Tensor>>{},
            /*sort_dim_padded=*/false),
        std::exception);
}

// Power-of-two control: the tightened validation must keep accepting the
// widths the composite actually dispatches.
TEST_F(SortPrimValidationFixture, AcceptsPowerOfTwoWidth) {
    auto& device = *device_;
    const auto input = ttnn::zeros(ttnn::Shape({1, 1, 32, 256}), DataType::BFLOAT16, ttnn::TILE_LAYOUT, device);
    EXPECT_NO_THROW(ttnn::prim::sort(
        input,
        /*dim=*/-1,
        /*descending=*/false,
        /*stable=*/false,
        input.memory_config(),
        std::vector<std::optional<Tensor>>{},
        /*sort_dim_padded=*/false));
}

// Padded control: a logical width of 4090 is tile-padded to 4096 with 0, the descending uint16 padding value,
// so every value ties with the padding (MultiCore DRAM factory). No padding index may reach the output.
TEST_F(SortPrimValidationFixture, PaddedSortDimKeepsPaddingIndicesOut) {
    auto& device = *device_;
    const auto input = ttnn::zeros(ttnn::Shape({1, 1, 32, 4090}), DataType::UINT16, ttnn::TILE_LAYOUT, device);
    const auto outputs = ttnn::prim::sort(
        input,
        /*dim=*/-1,
        /*descending=*/true,
        /*stable=*/false,
        input.memory_config(),
        std::vector<std::optional<Tensor>>{},
        /*sort_dim_padded=*/true);
    const auto indices = outputs[1].to_vector<uint32_t>();
    const uint32_t n = input.logical_shape()[-1];
    EXPECT_LT(*std::max_element(indices.begin(), indices.end()), n);
}

// The composite rejects UINT16 indices for a sort dimension of more than 65536 before dispatch, so these call the
// prim directly to reach its own check: UINT16 preallocated indices for 131072 elements raise, UINT32 ones don't.
// The message is checked, so another error for this shape can't stand in for the index check.
TEST_F(SortPrimValidationFixture, RejectsUint16IndicesForWideSortDim) {
    using ::testing::HasSubstr;
    using ::testing::ThrowsMessage;
    auto& device = *device_;
    const ttnn::Shape shape({1, 1, 32, 131072});
    const auto input = ttnn::zeros(shape, DataType::BFLOAT16, ttnn::TILE_LAYOUT, device);
    const auto values = ttnn::zeros(shape, DataType::BFLOAT16, ttnn::TILE_LAYOUT, device);
    const auto indices = ttnn::zeros(shape, DataType::UINT16, ttnn::TILE_LAYOUT, device);
    EXPECT_THAT(
        [&] {
            ttnn::prim::sort(
                input,
                /*dim=*/-1,
                /*descending=*/false,
                /*stable=*/false,
                input.memory_config(),
                std::vector<std::optional<Tensor>>{values, indices},
                /*sort_dim_padded=*/false);
        },
        ThrowsMessage<std::exception>(HasSubstr(
            "Output indices tensor dtype must be UINT32 when the sort dimension has more than 65536 elements")));
}

TEST_F(SortPrimValidationFixture, AcceptsUint32IndicesForWideSortDim) {
    auto& device = *device_;
    const ttnn::Shape shape({1, 1, 32, 131072});
    const auto input = ttnn::zeros(shape, DataType::BFLOAT16, ttnn::TILE_LAYOUT, device);
    const auto values = ttnn::zeros(shape, DataType::BFLOAT16, ttnn::TILE_LAYOUT, device);
    const auto indices = ttnn::zeros(shape, DataType::UINT32, ttnn::TILE_LAYOUT, device);
    EXPECT_NO_THROW(ttnn::prim::sort(
        input,
        /*dim=*/-1,
        /*descending=*/false,
        /*stable=*/false,
        input.memory_config(),
        std::vector<std::optional<Tensor>>{values, indices},
        /*sort_dim_padded=*/false));
}

}  // namespace ttnn::prim::test

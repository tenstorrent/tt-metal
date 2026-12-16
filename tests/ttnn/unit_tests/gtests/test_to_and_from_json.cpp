// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <optional>
#include <set>
#include <variant>

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/vocabulary/shape.hpp>
#include <tt-metalium/memory/tensor/spec/layout/page_config.hpp>
#include <tt-metalium/memory/tensor/spec/layout/tensor_layout.hpp>
#include <tt-metalium/memory/tensor/spec/memory_config/memory_config.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include "gtest/gtest.h"
#include <tt_stl/reflection.hpp>
#include "ttnn/operations/eltwise/unary/common/unary_op_types.hpp"
#include "ttnn/operations/matmul/device/config/matmul_program_config_types.hpp"
#include "ttnn/tensor/types.hpp"
#include "ttnn/types.hpp"

struct TestMemoryConfigParams {
    ttnn::MemoryConfig memory_config;
};

class TEST_MEMORY_CONFIG : public ::testing::TestWithParam<TestMemoryConfigParams> {};

TEST_P(TEST_MEMORY_CONFIG, SerializeDeserialize) {
    const auto& memory_config = GetParam().memory_config;
    auto json_object = ttsl::json::to_json(memory_config);

    auto deserialized_memory_config = ttsl::json::from_json<ttnn::MemoryConfig>(json_object);

    ASSERT_EQ(memory_config, deserialized_memory_config);
}

INSTANTIATE_TEST_SUITE_P(
    TEST_JSON_CONVERSION,
    TEST_MEMORY_CONFIG,
    // clang-format off
    ::testing::Values(
        // Interleaved
        TestMemoryConfigParams{
            ttnn::MemoryConfig{
                tt::tt_metal::TensorMemoryLayout::INTERLEAVED,
                ttnn::BufferType::DRAM
            }
        },
        // Sharded
        TestMemoryConfigParams{
            ttnn::MemoryConfig{
                tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED,
                ttnn::BufferType::DRAM,
                tt::tt_metal::ShardSpec(
                    tt::tt_metal::CoreRangeSet{std::set<tt::tt_metal::CoreRange>{tt::tt_metal::CoreRange{tt::tt_metal::CoreCoord{1, 2}, tt::tt_metal::CoreCoord{7, 4}}}},
                    {32, 128},
                    tt::tt_metal::ShardOrientation::ROW_MAJOR
                )
            }
        }
    )  // Values
    // clang-format on
);

TEST(TEST_JSON_CONVERSION, ShapeRoundTrips) {
    const tt::tt_metal::Shape shape({2, 3, 32});
    // Shape converts to an array, which from_json reads back.
    EXPECT_EQ(ttsl::json::to_json(shape).dump(), "[2,3,32]");
    EXPECT_EQ(ttsl::json::from_json<tt::tt_metal::Shape>(ttsl::json::to_json(shape)), shape);
}

TEST(TEST_JSON_CONVERSION, NdShardSpecConfigRoundTrips) {
    using namespace tt::tt_metal;
    const CoreRangeSet grid(CoreRange({0, 0}, {3, 0}));
    const MemoryConfig a(BufferType::L1, NdShardSpec(Shape({32, 32}), grid, ShardOrientation::ROW_MAJOR));
    const MemoryConfig b(BufferType::L1, NdShardSpec(Shape({64, 32}), grid, ShardOrientation::ROW_MAJOR));
    // Configs that differ only in their shard shape must not convert to the same JSON.
    EXPECT_NE(ttsl::json::to_json(a).dump(), ttsl::json::to_json(b).dump());
    EXPECT_EQ(ttsl::json::from_json<MemoryConfig>(ttsl::json::to_json(a)), a);
}

TEST(TEST_JSON_CONVERSION, NdShardSpecConfigFromTensorRoundTrips) {
    using namespace tt::tt_metal;
    const CoreRangeSet grid(CoreRange({0, 0}, {3, 0}));
    const MemoryConfig requested(BufferType::L1, NdShardSpec(Shape({32, 32}), grid, ShardOrientation::ROW_MAJOR));
    const TensorSpec spec(Shape({128, 32}), TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), requested));
    const MemoryConfig& from_tensor = spec.memory_config();
    // A tensor created from an nd_shard_spec derives a 2D layout and shard spec, which the JSON doesn't keep.
    ASSERT_EQ(from_tensor.memory_layout(), TensorMemoryLayout::HEIGHT_SHARDED);
    // Reading it back gives the config the tensor was created from, which compares equal.
    EXPECT_EQ(ttsl::json::from_json<MemoryConfig>(ttsl::json::to_json(from_tensor)), from_tensor);
}

TEST(TEST_JSON_CONVERSION, MemoryConfigJsonIsStable) {
    using namespace tt::tt_metal;
    const CoreRangeSet grid(CoreRange({0, 0}, {3, 0}));
    const MemoryConfig legacy(
        TensorMemoryLayout::HEIGHT_SHARDED, BufferType::L1, ShardSpec(grid, {32, 32}, ShardOrientation::ROW_MAJOR));
    const MemoryConfig nd(BufferType::L1, NdShardSpec(Shape({32, 32}), grid, ShardOrientation::ROW_MAJOR));
    // The JSON is a persisted cache key, as in model weight caches, so its bytes must not change.
    EXPECT_EQ(
        ttsl::json::to_json(MemoryConfig()).dump(),
        R"({"buffer_type":0,"created_with_nd_shard_spec":false,"memory_layout":0,"per_core_allocation":false})");
    EXPECT_EQ(
        ttsl::json::to_json(legacy).dump(),
        R"({"buffer_type":1,"created_with_nd_shard_spec":false,"memory_layout":2,"per_core_allocation":false,)"
        R"("shard_spec":{"grid":[{"end":{"x":3,"y":0},"start":{"x":0,"y":0}}],"orientation":0,"shape":[32,32]}})");
    EXPECT_EQ(
        ttsl::json::to_json(nd).dump(),
        R"({"buffer_type":1,"created_with_nd_shard_spec":true,"memory_layout":5,"nd_shard_spec":{"grid":[{"end":)"
        R"({"x":3,"y":0},"start":{"x":0,"y":0}}],"orientation":0,"shard_distribution_strategy":0,"shard_shape":[32,32]},)"
        R"("per_core_allocation":false})");
}

TEST(TEST_JSON_CONVERSION, TEST_MATMUL_CONFIG) {
    auto matmul_multi_core_reuse_program_config =
        ttnn::operations::matmul::MatmulMultiCoreReuseProgramConfig{tt::tt_metal::CoreCoord{2, 3}, 32, 64, 48, 128, 96};
    auto matmul_program_config = ttnn::operations::matmul::MatmulProgramConfig{matmul_multi_core_reuse_program_config};

    auto json_object = ttsl::json::to_json(matmul_program_config);

    auto deserialized_matmul_program_config =
        ttsl::json::from_json<ttnn::operations::matmul::MatmulProgramConfig>(json_object);

    ASSERT_EQ(
        matmul_multi_core_reuse_program_config.compute_with_storage_grid_size,
        std::get<ttnn::operations::matmul::MatmulMultiCoreReuseProgramConfig>(deserialized_matmul_program_config)
            .compute_with_storage_grid_size);
    ASSERT_EQ(
        matmul_multi_core_reuse_program_config.in0_block_w,
        std::get<ttnn::operations::matmul::MatmulMultiCoreReuseProgramConfig>(deserialized_matmul_program_config)
            .in0_block_w);
    ASSERT_EQ(
        matmul_multi_core_reuse_program_config.out_subblock_h,
        std::get<ttnn::operations::matmul::MatmulMultiCoreReuseProgramConfig>(deserialized_matmul_program_config)
            .out_subblock_h);
    ASSERT_EQ(
        matmul_multi_core_reuse_program_config.out_subblock_w,
        std::get<ttnn::operations::matmul::MatmulMultiCoreReuseProgramConfig>(deserialized_matmul_program_config)
            .out_subblock_w);
    ASSERT_EQ(
        matmul_multi_core_reuse_program_config.per_core_M,
        std::get<ttnn::operations::matmul::MatmulMultiCoreReuseProgramConfig>(deserialized_matmul_program_config)
            .per_core_M);
    ASSERT_EQ(
        matmul_multi_core_reuse_program_config.per_core_N,
        std::get<ttnn::operations::matmul::MatmulMultiCoreReuseProgramConfig>(deserialized_matmul_program_config)
            .per_core_N);
}

TEST(TEST_JSON_CONVERSION, TEST_UNARY_WITH_PARAM) {
    // Regression: to_json writes the key "param", but from_json read "params".
    const ttnn::operations::unary::UnaryWithParam op{ttnn::operations::unary::UnaryOpType::POWER, 2.5f};

    auto json_object = ttsl::json::to_json(op);
    auto deserialized = ttsl::json::from_json<ttnn::operations::unary::UnaryWithParam>(json_object);

    ASSERT_EQ(deserialized.op_type, op.op_type);
    ASSERT_EQ(deserialized.params, op.params);
}

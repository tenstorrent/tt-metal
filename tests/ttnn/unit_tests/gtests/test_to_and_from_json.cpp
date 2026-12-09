// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <optional>
#include <set>
#include <variant>

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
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

TEST(TEST_JSON_CONVERSION, MATMUL_CONFIG_REJECTS_NON_OBJECT_VARIANT_VALUE) {
    using ttnn::operations::matmul::MatmulProgramConfig;
    const nlohmann::json malformed = {{"index", 0}, {"value", 5}};
    EXPECT_THROW((void)ttsl::json::from_json<MatmulProgramConfig>(malformed), nlohmann::json::type_error);
}

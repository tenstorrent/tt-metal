// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Tests for TensorSpec validation of sharding configurations.
//
// These tests verify that TensorSpec correctly rejects illegal shard specifications
// with appropriate error messages. Specifically, it validates:
// - HEIGHT_SHARDED: Shard width must match tensor physical width, and enough cores must be available
// - WIDTH_SHARDED: Shard height must match tensor physical height, and enough cores must be available
//
// These are pure validation tests that don't require device access.

#include <gtest/gtest.h>
#include <gmock/gmock.h>

#include <functional>
#include <string>

#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/vocabulary/shape.hpp>
#include <tt-metalium/data_formats/tile.hpp>
#include <tt-metalium/utils/work_split.hpp>

#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt-metalium/memory/tensor/spec/memory_config/memory_config.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include <tt-metalium/memory/tensor/spec/layout/page_config.hpp>
#include <tt-metalium/memory/tensor/spec/layout/tensor_layout.hpp>
#include <tt-metalium/experimental/per_core_allocation/memory_config.hpp>
#include <tt-metalium/experimental/range_lockstep_allocation/memory_config.hpp>
#include <tt-metalium/experimental/tensor_serialization_support.hpp>

using namespace tt::tt_metal;

const CoreCoord grid_size{8, 7};

struct IllegalShardSpecParams {
    Shape shape;
    PageConfig page_config;
    MemoryConfig memory_config;
    std::string expected_err_msg;
};

class IllegalTensorSpecCreationTests : public ::testing::TestWithParam<IllegalShardSpecParams> {};

TEST_P(IllegalTensorSpecCreationTests, ExpectFailAndCheckErrMsg) {
    const auto& params = GetParam();

    auto tensor_layout = TensorLayout(DataType::BFLOAT16, params.page_config, params.memory_config);
    EXPECT_THAT(
        std::function<void()>(
            [&params, &tensor_layout]() { auto tensor_spec = TensorSpec(params.shape, tensor_layout); }),
        ThrowsMessage<std::runtime_error>(::testing::HasSubstr(params.expected_err_msg)));
}

INSTANTIATE_TEST_SUITE_P(
    TensorShardingTests,
    IllegalTensorSpecCreationTests,
    // clang-format off
    ::testing::Values(
        // HEIGHT sharded: Not enough cores
        IllegalShardSpecParams{
            .shape = Shape{100, 16},
            .page_config = PageConfig(Layout::TILE, Tile({32, 16})),
            .memory_config =
                MemoryConfig{
                    TensorMemoryLayout::HEIGHT_SHARDED,
                    BufferType::L1,
                    ShardSpec{
                            num_cores_to_corerangeset(3, grid_size, /*row_wise=*/true),
                            {32, 16},
                            ShardOrientation::ROW_MAJOR,
                        }
                },
            .expected_err_msg = "Number of shards along height 4 must not exceed number of cores 3"
        },
        // HEIGHT sharded: Shard width does not match
        IllegalShardSpecParams{
            .shape = Shape{100, 20},
            .page_config = PageConfig(Layout::TILE, Tile({32, 16})),
            .memory_config =
                MemoryConfig{
                    TensorMemoryLayout::HEIGHT_SHARDED,
                    BufferType::L1,
                    ShardSpec{
                            num_cores_to_corerangeset(10, grid_size, /*row_wise=*/true),
                            {32, 16},
                            ShardOrientation::ROW_MAJOR,
                        }
                },
            .expected_err_msg = "Shard width 16 must match physical width 32 for height sharded"
        },
        // WIDTH sharded: Not enough cores
        IllegalShardSpecParams{
            .shape = Shape{16, 100},
            .page_config = PageConfig(Layout::TILE, Tile({16, 32})),
            .memory_config =
                MemoryConfig{
                    TensorMemoryLayout::WIDTH_SHARDED,
                    BufferType::L1,
                    ShardSpec{
                            num_cores_to_corerangeset(3, grid_size, /*row_wise=*/true),
                            {16, 32},
                            ShardOrientation::ROW_MAJOR,
                        }
                },
            .expected_err_msg = "Number of shards along width 4 must not exceed number of cores 3"
        },
        // WIDTH sharded: Shard height does not match
        IllegalShardSpecParams{
            .shape = Shape{20, 100},
            .page_config = PageConfig(Layout::TILE, Tile({16, 32})),
            .memory_config =
                MemoryConfig{
                    TensorMemoryLayout::WIDTH_SHARDED,
                    BufferType::L1,
                    ShardSpec{
                            num_cores_to_corerangeset(10, grid_size, /*row_wise=*/true),
                            {16, 32},
                            ShardOrientation::ROW_MAJOR,
                        }
                },
            .expected_err_msg = "Shard height 16 must match physical height 32 for width sharded"
        },
        // HEIGHT sharded: Zero shard height
        IllegalShardSpecParams{
            .shape = Shape{64, 64},
            .page_config = PageConfig(Layout::TILE),
            .memory_config =
                MemoryConfig{
                    TensorMemoryLayout::HEIGHT_SHARDED,
                    BufferType::L1,
                    ShardSpec{
                            num_cores_to_corerangeset(1, grid_size, /*row_wise=*/true),
                            {0, 64},
                            ShardOrientation::ROW_MAJOR,
                        }
                },
            .expected_err_msg = "Shard shape must be greater than 0 in each sharded dim"
        },
        // WIDTH sharded: Zero shard width
        IllegalShardSpecParams{
            .shape = Shape{64, 64},
            .page_config = PageConfig(Layout::TILE),
            .memory_config =
                MemoryConfig{
                    TensorMemoryLayout::WIDTH_SHARDED,
                    BufferType::L1,
                    ShardSpec{
                            num_cores_to_corerangeset(1, grid_size, /*row_wise=*/true),
                            {64, 0},
                            ShardOrientation::ROW_MAJOR,
                        }
                },
            .expected_err_msg = "Shard shape must be greater than 0 in each sharded dim"
        },
        // BLOCK sharded: Zero shard height
        IllegalShardSpecParams{
            .shape = Shape{64, 64},
            .page_config = PageConfig(Layout::TILE),
            .memory_config =
                MemoryConfig{
                    TensorMemoryLayout::BLOCK_SHARDED,
                    BufferType::L1,
                    ShardSpec{
                            num_cores_to_corerangeset(1, grid_size, /*row_wise=*/true),
                            {0, 64},
                            ShardOrientation::ROW_MAJOR,
                        }
                },
            .expected_err_msg = "Shard shape must be greater than 0 in each sharded dim"
        },
        // BLOCK sharded: Zero shard width
        IllegalShardSpecParams{
            .shape = Shape{64, 64},
            .page_config = PageConfig(Layout::TILE),
            .memory_config =
                MemoryConfig{
                    TensorMemoryLayout::BLOCK_SHARDED,
                    BufferType::L1,
                    ShardSpec{
                            num_cores_to_corerangeset(1, grid_size, /*row_wise=*/true),
                            {64, 0},
                            ShardOrientation::ROW_MAJOR,
                        }
                },
            .expected_err_msg = "Shard shape must be greater than 0 in each sharded dim"
        }
    )  // Values
    // clang-format on
);

// A row-major tensor takes its width alignment from the shard width, so a zero width is rejected while the
// TensorLayout is built, ahead of the TensorSpec check.
class ZeroRowMajorShardWidthTests : public ::testing::TestWithParam<TensorMemoryLayout> {};

TEST_P(ZeroRowMajorShardWidthTests, ExpectFailAndCheckErrMsg) {
    const auto memory_config = MemoryConfig{
        GetParam(),
        BufferType::L1,
        ShardSpec{num_cores_to_corerangeset(1, grid_size, /*row_wise=*/true), {64, 0}, ShardOrientation::ROW_MAJOR},
    };
    EXPECT_THAT(
        std::function<void()>([&memory_config]() {
            auto tensor_spec = TensorSpec(
                Shape{64, 64}, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), memory_config));
        }),
        ThrowsMessage<std::runtime_error>(::testing::HasSubstr("Row Major width alignment must be greater than 0")));
}

INSTANTIATE_TEST_SUITE_P(
    TensorShardingTests,
    ZeroRowMajorShardWidthTests,
    ::testing::Values(TensorMemoryLayout::WIDTH_SHARDED, TensorMemoryLayout::BLOCK_SHARDED));

class MemoryConfigEqualityTest : public ::testing::Test {
protected:
    CoreRangeSet core_grid_ = num_cores_to_corerangeset(4, grid_size, true);
    ShardSpec shard_spec_a_{core_grid_, {32, 32}, ShardOrientation::ROW_MAJOR};
    ShardSpec shard_spec_b_{core_grid_, {64, 64}, ShardOrientation::ROW_MAJOR};
    NdShardSpec nd_shard_spec_a_{Shape{32, 32}, core_grid_, ShardOrientation::ROW_MAJOR};
    NdShardSpec nd_shard_spec_b_{Shape{64, 64}, core_grid_, ShardOrientation::ROW_MAJOR};
};

TEST_F(MemoryConfigEqualityTest, DefaultInterleaved) {
    MemoryConfig a;
    MemoryConfig b;
    EXPECT_EQ(a, b);
}

TEST_F(MemoryConfigEqualityTest, DifferentBufferType) {
    MemoryConfig dram(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM);
    MemoryConfig l1(TensorMemoryLayout::INTERLEAVED, BufferType::L1);
    EXPECT_NE(dram, l1);
}

TEST_F(MemoryConfigEqualityTest, DifferentMemoryLayout) {
    MemoryConfig interleaved(TensorMemoryLayout::INTERLEAVED, BufferType::L1);
    MemoryConfig height_sharded(TensorMemoryLayout::HEIGHT_SHARDED, BufferType::L1, shard_spec_a_);
    EXPECT_NE(interleaved, height_sharded);
}

TEST_F(MemoryConfigEqualityTest, BothLegacyShardSpec_Equal) {
    MemoryConfig a(TensorMemoryLayout::HEIGHT_SHARDED, BufferType::L1, shard_spec_a_);
    MemoryConfig b(TensorMemoryLayout::HEIGHT_SHARDED, BufferType::L1, shard_spec_a_);
    EXPECT_EQ(a, b);
}

TEST_F(MemoryConfigEqualityTest, BothLegacyShardSpec_Different) {
    MemoryConfig a(TensorMemoryLayout::HEIGHT_SHARDED, BufferType::L1, shard_spec_a_);
    MemoryConfig b(TensorMemoryLayout::HEIGHT_SHARDED, BufferType::L1, shard_spec_b_);
    EXPECT_NE(a, b);
}

TEST_F(MemoryConfigEqualityTest, BothNdShardSpec_Equal) {
    MemoryConfig a(BufferType::L1, nd_shard_spec_a_);
    MemoryConfig b(BufferType::L1, nd_shard_spec_a_);
    EXPECT_EQ(a, b);
}

TEST_F(MemoryConfigEqualityTest, BothNdShardSpec_Different) {
    MemoryConfig a(BufferType::L1, nd_shard_spec_a_);
    MemoryConfig b(BufferType::L1, nd_shard_spec_b_);
    EXPECT_NE(a, b);
}

TEST_F(MemoryConfigEqualityTest, BothNoShardSpec) {
    MemoryConfig a(TensorMemoryLayout::INTERLEAVED, BufferType::L1);
    MemoryConfig b(TensorMemoryLayout::INTERLEAVED, BufferType::L1);
    EXPECT_EQ(a, b);
}

TEST_F(MemoryConfigEqualityTest, NdShardCreatedIgnoresLegacyField) {
    // Two configs both created with nd_shard_spec should compare equal on nd_shard_spec alone,
    // even if one has a legacy shard_spec prepopulated and the other does not.
    MemoryConfig user_config(BufferType::L1, nd_shard_spec_a_);
    MemoryConfig tensor_config = create_memory_config_with_prepopulated_shard_specs({
        .memory_layout = TensorMemoryLayout::ND_SHARDED,
        .buffer_type = BufferType::L1,
        .shard_spec = shard_spec_a_,
        .nd_shard_spec = nd_shard_spec_a_,
        .created_with_nd_shard_spec = true,
        .per_core_allocation = false,
        .range_lockstep_allocation = false,
    });
    EXPECT_EQ(user_config, tensor_config);
}

TEST_F(MemoryConfigEqualityTest, NdShardCreatedIgnoresDerivedLayout) {
    MemoryConfig user_config(BufferType::L1, nd_shard_spec_a_);
    TensorSpec spec(Shape{128, 32}, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), user_config));
    const MemoryConfig& tensor_config = spec.memory_config();
    ASSERT_EQ(user_config.memory_layout(), TensorMemoryLayout::ND_SHARDED);
    // A tensor created from an nd_shard_spec derives a 2D layout for it when the spec fits a 2D shard.
    ASSERT_EQ(tensor_config.memory_layout(), TensorMemoryLayout::HEIGHT_SHARDED);
    EXPECT_EQ(user_config, tensor_config);
}

TEST_F(MemoryConfigEqualityTest, LegacyShardCreatedIgnoresNdField) {
    // Two configs both created with legacy shard_spec should compare equal on shard_spec alone,
    // even if one has an nd_shard_spec prepopulated and the other does not.
    MemoryConfig user_config(TensorMemoryLayout::HEIGHT_SHARDED, BufferType::L1, shard_spec_a_);
    MemoryConfig tensor_config = create_memory_config_with_prepopulated_shard_specs({
        .memory_layout = TensorMemoryLayout::HEIGHT_SHARDED,
        .buffer_type = BufferType::L1,
        .shard_spec = shard_spec_a_,
        .nd_shard_spec = nd_shard_spec_a_,
        .created_with_nd_shard_spec = false,
        .per_core_allocation = false,
        .range_lockstep_allocation = false,
    });
    EXPECT_EQ(user_config, tensor_config);
}

TEST_F(MemoryConfigEqualityTest, MixedCreationPath_BothFieldsMatch) {
    // One created with nd_shard_spec, the other with legacy shard_spec.
    // Equality falls through to comparing both fields.
    MemoryConfig nd_config = create_memory_config_with_prepopulated_shard_specs({
        .memory_layout = TensorMemoryLayout::ND_SHARDED,
        .buffer_type = BufferType::L1,
        .shard_spec = shard_spec_a_,
        .nd_shard_spec = nd_shard_spec_a_,
        .created_with_nd_shard_spec = true,
        .per_core_allocation = false,
        .range_lockstep_allocation = false,
    });
    MemoryConfig legacy_config = create_memory_config_with_prepopulated_shard_specs({
        .memory_layout = TensorMemoryLayout::ND_SHARDED,
        .buffer_type = BufferType::L1,
        .shard_spec = shard_spec_a_,
        .nd_shard_spec = nd_shard_spec_a_,
        .created_with_nd_shard_spec = false,
        .per_core_allocation = false,
        .range_lockstep_allocation = false,
    });
    EXPECT_EQ(nd_config, legacy_config);
}

TEST_F(MemoryConfigEqualityTest, MixedCreationPath_NdFieldDiffers) {
    MemoryConfig nd_config = create_memory_config_with_prepopulated_shard_specs({
        .memory_layout = TensorMemoryLayout::ND_SHARDED,
        .buffer_type = BufferType::L1,
        .shard_spec = shard_spec_a_,
        .nd_shard_spec = nd_shard_spec_a_,
        .created_with_nd_shard_spec = true,
        .per_core_allocation = false,
        .range_lockstep_allocation = false,
    });
    // This is not a realistic scenario, but it's here to test the equality operator.
    MemoryConfig legacy_config = create_memory_config_with_prepopulated_shard_specs({
        .memory_layout = TensorMemoryLayout::ND_SHARDED,
        .buffer_type = BufferType::L1,
        .shard_spec = shard_spec_a_,
        .nd_shard_spec = nd_shard_spec_b_,
        .created_with_nd_shard_spec = false,
        .per_core_allocation = false,
        .range_lockstep_allocation = false,
    });
    EXPECT_NE(nd_config, legacy_config);
}

TEST_F(MemoryConfigEqualityTest, MixedCreationPath_LegacyFieldDiffers) {
    MemoryConfig nd_config = create_memory_config_with_prepopulated_shard_specs({
        .memory_layout = TensorMemoryLayout::ND_SHARDED,
        .buffer_type = BufferType::L1,
        .shard_spec = shard_spec_a_,
        .nd_shard_spec = nd_shard_spec_a_,
        .created_with_nd_shard_spec = true,
        .per_core_allocation = false,
        .range_lockstep_allocation = false,
    });
    // This is not a realistic scenario, but it's here to test the equality operator.
    MemoryConfig legacy_config = create_memory_config_with_prepopulated_shard_specs({
        .memory_layout = TensorMemoryLayout::ND_SHARDED,
        .buffer_type = BufferType::L1,
        .shard_spec = shard_spec_b_,
        .nd_shard_spec = nd_shard_spec_a_,
        .created_with_nd_shard_spec = false,
        .per_core_allocation = false,
        .range_lockstep_allocation = false,
    });
    EXPECT_NE(nd_config, legacy_config);
}

TEST_F(MemoryConfigEqualityTest, NotEqualOperator) {
    MemoryConfig a(TensorMemoryLayout::HEIGHT_SHARDED, BufferType::L1, shard_spec_a_);
    MemoryConfig b(TensorMemoryLayout::HEIGHT_SHARDED, BufferType::L1, shard_spec_b_);
    EXPECT_TRUE(a != b);
    EXPECT_FALSE(a != a);
}

TEST_F(MemoryConfigEqualityTest, NotEqualOperator_NdShardSpec) {
    MemoryConfig a(BufferType::L1, nd_shard_spec_a_);
    MemoryConfig b(BufferType::L1, nd_shard_spec_b_);
    EXPECT_TRUE(a != b);
    EXPECT_FALSE(a != a);
}

TEST_F(MemoryConfigEqualityTest, WithNdShardSpecKeepsBufferTypeAndRangeLockstep) {
    MemoryConfig source(TensorMemoryLayout::HEIGHT_SHARDED, BufferType::L1, shard_spec_a_);
    experimental::range_lockstep_allocation::set_range_lockstep_allocation(source, true);
    const MemoryConfig rebuilt = source.with_nd_shard_spec(nd_shard_spec_b_);
    EXPECT_EQ(rebuilt.buffer_type(), BufferType::L1);
    EXPECT_EQ(rebuilt.nd_shard_spec(), nd_shard_spec_b_);
    EXPECT_TRUE(rebuilt.created_with_nd_shard_spec());
    EXPECT_TRUE(experimental::range_lockstep_allocation::is_range_lockstep_allocation(rebuilt));
}

TEST_F(MemoryConfigEqualityTest, WithNdShardSpecRejectsPerCoreAllocation) {
    MemoryConfig source(TensorMemoryLayout::HEIGHT_SHARDED, BufferType::L1, shard_spec_a_);
    experimental::per_core_allocation::set_per_core_allocation(source, true);
    EXPECT_ANY_THROW((void)source.with_nd_shard_spec(nd_shard_spec_a_));
}

TEST_F(MemoryConfigEqualityTest, WithShardSpecKeepsLayoutBufferTypeAndFlags) {
    MemoryConfig per_core(TensorMemoryLayout::BLOCK_SHARDED, BufferType::L1, shard_spec_a_);
    experimental::per_core_allocation::set_per_core_allocation(per_core, true);
    const MemoryConfig rebuilt = per_core.with_shard_spec(shard_spec_b_);
    EXPECT_EQ(rebuilt.memory_layout(), TensorMemoryLayout::BLOCK_SHARDED);
    EXPECT_EQ(rebuilt.buffer_type(), BufferType::L1);
    EXPECT_EQ(rebuilt.shard_spec(), shard_spec_b_);
    EXPECT_TRUE(experimental::per_core_allocation::is_per_core_allocation(rebuilt));

    MemoryConfig range_lockstep(TensorMemoryLayout::HEIGHT_SHARDED, BufferType::L1, shard_spec_a_);
    experimental::range_lockstep_allocation::set_range_lockstep_allocation(range_lockstep, true);
    EXPECT_TRUE(experimental::range_lockstep_allocation::is_range_lockstep_allocation(
        range_lockstep.with_shard_spec(shard_spec_b_)));
}

TEST_F(MemoryConfigEqualityTest, WithShardSpecRejectsNon2DShardedLayout) {
    // A shard spec needs a height, width or block sharded layout to go with it.
    EXPECT_ANY_THROW(
        (void)MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::L1).with_shard_spec(shard_spec_a_));
    EXPECT_ANY_THROW((void)MemoryConfig(BufferType::L1, nd_shard_spec_a_).with_shard_spec(shard_spec_a_));
}

TEST_F(MemoryConfigEqualityTest, ShardedTensorSpecKeepsRangeLockstep) {
    MemoryConfig config(BufferType::L1, nd_shard_spec_a_);
    experimental::range_lockstep_allocation::set_range_lockstep_allocation(config, true);
    const TensorSpec spec(Shape{128, 32}, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), config));
    // TensorSpec::sharded rebuilds the config with a new nd_shard_spec, which must keep the allocation flags.
    const TensorSpec resharded = spec.sharded(nd_shard_spec_b_, TensorSpec::ShardShapeAlignment::NONE);
    EXPECT_EQ(resharded.memory_config().nd_shard_spec(), nd_shard_spec_b_);
    EXPECT_TRUE(experimental::range_lockstep_allocation::is_range_lockstep_allocation(resharded.memory_config()));
}

TEST_F(MemoryConfigEqualityTest, InterleavedRejectsShardSpec) {
    // Allocation ignores an INTERLEAVED config's shard spec, so the constructor rejects one instead of dropping it.
    EXPECT_ANY_THROW(MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::L1, shard_spec_a_));
    // Only INTERLEAVED is restricted: INTERLEAVED without a shard spec, and a sharded layout with one, are accepted.
    EXPECT_NO_THROW(MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::L1));
    EXPECT_NO_THROW(MemoryConfig(TensorMemoryLayout::HEIGHT_SHARDED, BufferType::L1, shard_spec_a_));
}

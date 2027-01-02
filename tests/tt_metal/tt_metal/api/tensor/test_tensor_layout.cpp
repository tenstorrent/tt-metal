// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <tt-metalium/vocabulary/shape2d.hpp>
#include <initializer_list>
#include <memory>
#include <optional>

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include "common_tensor_test_utils.hpp"
#include "gtest/gtest.h"
#include <tt-metalium/vocabulary/shape.hpp>
#include <tt-metalium/memory/tensor/spec/layout/alignment.hpp>
#include <tt-metalium/memory/tensor/spec/layout/page_config.hpp>
#include <tt-metalium/memory/tensor/spec/layout/tensor_layout.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <gmock/gmock.h>
#include <tt_metal/impl/tensor/spec/layout/tensor_layout_impl.hpp>
#include <tt-metalium/experimental/tensor_layout_apis_with_custom_alignment.hpp>
#include <tt-metalium/vocabulary/node_coord.hpp>

namespace tt::tt_metal {
namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

const MemoryConfig DefaultMemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM, std::nullopt};
const MemoryConfig L1MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::L1, std::nullopt};

struct Inputs {
    Shape shape;
    DataType data_type;
    Layout layout;
};

struct Expected {
    tt::tt_metal::Shape2D physical_size;
    tt::tt_metal::Alignment alignment;
    tt::tt_metal::Strides strides;
    bool tensor_creation_works = true;
};

struct TensorLayoutTestParams {
    Inputs inputs;
    Expected expected;
};

class TensorLayoutComputeTests : public ::testing::TestWithParam<TensorLayoutTestParams> {};

TEST_P(TensorLayoutComputeTests, TensorLayout_Generic) {
    const auto& params = GetParam();
    TensorLayout layout(params.inputs.data_type, PageConfig(params.inputs.layout), DefaultMemoryConfig);

    EXPECT_EQ(layout.get_alignment(), params.expected.alignment);
    EXPECT_EQ(layout.impl().compute_physical_shape(params.inputs.shape), params.expected.physical_size);
    EXPECT_EQ(layout.impl().compute_strides(params.inputs.shape), params.expected.strides);

    if (params.expected.tensor_creation_works) {
        ::test_utils::test_tensor_on_device(params.inputs.shape, layout);
    }
}

INSTANTIATE_TEST_SUITE_P(
    TensorLayoutTests,
    TensorLayoutComputeTests,
    ::testing::Values(
        // Tiled
        TensorLayoutTestParams{
            Inputs{.shape = Shape{5, 4, 3, 2}, .data_type = DataType::BFLOAT16, .layout = Layout::TILE},
            Expected{
                .physical_size = {5 * 4 * 32, 32},
                .alignment = tt::tt_metal::Alignment({32, 32}),
                .strides = tt::tt_metal::Strides({4 * 32 * 32, 32 * 32, 32, 1})}},

        // Row Major, bfloat16, requires padding to 2
        TensorLayoutTestParams{
            Inputs{.shape = Shape{6, 5, 4, 3}, .data_type = DataType::BFLOAT16, .layout = Layout::ROW_MAJOR},
            Expected{
                .physical_size = {6 * 5 * 4, 3},
                .alignment = tt::tt_metal::Alignment({1}),
                .strides = tt::tt_metal::Strides({5 * 4 * 3, 4 * 3, 3, 1})}},

        // Row Major, uint32
        TensorLayoutTestParams{
            Inputs{.shape = Shape{6, 5, 4, 3}, .data_type = DataType::UINT32, .layout = Layout::ROW_MAJOR},
            Expected{
                .physical_size = {6 * 5 * 4, 3},
                .alignment = tt::tt_metal::Alignment({1}),
                .strides = tt::tt_metal::Strides({5 * 4 * 3, 4 * 3, 3, 1})}},

        // Row Major, bfloat16, requires padding to 2, aligned
        TensorLayoutTestParams{
            Inputs{.shape = Shape{6, 5, 4, 8}, .data_type = DataType::BFLOAT16, .layout = Layout::ROW_MAJOR},
            Expected{
                .physical_size = {6 * 5 * 4, 8},
                .alignment = tt::tt_metal::Alignment({1}),
                .strides = tt::tt_metal::Strides({5 * 4 * 8, 4 * 8, 8, 1})}},

        // Tile, 1 element
        TensorLayoutTestParams{
            Inputs{.shape = Shape{1, 1, 1, 1}, .data_type = DataType::BFLOAT16, .layout = Layout::TILE},
            Expected{
                .physical_size = {32, 32},
                .alignment = tt::tt_metal::Alignment({32, 32}),
                .strides = tt::tt_metal::Strides({32 * 32, 32 * 32, 32, 1})}},

        // Row Major, 1 element
        TensorLayoutTestParams{
            Inputs{.shape = Shape{1, 1, 1, 1}, .data_type = DataType::BFLOAT16, .layout = Layout::ROW_MAJOR},
            Expected{
                .physical_size = {1, 1},
                .alignment = tt::tt_metal::Alignment({1}),
                .strides = tt::tt_metal::Strides({1, 1, 1, 1})}},

        // Row Major, uint32_t 1 element
        TensorLayoutTestParams{
            Inputs{.shape = Shape{1, 1, 1, 1}, .data_type = DataType::UINT32, .layout = Layout::ROW_MAJOR},
            Expected{
                .physical_size = {1, 1},
                .alignment = tt::tt_metal::Alignment({1}),
                .strides = tt::tt_metal::Strides({1, 1, 1, 1})}},

        // Rank 0, RM, in bfloat16 needs additional padding to 4 bytes
        TensorLayoutTestParams{
            Inputs{.shape = Shape{}, .data_type = DataType::BFLOAT16, .layout = Layout::ROW_MAJOR},
            Expected{
                .physical_size = {1, 1},
                .alignment = tt::tt_metal::Alignment({1}),
                .strides = tt::tt_metal::Strides({}),
                .tensor_creation_works = false}},

        // Rank 0, RM, in uint32_t needs no additional padding
        TensorLayoutTestParams{
            Inputs{.shape = Shape{}, .data_type = DataType::UINT32, .layout = Layout::ROW_MAJOR},
            Expected{
                .physical_size = {1, 1},
                .alignment = tt::tt_metal::Alignment({1}),
                .strides = tt::tt_metal::Strides({}),
                .tensor_creation_works = false}},

        // Rank 0, Tile
        TensorLayoutTestParams{
            Inputs{.shape = Shape{}, .data_type = DataType::BFLOAT16, .layout = Layout::TILE},
            Expected{
                .physical_size = {32, 32},
                .alignment = tt::tt_metal::Alignment({32, 32}),
                .strides = tt::tt_metal::Strides({}),
                .tensor_creation_works = false}},

        // Rank 1, RM, bfloat16
        TensorLayoutTestParams{
            Inputs{.shape = Shape{1}, .data_type = DataType::BFLOAT16, .layout = Layout::ROW_MAJOR},
            Expected{
                .physical_size = {1, 1},
                .alignment = tt::tt_metal::Alignment({1}),
                .strides = tt::tt_metal::Strides({1}),
                .tensor_creation_works = false}},

        // Rank 1, RM, uint32
        TensorLayoutTestParams{
            Inputs{.shape = Shape{1}, .data_type = DataType::UINT32, .layout = Layout::ROW_MAJOR},
            Expected{
                .physical_size = {1, 1},
                .alignment = tt::tt_metal::Alignment({1}),
                .strides = tt::tt_metal::Strides({1}),
                .tensor_creation_works = false}},

        // Rank 1, Tile
        TensorLayoutTestParams{
            Inputs{.shape = Shape{1}, .data_type = DataType::BFLOAT16, .layout = Layout::TILE},
            Expected{
                .physical_size = {32, 32},
                .alignment = tt::tt_metal::Alignment({32, 32}),
                .strides = tt::tt_metal::Strides({1})}}));

struct LegacyPaddingRoundtripTestParams {
    Shape shape;
    Shape padded_shape;
};

class TensorLayoutLegacyPaddingRoundtipTests : public ::testing::TestWithParam<LegacyPaddingRoundtripTestParams> {};

TEST_P(TensorLayoutLegacyPaddingRoundtipTests, Tensor_LagacyPaddingRoundtrip) {
    const auto& params = GetParam();
    TensorLayout layout = tt::tt_metal::experimental::tensor_layout_from_padded_shape(
        DataType::BFLOAT16, Layout::ROW_MAJOR, DefaultMemoryConfig, params.shape, params.padded_shape);
    EXPECT_EQ(layout.compute_padded_shape(params.shape), params.padded_shape);

    ::test_utils::test_tensor_on_device(params.shape, layout);
}

INSTANTIATE_TEST_SUITE_P(
    TensorLayoutTests,
    TensorLayoutLegacyPaddingRoundtipTests,
    ::testing::Values(
        LegacyPaddingRoundtripTestParams{
            .shape = Shape{10},
            .padded_shape = Shape{32},
        },
        LegacyPaddingRoundtripTestParams{
            .shape = Shape{10},
            .padded_shape = Shape{20},
        },

        LegacyPaddingRoundtripTestParams{
            .shape = Shape{40, 30},
            .padded_shape = Shape{64, 32},
        },
        LegacyPaddingRoundtripTestParams{
            .shape = Shape{40, 30},
            .padded_shape = Shape{40, 32},
        },

        LegacyPaddingRoundtripTestParams{
            .shape = Shape{30, 20, 10},
            .padded_shape = Shape{32, 32, 32},
        },
        LegacyPaddingRoundtripTestParams{
            .shape = Shape{30, 20, 10},
            .padded_shape = Shape{30, 32, 32},
        },
        LegacyPaddingRoundtripTestParams{
            .shape = Shape{30, 20, 10},
            .padded_shape = Shape{30, 20, 12},
        },
        LegacyPaddingRoundtripTestParams{
            .shape = Shape{30, 20, 10},
            .padded_shape = Shape{30, 20, 10},
        },

        LegacyPaddingRoundtripTestParams{
            .shape = Shape{2, 3, 16, 16},
            .padded_shape = Shape{16, 16, 32, 32},
        },
        LegacyPaddingRoundtripTestParams{
            .shape = Shape{2, 3, 16, 16},
            .padded_shape = Shape{2, 16, 16, 16},
        },
        LegacyPaddingRoundtripTestParams{
            .shape = Shape{2, 3, 16, 16},
            .padded_shape = Shape{2, 3, 32, 32},
        },
        LegacyPaddingRoundtripTestParams{
            .shape = Shape{2, 3, 16, 16},
            .padded_shape = Shape{2, 3, 16, 32},
        },
        LegacyPaddingRoundtripTestParams{
            .shape = Shape{2, 3, 16, 16},
            .padded_shape = Shape{2, 3, 16, 16},
        },

        LegacyPaddingRoundtripTestParams{
            .shape = Shape{5, 4, 3, 16, 16},
            .padded_shape = Shape{16, 16, 16, 32, 32},
        },
        LegacyPaddingRoundtripTestParams{
            .shape = Shape{5, 4, 3, 16, 16},
            .padded_shape = Shape{5, 4, 4, 32, 32},
        },
        LegacyPaddingRoundtripTestParams{
            .shape = Shape{5, 4, 3, 16, 16},
            .padded_shape = Shape{5, 4, 3, 16, 32},
        },
        LegacyPaddingRoundtripTestParams{
            .shape = Shape{5, 4, 3, 16, 16},
            .padded_shape = Shape{5, 4, 3, 16, 16},
        }));

struct RowMajorPaddedShapeAlignmentTestParams {
    Shape shape;
    Shape padded_shape;
    tt::tt_metal::Alignment expected_alignment;
    tt::tt_metal::Shape2D expected_physical_shape;
    tt::tt_metal::Strides expected_strides;
};

class TensorLayoutRowMajorPaddedShapeAlignmentTests
    : public ::testing::TestWithParam<RowMajorPaddedShapeAlignmentTestParams> {};

TEST_P(TensorLayoutRowMajorPaddedShapeAlignmentTests, FromPaddedShape_ComputesFullAlignment) {
    const auto& params = GetParam();
    TensorLayout layout = tt::tt_metal::experimental::tensor_layout_from_padded_shape(
        DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), DefaultMemoryConfig, params.shape, params.padded_shape);

    EXPECT_EQ(layout.get_alignment(), params.expected_alignment);
    EXPECT_EQ(layout.impl().compute_physical_shape(params.shape), params.expected_physical_shape);
    EXPECT_EQ(layout.impl().compute_strides(params.shape), params.expected_strides);
    EXPECT_EQ(layout.compute_padded_shape(params.shape), params.padded_shape);
}

INSTANTIATE_TEST_SUITE_P(
    TensorLayoutTests,
    TensorLayoutRowMajorPaddedShapeAlignmentTests,
    ::testing::Values(
        RowMajorPaddedShapeAlignmentTestParams{
            .shape = Shape{30, 20, 10},
            .padded_shape = Shape{32, 32, 32},
            .expected_alignment = tt::tt_metal::Alignment({1024, 32, 32}),
            .expected_physical_shape = tt::tt_metal::Shape2D{1024, 32},
            .expected_strides = tt::tt_metal::Strides({32 * 32, 32, 1})},
        RowMajorPaddedShapeAlignmentTestParams{
            .shape = Shape{2, 3, 16, 16},
            .padded_shape = Shape{2, 16, 32, 32},
            .expected_alignment = tt::tt_metal::Alignment({1024, 512, 32, 32}),
            .expected_physical_shape = tt::tt_metal::Shape2D{1024, 32},
            .expected_strides = tt::tt_metal::Strides({16 * 32 * 32, 32 * 32, 32, 1})}));

// Regression tests for `legacyShapeToAlignment` on TILE-layout tensors that
// take the "INTERLEAVED with (deprecated) non-height/width padding" branch
// (i.e. logical and padded shapes differ on outer dimensions).
//
// Before the fix in tensor_layout.cpp, the outer-dimension alignment cascade
// was seeded with the substituted tile dimensions for TILE layout, causing
// `compute_physical_shape` to return a size smaller than the legacy padded
// volume whenever `padded[-2] > tile_height`. That smaller size was used to
// allocate device buffers, while host-side buffers were still packed for the
// original legacy padded volume, leading to a buffer overflow during
// `enqueue_write_tensor` (TT_FATAL in buffer.cpp: region.offset + region.size
// <= size()).
//
// These cases pick parameters where `alignment_can_be_2D == false` and
// `padded[-2]` exceeds the 32x32 tile dims, so the buggy cascade yields a
// strictly smaller physical shape than the fixed cascade.
struct TilePaddedAlignmentTestParams {
    Shape shape;
    Shape padded_shape;
    DataType dtype;
    tt::tt_metal::Alignment expected_alignment;
    tt::tt_metal::Shape2D expected_physical_shape;
};

class TensorLayoutTilePaddedAlignmentTests : public ::testing::TestWithParam<TilePaddedAlignmentTestParams> {};

TEST_P(TensorLayoutTilePaddedAlignmentTests, Tensor_TilePaddedAlignmentRegression) {
    const auto& params = GetParam();
    TensorLayout layout = tt::tt_metal::experimental::tensor_layout_from_padded_shape(
        params.dtype, Layout::TILE, DefaultMemoryConfig, params.shape, params.padded_shape);

    EXPECT_EQ(layout.get_alignment(), params.expected_alignment);

    // The physical shape must match the expected value: it reflects the outer
    // dimension cumulative alignment correctly carrying the original padded
    // dims, not the substituted tile dims. A too-small physical shape is the
    // direct signature of the bug.
    EXPECT_EQ(layout.impl().compute_physical_shape(params.shape), params.expected_physical_shape);

    // The physical volume must cover the legacy padded volume,
    // otherwise a host buffer packed for the legacy padded shape would not
    // fit into the device allocation.
    const size_t physical_volume =
        static_cast<size_t>(params.expected_physical_shape.height()) * params.expected_physical_shape.width();
    EXPECT_EQ(physical_volume, params.padded_shape.volume());

    // Roundtrip: compute_padded_shape on the logical shape must recover the
    // originally supplied legacy padded shape.
    EXPECT_EQ(layout.compute_padded_shape(params.shape), params.padded_shape);

    // End-to-end: allocating a device tensor with this spec and writing a
    // host buffer of `compute_packed_buffer_size_bytes` into it must succeed.
    // (With the buggy alignment the device allocation would be smaller than
    // the host buffer, triggering the buffer.cpp TT_FATAL.)
    ::test_utils::test_tensor_on_device(params.shape, layout);
}

INSTANTIATE_TEST_SUITE_P(
    TensorLayoutTests,
    TensorLayoutTilePaddedAlignmentTests,
    ::testing::Values(
        // Minimal reproducer: outer dim N padded from 1 -> 2, padded[-2]=64 > tile_h=32.
        TilePaddedAlignmentTestParams{
            .shape = Shape{1, 2, 60, 30},
            .padded_shape = Shape{2, 2, 64, 32},
            .dtype = DataType::BFLOAT16,
            .expected_alignment = tt::tt_metal::Alignment({256, 128, 32, 32}),
            .expected_physical_shape = tt::tt_metal::Shape2D{256, 32}},
        // Overpadding on H/W.
        TilePaddedAlignmentTestParams{
            .shape = Shape{1, 2, 18, 15},
            .padded_shape = Shape{2, 2, 64, 32},
            .dtype = DataType::BFLOAT16,
            .expected_alignment = tt::tt_metal::Alignment({256, 128, 64, 32}),
            .expected_physical_shape = tt::tt_metal::Shape2D{256, 32}},
        // Padding on C (dim -3) while N stays equal; padded[-2]=64 > 32.
        TilePaddedAlignmentTestParams{
            .shape = Shape{3, 1, 60, 30},
            .padded_shape = Shape{3, 2, 64, 32},
            .dtype = DataType::BFLOAT16,
            .expected_alignment = tt::tt_metal::Alignment({384, 128, 32, 32}),
            .expected_physical_shape = tt::tt_metal::Shape2D{384, 32}},

        // padded[-2]=96 > 32 and outer-dim padding on N.
        TilePaddedAlignmentTestParams{
            .shape = Shape{1, 3, 90, 30},
            .padded_shape = Shape{2, 3, 96, 32},
            .dtype = DataType::BFLOAT16,
            .expected_alignment = tt::tt_metal::Alignment({576, 288, 32, 32}),
            .expected_physical_shape = tt::tt_metal::Shape2D{576, 32}}));

// `alignment_can_be_2D` branch for TILE: when legacy H/W padding is no larger than the minimum required for
// tile layout on each of the last two dimensions, legacyShapeToAlignment uses tile height/width (not the
// padded H/W) so the layout matches default TILE alignment. If a dimension is overpadded, that edge is kept.
struct Tile2DInterleavedAlignmentTestParams {
    Shape shape;
    Shape padded_shape;
    Tile tile;
    tt::tt_metal::Alignment expected_alignment;
};

class TensorLayoutTile2DInterleavedAlignmentTests
    : public ::testing::TestWithParam<Tile2DInterleavedAlignmentTestParams> {};

TEST_P(TensorLayoutTile2DInterleavedAlignmentTests, FromPaddedShape_TileAlignmentUsesTileUnlessOverpadded) {
    const auto& params = GetParam();
    TensorLayout layout = tt::tt_metal::experimental::tensor_layout_from_padded_shape(
        DataType::BFLOAT16,
        PageConfig(Layout::TILE, params.tile),
        DefaultMemoryConfig,
        params.shape,
        params.padded_shape);

    EXPECT_EQ(layout.get_alignment(), params.expected_alignment);
    // Padded shape roundtrip: alignment must still recover the supplied legacy padded shape.
    EXPECT_EQ(layout.compute_padded_shape(params.shape), params.padded_shape);
}

INSTANTIATE_TEST_SUITE_P(
    TensorLayoutTests,
    TensorLayoutTile2DInterleavedAlignmentTests,
    ::testing::Values(
        // 2D: minimum tile padding only -> alignment is tile 32x32, not 32x64 from padded H/W.
        Tile2DInterleavedAlignmentTestParams{
            .shape = Shape{30, 60},
            .padded_shape = Shape{32, 64},
            .expected_alignment = tt::tt_metal::Alignment({32, 32}),
        },
        // Rank-3: only H/W differ from logical; same rule.
        Tile2DInterleavedAlignmentTestParams{
            .shape = Shape{1, 30, 60},
            .padded_shape = Shape{1, 32, 64},
            .expected_alignment = tt::tt_metal::Alignment({32, 32}),
        },
        // Width overpadded beyond minimum for logical width -> keep legacy padded width in alignment.
        Tile2DInterleavedAlignmentTestParams{
            .shape = Shape{30, 60},
            .padded_shape = Shape{32, 96},
            .expected_alignment = tt::tt_metal::Alignment({32, 96}),
        },
        // Height overpadded (e.g. 30 -> 64) -> keep that edge; width still uses tile when not overpadded.
        Tile2DInterleavedAlignmentTestParams{
            .shape = Shape{30, 60},
            .padded_shape = Shape{64, 64},
            .expected_alignment = tt::tt_metal::Alignment({64, 32}),
        },
        // Both H/W overpadded beyond minimum tile padding -> keep both legacy padded edges.
        Tile2DInterleavedAlignmentTestParams{
            .shape = Shape{30, 60},
            .padded_shape = Shape{64, 96},
            .expected_alignment = tt::tt_metal::Alignment({64, 96}),
        },
        // Custom tile: minimum tile padding should use the custom tile H/W, not the legacy padded H/W.
        Tile2DInterleavedAlignmentTestParams{
            .shape = Shape{15, 60},
            .padded_shape = Shape{16, 64},
            .tile = Tile({16, 32}),
            .expected_alignment = tt::tt_metal::Alignment({16, 32}),
        },
        // Custom tile with both H/W overpadded -> preserve overpadded dimensions.
        Tile2DInterleavedAlignmentTestParams{
            .shape = Shape{15, 60},
            .padded_shape = Shape{32, 96},
            .tile = Tile({16, 32}),
            .expected_alignment = tt::tt_metal::Alignment({32, 96}),
        }));

// A 2D-sharded tensor keeps the given height padding; a TILE one also keeps the given width padding, while a
// ROW_MAJOR one is padded to its shard width.
TEST(TensorLayoutTests, FromPaddedShapeKeepsPaddingOf2DShardedTensors) {
    const NodeRangeSet nodes(NodeRange{NodeCoord{0, 0}, NodeCoord{1, 0}});
    const auto padded_shape_of =
        [](const Layout layout, const MemoryConfig& memory_config, const Shape& shape, const Shape& padded_shape) {
            const TensorLayout tensor_layout = tt::tt_metal::experimental::tensor_layout_from_padded_shape(
                DataType::BFLOAT16, PageConfig(layout), memory_config, shape, padded_shape);
            return tensor_layout.impl().compute_padded_shape(shape);
        };

    const MemoryConfig tile_config{
        TensorMemoryLayout::HEIGHT_SHARDED, BufferType::L1, ShardSpec{nodes, {32, 64}, ShardOrientation::ROW_MAJOR}};
    EXPECT_EQ(padded_shape_of(Layout::TILE, tile_config, Shape{30, 40}, Shape{64, 64}), Shape({64, 64}));

    const MemoryConfig row_major_config{
        TensorMemoryLayout::HEIGHT_SHARDED, BufferType::L1, ShardSpec{nodes, {16, 16}, ShardOrientation::ROW_MAJOR}};
    EXPECT_EQ(padded_shape_of(Layout::ROW_MAJOR, row_major_config, Shape{30, 10}, Shape{32, 12}), Shape({32, 16}));
}

// A 2D-sharded ROW_MAJOR tensor is padded to the next multiple of its shard width after its width. A given padded width
// beyond that is rejected, not dropped; one that is several shards wide is kept.
TEST(TensorLayoutTests, FromPaddedShapeRejects2DShardedRowMajorPaddingBeyondShards) {
    const MemoryConfig memory_config{
        TensorMemoryLayout::WIDTH_SHARDED,
        BufferType::L1,
        ShardSpec{NodeRangeSet(NodeRange{NodeCoord{0, 0}, NodeCoord{1, 0}}), {2, 48}, ShardOrientation::ROW_MAJOR}};
    const auto layout_for = [&](const Shape& shape, const Shape& padded_shape) {
        return tt::tt_metal::experimental::tensor_layout_from_padded_shape(
            DataType::UINT32, PageConfig(Layout::ROW_MAJOR), memory_config, shape, padded_shape);
    };
    // Width 30 pads to 48, one shard, so a given 96 would be dropped.
    EXPECT_THAT(
        [&] { layout_for(Shape{2, 30}, Shape{2, 96}); },
        ::testing::ThrowsMessage<std::exception>(::testing::HasSubstr("is wider than 48")));
    // Two shards wide: the given padded width is kept.
    EXPECT_EQ(layout_for(Shape{2, 96}, Shape{2, 96}).impl().compute_padded_shape(Shape{2, 96}), Shape({2, 96}));
    EXPECT_EQ(layout_for(Shape{2, 90}, Shape{2, 96}).impl().compute_padded_shape(Shape{2, 90}), Shape({2, 96}));
}

// A custom alignment is combined with the default one so that the padded shape is a multiple of both.
TEST(TensorLayoutTests, CustomAlignmentCombinesWithDefaultByLcm) {
    const MemoryConfig memory_config(
        BufferType::L1,
        NdShardSpec{.shard_shape = Shape{1, 48}, .grid = NodeRangeSet(NodeRange{NodeCoord{0, 0}, NodeCoord{0, 0}})});
    const TensorLayout layout = tt::tt_metal::experimental::tensor_layout_with_custom_alignment(
        DataType::UINT32, PageConfig(Layout::ROW_MAJOR), memory_config, tt::tt_metal::Alignment({32}));

    EXPECT_EQ(layout.get_alignment(), tt::tt_metal::Alignment({96}));
    EXPECT_EQ(layout.impl().compute_padded_shape(Shape{2, 40}), Shape({2, 96}));
}

// A 2D shard spec of a ROW_MAJOR tensor must be as wide as a multiple of the width alignment. An ND shard narrower
// than that (48 wide with an alignment of 96) has no 2D spec: the tensor stays ND-sharded.
TEST(TensorLayoutTests, NdShardNarrowerThanRowMajorAlignmentHasNo2DSpec) {
    const auto spec_on = [](const NodeRange& nodes, const Shape& shard_shape, const Shape& shape) {
        const MemoryConfig memory_config(
            BufferType::L1, NdShardSpec{.shard_shape = shard_shape, .grid = NodeRangeSet(nodes)});
        return TensorSpec(
            shape,
            tt::tt_metal::experimental::tensor_layout_with_custom_alignment(
                DataType::UINT32, PageConfig(Layout::ROW_MAJOR), memory_config, tt::tt_metal::Alignment({32})));
    };
    // Two 48-wide shards across a 96-wide tensor: WIDTH_SHARDED over 2 nodes.
    const TensorSpec width = spec_on(NodeRange{NodeCoord{0, 0}, NodeCoord{1, 0}}, Shape{2, 48}, Shape{2, 96});
    EXPECT_FALSE(width.memory_config().shard_spec().has_value());
    // A 2 x 2 grid of 2 x 48 shards: BLOCK_SHARDED.
    const TensorSpec block = spec_on(NodeRange{NodeCoord{0, 0}, NodeCoord{1, 1}}, Shape{2, 48}, Shape{4, 96});
    EXPECT_FALSE(block.memory_config().shard_spec().has_value());
}

// A padded width unrelated to the shard width is not combined with it by lcm: an ND-sharded ROW_MAJOR tensor is padded
// to the next multiple of its shard width, which keeps a given width that already is one.
TEST(TensorLayoutTests, FromPaddedShapePadsShardedRowMajorWidthToShard) {
    const MemoryConfig memory_config(
        BufferType::L1,
        NdShardSpec{.shard_shape = Shape{1, 48}, .grid = NodeRangeSet(NodeRange{NodeCoord{0, 0}, NodeCoord{0, 0}})});
    const TensorLayout layout = tt::tt_metal::experimental::tensor_layout_from_padded_shape(
        DataType::UINT32, PageConfig(Layout::ROW_MAJOR), memory_config, Shape{2, 30}, Shape{2, 31});

    EXPECT_EQ(layout.impl().compute_padded_shape(Shape{2, 30}), Shape({2, 48}));

    // A padded width that is already a multiple of the shard width is kept.
    const TensorLayout wide_layout = tt::tt_metal::experimental::tensor_layout_from_padded_shape(
        DataType::UINT32, PageConfig(Layout::ROW_MAJOR), memory_config, Shape{2, 30}, Shape{2, 96});
    EXPECT_EQ(wide_layout.impl().compute_padded_shape(Shape{2, 30}), Shape({2, 96}));
}

// A custom alignment whose lcm with the default one doesn't fit into 32 bits is rejected.
TEST(TensorLayoutTests, CustomAlignmentRejectsLcmOutside32Bits) {
    const MemoryConfig memory_config(
        BufferType::L1,
        NdShardSpec{.shard_shape = Shape{1, 65536}, .grid = NodeRangeSet(NodeRange{NodeCoord{0, 0}, NodeCoord{0, 0}})});
    EXPECT_THAT(
        [&] {
            tt::tt_metal::experimental::tensor_layout_with_custom_alignment(
                DataType::UINT32, PageConfig(Layout::ROW_MAJOR), memory_config, tt::tt_metal::Alignment({65537}));
        },
        ::testing::ThrowsMessage<std::exception>(::testing::HasSubstr("doesn't fit into 32 bits")));
}

// A zero alignment entry is rejected, not used as a divisor (#58579).
TEST(TensorLayoutTests, CustomAlignmentRejectsZero) {
    const auto expect_rejected = [](Layout page_layout, const tt::tt_metal::Alignment& alignment) {
        EXPECT_THAT(
            [&] {
                tt::tt_metal::experimental::tensor_layout_with_custom_alignment(
                    DataType::BFLOAT16, PageConfig(page_layout), DefaultMemoryConfig, alignment);
            },
            ::testing::ThrowsMessage<std::exception>(::testing::HasSubstr("has a zero entry")));
    };
    expect_rejected(Layout::ROW_MAJOR, tt::tt_metal::Alignment({0, 32, 32}));
    expect_rejected(Layout::ROW_MAJOR, tt::tt_metal::Alignment({0}));
    expect_rejected(Layout::TILE, tt::tt_metal::Alignment({0, 32, 32}));
    expect_rejected(Layout::TILE, tt::tt_metal::Alignment({0, 0}));
}

// The padded shape of an empty tensor can have zeros, which are no alignment.
TEST(TensorLayoutTests, FromPaddedShapeAcceptsEmptyTensors) {
    const auto padded_shape = [](const Shape& logical_shape,
                                 const Shape& legacy_padded_shape,
                                 const MemoryConfig& memory_config = DefaultMemoryConfig) {
        return tt::tt_metal::experimental::tensor_layout_from_padded_shape(
                   DataType::UINT32, PageConfig(Layout::ROW_MAJOR), memory_config, logical_shape, legacy_padded_shape)
            .impl()
            .compute_padded_shape(logical_shape);
    };
    EXPECT_EQ(padded_shape(Shape{0, 30}, Shape{0, 32}), Shape({0, 32}));
    EXPECT_EQ(padded_shape(Shape{30, 0}, Shape{32, 0}), Shape({32, 0}));
    EXPECT_EQ(padded_shape(Shape{2, 0, 30}, Shape{2, 0, 32}), Shape({2, 0, 32}));

    const CoreRangeSet grid(CoreRange{CoreCoord{0, 0}, CoreCoord{0, 0}});
    const MemoryConfig width_sharded{
        TensorMemoryLayout::WIDTH_SHARDED, BufferType::L1, ShardSpec(grid, {4, 32}, ShardOrientation::ROW_MAJOR)};
    EXPECT_EQ(padded_shape(Shape{3, 0}, Shape{4, 0}, width_sharded), Shape({4, 0}));

    const MemoryConfig nd_sharded(BufferType::L1, NdShardSpec{.shard_shape = Shape{4, 32}, .grid = grid});
    EXPECT_EQ(padded_shape(Shape{3, 0}, Shape{4, 0}, nd_sharded), Shape({4, 0}));
}

// The width alignment a ROW_MAJOR tensor takes from a zero shard width is 1, so it can be passed back as a custom one.
TEST(TensorLayoutTests, DefaultAlignmentOfZeroShardWidthIsOne) {
    const CoreRangeSet grid(CoreRange{CoreCoord{0, 0}, CoreCoord{0, 0}});
    const std::array memory_configs{
        MemoryConfig{
            TensorMemoryLayout::HEIGHT_SHARDED, BufferType::L1, ShardSpec(grid, {32, 0}, ShardOrientation::ROW_MAJOR)},
        MemoryConfig(BufferType::L1, NdShardSpec{.shard_shape = Shape{32, 0}, .grid = grid})};
    for (const auto& memory_config : memory_configs) {
        const TensorLayout layout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), memory_config);
        EXPECT_EQ(layout.get_alignment(), tt::tt_metal::Alignment({1}));
        const TensorLayout reused = tt::tt_metal::experimental::tensor_layout_with_custom_alignment(
            DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), memory_config, layout.get_alignment());
        EXPECT_EQ(reused.get_alignment(), tt::tt_metal::Alignment({1}));
    }
}

// A sharded memory config without a shard spec is rejected, not dereferenced.
TEST(TensorLayoutTests, FromPaddedShapeRejectsShardedRowMajorWithoutShardSpec) {
    const MemoryConfig memory_config{TensorMemoryLayout::WIDTH_SHARDED, BufferType::L1, std::nullopt};
    EXPECT_THAT(
        [&] {
            tt::tt_metal::experimental::tensor_layout_from_padded_shape(
                DataType::UINT32, PageConfig(Layout::ROW_MAJOR), memory_config, Shape{2, 30}, Shape{2, 32});
        },
        ::testing::ThrowsMessage<std::exception>(::testing::HasSubstr("must have Shard Spec specified")));
}

struct ConsumedMemoryBytesPerBankTestParams {
    Shape shape;
    TensorLayout tensor_layout;
    size_t expected_consumed_memory_bytes_per_bank = 0;
};

class ConsumedMemoryBytesPerBankTests : public ::testing::TestWithParam<ConsumedMemoryBytesPerBankTestParams> {};

TEST_P(ConsumedMemoryBytesPerBankTests, TestConsumedMemoryBytesPerBank) {
    const auto& params = GetParam();

    size_t page_alignment = 0;
    size_t num_banks = 0;
    if (params.tensor_layout.get_memory_config().buffer_type() == BufferType::L1) {
        num_banks = 64;
        page_alignment = 16;
    } else {
        num_banks = 12;
        page_alignment = 32;
    }

    EXPECT_EQ(
        params.tensor_layout.impl().compute_consumed_memory_bytes_per_bank(params.shape, page_alignment, num_banks),
        params.expected_consumed_memory_bytes_per_bank);
}

INSTANTIATE_TEST_SUITE_P(
    TensorLayoutTests,
    ConsumedMemoryBytesPerBankTests,
    ::testing::Values(
        ConsumedMemoryBytesPerBankTestParams{
            .shape = Shape{1, 1},
            .tensor_layout = TensorLayout(DataType::UINT8, PageConfig(Layout::ROW_MAJOR), DefaultMemoryConfig),
            .expected_consumed_memory_bytes_per_bank = 32,
        },
        ConsumedMemoryBytesPerBankTestParams{
            .shape = Shape{12, 1},
            .tensor_layout = TensorLayout(DataType::UINT8, PageConfig(Layout::ROW_MAJOR), DefaultMemoryConfig),
            .expected_consumed_memory_bytes_per_bank = 32,
        },
        ConsumedMemoryBytesPerBankTestParams{
            .shape = Shape{12, 32},
            .tensor_layout = TensorLayout(DataType::UINT8, PageConfig(Layout::ROW_MAJOR), DefaultMemoryConfig),
            .expected_consumed_memory_bytes_per_bank = 32,
        },
        ConsumedMemoryBytesPerBankTestParams{
            .shape = Shape{13, 32},
            .tensor_layout = TensorLayout(DataType::UINT8, PageConfig(Layout::ROW_MAJOR), DefaultMemoryConfig),
            .expected_consumed_memory_bytes_per_bank = 64,
        },
        ConsumedMemoryBytesPerBankTestParams{
            .shape = Shape{13, 33},
            .tensor_layout = TensorLayout(DataType::UINT8, PageConfig(Layout::ROW_MAJOR), DefaultMemoryConfig),
            .expected_consumed_memory_bytes_per_bank = 128,
        },
        ConsumedMemoryBytesPerBankTestParams{
            .shape = Shape{1, 1},
            .tensor_layout = TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), DefaultMemoryConfig),
            .expected_consumed_memory_bytes_per_bank = 32,
        },
        ConsumedMemoryBytesPerBankTestParams{
            .shape = Shape{12, 1},
            .tensor_layout = TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), DefaultMemoryConfig),
            .expected_consumed_memory_bytes_per_bank = 32,
        },
        ConsumedMemoryBytesPerBankTestParams{
            .shape = Shape{12, 16},
            .tensor_layout = TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), DefaultMemoryConfig),
            .expected_consumed_memory_bytes_per_bank = 32,
        },
        ConsumedMemoryBytesPerBankTestParams{
            .shape = Shape{13, 16},
            .tensor_layout = TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), DefaultMemoryConfig),
            .expected_consumed_memory_bytes_per_bank = 64,
        },
        ConsumedMemoryBytesPerBankTestParams{
            .shape = Shape{13, 17},
            .tensor_layout = TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), DefaultMemoryConfig),
            .expected_consumed_memory_bytes_per_bank = 128,
        },
        ConsumedMemoryBytesPerBankTestParams{
            .shape = Shape{1, 1},
            .tensor_layout = TensorLayout(DataType::UINT8, PageConfig(Layout::ROW_MAJOR), L1MemoryConfig),
            .expected_consumed_memory_bytes_per_bank = 16,
        },
        ConsumedMemoryBytesPerBankTestParams{
            .shape = Shape{64, 1},
            .tensor_layout = TensorLayout(DataType::UINT8, PageConfig(Layout::ROW_MAJOR), L1MemoryConfig),
            .expected_consumed_memory_bytes_per_bank = 16,
        },
        ConsumedMemoryBytesPerBankTestParams{
            .shape = Shape{64, 16},
            .tensor_layout = TensorLayout(DataType::UINT8, PageConfig(Layout::ROW_MAJOR), L1MemoryConfig),
            .expected_consumed_memory_bytes_per_bank = 16,
        },
        ConsumedMemoryBytesPerBankTestParams{
            .shape = Shape{65, 16},
            .tensor_layout = TensorLayout(DataType::UINT8, PageConfig(Layout::ROW_MAJOR), L1MemoryConfig),
            .expected_consumed_memory_bytes_per_bank = 32,
        },
        ConsumedMemoryBytesPerBankTestParams{
            .shape = Shape{65, 17},
            .tensor_layout = TensorLayout(DataType::UINT8, PageConfig(Layout::ROW_MAJOR), L1MemoryConfig),
            .expected_consumed_memory_bytes_per_bank = 64,
        },
        ConsumedMemoryBytesPerBankTestParams{
            .shape = Shape{1, 1},
            .tensor_layout = TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), L1MemoryConfig),
            .expected_consumed_memory_bytes_per_bank = 16,
        },
        ConsumedMemoryBytesPerBankTestParams{
            .shape = Shape{64, 1},
            .tensor_layout = TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), L1MemoryConfig),
            .expected_consumed_memory_bytes_per_bank = 16,
        },
        ConsumedMemoryBytesPerBankTestParams{
            .shape = Shape{64, 8},
            .tensor_layout = TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), L1MemoryConfig),
            .expected_consumed_memory_bytes_per_bank = 16,
        },
        ConsumedMemoryBytesPerBankTestParams{
            .shape = Shape{65, 8},
            .tensor_layout = TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), L1MemoryConfig),
            .expected_consumed_memory_bytes_per_bank = 32,
        },
        ConsumedMemoryBytesPerBankTestParams{
            .shape = Shape{65, 9},
            .tensor_layout = TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), L1MemoryConfig),
            .expected_consumed_memory_bytes_per_bank = 64,
        },
        ConsumedMemoryBytesPerBankTestParams{
            .shape = Shape{7 * 32, 7 * 32},
            .tensor_layout = TensorLayout(
                DataType::UINT8,
                PageConfig(Layout::TILE),
                MemoryConfig(
                    TensorMemoryLayout::HEIGHT_SHARDED,
                    BufferType::DRAM,
                    ShardSpec(CoreRangeSet(CoreRange{CoreCoord{0, 0}, CoreCoord{12, 0}}), Shape2D{32, 7 * 32}))),
            .expected_consumed_memory_bytes_per_bank = 32 * 7 * 32,
        },
        ConsumedMemoryBytesPerBankTestParams{
            .shape = Shape{7 * 32, 7 * 32},
            .tensor_layout = TensorLayout(
                DataType::BFLOAT16,
                PageConfig(Layout::TILE),
                MemoryConfig(
                    TensorMemoryLayout::HEIGHT_SHARDED,
                    BufferType::DRAM,
                    ShardSpec(CoreRangeSet(CoreRange{CoreCoord{0, 0}, CoreCoord{12, 0}}), Shape2D{32, 7 * 32}))),
            .expected_consumed_memory_bytes_per_bank = 32 * 7 * 32 * 2,
        },
        ConsumedMemoryBytesPerBankTestParams{
            .shape = Shape{125 * 32, 125 * 32},
            .tensor_layout = TensorLayout(
                DataType::UINT8,
                PageConfig(Layout::TILE),
                MemoryConfig(
                    BufferType::L1,
                    NdShardSpec{
                        .shard_shape = Shape{2 * 32, 2 * 32},
                        .grid = CoreRangeSet(CoreRange{CoreCoord{0, 0}, CoreCoord{7, 7}}),
                    })),
            .expected_consumed_memory_bytes_per_bank = 63 * 2 * 32 * 2 * 32,
        },
        ConsumedMemoryBytesPerBankTestParams{
            .shape = Shape{125 * 32, 125 * 32},
            .tensor_layout = TensorLayout(
                DataType::BFLOAT16,
                PageConfig(Layout::TILE),
                MemoryConfig(
                    BufferType::L1,
                    NdShardSpec{
                        .shard_shape = Shape{2 * 32, 2 * 32},
                        .grid = CoreRangeSet(CoreRange{CoreCoord{0, 0}, CoreCoord{7, 7}}),
                    })),
            .expected_consumed_memory_bytes_per_bank = 63 * 2 * 32 * 2 * 32 * 2,
        },
        ConsumedMemoryBytesPerBankTestParams{
            .shape = Shape{5, 17, 4 * 32, 4 * 32},
            .tensor_layout = TensorLayout(
                DataType::UINT8,
                PageConfig(Layout::TILE),
                MemoryConfig(
                    BufferType::L1,
                    NdShardSpec{
                        .shard_shape = Shape{5, 1, 32, 32},
                        .grid = CoreRangeSet(CoreRange{CoreCoord{0, 0}, CoreCoord{7, 7}}),
                    })),
            .expected_consumed_memory_bytes_per_bank = 5 * 5 * 32 * 32,
        },
        ConsumedMemoryBytesPerBankTestParams{
            .shape = Shape{5, 17, 4 * 32, 4 * 32},
            .tensor_layout = TensorLayout(
                DataType::BFLOAT16,
                PageConfig(Layout::TILE),
                MemoryConfig(
                    BufferType::L1,
                    NdShardSpec{
                        .shard_shape = Shape{5, 1, 32, 32},
                        .grid = CoreRangeSet(CoreRange{CoreCoord{0, 0}, CoreCoord{7, 7}}),
                    })),
            .expected_consumed_memory_bytes_per_bank = 5 * 5 * 32 * 32 * 2,
        }));

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace
}  // namespace tt::tt_metal

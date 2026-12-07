// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tensor/flatbuffer/tensor_spec_flatbuffer.hpp"

#include <tt-metalium/experimental/per_core_allocation/memory_config.hpp>
#include <tt-metalium/experimental/range_lockstep_allocation/memory_config.hpp>
#include <tt-metalium/experimental/tensor_serialization_support.hpp>
#include <tt_stl/assert.hpp>

namespace ttnn {

tt::tt_metal::CoreRangeSet from_flatbuffer(const flatbuffer::CoreRangeSet* core_range_set) {
    std::vector<tt::tt_metal::CoreRange> ranges;
    ranges.reserve(core_range_set->ranges()->size());
    for (const auto* range : *core_range_set->ranges()) {
        ranges.emplace_back(
            tt::tt_metal::CoreCoord{range->start()->x(), range->start()->y()},
            tt::tt_metal::CoreCoord{range->end()->x(), range->end()->y()});
    }
    return tt::tt_metal::CoreRangeSet{std::move(ranges)};
}

flatbuffers::Offset<flatbuffer::CoreRangeSet> to_flatbuffer(
    flatbuffers::FlatBufferBuilder& builder, const tt::tt_metal::CoreRangeSet& core_range_set) {
    std::vector<flatbuffers::Offset<flatbuffer::CoreRange>> range_offsets;
    range_offsets.reserve(core_range_set.ranges().size());
    for (const auto& range : core_range_set.ranges()) {
        auto start = flatbuffer::CreateCoreCoord(builder, range.start_coord.x, range.start_coord.y);
        auto end = flatbuffer::CreateCoreCoord(builder, range.end_coord.x, range.end_coord.y);
        range_offsets.push_back(flatbuffer::CreateCoreRange(builder, start, end));
    }
    auto ranges_vector = builder.CreateVector(range_offsets);
    return flatbuffer::CreateCoreRangeSet(builder, ranges_vector);
}

tt::tt_metal::DataType from_flatbuffer(flatbuffer::DataType type) {
    switch (type) {
        case flatbuffer::DataType::BFloat16: return tt::tt_metal::DataType::BFLOAT16;
        case flatbuffer::DataType::Float32: return tt::tt_metal::DataType::FLOAT32;
        case flatbuffer::DataType::UInt32: return tt::tt_metal::DataType::UINT32;
        case flatbuffer::DataType::BFloat8B: return tt::tt_metal::DataType::BFLOAT8_B;
        case flatbuffer::DataType::BFloat4B: return tt::tt_metal::DataType::BFLOAT4_B;
        case flatbuffer::DataType::UInt8: return tt::tt_metal::DataType::UINT8;
        case flatbuffer::DataType::UInt16: return tt::tt_metal::DataType::UINT16;
        case flatbuffer::DataType::Int32: return tt::tt_metal::DataType::INT32;
        case flatbuffer::DataType::Int8: return tt::tt_metal::DataType::INT8;
        case flatbuffer::DataType::MxFp8E4M3: return tt::tt_metal::DataType::MXFP8_E4M3;
        case flatbuffer::DataType::MxFp8E5M2: return tt::tt_metal::DataType::MXFP8_E5M2;
        case flatbuffer::DataType::MxFp6E2M3: return tt::tt_metal::DataType::MXFP6_E2M3;
        case flatbuffer::DataType::MxFp6E3M2: return tt::tt_metal::DataType::MXFP6_E3M2;
        case flatbuffer::DataType::MxFp4: return tt::tt_metal::DataType::MXFP4;
        case flatbuffer::DataType::MxInt8: return tt::tt_metal::DataType::MXINT8;
        case flatbuffer::DataType::MxInt4: return tt::tt_metal::DataType::MXINT4;
        case flatbuffer::DataType::MxInt2: return tt::tt_metal::DataType::MXINT2;
        case flatbuffer::DataType::GgufPQ2_0: return tt::tt_metal::DataType::GGUF_PQ2_0;
        case flatbuffer::DataType::GgufQ8_0: return tt::tt_metal::DataType::GGUF_Q8_0;
        case flatbuffer::DataType::GgufQ4_0: return tt::tt_metal::DataType::GGUF_Q4_0;
        case flatbuffer::DataType::GgufIQ4_NL: return tt::tt_metal::DataType::GGUF_IQ4_NL;
        case flatbuffer::DataType::GgufMXFP4: return tt::tt_metal::DataType::GGUF_MXFP4;
        case flatbuffer::DataType::GgufNVFP4: return tt::tt_metal::DataType::GGUF_NVFP4;
        case flatbuffer::DataType::GgufQ6_K: return tt::tt_metal::DataType::GGUF_Q6_K;
        case flatbuffer::DataType::GgufQ4_K: return tt::tt_metal::DataType::GGUF_Q4_K;
        case flatbuffer::DataType::GgufQ5_K: return tt::tt_metal::DataType::GGUF_Q5_K;
        case flatbuffer::DataType::GgufQ3_K: return tt::tt_metal::DataType::GGUF_Q3_K;
        case flatbuffer::DataType::GgufQ2_K: return tt::tt_metal::DataType::GGUF_Q2_K;
        case flatbuffer::DataType::GgufIQ4_XS: return tt::tt_metal::DataType::GGUF_IQ4_XS;
        case flatbuffer::DataType::GgufTQ2_0: return tt::tt_metal::DataType::GGUF_TQ2_0;
        case flatbuffer::DataType::GgufQ2_0: return tt::tt_metal::DataType::GGUF_Q2_0;
        case flatbuffer::DataType::GgufQ1_0: return tt::tt_metal::DataType::GGUF_Q1_0;
        case flatbuffer::DataType::GgufIQ2_XXS: return tt::tt_metal::DataType::GGUF_IQ2_XXS;
        case flatbuffer::DataType::GgufIQ1_S: return tt::tt_metal::DataType::GGUF_IQ1_S;
        case flatbuffer::DataType::GgufIQ2_S: return tt::tt_metal::DataType::GGUF_IQ2_S;
        case flatbuffer::DataType::GgufIQ3_S: return tt::tt_metal::DataType::GGUF_IQ3_S;
        case flatbuffer::DataType::GgufIQ3_XXS: return tt::tt_metal::DataType::GGUF_IQ3_XXS;
        case flatbuffer::DataType::GgufIQ2_XS: return tt::tt_metal::DataType::GGUF_IQ2_XS;
        case flatbuffer::DataType::GgufIQ1_M: return tt::tt_metal::DataType::GGUF_IQ1_M;
        case flatbuffer::DataType::GgufQ4_1: return tt::tt_metal::DataType::GGUF_Q4_1;
        case flatbuffer::DataType::GgufQ5_0: return tt::tt_metal::DataType::GGUF_Q5_0;
        case flatbuffer::DataType::GgufQ5_1: return tt::tt_metal::DataType::GGUF_Q5_1;
        case flatbuffer::DataType::GgufTQ1_0: return tt::tt_metal::DataType::GGUF_TQ1_0;
        case flatbuffer::DataType::GgufIQ2_XXS_Expanded: return tt::tt_metal::DataType::GGUF_IQ2_XXS_EXPANDED;
        case flatbuffer::DataType::GgufIQ1_S_Expanded: return tt::tt_metal::DataType::GGUF_IQ1_S_EXPANDED;
        case flatbuffer::DataType::GgufIQ2_S_Expanded: return tt::tt_metal::DataType::GGUF_IQ2_S_EXPANDED;
        case flatbuffer::DataType::GgufIQ3_S_Expanded: return tt::tt_metal::DataType::GGUF_IQ3_S_EXPANDED;
        case flatbuffer::DataType::GgufIQ3_XXS_Expanded: return tt::tt_metal::DataType::GGUF_IQ3_XXS_EXPANDED;
        case flatbuffer::DataType::GgufIQ2_XS_Expanded: return tt::tt_metal::DataType::GGUF_IQ2_XS_EXPANDED;
        case flatbuffer::DataType::GgufIQ1_M_Expanded: return tt::tt_metal::DataType::GGUF_IQ1_M_EXPANDED;
        case flatbuffer::DataType::GgufTQ1_0_Expanded: return tt::tt_metal::DataType::GGUF_TQ1_0_EXPANDED;
        case flatbuffer::DataType::Invalid: return tt::tt_metal::DataType::INVALID;
        default: break;
    }
    TT_THROW("Unsupported DataType from flatbuffer.");
}

flatbuffer::DataType to_flatbuffer(tt::tt_metal::DataType type) {
    switch (type) {
        case tt::tt_metal::DataType::BFLOAT16: return flatbuffer::DataType::BFloat16;
        case tt::tt_metal::DataType::FLOAT32: return flatbuffer::DataType::Float32;
        case tt::tt_metal::DataType::UINT32: return flatbuffer::DataType::UInt32;
        case tt::tt_metal::DataType::BFLOAT8_B: return flatbuffer::DataType::BFloat8B;
        case tt::tt_metal::DataType::BFLOAT4_B: return flatbuffer::DataType::BFloat4B;
        case tt::tt_metal::DataType::UINT8: return flatbuffer::DataType::UInt8;
        case tt::tt_metal::DataType::UINT16: return flatbuffer::DataType::UInt16;
        case tt::tt_metal::DataType::INT32: return flatbuffer::DataType::Int32;
        case tt::tt_metal::DataType::INT8: return flatbuffer::DataType::Int8;
        case tt::tt_metal::DataType::FP8_E4M3: TT_THROW("FP8_E4M3 cannot be serialized to flatbuffer");
        case tt::tt_metal::DataType::MXFP8_E4M3: return flatbuffer::DataType::MxFp8E4M3;
        case tt::tt_metal::DataType::MXFP8_E5M2: return flatbuffer::DataType::MxFp8E5M2;
        case tt::tt_metal::DataType::MXFP6_E2M3: return flatbuffer::DataType::MxFp6E2M3;
        case tt::tt_metal::DataType::MXFP6_E3M2: return flatbuffer::DataType::MxFp6E3M2;
        case tt::tt_metal::DataType::MXFP4: return flatbuffer::DataType::MxFp4;
        case tt::tt_metal::DataType::MXINT8: return flatbuffer::DataType::MxInt8;
        case tt::tt_metal::DataType::MXINT4: return flatbuffer::DataType::MxInt4;
        case tt::tt_metal::DataType::MXINT2: return flatbuffer::DataType::MxInt2;
        case tt::tt_metal::DataType::GGUF_PQ2_0: return flatbuffer::DataType::GgufPQ2_0;
        case tt::tt_metal::DataType::GGUF_Q8_0: return flatbuffer::DataType::GgufQ8_0;
        case tt::tt_metal::DataType::GGUF_Q4_0: return flatbuffer::DataType::GgufQ4_0;
        case tt::tt_metal::DataType::GGUF_IQ4_NL: return flatbuffer::DataType::GgufIQ4_NL;
        case tt::tt_metal::DataType::GGUF_MXFP4: return flatbuffer::DataType::GgufMXFP4;
        case tt::tt_metal::DataType::GGUF_NVFP4: return flatbuffer::DataType::GgufNVFP4;
        case tt::tt_metal::DataType::GGUF_Q6_K: return flatbuffer::DataType::GgufQ6_K;
        case tt::tt_metal::DataType::GGUF_Q4_K: return flatbuffer::DataType::GgufQ4_K;
        case tt::tt_metal::DataType::GGUF_Q5_K: return flatbuffer::DataType::GgufQ5_K;
        case tt::tt_metal::DataType::GGUF_Q3_K: return flatbuffer::DataType::GgufQ3_K;
        case tt::tt_metal::DataType::GGUF_Q2_K: return flatbuffer::DataType::GgufQ2_K;
        case tt::tt_metal::DataType::GGUF_IQ4_XS: return flatbuffer::DataType::GgufIQ4_XS;
        case tt::tt_metal::DataType::GGUF_TQ2_0: return flatbuffer::DataType::GgufTQ2_0;
        case tt::tt_metal::DataType::GGUF_Q2_0: return flatbuffer::DataType::GgufQ2_0;
        case tt::tt_metal::DataType::GGUF_Q1_0: return flatbuffer::DataType::GgufQ1_0;
        case tt::tt_metal::DataType::GGUF_IQ2_XXS: return flatbuffer::DataType::GgufIQ2_XXS;
        case tt::tt_metal::DataType::GGUF_IQ1_S: return flatbuffer::DataType::GgufIQ1_S;
        case tt::tt_metal::DataType::GGUF_IQ2_S: return flatbuffer::DataType::GgufIQ2_S;
        case tt::tt_metal::DataType::GGUF_IQ3_S: return flatbuffer::DataType::GgufIQ3_S;
        case tt::tt_metal::DataType::GGUF_IQ3_XXS: return flatbuffer::DataType::GgufIQ3_XXS;
        case tt::tt_metal::DataType::GGUF_IQ2_XS: return flatbuffer::DataType::GgufIQ2_XS;
        case tt::tt_metal::DataType::GGUF_IQ1_M: return flatbuffer::DataType::GgufIQ1_M;
        case tt::tt_metal::DataType::GGUF_Q4_1: return flatbuffer::DataType::GgufQ4_1;
        case tt::tt_metal::DataType::GGUF_Q5_0: return flatbuffer::DataType::GgufQ5_0;
        case tt::tt_metal::DataType::GGUF_Q5_1: return flatbuffer::DataType::GgufQ5_1;
        case tt::tt_metal::DataType::GGUF_TQ1_0: return flatbuffer::DataType::GgufTQ1_0;
        case tt::tt_metal::DataType::GGUF_IQ2_XXS_EXPANDED: return flatbuffer::DataType::GgufIQ2_XXS_Expanded;
        case tt::tt_metal::DataType::GGUF_IQ1_S_EXPANDED: return flatbuffer::DataType::GgufIQ1_S_Expanded;
        case tt::tt_metal::DataType::GGUF_IQ2_S_EXPANDED: return flatbuffer::DataType::GgufIQ2_S_Expanded;
        case tt::tt_metal::DataType::GGUF_IQ3_S_EXPANDED: return flatbuffer::DataType::GgufIQ3_S_Expanded;
        case tt::tt_metal::DataType::GGUF_IQ3_XXS_EXPANDED: return flatbuffer::DataType::GgufIQ3_XXS_Expanded;
        case tt::tt_metal::DataType::GGUF_IQ2_XS_EXPANDED: return flatbuffer::DataType::GgufIQ2_XS_Expanded;
        case tt::tt_metal::DataType::GGUF_IQ1_M_EXPANDED: return flatbuffer::DataType::GgufIQ1_M_Expanded;
        case tt::tt_metal::DataType::GGUF_TQ1_0_EXPANDED: return flatbuffer::DataType::GgufTQ1_0_Expanded;
        case tt::tt_metal::DataType::INVALID: return flatbuffer::DataType::Invalid;
        default: break;
    }
    TT_THROW("Unsupported DataType to flatbuffer.");
}

namespace {

using ttnn::from_flatbuffer;
using ttnn::to_flatbuffer;

tt::tt_metal::BufferType from_flatbuffer(flatbuffer::BufferType type) {
    switch (type) {
        case flatbuffer::BufferType::DRAM: return tt::tt_metal::BufferType::DRAM;
        case flatbuffer::BufferType::L1: return tt::tt_metal::BufferType::L1;
        case flatbuffer::BufferType::SystemMemory: return tt::tt_metal::BufferType::SYSTEM_MEMORY;
        case flatbuffer::BufferType::L1Small: return tt::tt_metal::BufferType::L1_SMALL;
        case flatbuffer::BufferType::Trace: return tt::tt_metal::BufferType::TRACE;
    }
    TT_THROW("Unsupported BufferType from flatbuffer.");
}

tt::tt_metal::TensorMemoryLayout from_flatbuffer(flatbuffer::TensorMemoryLayout layout) {
    switch (layout) {
        case flatbuffer::TensorMemoryLayout::Interleaved: return tt::tt_metal::TensorMemoryLayout::INTERLEAVED;
        case flatbuffer::TensorMemoryLayout::HeightSharded: return tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED;
        case flatbuffer::TensorMemoryLayout::WidthSharded: return tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED;
        case flatbuffer::TensorMemoryLayout::BlockSharded: return tt::tt_metal::TensorMemoryLayout::BLOCK_SHARDED;
        case flatbuffer::TensorMemoryLayout::NdSharded: return tt::tt_metal::TensorMemoryLayout::ND_SHARDED;
    }
    TT_THROW("Unsupported TensorMemoryLayout from flatbuffer.");
}

flatbuffer::TensorMemoryLayout to_flatbuffer(tt::tt_metal::TensorMemoryLayout layout) {
    switch (layout) {
        case tt::tt_metal::TensorMemoryLayout::INTERLEAVED: return flatbuffer::TensorMemoryLayout::Interleaved;
        case tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED: return flatbuffer::TensorMemoryLayout::HeightSharded;
        case tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED: return flatbuffer::TensorMemoryLayout::WidthSharded;
        case tt::tt_metal::TensorMemoryLayout::BLOCK_SHARDED: return flatbuffer::TensorMemoryLayout::BlockSharded;
        case tt::tt_metal::TensorMemoryLayout::ND_SHARDED: return flatbuffer::TensorMemoryLayout::NdSharded;
        default: TT_THROW("Unsupported TensorMemoryLayout to flatbuffer.");
    }
}

flatbuffer::BufferType to_flatbuffer(tt::tt_metal::BufferType type) {
    switch (type) {
        case tt::tt_metal::BufferType::DRAM: return flatbuffer::BufferType::DRAM;
        case tt::tt_metal::BufferType::L1: return flatbuffer::BufferType::L1;
        case tt::tt_metal::BufferType::SYSTEM_MEMORY: return flatbuffer::BufferType::SystemMemory;
        case tt::tt_metal::BufferType::L1_SMALL: return flatbuffer::BufferType::L1Small;
        case tt::tt_metal::BufferType::TRACE: return flatbuffer::BufferType::Trace;
    }
    TT_THROW("Unsupported BufferType to flatbuffer.");
}

tt::tt_metal::ShardOrientation from_flatbuffer(flatbuffer::ShardOrientation orientation) {
    switch (orientation) {
        case flatbuffer::ShardOrientation::RowMajor: return tt::tt_metal::ShardOrientation::ROW_MAJOR;
        case flatbuffer::ShardOrientation::ColMajor: return tt::tt_metal::ShardOrientation::COL_MAJOR;
    }
    TT_THROW("Unsupported ShardOrientation from flatbuffer.");
}

flatbuffer::ShardOrientation to_flatbuffer(tt::tt_metal::ShardOrientation orientation) {
    switch (orientation) {
        case tt::tt_metal::ShardOrientation::ROW_MAJOR: return flatbuffer::ShardOrientation::RowMajor;
        case tt::tt_metal::ShardOrientation::COL_MAJOR: return flatbuffer::ShardOrientation::ColMajor;
    }
    TT_THROW("Unsupported ShardOrientation to flatbuffer.");
}

flatbuffer::ShardDistributionStrategy to_flatbuffer(tt::tt_metal::ShardDistributionStrategy strategy) {
    switch (strategy) {
        case tt::tt_metal::ShardDistributionStrategy::ROUND_ROBIN_1D:
            return flatbuffer::ShardDistributionStrategy::ROUND_ROBIN_1D;
        case tt::tt_metal::ShardDistributionStrategy::GRID_2D: return flatbuffer::ShardDistributionStrategy::GRID_2D;
        case tt::tt_metal::ShardDistributionStrategy::CONTIGUOUS_1D:
            return flatbuffer::ShardDistributionStrategy::CONTIGUOUS_1D;
    }
    TT_THROW("Unsupported ShardDistributionStrategy to flatbuffer.");
}

tt::tt_metal::ShardDistributionStrategy from_flatbuffer(flatbuffer::ShardDistributionStrategy strategy) {
    switch (strategy) {
        case flatbuffer::ShardDistributionStrategy::ROUND_ROBIN_1D:
            return tt::tt_metal::ShardDistributionStrategy::ROUND_ROBIN_1D;
        case flatbuffer::ShardDistributionStrategy::GRID_2D: return tt::tt_metal::ShardDistributionStrategy::GRID_2D;
        case flatbuffer::ShardDistributionStrategy::CONTIGUOUS_1D:
            return tt::tt_metal::ShardDistributionStrategy::CONTIGUOUS_1D;
    }
    TT_THROW("Unsupported ShardDistributionStrategy from flatbuffer.");
}

tt::tt_metal::ShardSpec from_flatbuffer(const flatbuffer::ShardSpec* spec) {
    tt::tt_metal::CoreRangeSet grid = from_flatbuffer(spec->grid());
    std::array<uint32_t, 2> shape = {spec->shape_h(), spec->shape_w()};
    tt::tt_metal::ShardOrientation orientation = from_flatbuffer(spec->orientation());
    return tt::tt_metal::ShardSpec(grid, shape, orientation);
}

flatbuffers::Offset<flatbuffer::ShardSpec> to_flatbuffer(
    const tt::tt_metal::ShardSpec& spec, flatbuffers::FlatBufferBuilder& builder) {
    flatbuffers::Offset<flatbuffer::ShardShape> physical_shard_shape = 0;
    return flatbuffer::CreateShardSpec(
        builder,
        to_flatbuffer(builder, spec.grid),
        spec.shape[0],
        spec.shape[1],
        to_flatbuffer(spec.orientation),
        flatbuffer::ShardModeDeprecated::Physical,
        physical_shard_shape);
}

flatbuffers::Offset<flatbuffer::NdShardSpec> to_flatbuffer(
    const tt::tt_metal::NdShardSpec& spec, flatbuffers::FlatBufferBuilder& builder) {
    auto flat_shape = builder.CreateVector(spec.shard_shape.view().data(), spec.shard_shape.rank());
    return flatbuffer::CreateNdShardSpec(
        builder,
        flat_shape,
        to_flatbuffer(builder, spec.grid),
        to_flatbuffer(spec.orientation),
        to_flatbuffer(spec.shard_distribution_strategy));
}

tt::tt_metal::NdShardSpec from_flatbuffer(const flatbuffer::NdShardSpec* spec) {
    return tt::tt_metal::NdShardSpec(
        Shape(ttsl::SmallVector<uint32_t>(spec->shard_shape()->cbegin(), spec->shard_shape()->cend())),
        from_flatbuffer(spec->grid()),
        from_flatbuffer(spec->orientation()),
        from_flatbuffer(spec->shard_distribution_strategy()));
}

tt::tt_metal::TensorLayout from_flatbuffer(const flatbuffer::TensorLayout* layout) {
    tt::tt_metal::PageConfig page_config = [&] {
        switch (layout->page_config_type()) {
            case flatbuffer::PageConfig::row_major: return tt::tt_metal::PageConfig(tt::tt_metal::Layout::ROW_MAJOR);
            case flatbuffer::PageConfig::tile: {
                const auto* tile_page_config = layout->page_config_as_tile();
                const auto* flat_tile = tile_page_config->tile();
                const std::array tile_shape{flat_tile->tile_shape_h(), flat_tile->tile_shape_w()};
                if (flat_tile->face_shape_h() == 0 && flat_tile->face_shape_w() == 0) {
                    return tt::tt_metal::PageConfig(
                        tt::tt_metal::Layout::TILE, tt::tt_metal::Tile(tile_shape, flat_tile->transpose_tile()));
                }
                return tt::tt_metal::PageConfig(
                    tt::tt_metal::Layout::TILE,
                    tt::tt_metal::Tile(
                        tile_shape,
                        std::array{flat_tile->face_shape_h(), flat_tile->face_shape_w()},
                        flat_tile->transpose_tile()));
            }
            default: TT_THROW("Unsupported PageConfig type from flatbuffer.");
        }
    }();

    return tt::tt_metal::restore_tensor_layout_from_serialized(
        from_flatbuffer(layout->data_type()),
        page_config,
        ttnn::from_flatbuffer(layout->memory_config()),
        tt::tt_metal::Alignment(
            ttsl::SmallVector<uint32_t>(layout->alignment()->cbegin(), layout->alignment()->cend())));
}

flatbuffers::Offset<flatbuffer::TensorLayout> to_flatbuffer(
    const tt::tt_metal::TensorLayout& layout, flatbuffers::FlatBufferBuilder& builder) {
    const auto& alignment = layout.get_alignment();
    auto flat_alignment = builder.CreateVector(alignment.view().data(), alignment.size());
    auto page_config = layout.get_page_config();
    if (page_config.get_layout() == tt::tt_metal::Layout::TILE) {
        auto tile = page_config.get_tile();
        auto flat_tile = flatbuffer::CreateTile(
            builder,
            tile.get_height(),
            tile.get_width(),
            tile.get_transpose_of_faces(),
            tile.get_face_shape()[0],
            tile.get_face_shape()[1]);
        return flatbuffer::CreateTensorLayout(
            builder,
            to_flatbuffer(layout.get_data_type()),
            flatbuffer::PageConfig::tile,
            flatbuffer::CreateTilePageConfig(builder, flat_tile).Union(),
            ttnn::to_flatbuffer(layout.get_memory_config(), builder),
            flat_alignment);
    }
    if (page_config.get_layout() == tt::tt_metal::Layout::ROW_MAJOR) {
        return flatbuffer::CreateTensorLayout(
            builder,
            to_flatbuffer(layout.get_data_type()),
            flatbuffer::PageConfig::row_major,
            flatbuffer::CreateRowMajorPageConfig(builder).Union(),
            ttnn::to_flatbuffer(layout.get_memory_config(), builder),
            flat_alignment);
    }
    TT_THROW("Unsupported PageConfig type to flatbuffer.");
}

}  // namespace

flatbuffers::Offset<flatbuffer::MemoryConfig> to_flatbuffer(
    const tt::tt_metal::MemoryConfig& config, flatbuffers::FlatBufferBuilder& builder) {
    flatbuffers::Offset<flatbuffer::ShardSpec> shard_spec = 0;
    flatbuffers::Offset<flatbuffer::NdShardSpec> nd_shard_spec = 0;
    if (config.shard_spec().has_value()) {
        shard_spec = to_flatbuffer(*config.shard_spec(), builder);
    }
    if (config.nd_shard_spec().has_value()) {
        nd_shard_spec = to_flatbuffer(*config.nd_shard_spec(), builder);
    }
    return flatbuffer::CreateMemoryConfig(
        builder,
        to_flatbuffer(config.memory_layout()),
        to_flatbuffer(config.buffer_type()),
        shard_spec,
        nd_shard_spec,
        config.created_with_nd_shard_spec(),
        tt::tt_metal::experimental::per_core_allocation::is_per_core_allocation(config),
        tt::tt_metal::experimental::range_lockstep_allocation::is_range_lockstep_allocation(config));
}

tt::tt_metal::MemoryConfig from_flatbuffer(const flatbuffer::MemoryConfig* config) {
    std::optional<tt::tt_metal::ShardSpec> shard_spec;
    std::optional<tt::tt_metal::NdShardSpec> nd_shard_spec;
    if (config->shard_spec()) {
        shard_spec = from_flatbuffer(config->shard_spec());
    }
    if (config->nd_shard_spec()) {
        nd_shard_spec = from_flatbuffer(config->nd_shard_spec());
    }
    return tt::tt_metal::create_memory_config_with_prepopulated_shard_specs({
        .memory_layout = from_flatbuffer(config->memory_layout()),
        .buffer_type = from_flatbuffer(config->buffer_type()),
        .shard_spec = shard_spec,
        .nd_shard_spec = nd_shard_spec,
        .created_with_nd_shard_spec = config->created_with_nd_shard_spec(),
        .per_core_allocation = config->per_core_allocation(),
        .range_lockstep_allocation = config->range_lockstep_allocation(),
    });
}

flatbuffers::Offset<flatbuffer::TensorSpec> to_flatbuffer(
    const tt::tt_metal::TensorSpec& spec, flatbuffers::FlatBufferBuilder& builder) {
    const auto& shape = spec.logical_shape();
    auto flat_shape = builder.CreateVector(shape.view().data(), shape.rank());
    return flatbuffer::CreateTensorSpec(builder, flat_shape, to_flatbuffer(spec.tensor_layout(), builder));
}

tt::tt_metal::TensorSpec from_flatbuffer(const flatbuffer::TensorSpec* spec) {
    return tt::tt_metal::TensorSpec(
        Shape(ttsl::SmallVector<uint32_t>(spec->shape()->cbegin(), spec->shape()->cend())),
        from_flatbuffer(spec->tensor_layout()));
}

}  // namespace ttnn

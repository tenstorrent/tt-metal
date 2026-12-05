// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt-metalium/experimental/per_core_allocation/memory_config.hpp>
#include <tt-metalium/experimental/range_lockstep_allocation/memory_config.hpp>
#include <tt-metalium/memory/tensor/spec/memory_config/memory_config.hpp>
#include <tt-metalium/experimental/tensor_serialization_support.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt_stl/assert.hpp>
#include <tt_stl/fmt.hpp>

#include "layout/page_config_impl.hpp"
#include "layout/tensor_layout_impl.hpp"
#include <tt-metalium/experimental/tensor_layout_apis_with_custom_alignment.hpp>

namespace tt::tt_metal {

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

std::optional<std::string> get_shape_fits_shard_grid_error(
    const TensorLayout& tensor_layout, const Shape& logical_shape) {
    const auto& memory_config = tensor_layout.get_memory_config();
    if (!memory_config.is_sharded()) {
        return std::nullopt;
    }
    if (memory_config.created_with_nd_shard_spec() && memory_config.nd_shard_spec().has_value()) {
        const auto& nd_shard_shape = memory_config.nd_shard_spec()->shard_shape;
        for (size_t i = 0; i < nd_shard_shape.rank(); i++) {
            if (nd_shard_shape[i] == 0) {
                return fmt::format("ND shard shape must be greater than 0 in every dim, got {}", nd_shard_shape);
            }
        }
    }
    if (!memory_config.shard_spec().has_value()) {
        return std::nullopt;
    }
    // A 2D spec derived from an ND spec can describe another shape, when the config is reused. ND sharding fits any
    // shape, and TensorSpec::populate_sharding_specs() derives the 2D spec again for this one.
    if (memory_config.created_with_nd_shard_spec()) {
        return std::nullopt;
    }

    // Sharding checks use physical shape and physical shard shape
    // TODO: Review and port to use logical shapes
    const auto physical_shape = tensor_layout.impl().compute_physical_shape(logical_shape);
    const auto physical_height = physical_shape.height();
    const auto physical_width = physical_shape.width();

    const auto physical_shard_shape = tensor_layout.impl().get_physical_shard_shape();
    const auto physical_shard_height = physical_shard_shape.height();
    const auto physical_shard_width = physical_shard_shape.width();
    const bool divides_by_height = memory_config.memory_layout() != TensorMemoryLayout::WIDTH_SHARDED;
    const bool divides_by_width = memory_config.memory_layout() != TensorMemoryLayout::HEIGHT_SHARDED;
    if ((divides_by_height && physical_shard_height == 0) || (divides_by_width && physical_shard_width == 0)) {
        return fmt::format(
            "Shard shape must be greater than 0 in each sharded dim, got [{}, {}]",
            physical_shard_height,
            physical_shard_width);
    }

    const auto& shard_spec = memory_config.shard_spec().value();
    uint32_t num_cores = shard_spec.num_cores();

    if (memory_config.memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED) {
        if (physical_width != physical_shard_width) {
            return fmt::format(
                "Shard width {} must match physical width {} for height sharded", physical_shard_width, physical_width);
        }
        uint32_t num_shards = div_up(physical_height, physical_shard_height);
        if (num_shards > num_cores) {
            return fmt::format(
                "Number of shards along height {} must not exceed number of cores {}", num_shards, num_cores);
        }
    } else if (memory_config.memory_layout() == TensorMemoryLayout::WIDTH_SHARDED) {
        if (physical_height != physical_shard_height) {
            return fmt::format(
                "Shard height {} must match physical height {} for width sharded",
                physical_shard_height,
                physical_height);
        }
        uint32_t num_shards = div_up(physical_width, physical_shard_width);
        if (num_shards > num_cores) {
            return fmt::format(
                "Number of shards along width {} must not exceed number of cores {}", num_shards, num_cores);
        }
    } else if (memory_config.memory_layout() == TensorMemoryLayout::BLOCK_SHARDED) {
        if (shard_spec.grid.ranges().size() != 1) {
            return std::string("Shard grid must be one full rectangular grid for block sharded!");
        }
        uint32_t num_shards_along_height = div_up(physical_height, physical_shard_height);
        uint32_t num_shards_along_width = div_up(physical_width, physical_shard_width);

        const CoreCoord shard_grid = shard_spec.grid.bounding_box().grid_size();
        if (shard_spec.orientation == ShardOrientation::ROW_MAJOR) {
            if (num_shards_along_height > shard_grid.y) {
                return fmt::format(
                    "Number of shards along height {} must not exceed number of rows {} for row major orientation!",
                    num_shards_along_height,
                    shard_grid.y);
            }
            if (num_shards_along_width > shard_grid.x) {
                return fmt::format(
                    "Number of shards along width {} must not exceed number of columns {} for row major orientation!",
                    num_shards_along_width,
                    shard_grid.x);
            }
        } else {
            if (num_shards_along_height > shard_grid.x) {
                return fmt::format(
                    "Number of shards along height {} must not exceed number of columns {} for column major "
                    "orientation!",
                    num_shards_along_height,
                    shard_grid.x);
            }
            if (num_shards_along_width > shard_grid.y) {
                return fmt::format(
                    "Number of shards along width {} must not exceed number of rows {} for column major orientation!",
                    num_shards_along_width,
                    shard_grid.y);
            }
        }
    }
    return std::nullopt;
}

void validate_dtype_and_layout(DataType dtype, Layout layout) {
    auto supported_dtype = [&dtype]() {
        TT_FATAL(
            (dtype == DataType::UINT32 || dtype == DataType::INT32 || dtype == DataType::FLOAT32 ||
             dtype == DataType::UINT8 || dtype == DataType::INT8 || dtype == DataType::UINT16 ||
             dtype == DataType::BFLOAT16 || dtype == DataType::BFLOAT8_B || dtype == DataType::BFLOAT4_B ||
             dtype == DataType::FP8_E4M3 || is_mx(dtype)),
            "Only UINT32, INT32, FLOAT32, UINT16, UINT8, INT8, BFLOAT16, BFLOAT8_B, BFLOAT4_B, FP8_E4M3, or MX dtypes "
            "are supported on device!");
    };
    auto supported_layout = [&dtype, &layout]() {
        switch (dtype) {
            case DataType::UINT32:
            case DataType::INT32:
            case DataType::FLOAT32:
            case DataType::UINT8:
            case DataType::INT8:
            case DataType::UINT16:
            case DataType::BFLOAT16: break;
            case DataType::BFLOAT8_B:
            case DataType::BFLOAT4_B:
                TT_FATAL(layout == Layout::TILE, "Only TILE layout is supported for BFLOAT8_B dtype!");
                break;
            case DataType::MXFP8_E4M3:
            case DataType::MXFP8_E5M2:
            case DataType::MXFP6_E2M3:
            case DataType::MXFP6_E3M2:
            case DataType::MXFP4:
            case DataType::MXINT8:
            case DataType::MXINT4:
            case DataType::MXINT2:
                // Arch validation (MX is Quasar only) happens when the tensor is placed on a device.
                TT_FATAL(layout == Layout::TILE, "Only TILE layout is supported for {} dtype!", dtype);
                break;
            case DataType::FP8_E4M3:
                // Arch validation is each producer op's responsibility (e.g., the combine op
                // validator at ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/combine/
                // device/combine_device_operation.cpp); this dtype/layout validator has no
                // MeshDevice handle and so stays arch-agnostic.
                // Layout note: ROW_MAJOR-only here because FP8_E4M3 is currently produced
                // exclusively as the row-major output of the DeepSeek V3 Prefill combine op
                // (ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/combine).
                TT_FATAL(layout == Layout::ROW_MAJOR, "Only ROW_MAJOR layout is supported for FP8_E4M3 dtype!");
                break;
            default:
                TT_FATAL(
                    false,
                    "Only UINT32, INT32, FLOAT32, UINT16, UINT8, INT8, BFLOAT16, BFLOAT8_B, BFLOAT4_B, or FP8_E4M3 "
                    "dtypes are "
                    "supported on device!");
                break;
        }
    };
    supported_dtype();
    supported_layout();
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

bool can_shape_fits_shard_grid(const TensorLayout& tensor_layout, const Shape& logical_shape) {
    return !CMAKE_UNIQUE_NAMESPACE::get_shape_fits_shard_grid_error(tensor_layout, logical_shape).has_value();
}

TensorSpec::TensorSpec(tt::tt_metal::Shape logical_shape, TensorLayout tensor_layout) :
    logical_shape_(std::move(logical_shape)),
    tensor_layout_(std::move(tensor_layout)),
    cached_padded_shape_(tensor_layout_.impl().compute_padded_shape(logical_shape_)),
    cached_logical_2d_shape_(tensor_layout_.impl().compute_logical_2d_shape(logical_shape_)),
    cached_physical_shape_(tensor_layout_.impl().compute_physical_shape(logical_shape_)) {
    auto shard_grid_fit_error = CMAKE_UNIQUE_NAMESPACE::get_shape_fits_shard_grid_error(tensor_layout_, logical_shape_);
    TT_FATAL(!shard_grid_fit_error.has_value(), "{}", shard_grid_fit_error);
    CMAKE_UNIQUE_NAMESPACE::validate_dtype_and_layout(data_type(), layout());
    populate_sharding_specs();
}

Strides TensorSpec::compute_strides() const { return tensor_layout_.impl().compute_strides(logical_shape_); }

BufferShardingArgs TensorSpec::compute_buffer_sharding_args() const {
    return tensor_layout_.impl().compute_buffer_sharding_args(logical_shape_);
}

size_t TensorSpec::compute_packed_buffer_size_bytes() const {
    return tensor_layout_.impl().compute_packed_buffer_size_bytes(logical_shape_);
}

size_t TensorSpec::compute_page_size_bytes() const {
    return tensor_layout_.impl().compute_page_size_bytes(logical_shape_);
}

size_t TensorSpec::compute_consumed_memory_bytes_per_bank(size_t page_alignment, size_t num_banks) const {
    return tensor_layout_.impl().compute_consumed_memory_bytes_per_bank(logical_shape_, page_alignment, num_banks);
}

TensorSpec TensorSpec::sharded_across_dims(
    ttsl::Span<const int32_t> dims, CoreRangeSet grid, ShardOrientation orientation) const {
    Shape shard_shape = padded_shape();
    for (auto dim : dims) {
        // Shape::operator[] accepts indices down to -4 for every rank by design (negative indexing
        // reaches the internal padding), so a dim below -rank used to be a silent no-op here.
        TT_FATAL(
            dim >= -static_cast<int32_t>(shard_shape.rank()) && dim < static_cast<int32_t>(shard_shape.rank()),
            "sharded_across_dims dimension {} is out of range for a tensor of rank {}",
            dim,
            shard_shape.rank());
        shard_shape[dim] = 1;
    }
    NdShardSpec shard_spec(std::move(shard_shape), std::move(grid), orientation);
    return sharded(std::move(shard_spec), ShardShapeAlignment::RECOMMENDED);
}

TensorSpec TensorSpec::sharded_across_dims_except(
    ttsl::Span<const int32_t> dims, CoreRangeSet grid, ShardOrientation orientation) const {
    const auto& padded_shape = this->padded_shape();
    Shape shard_shape = Shape().to_rank(padded_shape.rank());
    for (auto dim : dims) {
        // Same padding-index pitfall as sharded_across_dims: an out-of-range negative dim would
        // write the padding and leave the dimension sharded instead of excepted.
        TT_FATAL(
            dim >= -static_cast<int32_t>(shard_shape.rank()) && dim < static_cast<int32_t>(shard_shape.rank()),
            "sharded_across_dims_except dimension {} is out of range for a tensor of rank {}",
            dim,
            shard_shape.rank());
        shard_shape[dim] = padded_shape[dim];
    }
    auto shard_spec = NdShardSpec(std::move(shard_shape), std::move(grid), orientation);
    return sharded(std::move(shard_spec), ShardShapeAlignment::RECOMMENDED);
}

TensorSpec TensorSpec::height_sharded(CoreRangeSet grid, ShardOrientation orientation) const {
    auto num_cores = grid.num_cores();
    auto shard_height = div_up(physical_shape().height(), num_cores);
    NdShardSpec shard_spec(
        Shape({static_cast<uint32_t>(shard_height), static_cast<uint32_t>(physical_shape().width())}),
        std::move(grid),
        orientation);
    return sharded(std::move(shard_spec), ShardShapeAlignment::REQUIRED);
}

TensorSpec TensorSpec::width_sharded(CoreRangeSet grid, ShardOrientation orientation) const {
    auto num_cores = grid.num_cores();
    auto shard_width = div_up(physical_shape().width(), num_cores);
    NdShardSpec shard_spec(
        Shape({static_cast<uint32_t>(physical_shape().height()), static_cast<uint32_t>(shard_width)}),
        std::move(grid),
        orientation);
    return sharded(std::move(shard_spec), ShardShapeAlignment::REQUIRED);
}

TensorSpec TensorSpec::block_sharded(CoreRange grid, ShardOrientation orientation) const {
    auto grid_size = grid.grid_size();
    auto shard_height =
        div_up(physical_shape().height(), orientation == ShardOrientation::ROW_MAJOR ? grid_size.y : grid_size.x);
    auto shard_width =
        div_up(physical_shape().width(), orientation == ShardOrientation::ROW_MAJOR ? grid_size.x : grid_size.y);
    NdShardSpec shard_spec(
        Shape({static_cast<uint32_t>(shard_height), static_cast<uint32_t>(shard_width)}),
        grid,
        orientation,
        ShardDistributionStrategy::GRID_2D);
    return sharded(std::move(shard_spec), ShardShapeAlignment::RECOMMENDED);
}

TensorSpec TensorSpec::sharded(NdShardSpec nd_shard_spec, ShardShapeAlignment shard_alignment) const {
    if (shard_alignment != ShardShapeAlignment::NONE) {
        auto alignment = shard_alignment == ShardShapeAlignment::REQUIRED
                             ? get_required_shard_shape_alignment(page_config())
                             : page_config().get_recommended_shard_shape_alignment(data_type());
        auto& shard_shape = nd_shard_spec.shard_shape;
        for (int dim = 1; dim <= alignment.size(); dim++) {
            shard_shape[-dim] = round_up(shard_shape[-dim], alignment[-dim]);
        }
    }
    TensorLayout new_layout(
        data_type(), page_config(), MemoryConfig(memory_config().buffer_type(), std::move(nd_shard_spec)));
    return TensorSpec(logical_shape(), std::move(new_layout));
}

TensorSpec TensorSpec::sharded(
    Shape shard_shape,
    CoreRangeSet grid,
    ShardShapeAlignment shard_alignment,
    ShardOrientation orientation,
    ShardDistributionStrategy shard_distribution_strategy) const {
    return sharded(
        NdShardSpec(std::move(shard_shape), std::move(grid), orientation, shard_distribution_strategy),
        shard_alignment);
}

void TensorSpec::populate_sharding_specs() {
    if (memory_config().created_with_nd_shard_spec()) {
        auto upd_mem_config = populate_legacy_shard_spec_from_nd();
        if (!upd_mem_config.has_value() && memory_config().shard_spec().has_value()) {
            // Drop the 2D spec derived for another shape when the config is reused: there is none for this shape, and
            // keeping it would describe a layout the buffer doesn't have.
            const auto& mem_config = memory_config();
            upd_mem_config = create_memory_config_with_prepopulated_shard_specs({
                .memory_layout = TensorMemoryLayout::ND_SHARDED,
                .buffer_type = mem_config.buffer_type(),
                .shard_spec = std::nullopt,
                .nd_shard_spec = mem_config.nd_shard_spec(),
                .created_with_nd_shard_spec = true,
                .per_core_allocation = experimental::per_core_allocation::is_per_core_allocation(mem_config),
                .range_lockstep_allocation =
                    experimental::range_lockstep_allocation::is_range_lockstep_allocation(mem_config),
            });
        }
        if (upd_mem_config.has_value()) {
            tensor_layout_ = experimental::tensor_layout_with_custom_alignment(
                tensor_layout_.get_data_type(),
                tensor_layout_.get_page_config(),
                *upd_mem_config,
                tensor_layout_.get_alignment());
        }
    } else if (memory_config().shard_spec()) {
        tensor_layout_ = experimental::tensor_layout_with_custom_alignment(
            tensor_layout_.get_data_type(),
            tensor_layout_.get_page_config(),
            populate_nd_shard_spec_from_legacy(),
            tensor_layout_.get_alignment());
    }
}

MemoryConfig TensorSpec::populate_nd_shard_spec_from_legacy() const {
    const auto& mem_config = memory_config();
    auto mem_layout = mem_config.memory_layout();
    const auto& shard_spec = mem_config.shard_spec().value();

    NdShardSpec nd_shard_spec{
        .shard_shape = Shape({shard_spec.shape[0], shard_spec.shape[1]}),
        .grid = shard_spec.grid,
        .orientation = shard_spec.orientation,
    };
    if (padded_shape().rank() == 1) {
        TT_FATAL(shard_spec.shape[0] == 1, "Shard shape must be 1D for 1D tensor!");
        nd_shard_spec.shard_shape = Shape({shard_spec.shape[1]});
    }

    // For block sharding, we need to use 2D grid distribution to ensure the same distribution of shards
    if (mem_layout == TensorMemoryLayout::BLOCK_SHARDED) {
        nd_shard_spec.shard_distribution_strategy = ShardDistributionStrategy::GRID_2D;
    }

    return create_memory_config_with_prepopulated_shard_specs({
        .memory_layout = mem_config.memory_layout(),
        .buffer_type = mem_config.buffer_type(),
        .shard_spec = mem_config.shard_spec(),
        .nd_shard_spec = std::move(nd_shard_spec),
        .created_with_nd_shard_spec = mem_config.created_with_nd_shard_spec(),
        .per_core_allocation = experimental::per_core_allocation::is_per_core_allocation(mem_config),
        .range_lockstep_allocation = experimental::range_lockstep_allocation::is_range_lockstep_allocation(mem_config),
    });
}

std::optional<MemoryConfig> TensorSpec::populate_legacy_shard_spec_from_nd() const {
    const auto& mem_config = memory_config();
    const auto& nd_shard_spec = mem_config.nd_shard_spec().value();
    const auto& nd_shard_shape = nd_shard_spec.shard_shape;

    // CONTIGUOUS_1D has no legacy equivalent: its shard->bank placement (adjacent shards packed onto the same bank)
    // is not expressible as any legacy WIDTH/HEIGHT/BLOCK_SHARDED layout. Don't fabricate a (garbled) legacy spec --
    // leave the tensor ND-sharding-only.
    if (nd_shard_spec.shard_distribution_strategy == ShardDistributionStrategy::CONTIGUOUS_1D) {
        return std::nullopt;
    }

    // Trying to flatten ND shard shape into 2D
    std::array<uint32_t, 2> shard_shape = {1, nd_shard_shape[-1]};
    size_t cur_tensor_volume = padded_shape()[-1];
    for (int dim = -2; dim >= -static_cast<int>(nd_shard_shape.rank()); dim--) {
        auto tensor_size = padded_shape()[dim];
        auto shard_size = nd_shard_shape[dim];
        cur_tensor_volume *= tensor_size;
        shard_shape[0] *= shard_size;

        // Folding dimensions if shard shape is identical to tensor shape
        if (tensor_size == shard_size) {
            continue;
        }

        // All folding is now complete, determining if the calculated shard spec matches the original one

        // For conversion to be possible, this dimension must be the highest non-1 dimension in the shard shape
        if (nd_shard_shape.volume() != shard_shape[0] * shard_shape[1]) {
            return std::nullopt;
        }

        // We can perform the conversion in one of 3 cases:
        // 1. The current tensor dimension is divisible by the shard dimension
        // 2. This is the last dimension of the shard shape (not even 1s are allowed)
        // 3. All higher tensor dimensions are also 1s
        bool is_last_dim = dim == -static_cast<int>(nd_shard_shape.rank());
        bool is_divisible = tensor_size % shard_size == 0;
        bool all_next_tensor_dims_are_ones = padded_shape().volume() == cur_tensor_volume;
        if (is_last_dim || is_divisible || all_next_tensor_dims_are_ones) {
            break;
        }

        return std::nullopt;
    }

    // A ROW_MAJOR 2D shard must be as wide as a multiple of the width alignment, which can exceed an ND shard's width:
    // a custom alignment of 32 with a 48-wide shard gives lcm 96. Keep such a tensor ND-sharded.
    if (layout() == Layout::ROW_MAJOR && shard_shape[1] % tensor_layout_.get_alignment()[-1] != 0) {
        return std::nullopt;
    }

    ShardSpec shard_spec(nd_shard_spec.grid, shard_shape, nd_shard_spec.orientation);

    // Check that the number of shards fits onto the cores
    size_t num_shards_along_height = div_up(physical_shape().height(), shard_spec.shape[0]);
    size_t num_shards_along_width = div_up(physical_shape().width(), shard_spec.shape[1]);
    size_t total_num_shards = num_shards_along_height * num_shards_along_width;
    if (total_num_shards > shard_spec.grid.num_cores()) {
        return std::nullopt;
    }

    TensorMemoryLayout shard_kind = TensorMemoryLayout::BLOCK_SHARDED;
    if (nd_shard_spec.shard_distribution_strategy == ShardDistributionStrategy::ROUND_ROBIN_1D) {
        if (padded_shape()[-1] > 0 && shard_spec.shape[0] == padded_shape().volume() / padded_shape()[-1]) {
            shard_kind = TensorMemoryLayout::WIDTH_SHARDED;
        } else if (shard_spec.shape[1] == padded_shape()[-1]) {
            shard_kind = TensorMemoryLayout::HEIGHT_SHARDED;
        }
    }

    if (shard_kind != TensorMemoryLayout::BLOCK_SHARDED) {
        return create_memory_config_with_prepopulated_shard_specs({
            .memory_layout = shard_kind,
            .buffer_type = mem_config.buffer_type(),
            .shard_spec = std::move(shard_spec),
            .nd_shard_spec = mem_config.nd_shard_spec(),
            .created_with_nd_shard_spec = mem_config.created_with_nd_shard_spec(),
            .per_core_allocation = experimental::per_core_allocation::is_per_core_allocation(mem_config),
            .range_lockstep_allocation =
                experimental::range_lockstep_allocation::is_range_lockstep_allocation(mem_config),
        });
    }

    // Block sharding requires a contiguous grid of cores
    if (shard_spec.grid.ranges().size() != 1) {
        return std::nullopt;
    }

    // Block sharding places a row of shards along the grid's x axis for ROW_MAJOR, and along its y axis for COL_MAJOR
    CoreCoord shard_grid = shard_spec.grid.ranges()[0].grid_size();
    const bool row_major = shard_spec.orientation == ShardOrientation::ROW_MAJOR;
    const size_t grid_size_along_width = row_major ? shard_grid.x : shard_grid.y;
    const size_t grid_size_along_height = row_major ? shard_grid.y : shard_grid.x;

    // If 1D distribution is used, we need the number of shards along width to match the grid size along it to
    // guarantee the same distribution of shards
    if (nd_shard_spec.shard_distribution_strategy == ShardDistributionStrategy::ROUND_ROBIN_1D &&
        num_shards_along_width != grid_size_along_width) {
        return std::nullopt;
    }

    // To match the shard distribution, the number of shards along width and height must fit into the grid
    if (num_shards_along_width > grid_size_along_width || num_shards_along_height > grid_size_along_height) {
        return std::nullopt;
    }

    return create_memory_config_with_prepopulated_shard_specs({
        .memory_layout = TensorMemoryLayout::BLOCK_SHARDED,
        .buffer_type = mem_config.buffer_type(),
        .shard_spec = std::move(shard_spec),
        .nd_shard_spec = mem_config.nd_shard_spec(),
        .created_with_nd_shard_spec = mem_config.created_with_nd_shard_spec(),
        .per_core_allocation = experimental::per_core_allocation::is_per_core_allocation(mem_config),
        .range_lockstep_allocation = experimental::range_lockstep_allocation::is_range_lockstep_allocation(mem_config),
    });
}

}  // namespace tt::tt_metal

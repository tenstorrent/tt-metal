// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC.
//
// SPDX-License-Identifier: Apache-2.0

#include "all_gather_for_matmul_device_operation.hpp"

#include <tt-metalium/data_formats/tile_constants.hpp>
#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

using namespace tt::tt_metal;
using namespace tt::constants;

namespace ttnn::prim {

bool all_gather_for_matmul_row_tiles(const Tensor& input_tensor) {
    return input_tensor.layout() == Layout::TILE && input_tensor.tensor_spec().tile().get_tile_shape()[0] < TILE_HEIGHT;
}

namespace {

tt::tt_metal::TensorSpec make_output_spec(
    const Tensor& input_tensor, const tt::tt_metal::CoreRangeSet& output_core_range_set, uint32_t num_groups) {
    if (all_gather_for_matmul_row_tiles(input_tensor)) {
        // Row tiles (h x 32, h < 32) pass through untouched: the replica is the input's own tiles, so its
        // shard is [padded rows, K] in the input's tile and dtype (padding rows are replicated too).
        const auto& padded_shape = input_tensor.padded_shape();
        const uint32_t width = padded_shape[-1];
        const uint32_t rows = padded_shape.volume() / width;
        auto output_shape = input_tensor.logical_shape();
        for (int dim = 0; dim < static_cast<int>(output_shape.rank()) - 2; ++dim) {
            output_shape[dim] = 1;
        }
        output_shape[-2] = rows * output_core_range_set.num_cores();
        ShardSpec shard{output_core_range_set, {rows, width}, ShardOrientation::ROW_MAJOR};
        if (num_groups > 1) {
            // A row block [rows, groups * Kg] in (rows, 32) tiles is groups runs of Kg / 32 tiles: tile row g of a
            // [groups * rows, Kg] tensor (batched matmul_decode's replicated A).
            const uint32_t group_width = width / num_groups;
            output_shape = ttnn::Shape({1, num_groups, rows * output_core_range_set.num_cores(), group_width});
            shard = ShardSpec{output_core_range_set, {num_groups * rows, group_width}, ShardOrientation::ROW_MAJOR};
        }
        return tt::tt_metal::TensorSpec(
            output_shape,
            TensorLayout(
                input_tensor.dtype(),
                PageConfig(Layout::TILE, input_tensor.tensor_spec().tile()),
                MemoryConfig{TensorMemoryLayout::HEIGHT_SHARDED, BufferType::L1, shard}));
    }
    const auto& logical_shape = input_tensor.logical_shape();
    const uint32_t logical_width = logical_shape[-1];
    // M covers every logical row, including rows spread over leading dims.
    const uint32_t logical_rows = logical_shape.volume() / logical_width;
    const uint32_t num_output_cores = output_core_range_set.num_cores();
    const DataType output_dtype =
        input_tensor.dtype() == DataType::BFLOAT8_B ? DataType::BFLOAT16 : input_tensor.dtype();

    // Replicas are stacked core-major along dim -2, so leading dims collapse to 1.
    auto output_logical_shape = logical_shape;
    for (int dim = 0; dim < static_cast<int>(output_logical_shape.rank()) - 2; ++dim) {
        output_logical_shape[dim] = 1;
    }
    output_logical_shape[-2] = logical_rows * num_output_cores;

    const ShardSpec output_shard_spec{
        output_core_range_set, {logical_rows, logical_width}, ShardOrientation::ROW_MAJOR};
    const MemoryConfig output_memory_config{TensorMemoryLayout::HEIGHT_SHARDED, BufferType::L1, output_shard_spec};

    return tt::tt_metal::TensorSpec(
        output_logical_shape, TensorLayout(output_dtype, PageConfig(Layout::ROW_MAJOR), output_memory_config));
}

}  // namespace

void AllGatherForMatmulDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input;

    TT_FATAL(input_tensor.storage_type() == StorageType::DEVICE, "Input must be on device");
    TT_FATAL(input_tensor.buffer() != nullptr, "Input must be allocated on device");
    TT_FATAL(input_tensor.is_sharded(), "Input must be sharded");
    const auto input_layout = input_tensor.memory_config().memory_layout();
    const bool width_sharded = input_layout == TensorMemoryLayout::WIDTH_SHARDED;
    const bool height_sharded = input_layout == TensorMemoryLayout::HEIGHT_SHARDED;
    TT_FATAL(width_sharded || height_sharded, "Input must be WIDTH_SHARDED or HEIGHT_SHARDED, got {}", input_layout);
    TT_FATAL(input_tensor.memory_config().buffer_type() == BufferType::L1, "Input must be in L1");
    TT_FATAL(input_tensor.shard_spec().has_value(), "Input must have a shard spec");
    TT_FATAL(
        input_tensor.layout() == Layout::TILE || input_tensor.layout() == Layout::ROW_MAJOR,
        "Input must use TILE or ROW_MAJOR layout");
    TT_FATAL(
        input_tensor.dtype() != DataType::BFLOAT8_B || input_tensor.layout() == Layout::TILE,
        "ROW_MAJOR input cannot be BFLOAT8_B");
    TT_FATAL(input_tensor.logical_shape().rank() >= 2, "Input rank must be at least 2");
    TT_FATAL(!args.output_core_range_set.empty(), "Output core range set must not be empty");

    const auto device_grid = input_tensor.device()->compute_with_storage_grid_size();
    const auto output_bbox = args.output_core_range_set.bounding_box();
    TT_FATAL(
        output_bbox.end_coord.x < device_grid.x && output_bbox.end_coord.y < device_grid.y,
        "Output core range set bounding box {} exceeds device grid {}",
        output_bbox,
        device_grid);
    const auto input_bbox = input_tensor.shard_spec()->grid.bounding_box();
    TT_FATAL(
        input_bbox.end_coord.x < device_grid.x && input_bbox.end_coord.y < device_grid.y,
        "Input shard grid bounding box {} exceeds device grid {}",
        input_bbox,
        device_grid);

    const auto& logical_shape = input_tensor.logical_shape();
    const auto& padded_shape = input_tensor.padded_shape();
    const auto& input_shard = input_tensor.shard_spec().value();
    const uint32_t logical_width = logical_shape[-1];
    const uint32_t padded_width = padded_shape[-1];
    const uint32_t flattened_height = padded_shape.volume() / padded_width;
    if (height_sharded && input_shard.grid.num_cores() > 1) {
        TT_FATAL(
            input_tensor.layout() == Layout::ROW_MAJOR,
            "HEIGHT_SHARDED input on several cores must be ROW_MAJOR, got {}",
            input_tensor.layout());
        TT_FATAL(
            input_shard.orientation == ShardOrientation::ROW_MAJOR,
            "HEIGHT_SHARDED input on several cores must use a ROW_MAJOR shard orientation");
        TT_FATAL(
            input_shard.shape[0] * input_shard.grid.num_cores() == flattened_height,
            "HEIGHT_SHARDED input shards must exactly cover the flattened height {}: {} cores x shard height {}",
            flattened_height,
            input_shard.grid.num_cores(),
            input_shard.shape[0]);
    } else {
        TT_FATAL(
            input_shard.shape[0] == flattened_height,
            "Input shard height {} must cover the full flattened tensor height {}",
            input_shard.shape[0],
            flattened_height);
    }
    if (height_sharded) {
        TT_FATAL(
            input_shard.shape[1] == padded_width,
            "HEIGHT_SHARDED input shard width {} must equal padded width {}",
            input_shard.shape[1],
            padded_width);
        TT_FATAL(
            padded_width == logical_width,
            "HEIGHT_SHARDED input padded width {} must equal logical width {} so the replica can be multicast as one "
            "contiguous blob",
            padded_width,
            logical_width);
    } else {
        TT_FATAL(
            input_shard.shape[1] * input_shard.grid.num_cores() == padded_width,
            "Input shards must exactly cover padded width {}: {} cores x shard width {}",
            padded_width,
            input_shard.grid.num_cores(),
            input_shard.shape[1]);
        if (input_tensor.layout() == Layout::ROW_MAJOR) {
            TT_FATAL(
                padded_width == logical_width,
                "ROW_MAJOR WIDTH_SHARDED input padded width {} must equal logical width {}",
                padded_width,
                logical_width);
            TT_FATAL(
                (input_shard.shape[1] * input_tensor.element_size()) % 16 == 0,
                "ROW_MAJOR WIDTH_SHARDED shard width {} ({} bytes) must be 16-byte aligned for NoC writes",
                input_shard.shape[1],
                input_shard.shape[1] * input_tensor.element_size());
        }
    }
    if (all_gather_for_matmul_row_tiles(input_tensor)) {
        const auto tile = input_tensor.tensor_spec().tile().get_tile_shape();
        TT_FATAL(tile[1] == TILE_WIDTH, "Row-tile input must use {}-wide tiles, got {}", TILE_WIDTH, tile[1]);
        TT_FATAL(
            input_shard.shape[0] % tile[0] == 0 && input_shard.shape[1] % TILE_WIDTH == 0,
            "Row-tile input shard shape {} must be tile-aligned to {}x{}",
            input_shard.shape,
            tile[0],
            tile[1]);
        if (width_sharded) {
            TT_FATAL(
                flattened_height == tile[0],
                "WIDTH_SHARDED row-tile input must be one tile row (padded height {} == tile height {}), so each "
                "core's shard is one contiguous run of the replica",
                flattened_height,
                tile[0]);
        } else {
            TT_FATAL(input_shard.grid.num_cores() == 1, "HEIGHT_SHARDED row-tile input must live on a single core");
        }
    } else if (input_tensor.layout() == Layout::TILE) {
        TT_FATAL(
            input_shard.shape[0] % TILE_HEIGHT == 0 && input_shard.shape[1] % TILE_WIDTH == 0,
            "TILE input shard shape {} must be tile-aligned",
            input_shard.shape);
    }

    TT_FATAL(args.num_groups >= 1, "num_groups must be at least 1");
    if (args.num_groups > 1) {
        TT_FATAL(
            all_gather_for_matmul_row_tiles(input_tensor),
            "num_groups > 1 is only supported for row-tile (h x 32, h < 32) inputs");
        TT_FATAL(
            padded_width % (args.num_groups * TILE_WIDTH) == 0,
            "num_groups {} must split the width {} into whole {}-wide tiles",
            args.num_groups,
            padded_width,
            TILE_WIDTH);
    }
    if (tensor_args.preallocated_output.has_value()) {
        const auto expected_spec = make_output_spec(input_tensor, args.output_core_range_set, args.num_groups);
        TT_FATAL(
            tensor_args.preallocated_output->tensor_spec() == expected_spec,
            "Preallocated output tensor spec must match the inferred HEIGHT_SHARDED output spec");
    }
}

tt::tt_metal::TensorSpec AllGatherForMatmulDeviceOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    if (tensor_args.preallocated_output.has_value()) {
        return tensor_args.preallocated_output->tensor_spec();
    }

    return make_output_spec(tensor_args.input, args.output_core_range_set, args.num_groups);
}

Tensor AllGatherForMatmulDeviceOperation::create_output_tensors(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    if (tensor_args.preallocated_output.has_value()) {
        return tensor_args.preallocated_output.value();
    }
    return create_device_tensor(compute_output_specs(args, tensor_args), tensor_args.input.device());
}

Tensor all_gather_for_matmul(
    const Tensor& input_tensor,
    const tt::tt_metal::CoreRangeSet& output_core_range_set,
    const std::optional<Tensor>& preallocated_output,
    uint32_t num_groups) {
    return ttnn::device_operation::launch<AllGatherForMatmulDeviceOperation>(
        AllGatherForMatmulParams{.output_core_range_set = output_core_range_set, .num_groups = num_groups},
        AllGatherForMatmulInputs{.input = input_tensor, .preallocated_output = preallocated_output});
}

}  // namespace ttnn::prim

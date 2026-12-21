// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "interleaved_to_sharded_partial_op.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/specification/tensor_spec_relaxations.hpp>
#include <ttnn/operation.hpp>

namespace ttnn::prim {
void InterleavedToShardedPartialDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const Tensor& input_tensor) {
    const auto& num_slices = operation_attributes.num_slices;
    const auto& slice_index = operation_attributes.slice_index;
    const auto& grid_size = operation_attributes.grid_size;
    const auto& output_dtype = operation_attributes.output_dtype;

    // Validate output tensor
    TT_FATAL(
        slice_index >= 0 && slice_index < num_slices,
        "Slice index and num_slices don't match! Index = {} num_slices = {}",
        slice_index,
        num_slices);
    TT_FATAL(input_tensor.layout() == Layout::TILE, "Currently, only tile layout is supported for partial I->S");
    // The factory sizes its units and tile counts from the architectural 32x32 constants, and the tile
    // is absent from compute_program_hash, so a non-standard tile would both compile a mis-sized
    // program and alias onto a cached 32x32 one.
    {
        const auto tile = input_tensor.tensor_spec().tile();
        TT_FATAL(
            tile.get_height() == tt::constants::TILE_HEIGHT && tile.get_width() == tt::constants::TILE_WIDTH,
            "interleaved_to_sharded_partial does not currently support tiles other than 32x32, got {}x{}",
            tile.get_height(),
            tile.get_width());
    }
    TT_FATAL(
        (input_tensor.physical_volume() / input_tensor.padded_shape()[-1]) % num_slices == 0,
        "Total height of a tensor must be divisible by num_slices!");
    // Slices start at multiples of their row count, so a slice of partial tile rows would start mid-tile and
    // copy the wrong rows.
    {
        const uint32_t total_rows = input_tensor.physical_volume() / input_tensor.padded_shape()[-1];
        TT_FATAL(
            (total_rows / num_slices) % tt::constants::TILE_HEIGHT == 0,
            "Each slice must have a multiple of {} rows, but {} rows in {} slices give {} rows per slice",
            tt::constants::TILE_HEIGHT,
            total_rows,
            num_slices,
            total_rows / num_slices);
    }

    TT_FATAL(input_tensor.storage_type() == StorageType::DEVICE, "Operands to shard need to be on device!");
    TT_FATAL(input_tensor.is_allocated(), "Operands to shard need to be allocated in buffers on device!");
    // The shard is addressed as a run of tiles of the format's tile size. An MX tile (Quasar: 32 B of block exponents
    // plus the elements) is not a multiple of every buffer alignment; a shard whose pages are padded up to the
    // alignment would be written at the wrong offsets, so reject that buffer type.
    if (tt::tt_metal::is_mx(output_dtype)) {
        const uint32_t mx_tile_size = tt::tile_size(tt::tt_metal::datatype_to_dataformat_converter(output_dtype));
        const uint32_t alignment =
            input_tensor.device()->allocator()->get_alignment(operation_attributes.output_mem_config.buffer_type());
        TT_FATAL(
            mx_tile_size % alignment == 0,
            "interleaved_to_sharded_partial: an MX output ({}) is not supported in this buffer type: the {} B tile is "
            "not a multiple of the {} B buffer alignment; shard it into L1",
            output_dtype,
            mx_tile_size,
            alignment);
    }

    TT_FATAL(
        input_tensor.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
        "Input tensor must be Interleaved");
    if (input_tensor.dtype() != output_dtype) {
        TT_FATAL(
            input_tensor.layout() == Layout::TILE,
            "Input tensor layout must be TILE but got {}",
            input_tensor.layout());
        TT_FATAL(
            ttnn::operations::data_movement::is_datacopy_safe_dtype_conversion(input_tensor.dtype(), output_dtype),
            "interleaved_to_sharded_partial: datacopy cannot convert {} -> {} (reinterprets bits); use "
            "ttnn.typecast.",
            input_tensor.dtype(),
            output_dtype);
    }
    auto device_grid = input_tensor.device()->compute_with_storage_grid_size();
    TT_FATAL(
        grid_size.x <= device_grid.x && grid_size.y <= device_grid.y,
        "Grid size for sharding must be less than or equal to total grid available");
}

tt::tt_metal::TensorSpec InterleavedToShardedPartialDeviceOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const Tensor& input_tensor) {
    auto shape = input_tensor.padded_shape();

    uint32_t total_height = input_tensor.physical_volume() / shape[-1];
    uint32_t new_height = total_height / operation_attributes.num_slices;

    shape[0] = 1;
    shape[1] = 1;
    shape[2] = new_height;
    // Slices are cut along the padded rows, but every row is copied at full width, so the output keeps
    // the input's logical width (the TILE layout pads it back to the same tile-aligned width).
    shape[-1] = input_tensor.logical_shape()[-1];

    auto mem_config = MemoryConfig(
        operation_attributes.output_mem_config.memory_layout(),
        operation_attributes.output_mem_config.buffer_type(),
        operation_attributes.shard_spec);

    return tt::tt_metal::TensorSpec(
        shape,
        tt::tt_metal::TensorLayout(
            operation_attributes.output_dtype, tt::tt_metal::PageConfig(input_tensor.layout()), mem_config));
}

Tensor InterleavedToShardedPartialDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const Tensor& input_tensor) {
    auto output_spec = compute_output_specs(operation_attributes, input_tensor);
    return create_device_tensor(output_spec, input_tensor.device());
}

ttsl::hash::hash_t InterleavedToShardedPartialDeviceOperation::compute_program_hash(
    const operation_attributes_t& operation_attributes, const Tensor& input_tensor) {
    // slice_index is deliberately excluded from the key: it only feeds the runtime read-offset
    // starting_idx_h (same program structure for every slice of a given num_slices), and it is
    // re-applied on every cache hit by InterleavedToShardedPartialProgramFactory::
    // override_runtime_arguments. Keying on it would rebuild the
    // program for each slice of a partial-slicing loop. num_slices -- which drives the work split --
    // stays keyed.
    // padded_shape and the input's memory config both reach the compiled program and neither is
    // refreshed on a hit: the factory bakes shape-derived reader/writer args at first miss while
    // override_runtime_arguments refreshes only the tensor bindings and the starting offset, and the
    // input buffer type selects the input tensor binding, whether the scratchpad exists and the input
    // DFB page size. The non-partial sibling already keys both. The input is keyed as Metal 2.0 matches it
    // under match_padded_shape_only + relax_tensor_layout_alignment, which covers both: its padded shape
    // and the rest of its TensorLayout (dtype, page config, memory config) (#59915). Its logical shape and
    // Alignment are left out: the factory works only from the padded shape.
    // The output is keyed on its padded shape and TensorLayout, as Metal 2.0 matches it under
    // match_padded_shape_only. Its width is the input's logical width, which the input term above
    // leaves free, so inputs with the same padded shape can produce outputs with different padded
    // shapes: a plain 64-wide input gives a 64-wide output, logical width 32 stored 64 wide gives a
    // 32-wide one. A cache hit must not cross that boundary (#59915).
    return tt::tt_metal::operation::hash_operation<InterleavedToShardedPartialDeviceOperation>(
        operation_attributes.grid_size,
        operation_attributes.shard_spec,
        operation_attributes.num_slices,
        operation_attributes.output_mem_config,
        operation_attributes.output_dtype,
        tt::tt_metal::hash_tensorspec_with_relaxation(
            input_tensor.tensor_spec(), {.match_padded_shape_only = true, .relax_tensor_layout_alignment = true}),
        tt::tt_metal::hash_tensorspec_with_relaxation(
            compute_output_specs(operation_attributes, input_tensor), {.match_padded_shape_only = true}));
}

Tensor interleaved_to_sharded_partial(
    const Tensor& input_tensor,
    const CoreCoord& grid_size,
    const tt::tt_metal::ShardSpec& shard_spec,
    uint32_t num_slices,
    uint32_t slice_index,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const tt::tt_metal::DataType& output_dtype) {
    return ttnn::device_operation::launch<InterleavedToShardedPartialDeviceOperation>(
        InterleavedToShardedPartialParams{
            .grid_size = grid_size,
            .shard_spec = shard_spec,
            .num_slices = num_slices,
            .slice_index = slice_index,
            .output_mem_config = output_mem_config,
            .output_dtype = output_dtype},
        input_tensor);
}
}  // namespace ttnn::prim

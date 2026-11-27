// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "slice_write_device_operation.hpp"

#include <algorithm>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt_stl/assert.hpp>
#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"

using namespace tt::tt_metal;

namespace ttnn::experimental::prim {

SliceWriteDeviceOperation::program_factory_t SliceWriteDeviceOperation::select_program_factory(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& input = tensor_args.input;
    const bool has_step =
        std::any_of(operation_attributes.step.cbegin(), operation_attributes.step.cend(), [](uint32_t step_val) {
            return step_val != 1;
        });

    // Logic from slice_write_multi_core
    if (input.is_sharded()) {
        TT_FATAL(!has_step, "Step is not supported for sharded slice_write operation");
        if (input.layout() == Layout::ROW_MAJOR) {
            return SliceWriteRMShardedInputProgramFactory{};
        }
        if (input.layout() == Layout::TILE) {
            if (operation_attributes.runtime_shapes) {
                return SliceWriteTiledShardedInputRuntimeShapesProgramFactory{};
            }
            return SliceWriteTiledShardedInputProgramFactory{};
        }
        TT_THROW("Unsupported input memory layout for slice_write operation");

    } else {
        if (input.layout() == Layout::TILE && tensor_args.output.layout() == Layout::TILE) {
            TT_FATAL(!has_step, "Step is not supported for tiled interleaved slice_write operation");
            return SliceWriteTiledInterleavedProgramFactory{};
        }
        return SliceWriteRMInterleavedProgramFactory{};
    }
}

void SliceWriteDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input;
    const auto& output_tensor = tensor_args.output;
    const auto output_padded_shape = output_tensor.padded_shape();

    TT_FATAL(input_tensor.storage_type() == StorageType::DEVICE, "Operands to slice_write need to be on device!");
    TT_FATAL(input_tensor.is_allocated(), "Operands to slice_write need to be allocated in buffers on device!");
    TT_FATAL(
        input_tensor.layout() == Layout::TILE || input_tensor.layout() == Layout::ROW_MAJOR,
        "Input tensor layout must be TILE or ROW_MAJOR but got {}",
        input_tensor.layout());
    TT_FATAL(
        input_tensor.padded_shape().rank() == args.slice_start.rank() &&
            output_padded_shape.rank() == args.slice_start.rank() && args.slice_start.rank() == args.slice_end.rank(),
        "Ranks of input tensor, output_tensor, slice start and slice end should be equal. Got {} {} {} {}",
        input_tensor.padded_shape().rank(),
        output_padded_shape.rank(),
        args.slice_start.rank(),
        args.slice_end.rank());
    // The runtime-shapes factory clips the slice to the output's H and W.
    const bool clips = std::holds_alternative<SliceWriteTiledShardedInputRuntimeShapesProgramFactory>(
        select_program_factory(args, tensor_args));
    for (uint32_t i = 0; i < output_padded_shape.rank(); i++) {
        TT_FATAL(
            args.slice_start[i] < output_padded_shape[i],
            "Start is outside the bounds of the output tensor for index {}. Got {}. Size {}",
            i,
            args.slice_start[i],
            output_padded_shape[i]);
        TT_FATAL(
            args.slice_end[i] <= output_padded_shape[i] || (clips && (i == 1 || i == 2)),
            "Ends {} must be less than or equal to the shape of the tensor {}",
            args.slice_end[i],
            output_padded_shape[i]);
        // Check if start shape is <= end shape
        TT_FATAL(
            args.slice_start[i] <= args.slice_end[i],
            "Slice start {} should be less than slice end {}",
            args.slice_start[i],
            args.slice_end[i]);
    }
    // If the input tensor is sharded, then rank should be 4
    TT_FATAL(
        !input_tensor.is_sharded() || input_tensor.padded_shape().rank() == 4,
        "Sharded input tensor should be of rank 4. Got {}",
        input_tensor.padded_shape().rank());
    TT_FATAL(
        !input_tensor.is_sharded() || input_tensor.layout() != Layout::ROW_MAJOR ||
            output_tensor.layout() == Layout::ROW_MAJOR,
        "Slice write with a ROW_MAJOR sharded input expects output tensor to be in ROW_MAJOR layout, got {}",
        output_tensor.layout());
    TT_FATAL(
        !input_tensor.is_sharded() || input_tensor.layout() != Layout::ROW_MAJOR ||
            output_padded_shape[-1] == output_tensor.logical_shape()[-1],
        "Slice write with a ROW_MAJOR sharded input expects the output's padded last dim to equal its logical last "
        "dim, got padded {} vs logical {}",
        output_padded_shape[-1],
        output_tensor.logical_shape()[-1]);

    if (!input_tensor.is_sharded() && input_tensor.layout() == Layout::TILE && output_tensor.layout() == Layout::TILE) {
        const auto& tile = output_tensor.tensor_spec().tile();
        const uint32_t tile_h = tile.get_height();
        const uint32_t tile_w = tile.get_width();
        TT_FATAL(
            input_tensor.dtype() == output_tensor.dtype(),
            "Tiled interleaved slice_write requires matching dtypes, got {} and {}",
            input_tensor.dtype(),
            output_tensor.dtype());
        const auto& input_tile = input_tensor.tensor_spec().tile();
        TT_FATAL(
            input_tile == tile && input_tile.get_transpose_within_face() == tile.get_transpose_within_face() &&
                input_tile.get_transpose_of_faces() == tile.get_transpose_of_faces(),
            "Tiled interleaved slice_write requires matching tile shapes and transpose flags");
        TT_FATAL(
            output_padded_shape.rank() >= 2 && output_padded_shape.rank() <= ttnn::MAX_NUM_DIMENSIONS,
            "Tiled interleaved slice_write requires rank in [2, {}], got {}",
            ttnn::MAX_NUM_DIMENSIONS,
            output_padded_shape.rank());
        TT_FATAL(
            args.slice_start[-2] % tile_h == 0 && args.slice_start[-1] % tile_w == 0,
            "Tiled interleaved slice_write requires tile-aligned start on last two dims, got ({}, {}) for tile "
            "({}, {})",
            args.slice_start[-2],
            args.slice_start[-1],
            tile_h,
            tile_w);
        TT_FATAL(
            args.slice_end[-2] % tile_h == 0 && args.slice_end[-1] % tile_w == 0,
            "Tiled interleaved slice_write requires tile-aligned padded end on last two dims, got ({}, {}) for tile "
            "({}, {})",
            args.slice_end[-2],
            args.slice_end[-1],
            tile_h,
            tile_w);
        const auto& input_padded_shape = input_tensor.padded_shape();
        for (uint32_t dim = 0; dim < output_padded_shape.rank(); ++dim) {
            const uint32_t expected_padded_extent = args.slice_end[dim] - args.slice_start[dim];
            TT_FATAL(
                input_padded_shape[dim] == expected_padded_extent,
                "Tiled interleaved slice_write requires input padded dim {} ({}) to equal slice extent ({})",
                dim,
                input_padded_shape[dim],
                expected_padded_extent);
        }
    }

    // The tiled sharded-input factories need a start on whole tiles. This runs
    // on a cache hit too, as the runtime-shapes factory's key leaves out the
    // start, so a W start of 16 would otherwise reuse a program built for a
    // start of 0.
    if (input_tensor.is_sharded() && input_tensor.layout() == Layout::TILE) {
        TT_FATAL(
            args.slice_start[-1] == 0,
            "Slice write expects output start for the last dimension to be 0, got {}",
            args.slice_start[-1]);
        TT_FATAL(
            args.slice_start[-2] % tt::constants::TILE_HEIGHT == 0,
            "Slice write expects output start for the second last dimension to be a multiple of tile height, got {}",
            args.slice_start[-2]);
    }
    // The runtime-shapes factory compiles the output's accessor args, which a
    // sharded output would tie to its shape.
    TT_FATAL(
        !clips || !output_tensor.is_sharded(), "slice_write with runtime_shapes needs an interleaved output tensor");
}

ttsl::hash::hash_t SliceWriteDeviceOperation::compute_program_hash(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto factory = select_program_factory(args, tensor_args);
    // The interleaved factories derive start offsets in runtime args, which override_runtime_arguments
    // recomputes on a cache hit. RM interleaved still compiles the last-dim start and step; tiled
    // interleaved has no compile-time dependence on slice_start/slice_end (and always has unit step).
    if (std::holds_alternative<SliceWriteRMInterleavedProgramFactory>(factory)) {
        return ttsl::hash::hash_objects_with_default_seed(
            factory.index(), args.slice_start[-1], args.step, tensor_args);
    }
    if (std::holds_alternative<SliceWriteTiledInterleavedProgramFactory>(factory)) {
        return ttsl::hash::hash_objects_with_default_seed(factory.index(), tensor_args);
    }
    // The runtime-shapes factory takes the start and the output's outer and
    // spatial sizes as runtime args. It keys on the slice's extent, the input
    // and the output's channels and buffer.
    if (std::holds_alternative<SliceWriteTiledShardedInputRuntimeShapesProgramFactory>(factory)) {
        const auto& output = tensor_args.output;
        ttsl::SmallVector<uint32_t> extent(args.slice_end.rank());
        for (uint32_t i = 0; i < extent.size(); i++) {
            extent[i] = args.slice_end[i] - args.slice_start[i];
        }
        return ttsl::hash::hash_objects_with_default_seed(
            factory.index(),
            extent,
            args.slice_start[-1],
            args.step,
            tensor_args.input,
            output.dtype(),
            output.layout(),
            output.memory_config(),
            output.logical_shape().rank(),
            output.logical_shape()[-1],
            output.padded_shape()[-1]);
    }
    return ttsl::hash::hash_objects_with_default_seed(factory.index(), args, tensor_args);
}

tt::tt_metal::TensorSpec SliceWriteDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& tensor_args) {
    return tensor_args.output.tensor_spec();
}

Tensor SliceWriteDeviceOperation::create_output_tensors(
    const operation_attributes_t&, const tensor_args_t& tensor_args) {
    return tensor_args.output;
}

}  // namespace ttnn::experimental::prim

namespace ttnn::prim {

Tensor slice_write(
    const Tensor& input_tensor,
    Tensor& output_tensor,
    const ttnn::Shape& slice_start,
    const ttnn::Shape& slice_end,
    const ttnn::Shape& step,
    bool runtime_shapes) {
    using OperationType = ttnn::experimental::prim::SliceWriteDeviceOperation;

    auto operation_attributes = OperationType::operation_attributes_t{
        .slice_start = slice_start,
        .slice_end = slice_end,
        .step = step,
        .runtime_shapes = runtime_shapes,
    };
    auto tensor_args = OperationType::tensor_args_t{.input = input_tensor, .output = output_tensor};

    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}

}  // namespace ttnn::prim

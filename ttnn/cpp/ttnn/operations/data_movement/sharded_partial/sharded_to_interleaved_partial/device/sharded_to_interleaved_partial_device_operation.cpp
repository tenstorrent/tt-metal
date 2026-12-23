// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/data_movement/sharded_partial/sharded_to_interleaved_partial/device/sharded_to_interleaved_partial_device_operation.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/operations/core/caller_owned_topology.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"

using namespace tt::tt_metal;

namespace ttnn::prim {
void ShardedToInterleavedPartialDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input_tensor;
    const auto& cache_tensor = tensor_args.cache_tensor;
    auto shard_spec = input_tensor.shard_spec().value();

    // Validate output tensor
    TT_FATAL(
        args.slice_index >= 0 && args.slice_index < args.num_slices,
        "Slice index and num_slices don't match! Index = {} num_slices = {}",
        args.slice_index,
        args.num_slices);
    TT_FATAL(input_tensor.layout() == Layout::TILE, "Currently, only tile layout is supported for partial S->I");
    TT_FATAL(
        cache_tensor.layout() == input_tensor.layout(),
        "Cache tensor layout must match input tensor layout, got {} and {}",
        cache_tensor.layout(),
        input_tensor.layout());
    TT_FATAL(
        cache_tensor.padded_shape()[-1] > 0,
        "Cache tensor width must be greater than 0, got shape {}",
        cache_tensor.padded_shape());
    TT_FATAL(
        (cache_tensor.physical_volume() / cache_tensor.padded_shape()[-1]) % args.num_slices == 0,
        "Total height of a tensor must be divisible by num_slices!");
    // The slice is written at a multiple of its row count, so it must be whole tile rows and exactly one slice of
    // the cache tensor: a slice of partial tile rows starts mid-tile, and a larger slice writes past the cache.
    {
        const uint32_t cache_rows = cache_tensor.physical_volume() / cache_tensor.padded_shape()[-1];
        const uint32_t slice_rows = cache_rows / args.num_slices;
        TT_FATAL(
            slice_rows % tt::constants::TILE_HEIGHT == 0,
            "Each slice must have a multiple of {} rows, but {} rows in {} slices give {} rows per slice",
            tt::constants::TILE_HEIGHT,
            cache_rows,
            args.num_slices,
            slice_rows);
        // An empty input writes nothing (skip_launch), so it has no slice size to match.
        TT_FATAL(
            input_tensor.logical_volume() == 0 ||
                (input_tensor.physical_volume() / input_tensor.padded_shape()[-1] == slice_rows &&
                 input_tensor.padded_shape()[-1] == cache_tensor.padded_shape()[-1]),
            "The slice must have the {} rows and the width {} of one slice of the cache tensor, but its padded shape "
            "is {}",
            slice_rows,
            cache_tensor.padded_shape()[-1],
            input_tensor.padded_shape());
    }

    TT_FATAL(input_tensor.storage_type() == StorageType::DEVICE, "Operands to shard need to be on device!");
    TT_FATAL(input_tensor.is_allocated(), "Operands to shard need to be allocated in buffers on device!");

    TT_FATAL(input_tensor.memory_config().is_sharded(), "Input tensor must be sharded");
    if (input_tensor.memory_config().memory_layout() != TensorMemoryLayout::HEIGHT_SHARDED &&
        input_tensor.logical_volume() != 0) {
        if (input_tensor.padded_shape()[-1] % shard_spec.shape[1] != 0 ||
            ((input_tensor.physical_volume() / input_tensor.padded_shape()[-1]) % shard_spec.shape[0]) != 0) {
            TT_FATAL(
                input_tensor.shard_spec().value().grid.ranges().size() == 1,
                "Input tensor shard spec must have exactly 1 grid range but got {}",
                input_tensor.shard_spec().value().grid.ranges().size());
        }
    }
    if (input_tensor.dtype() != args.output_dtype) {
        TT_FATAL(
            input_tensor.layout() == Layout::TILE,
            "Input tensor layout must be TILE but got {}",
            input_tensor.layout());
        TT_FATAL(
            ttnn::operations::data_movement::is_datacopy_safe_dtype_conversion(input_tensor.dtype(), args.output_dtype),
            "sharded_to_interleaved_partial: datacopy cannot convert {} -> {} (reinterprets bits); use "
            "ttnn.typecast.",
            input_tensor.dtype(),
            args.output_dtype);
    }
}

tt::tt_metal::TensorSpec ShardedToInterleavedPartialDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& tensor_args) {
    // Return the spec of the cache tensor since we're writing to it
    return tensor_args.cache_tensor.tensor_spec();
}

Tensor ShardedToInterleavedPartialDeviceOperation::create_output_tensors(
    const operation_attributes_t&, const tensor_args_t& tensor_args) {
    // Return the cache tensor itself - it's preallocated
    return tensor_args.cache_tensor;
}

std::vector<tt::tt_metal::TensorTopology> ShardedToInterleavedPartialDeviceOperation::compute_output_topologies(
    const operation_attributes_t&, const tensor_args_t& tensor_args) {
    // In-place partial write into the caller's cache. The cache's own label stays while it still describes the
    // data: an input that is replicated, or sharded only along mesh axes the cache is sharded along too, writes a
    // slice whose per-device differences the cache's label already declares, so the cache's distribution is as
    // labelled (cf. update_padded_kv_cache). An input sharded along a mesh axis on which the cache is replicated
    // writes a different slice on every device there; a Replicate label kept on the cache would then be false, and
    // the flatbuffer serialiser deduplicates the shards of a Replicate axis. The shared rule declines in that case
    // and the hook returns {} so the framework's union (the input's label) is applied -- to the returned handle
    // and, since it aliases the cache's storage, to the caller's handle. See caller_owned_topology.hpp.
    if (const auto label = ttnn::operations::core::caller_owned_output_topology(
            tensor_args.cache_tensor, {&tensor_args.input_tensor}, "sharded_to_interleaved_partial")) {
        return {*label};
    }
    return {};
}

tt::tt_metal::operation::OpPerformanceModelGeneral<ShardedToInterleavedPartialDeviceOperation::tensor_return_value_t>
ShardedToInterleavedPartialDeviceOperation::create_op_performance_model(
    const operation_attributes_t& /*operation_attributes*/,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& output_tensor) const {
    int ideal_dev_clock_cycles =
        ttnn::operations::data_movement::common_tm_bw_model(tensor_args.input_tensor, output_tensor);
    tt::tt_metal::operation::OpPerformanceModelGeneral<tensor_return_value_t> result(
        {tensor_args.input_tensor}, {output_tensor}, ideal_dev_clock_cycles);
    return result;
}

Tensor sharded_to_interleaved_partial(
    const Tensor& input_tensor,
    const Tensor& cache_tensor,
    uint32_t num_slices,
    uint32_t slice_index,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const tt::tt_metal::DataType& output_dtype) {
    return ttnn::device_operation::launch<ShardedToInterleavedPartialDeviceOperation>(
        ShardedToInterleavedPartialParams{
            .num_slices = num_slices,
            .slice_index = slice_index,
            .output_mem_config = output_mem_config,
            .output_dtype = output_dtype},
        ShardedToInterleavedPartialInputs{input_tensor, cache_tensor});
}

}  // namespace ttnn::prim

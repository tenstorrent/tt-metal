// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "interleaved_to_sharded_op.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/device_operation.hpp"
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <ttnn/operation.hpp>
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::prim {

std::pair<bool, std::string> InterleavedToShardedDeviceOperation::validate_inputs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input_tensor;
    const auto& output_mem_config = operation_attributes.output_mem_config;
    const auto& output_dtype = operation_attributes.output_dtype;

    if (input_tensor.storage_type() != StorageType::DEVICE) {
        return {false, "Operands to shard need to be on device!"};
    }
    if (!input_tensor.is_allocated()) {
        return {false, "Operands to shard need to be allocated in buffers on device!"};
    }
    if (input_tensor.padded_shape()[-1] == 0) {
        return {false, fmt::format("Input tensor width must be greater than 0, got shape {}", input_tensor.padded_shape())};
    }
    if (operations::data_movement::has_non_default_tile_padding(input_tensor)) {
        return {
            false,
            fmt::format(
                "Input tiles are sharded in order on the default tile grid, so the input's padded shape {} must be the "
                "default one for its logical shape {}; ttnn.interleaved_to_sharded and ttnn.to_memory_config rebuild it",
                input_tensor.padded_shape(),
                input_tensor.logical_shape())};
    }

    // Reject dtype/layout combinations that would hard-fail during tt::tt_metal::TensorSpec construction in compute_output_specs().
    // These low-precision packed formats require tiled layout.
    const bool output_dtype_requires_tile =
        output_dtype == DataType::BFLOAT8_B || output_dtype == DataType::BFLOAT4_B;
    if (output_dtype_requires_tile && input_tensor.layout() == Layout::ROW_MAJOR) {
        return {false, "Output dtype BFLOAT8_B/BFLOAT4_B requires TILE layout, but input tensor layout is ROW_MAJOR"};
    }
    // MX (Quasar) is TILE only as well. The shard is addressed as a run of tiles of the format's tile size, and an MX
    // tile (32 B of block exponents plus the elements) is not a multiple of every buffer alignment: a shard whose
    // pages are padded up to the alignment would be written at the wrong offsets, so reject that buffer type.
    if (tt::tt_metal::is_mx(output_dtype) || tt::tt_metal::is_mx(input_tensor.dtype())) {
        if (input_tensor.layout() == Layout::ROW_MAJOR) {
            return {false, fmt::format("Output dtype {} requires TILE layout, but input tensor layout is ROW_MAJOR", output_dtype)};
        }
        const uint32_t mx_tile_size = tt::tile_size(tt::tt_metal::datatype_to_dataformat_converter(output_dtype));
        const uint32_t alignment = input_tensor.device()->allocator()->get_alignment(output_mem_config.buffer_type());
        if (tt::tt_metal::is_mx(output_dtype) && mx_tile_size % alignment != 0) {
            return {false, fmt::format("interleaved_to_sharded: an MX output ({}) is not supported in this buffer type: the {} B tile is not a multiple of the {} B buffer alignment; shard it into L1", output_dtype, mx_tile_size, alignment)};
        }
    }

    // tt::tt_metal::TensorSpec construction normalizes ND shard specs to equivalent 2D layouts when possible.
    // Use the normalized memory config for validation so that convertible ND specs are accepted.
    auto resolved_output_mem_config = output_mem_config;
    if (output_mem_config.memory_layout() == tt::tt_metal::TensorMemoryLayout::ND_SHARDED) {
        // Normalize from the input alone: with a pre-allocated output, compute_output_specs just hands
        // back the caller's own spec, so the checks below would end up testing that tensor against itself.
        auto output_spec =
            compute_output_specs(operation_attributes, tensor_args_t{input_tensor, /*output_tensor=*/std::nullopt});
        if (output_spec.memory_config().memory_layout() == tt::tt_metal::TensorMemoryLayout::ND_SHARDED) {
            return {
                false,
                "interleaved_to_sharded does not support ND sharding. Please use ttnn.to_memory_config or "
                "ttnn.copy instead."};
        }
        resolved_output_mem_config = output_spec.memory_config();
    }
    if (tensor_args.output_tensor.has_value()) {
        const auto& output_tensor = tensor_args.output_tensor.value();
        if (output_tensor.logical_shape() != input_tensor.logical_shape()) {
            return {false, "Mismatched output shape"};
        }
        if (output_tensor.memory_config() != resolved_output_mem_config) {
            return {false, "Mismatched output memory config"};
        }
        if (output_tensor.dtype() != output_dtype) {
            return {false, "Mismatched output dtype"};
        }
        if (output_tensor.storage_type() != StorageType::DEVICE) {
            return {false, "Operands to shard need to be on device!"};
        }
        if (!output_tensor.is_allocated()) {
            return {false, "Operands to shard need to be allocated in buffers on device!"};
        }
        if (output_tensor.device() != input_tensor.device()) {
            return {false, "Operands to shard need to be on the same device!"};
        }
        if (output_tensor.layout() != input_tensor.layout()) {
            return {false, "Output tensor layout must match input tensor layout"};
        }
    }
    if (input_tensor.memory_config().memory_layout() != tt::tt_metal::TensorMemoryLayout::INTERLEAVED) {
        return {false, fmt::format("Input tensor memory layout must be INTERLEAVED, but got {}", input_tensor.memory_config().memory_layout())};
    }
    if (!output_mem_config.is_sharded()) {
        return {false, "Output memory config must be sharded"};
    }

    if (resolved_output_mem_config.memory_layout() == tt::tt_metal::TensorMemoryLayout::BLOCK_SHARDED) {
        if (resolved_output_mem_config.buffer_type() != tt::tt_metal::BufferType::L1) {
            return {false, "We don't support DRAM block sharding"};
        }
    }
    if (input_tensor.layout() == Layout::ROW_MAJOR) {
        const uint32_t l1_alignment =
            tt::tt_metal::experimental::get_device_properties(*input_tensor.device()).node_local_mem_alignment();
        if ((*resolved_output_mem_config.shard_spec()).shape[1] * input_tensor.element_size() % l1_alignment != 0) {
            return {false, "Shard page size must currently have L1 aligned page size"};
        }
    }
    if (input_tensor.dtype() != output_dtype) {
        if (input_tensor.layout() != Layout::TILE) {
            return {false, "Input tensor layout must be TILE when dtype conversion is needed"};
        }
        if (!ttnn::operations::data_movement::is_datacopy_safe_dtype_conversion(
                input_tensor.dtype(), output_dtype)) {
            return {
                false,
                fmt::format(
                    "interleaved_to_sharded: datacopy cannot convert {} -> {} (reinterprets bits); use "
                    "ttnn.typecast.",
                    input_tensor.dtype(),
                    output_dtype)};
        }
    }
    if (input_tensor.layout() == Layout::TILE) {
        auto tile = input_tensor.tensor_spec().tile();
        if (tile.get_height() != tt::constants::TILE_HEIGHT || tile.get_width() != tt::constants::TILE_WIDTH) {
            return {false, fmt::format("interleaved_to_sharded requires standard 32x32 tiles, got {}x{}", tile.get_height(), tile.get_width())};
        }
        if (tensor_args.output_tensor.has_value()) {
            auto out_tile = tensor_args.output_tensor.value().tensor_spec().tile();
            if (out_tile != tile) {
                return {false, "Output tensor tile shape must match input tensor tile shape"};
            }
        }
    }
    return {true, ""};
}

void InterleavedToShardedDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    auto [valid, msg] = validate_inputs(operation_attributes, tensor_args);
    TT_FATAL(valid, "{}", msg);
}

InterleavedToShardedDeviceOperation::spec_return_value_t InterleavedToShardedDeviceOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    if (tensor_args.output_tensor.has_value()) {
        return tensor_args.output_tensor.value().tensor_spec();
    }

    const auto& input_tensor = tensor_args.input_tensor;
    return tt::tt_metal::TensorSpec(
        input_tensor.logical_shape(),
        tt::tt_metal::TensorLayout(
            operation_attributes.output_dtype,
            tt::tt_metal::PageConfig(input_tensor.layout()),
            operation_attributes.output_mem_config));
}

InterleavedToShardedDeviceOperation::tensor_return_value_t InterleavedToShardedDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    if (tensor_args.output_tensor.has_value()) {
        return tensor_args.output_tensor.value();
    }

    const auto& input_tensor = tensor_args.input_tensor;
    auto spec = compute_output_specs(operation_attributes, tensor_args);
    return create_device_tensor(spec, input_tensor.device());
}

ttsl::hash::hash_t InterleavedToShardedDeviceOperation::compute_program_hash(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input_tensor;
    // keep_l1_aligned is deliberately absent: the factory hardcodes it to true and never reads the
    // attribute, so keying on it would split the cache between byte-identical programs.
    //
    // Key on the whole TensorSpec instead of picking out fields: once this is ported to Metal 2.0, a
    // cache hit is rejected outright if any spec field differs, and alignment is the one the old
    // shape pair left free. The spec still covers the shapes that used to be hashed explicitly.
    auto hash = tt::tt_metal::operation::hash_operation<InterleavedToShardedDeviceOperation>(
        operation_attributes.output_mem_config, operation_attributes.output_dtype, input_tensor.tensor_spec());

    // The factory reads its shard spec, core ranges and CB sizes off the output, so key that too --
    // but only when the caller supplies one, since otherwise it's derived from what's already hashed.
    if (tensor_args.output_tensor.has_value()) {
        hash = ttsl::hash::hash_objects(hash, tensor_args.output_tensor->tensor_spec());
    }
    return hash;
}

Tensor interleaved_to_sharded(
    const Tensor& input_tensor,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const tt::tt_metal::DataType& output_dtype,
    bool keep_l1_aligned,
    const std::optional<Tensor>& preallocated_output) {
    return ttnn::device_operation::launch<InterleavedToShardedDeviceOperation>(
        InterleavedToShardedParams{output_mem_config, output_dtype, keep_l1_aligned},
        InterleavedToShardedInputs{input_tensor, preallocated_output});
}
}  // namespace ttnn::prim

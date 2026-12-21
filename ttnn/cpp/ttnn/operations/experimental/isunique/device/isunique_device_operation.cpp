// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "isunique_device_operation.hpp"

#include <enchantum/enchantum.hpp>
#include "ttnn/device_operation.hpp"

#include <algorithm>

namespace ttnn::experimental::prim {

namespace {

constexpr auto OUTPUT_DTYPE = DataType::UINT32;
// The kernels index the input with 32-bit offsets, which must not wrap when a chunk length is added.
constexpr uint64_t MAX_INPUT_VOLUME = uint64_t{1} << 31;

bool is_supported_dtype(DataType dtype) {
    return dtype == DataType::BFLOAT16 || dtype == DataType::FLOAT32 || dtype == DataType::INT32 ||
           dtype == DataType::UINT32 || dtype == DataType::UINT16 || dtype == DataType::UINT8;
}

Shape output_shape(const Shape& input_shape, std::optional<int32_t> dim, bool keepdim) {
    const auto rank = input_shape.rank();
    ttsl::SmallVector<uint32_t> dims;
    if (!dim.has_value() || rank == 0) {
        if (keepdim) {
            dims.assign(rank, 1);
        }
        return Shape(dims);
    }
    for (size_t i = 0; i < rank; ++i) {
        if (i != static_cast<size_t>(*dim)) {
            dims.push_back(input_shape[i]);
        } else if (keepdim) {
            dims.push_back(1);
        }
    }
    return Shape(dims);
}

// Row-major width, block and ND sharding pad the last dim up to a whole number of shards.
bool is_padded_in_last_dim_only(const Shape& logical, const Shape& padded) {
    const auto dim_or_one = [](const Shape& shape, int i) {
        return -i <= static_cast<int>(shape.rank()) ? shape[i] : 1u;
    };
    const int rank = static_cast<int>(std::max(logical.rank(), padded.rank()));
    for (int i = -rank; i < -1; ++i) {
        if (dim_or_one(logical, i) != dim_or_one(padded, i)) {
            return false;
        }
    }
    return true;
}

}  // namespace

void IsUniqueDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& input = tensor_args.input_tensor;

    TT_FATAL(input.storage_type() == StorageType::DEVICE, "isunique: input tensor must be on a device");
    TT_FATAL(input.is_allocated(), "isunique: input tensor must be allocated");
    TT_FATAL(
        is_supported_dtype(input.dtype()),
        "isunique: input dtype must be BFLOAT16, FLOAT32, INT32, UINT32, UINT16 or UINT8, got {}",
        enchantum::to_string(input.dtype()));
    TT_FATAL(
        args.value_dtype == input.dtype() ||
            (args.value_dtype == DataType::BFLOAT16 && input.dtype() == DataType::UINT16),
        "isunique: cannot compare a {} input as {}",
        enchantum::to_string(input.dtype()),
        enchantum::to_string(args.value_dtype));
    TT_FATAL(input.layout() == Layout::ROW_MAJOR, "isunique: device operation expects a ROW_MAJOR input");
    TT_FATAL(
        is_padded_in_last_dim_only(input.logical_shape(), input.padded_shape()),
        "isunique: input may be padded only in the last dim, logical shape {} padded shape {}",
        input.logical_shape(),
        input.padded_shape());
    TT_FATAL(
        input.logical_shape().volume() <= MAX_INPUT_VOLUME,
        "isunique: input has {} values, more than the supported {}",
        input.logical_shape().volume(),
        MAX_INPUT_VOLUME);
    TT_FATAL(!args.output_memory_config.is_sharded(), "isunique: sharded output is not supported");
    if (args.dim.has_value()) {
        TT_FATAL(
            *args.dim >= 0 && static_cast<size_t>(*args.dim) < input.logical_shape().rank(),
            "isunique: dim {} out of range for rank {}",
            *args.dim,
            input.logical_shape().rank());
    }
}

IsUniqueDeviceOperation::spec_return_value_t IsUniqueDeviceOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    return {
        output_shape(tensor_args.input_tensor.logical_shape(), args.dim, args.keepdim),
        {OUTPUT_DTYPE, {Layout::ROW_MAJOR}, args.output_memory_config},
    };
}

IsUniqueDeviceOperation::tensor_return_value_t IsUniqueDeviceOperation::create_output_tensors(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto spec = compute_output_specs(args, tensor_args);
    if (!tensor_args.optional_output.has_value()) {
        return create_device_tensor(spec, tensor_args.input_tensor.device());
    }
    const auto& out = *tensor_args.optional_output;
    TT_FATAL(out.storage_type() == StorageType::DEVICE, "isunique: out must be on a device");
    TT_FATAL(out.is_allocated(), "isunique: out must be allocated");
    TT_FATAL(
        out.device() == tensor_args.input_tensor.device(), "isunique: out must be on the same device as the input");
    TT_FATAL(
        out.dtype() == OUTPUT_DTYPE, "isunique: out dtype must be UINT32, got {}", enchantum::to_string(out.dtype()));
    TT_FATAL(out.layout() == Layout::ROW_MAJOR, "isunique: out must be ROW_MAJOR");
    TT_FATAL(!out.is_sharded(), "isunique: sharded out is not supported");
    TT_FATAL(
        out.memory_config() == args.output_memory_config,
        "isunique: memory_config {} does not match the memory config {} of out",
        args.output_memory_config,
        out.memory_config());
    TT_FATAL(
        out.logical_shape() == spec.logical_shape() && out.padded_shape() == spec.logical_shape(),
        "isunique: out shape must be {}, got logical {} padded {}",
        spec.logical_shape(),
        out.logical_shape(),
        out.padded_shape());
    return out;
}

Tensor isunique(
    const Tensor& input,
    std::optional<int32_t> dim,
    bool keepdim,
    const tt::tt_metal::MemoryConfig& output_memory_config,
    const std::optional<Tensor>& optional_output,
    DataType value_dtype) {
    const auto operation_attributes = IsUniqueParams{
        .dim = dim,
        .keepdim = keepdim,
        .output_memory_config = output_memory_config,
        .value_dtype = value_dtype,
    };
    const auto tensor_args = IsUniqueInputs{
        .input_tensor = input,
        .optional_output = optional_output,
    };
    if (IsUniqueDeviceOperation::compute_output_specs(operation_attributes, tensor_args).logical_shape().volume() ==
        0) {
        IsUniqueDeviceOperation::validate_on_program_cache_miss(operation_attributes, tensor_args);
        return IsUniqueDeviceOperation::create_output_tensors(operation_attributes, tensor_args);
    }
    return ttnn::device_operation::launch<IsUniqueDeviceOperation>(operation_attributes, tensor_args);
}

}  // namespace ttnn::experimental::prim

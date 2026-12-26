// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "bernoulli_device_operation.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include <tt_stl/reflection.hpp>

namespace ttnn::operations::bernoulli {

void BernoulliDeviceOperation::validate_inputs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& input = tensor_args.input;
    const auto& output = tensor_args.output;

    TT_FATAL(
        operation_attributes.dtype == DataType::BFLOAT16 || operation_attributes.dtype == DataType::FLOAT32,
        "Bernoulli: Output dtype must be Float32 or Bfloat16");
    TT_FATAL(input.storage_type() == StorageType::DEVICE, "Bernoulli: Input tensor need to be on device");
    TT_FATAL(input.is_allocated(), "Bernoulli: Input tensor need to be allocated in buffers on device");
    TT_FATAL((input.layout() == Layout::TILE), "Bernoulli: Input tensor must be tilized");
    TT_FATAL(
        input.dtype() == DataType::BFLOAT16 || input.dtype() == DataType::FLOAT32,
        "Bernoulli: Input tensor must be Float32 or Bfloat16");

    if (output.has_value()) {
        TT_FATAL(output.value().storage_type() == StorageType::DEVICE, "Bernoulli: Output tensor need to be on device");
        TT_FATAL(
            output.value().is_allocated(), "Bernoulli: Output tensor need to be allocated in buffers on device");
        TT_FATAL((output.value().layout() == Layout::TILE), "Bernoulli: Output tensor must be tilized");
        TT_FATAL(
            output.value().dtype() == DataType::BFLOAT16 || output.value().dtype() == DataType::FLOAT32,
            "Bernoulli: Output tensor must be Float32 or Bfloat16");
        // The program walks output tiles and reads the input tile with the same index, so the shapes must match,
        // not just the element counts.
        TT_FATAL(
            input.logical_shape() == output.value().logical_shape() &&
                input.padded_shape() == output.value().padded_shape(),
            "Bernoulli: Output and input tensor shape must be equal, got {} and {}",
            input.logical_shape(),
            output.value().logical_shape());
    }
}

void BernoulliDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    validate_inputs(operation_attributes, tensor_args);
}

BernoulliDeviceOperation::spec_return_value_t BernoulliDeviceOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    if (tensor_args.output.has_value()) {
        return tensor_args.output->tensor_spec();
    }

    auto output_shape = tensor_args.input.logical_shape();
    return tt::tt_metal::TensorSpec(
        output_shape,
        tt::tt_metal::TensorLayout(
            operation_attributes.dtype, tt::tt_metal::PageConfig(Layout::TILE), operation_attributes.memory_config));
}

BernoulliDeviceOperation::tensor_return_value_t BernoulliDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    if (tensor_args.output.has_value()) {
        return tensor_args.output.value();
    }

    return create_device_tensor(compute_output_specs(operation_attributes, tensor_args), tensor_args.input.device());
}

}  // namespace ttnn::operations::bernoulli

namespace ttnn::prim {
ttnn::operations::bernoulli::BernoulliDeviceOperation::tensor_return_value_t bernoulli(
    const Tensor& input,
    uint32_t seed,
    const std::optional<Tensor>& output,
    const std::optional<DataType>& dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config) {
    using OperationType = ttnn::operations::bernoulli::BernoulliDeviceOperation;
    TT_FATAL(input.device() != nullptr, "Bernoulli: Input tensor needs to be on device");

    auto operation_attributes = OperationType::operation_attributes_t{
        seed,
        dtype.value_or(DataType::FLOAT32),
        memory_config.value_or(input.memory_config()),
        init_device_compute_kernel_config(input.device()->arch(), compute_kernel_config, tt::tt_metal::MathFidelity::HiFi4)};
    auto tensor_args = OperationType::tensor_args_t{input, output};

    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}
}  // namespace ttnn::prim

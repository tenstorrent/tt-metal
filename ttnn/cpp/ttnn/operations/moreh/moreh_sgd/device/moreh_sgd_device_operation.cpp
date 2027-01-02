// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "moreh_sgd_device_operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/device_operation.hpp"

#include "ttnn/operations/moreh/moreh_helper_functions.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/types.hpp"

namespace ttnn::operations::moreh::moreh_sgd {
void MorehSgdOperation::validate_inputs(
    const operation_attributes_t& /*operation_attributes*/, const tensor_args_t& tensor_args) {
    const auto& params_in = tensor_args.param_in;
    const auto& grad = tensor_args.grad;

    check_tensor(params_in, "moreh_sgd", "params_in", {DataType::BFLOAT16});
    check_tensor(grad, "moreh_sgd", "grad", {DataType::BFLOAT16});

    if (tensor_args.momentum_buffer_in) {
        check_tensor(*tensor_args.momentum_buffer_in, "moreh_sgd", "momentum_buffer_in", {DataType::BFLOAT16});
    }

    if (tensor_args.param_out.has_value()) {
        check_tensor(tensor_args.param_out.value(), "moreh_sgd", "param_out", {DataType::BFLOAT16});
    }

    if (tensor_args.momentum_buffer_out.has_value()) {
        check_tensor(tensor_args.momentum_buffer_out.value(), "moreh_sgd", "momentum_buffer_out", {DataType::BFLOAT16});
    }

    const auto& param_shape = params_in.logical_shape();
    const auto check_shape = [&](const Tensor& tensor, const char* name) {
        TT_FATAL(
            tensor.logical_shape() == param_shape,
            "moreh_sgd: {} shape {} must match the param shape {}",
            name,
            tensor.logical_shape(),
            param_shape);
    };
    check_shape(grad, "grad");
    if (tensor_args.momentum_buffer_in.has_value()) {
        check_shape(tensor_args.momentum_buffer_in.value(), "momentum_buffer_in");
    }
    if (tensor_args.param_out.has_value()) {
        check_shape(tensor_args.param_out.value(), "param_out");
    }
    if (tensor_args.momentum_buffer_out.has_value()) {
        check_shape(tensor_args.momentum_buffer_out.value(), "momentum_buffer_out");
    }
};

void MorehSgdOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    validate_inputs(operation_attributes, tensor_args);
};

MorehSgdOperation::spec_return_value_t MorehSgdOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    auto input_tensor_shape = tensor_args.param_in.logical_shape();
    auto dtype = tensor_args.param_in.dtype();
    Layout layout{Layout::TILE};

    std::vector<std::optional<tt::tt_metal::TensorSpec>> ret;
    ret.reserve(2);

    if (tensor_args.param_out.has_value()) {
        ret.push_back(tensor_args.param_out->tensor_spec());
    } else {
        ret.push_back(tt::tt_metal::TensorSpec(
            input_tensor_shape, TensorLayout(dtype, PageConfig(layout), operation_attributes.param_out_memory_config)));
    }

    if (tensor_args.momentum_buffer_out.has_value()) {
        ret.push_back(tensor_args.momentum_buffer_out->tensor_spec());
    } else if (operation_attributes.momentum != 0.0f) {
        ret.push_back(tt::tt_metal::TensorSpec(
            input_tensor_shape,
            TensorLayout(dtype, PageConfig(layout), operation_attributes.momentum_buffer_out_memory_config)));
    } else {
        ret.push_back(std::nullopt);
    }

    return ret;
};

MorehSgdOperation::tensor_return_value_t MorehSgdOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& output_specs = compute_output_specs(operation_attributes, tensor_args);
    auto* device = tensor_args.param_in.device();

    std::vector<std::optional<Tensor>> ret;
    ret.reserve(2);

    if (tensor_args.param_out.has_value()) {
        ret.push_back(tensor_args.param_out);
    } else {
        ret.push_back(create_device_tensor(*output_specs[0], device));
    }

    if (tensor_args.momentum_buffer_out.has_value()) {
        ret.push_back(tensor_args.momentum_buffer_out);
    } else if (output_specs[1].has_value()) {
        ret.push_back(create_device_tensor(*output_specs[1], device));
    } else {
        ret.push_back(std::nullopt);
    }

    return ret;
}
}  // namespace ttnn::operations::moreh::moreh_sgd

namespace ttnn::prim {
ttnn::operations::moreh::moreh_sgd::MorehSgdOperation::tensor_return_value_t moreh_sgd(
    const Tensor& param_in,
    const Tensor& grad,
    const std::optional<Tensor>& momentum_buffer_in,
    const std::optional<Tensor>& param_out,
    const std::optional<Tensor>& momentum_buffer_out,
    float lr,
    float momentum,
    float dampening,
    float weight_decay,
    bool nesterov,
    bool momentum_initialized,
    const std::optional<MemoryConfig>& param_out_memory_config,
    const std::optional<MemoryConfig>& momentum_buffer_out_memory_config,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config) {
    using OperationType = ttnn::operations::moreh::moreh_sgd::MorehSgdOperation;
    operations::check_tensor_on_device(param_in, "moreh_sgd", "param_in");
    auto operation_attributes = OperationType::operation_attributes_t{
        lr,
        momentum,
        dampening,
        weight_decay,
        nesterov,
        momentum_initialized,
        param_out_memory_config.value_or(param_in.memory_config()),
        momentum_buffer_out_memory_config.value_or(param_in.memory_config()),
        init_device_compute_kernel_config(param_in.device()->arch(), compute_kernel_config, tt::tt_metal::MathFidelity::HiFi4)};
    auto tensor_args = OperationType::tensor_args_t{param_in, grad, momentum_buffer_in, param_out, momentum_buffer_out};
    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}
}  // namespace ttnn::prim

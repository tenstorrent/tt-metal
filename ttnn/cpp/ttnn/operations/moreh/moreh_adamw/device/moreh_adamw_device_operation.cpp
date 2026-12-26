// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "moreh_adamw_device_operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

#include <optional>

#include "ttnn/operations/moreh/moreh_helper_functions.hpp"
#include "ttnn/tensor/types.hpp"
#include "ttnn/device_operation.hpp"

namespace ttnn::operations::moreh::moreh_adamw {

void MorehAdamWDeviceOperation::validate_inputs(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    check_tensor(tensor_args.param_in, "moreh_adamw", "param_in", {DataType::BFLOAT16, DataType::BFLOAT8_B});
    check_tensor(tensor_args.grad, "moreh_adamw", "grad", {DataType::BFLOAT16, DataType::BFLOAT8_B});
    check_tensor(tensor_args.exp_avg_in, "moreh_adamw", "exp_avg_in", {DataType::BFLOAT16, DataType::BFLOAT8_B});
    check_tensor(tensor_args.exp_avg_sq_in, "moreh_adamw", "exp_avg_sq_in", {DataType::BFLOAT16, DataType::BFLOAT8_B});

    if (tensor_args.max_exp_avg_sq_in.has_value()) {
        check_tensor(
            tensor_args.max_exp_avg_sq_in.value(),
            "moreh_adamw",
            "max_exp_avg_sq_in",
            {DataType::BFLOAT16, DataType::BFLOAT8_B});
    }

    if (tensor_args.param_out.has_value()) {
        check_tensor(
            tensor_args.param_out.value(), "moreh_adamw", "param_out", {DataType::BFLOAT16, DataType::BFLOAT8_B});
    }
    if (tensor_args.exp_avg_out.has_value()) {
        check_tensor(
            tensor_args.exp_avg_out.value(), "moreh_adamw", "exp_avg_out", {DataType::BFLOAT16, DataType::BFLOAT8_B});
    }
    if (tensor_args.exp_avg_sq_out.has_value()) {
        check_tensor(
            tensor_args.exp_avg_sq_out.value(),
            "moreh_adamw",
            "exp_avg_sq_out",
            {DataType::BFLOAT16, DataType::BFLOAT8_B});
    }
    if (tensor_args.max_exp_avg_sq_out.has_value()) {
        check_tensor(
            tensor_args.max_exp_avg_sq_out.value(),
            "moreh_adamw",
            "max_exp_avg_sq_out",
            {DataType::BFLOAT16, DataType::BFLOAT8_B});
    }

    // The program sizes and formats every buffer from param_in, so each preallocated output must match it.
    for (const auto* out :
         {&tensor_args.param_out,
          &tensor_args.exp_avg_out,
          &tensor_args.exp_avg_sq_out,
          &tensor_args.max_exp_avg_sq_out}) {
        if (out->has_value()) {
            TT_FATAL(
                (*out)->dtype() == tensor_args.param_in.dtype(),
                "moreh_adamw: output dtype {} must match the param_in dtype {}",
                (*out)->dtype(),
                tensor_args.param_in.dtype());
        }
    }

    // The reader fills the scalar/intermediate CBs (which take param_in's format unless fp32_dest_acc_en)
    // with raw 16/32-bit tiles, which a block-float page can neither hold nor represent.
    if (tensor_args.param_in.dtype() == DataType::BFLOAT8_B) {
        const auto fp32_dest_acc_en = std::get<2>(
            get_compute_kernel_config_args(tensor_args.param_in.device()->arch(), attributes.compute_kernel_config));
        TT_FATAL(
            fp32_dest_acc_en,
            "moreh_adamw: param_in of dtype BFLOAT8_B requires compute_kernel_config.fp32_dest_acc_en = true");
    }

    const auto& param_shape = tensor_args.param_in.logical_shape();
    const auto check_shape = [&](const Tensor& tensor, const char* name) {
        TT_FATAL(
            tensor.logical_shape() == param_shape,
            "moreh_adamw: {} shape {} must match the param shape {}",
            name,
            tensor.logical_shape(),
            param_shape);
    };
    check_shape(tensor_args.grad, "grad");
    check_shape(tensor_args.exp_avg_in, "exp_avg_in");
    check_shape(tensor_args.exp_avg_sq_in, "exp_avg_sq_in");
    if (tensor_args.max_exp_avg_sq_in.has_value()) {
        check_shape(tensor_args.max_exp_avg_sq_in.value(), "max_exp_avg_sq_in");
    }
    if (tensor_args.param_out.has_value()) {
        check_shape(tensor_args.param_out.value(), "param_out");
    }
    if (tensor_args.exp_avg_out.has_value()) {
        check_shape(tensor_args.exp_avg_out.value(), "exp_avg_out");
    }
    if (tensor_args.exp_avg_sq_out.has_value()) {
        check_shape(tensor_args.exp_avg_sq_out.value(), "exp_avg_sq_out");
    }
    if (tensor_args.max_exp_avg_sq_out.has_value()) {
        check_shape(tensor_args.max_exp_avg_sq_out.value(), "max_exp_avg_sq_out");
    }
}

void MorehAdamWDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    validate_inputs(attributes, tensor_args);
}

MorehAdamWDeviceOperation::spec_return_value_t MorehAdamWDeviceOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    auto output_shape = tensor_args.param_in.logical_shape();
    auto dtype = tensor_args.param_in.dtype();
    auto memory_config = operation_attributes.memory_config;

    std::vector<std::optional<tt::tt_metal::TensorSpec>> result;
    result.reserve(4);
    tt::tt_metal::TensorSpec outSpec(output_shape, TensorLayout(dtype, PageConfig(Layout::TILE), memory_config));

    if (tensor_args.param_out.has_value()) {
        result.push_back(tensor_args.param_out->tensor_spec());
    } else {
        result.push_back(outSpec);
    }

    if (tensor_args.exp_avg_out.has_value()) {
        result.push_back(tensor_args.exp_avg_out->tensor_spec());
    } else {
        result.push_back(outSpec);
    }

    if (tensor_args.exp_avg_sq_out.has_value()) {
        result.push_back(tensor_args.exp_avg_sq_out->tensor_spec());
    } else {
        result.push_back(outSpec);
    }

    if (tensor_args.max_exp_avg_sq_out.has_value()) {
        result.push_back(tensor_args.max_exp_avg_sq_out->tensor_spec());
    } else if (operation_attributes.amsgrad) {
        result.push_back(outSpec);
    } else {
        result.push_back(std::nullopt);
    }

    return result;
}

MorehAdamWDeviceOperation::tensor_return_value_t MorehAdamWDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    auto output_specs = compute_output_specs(operation_attributes, tensor_args);
    auto* device = tensor_args.param_in.device();

    tensor_return_value_t result;

    if (tensor_args.param_out.has_value()) {
        result.push_back(tensor_args.param_out);
    } else {
        result.push_back(create_device_tensor(*output_specs[0], device));
    }

    if (tensor_args.exp_avg_out.has_value()) {
        result.push_back(tensor_args.exp_avg_out);
    } else {
        result.push_back(create_device_tensor(*output_specs[1], device));
    }

    if (tensor_args.exp_avg_sq_out.has_value()) {
        result.push_back(tensor_args.exp_avg_sq_out);
    } else {
        result.push_back(create_device_tensor(*output_specs[2], device));
    }

    if (tensor_args.max_exp_avg_sq_out.has_value()) {
        result.push_back(tensor_args.max_exp_avg_sq_out);
    } else if (output_specs[3].has_value()) {
        result.push_back(create_device_tensor(*output_specs[3], device));
    } else {
        result.push_back(std::nullopt);
    }

    return result;
}
}  // namespace ttnn::operations::moreh::moreh_adamw

namespace ttnn::prim {
ttnn::operations::moreh::moreh_adamw::MorehAdamWDeviceOperation::tensor_return_value_t moreh_adamw(
    const Tensor& param_in,
    const Tensor& grad,
    const Tensor& exp_avg_in,
    const Tensor& exp_avg_sq_in,
    std::optional<float> lr,
    std::optional<float> beta1,
    std::optional<float> beta2,
    std::optional<float> eps,
    std::optional<float> weight_decay,
    std::optional<uint32_t> step,
    std::optional<bool> amsgrad,
    const std::optional<Tensor>& max_exp_avg_sq_in,
    const std::optional<Tensor>& param_out,
    const std::optional<Tensor>& exp_avg_out,
    const std::optional<Tensor>& exp_avg_sq_out,
    const std::optional<Tensor>& max_exp_avg_sq_out,
    const std::optional<ttnn::MemoryConfig>& memory_config,
    std::optional<const DeviceComputeKernelConfig> compute_kernel_config) {
    using OperationType = ttnn::operations::moreh::moreh_adamw::MorehAdamWDeviceOperation;
    operations::check_tensor_on_device(param_in, "moreh_adamw", "param_in");
    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{
            .lr = lr.value_or(0.001f),
            .beta1 = beta1.value_or(0.9f),
            .beta2 = beta2.value_or(0.999f),
            .eps = eps.value_or(1e-8f),
            .weight_decay = weight_decay.value_or(1e-2f),
            .step = step.value_or(0),
            .amsgrad = amsgrad.value_or(false),
            .memory_config = memory_config.value_or(param_in.memory_config()),
            .compute_kernel_config = init_device_compute_kernel_config(
                param_in.device()->arch(), compute_kernel_config, tt::tt_metal::MathFidelity::HiFi4)},
        OperationType::tensor_args_t{
            .param_in = param_in,
            .grad = grad,
            .exp_avg_in = exp_avg_in,
            .exp_avg_sq_in = exp_avg_sq_in,
            .max_exp_avg_sq_in = max_exp_avg_sq_in,
            .param_out = param_out,
            .exp_avg_out = exp_avg_out,
            .exp_avg_sq_out = exp_avg_sq_out,
            .max_exp_avg_sq_out = max_exp_avg_sq_out});
}
}  // namespace ttnn::prim

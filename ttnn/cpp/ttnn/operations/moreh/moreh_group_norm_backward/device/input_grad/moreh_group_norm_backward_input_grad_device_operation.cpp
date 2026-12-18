// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "moreh_group_norm_backward_input_grad_device_operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

#include "ttnn/device_operation.hpp"
#include "ttnn/operations/moreh/moreh_helper_functions.hpp"

namespace ttnn::operations::moreh::moreh_group_norm_backward {
namespace {

uint64_t expected_mean_rstd_volume_input_grad(const Tensor& output_grad, uint32_t num_groups) {
    return static_cast<uint64_t>(output_grad.logical_shape()[0]) * num_groups;
}

}  // namespace

void MorehGroupNormBackwardInputGradOperation::validate_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& output_grad = tensor_args.output_grad;
    const auto& input = tensor_args.input;
    const auto& mean = tensor_args.mean;
    const auto& rstd = tensor_args.rstd;

    const auto& input_grad = tensor_args.input_grad;

    const auto& gamma = tensor_args.gamma;

    auto num_groups = operation_attributes.num_groups;

    check_tensor(output_grad, "moreh_group_norm_backward_input_grad", "output_grad");
    check_tensor(input, "moreh_group_norm_backward_input_grad", "input");
    check_tensor(mean, "moreh_group_norm_backward_input_grad", "mean");
    check_tensor(rstd, "moreh_group_norm_backward_input_grad", "rstd");

    check_tensor(input_grad, "moreh_group_norm_backward_input_grad", "input_grad");

    check_tensor(gamma, "moreh_group_norm_backward_input_grad", "gamma");

    // output_grad (N, C, H, W)
    TT_FATAL(num_groups > 0, "num_groups must be greater than 0.");
    auto C = output_grad.padded_shape()[1];
    TT_FATAL(C % num_groups == 0, "output_grad_shape[1] must be divisible by num_groups.");
    // input (N, C, H, W)
    C = input.padded_shape()[1];
    TT_FATAL(C % num_groups == 0, "input_shape[1] must be divisible by num_groups.");
    // input_grad (N, C, H, W)
    if (input_grad.has_value()) {
        C = input_grad.value().padded_shape()[1];
        TT_FATAL(C % num_groups == 0, "input_grad_shape[1] must be divisible by num_groups.");
    }
    // gamma (1, 1, 1, C), with C the input's channel count: the reader loads one value per input
    // channel, so a narrower gamma would be read past its end.
    if (gamma.has_value()) {
        const auto input_channels = input.logical_shape()[1];
        const auto& gamma_shape = gamma.value().logical_shape();
        TT_FATAL(
            gamma_shape[-1] == input_channels && gamma_shape.volume() == input_channels,
            "moreh_group_norm_backward: gamma shape {} must be (1, 1, 1, {}) to match the input's channels",
            gamma_shape,
            input_channels);
    }

    // mean (1, 1, N, num_groups)
    TT_FATAL(mean.logical_shape()[-1] == num_groups, "mean_shape[-1] must match num_groups.");
    TT_FATAL(
        mean.logical_volume() == expected_mean_rstd_volume_input_grad(output_grad, num_groups),
        "mean must have logical volume {}. Got {}.",
        expected_mean_rstd_volume_input_grad(output_grad, num_groups),
        mean.logical_volume());
    // rstd (1, 1, N, num_groups)
    TT_FATAL(rstd.logical_shape()[-1] == num_groups, "rstd_shape[-1] must match num_groups.");
    TT_FATAL(
        rstd.logical_volume() == expected_mean_rstd_volume_input_grad(output_grad, num_groups),
        "rstd must have logical volume {}. Got {}.",
        expected_mean_rstd_volume_input_grad(output_grad, num_groups),
        rstd.logical_volume());
}

void MorehGroupNormBackwardInputGradOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    validate_tensors(operation_attributes, tensor_args);
}

MorehGroupNormBackwardInputGradOperation::spec_return_value_t
MorehGroupNormBackwardInputGradOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    if (tensor_args.input_grad.has_value()) {
        return {tensor_args.input_grad->tensor_spec()};
    }
    return tt::tt_metal::TensorSpec(
        tensor_args.output_grad.logical_shape(),
        TensorLayout(
            tensor_args.output_grad.dtype(), PageConfig(Layout::TILE), operation_attributes.input_grad_memory_config));
}

MorehGroupNormBackwardInputGradOperation::tensor_return_value_t
MorehGroupNormBackwardInputGradOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    if (tensor_args.input_grad.has_value()) {
        return {tensor_args.input_grad.value()};
    }

    return create_device_tensor(
        compute_output_specs(operation_attributes, tensor_args), tensor_args.output_grad.device());
}

}  // namespace ttnn::operations::moreh::moreh_group_norm_backward

namespace ttnn::prim {
ttnn::operations::moreh::moreh_group_norm_backward::MorehGroupNormBackwardInputGradOperation::tensor_return_value_t
moreh_group_norm_backward_input_grad(
    const Tensor& output_grad,
    const Tensor& input,
    const Tensor& mean,
    const Tensor& rstd,
    uint32_t num_groups,
    const std::optional<const Tensor>& gamma,
    const std::optional<const Tensor>& input_grad,
    const std::optional<MemoryConfig>& input_grad_memory_config,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config) {
    using OperationType =
        ttnn::operations::moreh::moreh_group_norm_backward::MorehGroupNormBackwardInputGradOperation;
    operations::check_tensor_on_device(input, "moreh_group_norm_backward", "input");
    const auto arch = input.device()->arch();
    // Due to hardware bug (#38306), HiFi4 + fp32_dest_acc_en can sometime produce incorrect results on Wormhole.
    // Use HiFi3 when fp32_dest_acc_en is True on Wormhole (less likely to give bad results).
    const auto math_fidelity =
        arch == tt::ARCH::WORMHOLE_B0 ? tt::tt_metal::MathFidelity::HiFi3 : tt::tt_metal::MathFidelity::HiFi4;
    ttnn::verify_numerical_configuration(arch, compute_kernel_config);
    OperationType::operation_attributes_t operation_attributes{
        num_groups,
        input_grad_memory_config.value_or(output_grad.memory_config()),
        init_device_compute_kernel_config(
            arch,
            compute_kernel_config,
            math_fidelity,
            /*default_approx_mode=*/true,
            /*default_fp32_acc=*/true)};
    OperationType::tensor_args_t tensor_args{output_grad, input, mean, rstd, gamma, input_grad};
    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}
}  // namespace ttnn::prim

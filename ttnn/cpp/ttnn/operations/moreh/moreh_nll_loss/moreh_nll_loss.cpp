
// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "moreh_nll_loss.hpp"

#include "moreh_nll_loss_helper.hpp"
#include "moreh_nll_loss_step1/device/moreh_nll_loss_step1_device_operation.hpp"
#include "moreh_nll_loss_step2/device/moreh_nll_loss_step2_device_operation.hpp"
#include "ttnn/operations/moreh/moreh_helper_functions.hpp"

namespace ttnn {

Tensor moreh_nll_loss(
    const Tensor& input_tensor,
    const Tensor& target_tensor,
    const std::string& reduction,
    const std::optional<Tensor>& weight_tensor,
    const std::optional<Tensor>& divisor_tensor,
    const std::optional<Tensor>& output_tensor,
    const int32_t ignore_index,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config) {
    using namespace operations::moreh;

    ttnn::operations::check_tensor_on_device(target_tensor, "moreh_nll_loss", "target_tensor");
    const auto compute_kernel_config_val =
        init_device_compute_kernel_config(target_tensor.device()->arch(), compute_kernel_config, tt::tt_metal::MathFidelity::HiFi4);
    if (reduction == MEAN) {
        TT_FATAL(divisor_tensor.has_value(), "Divisor tensor must not be empty");

        const Tensor& step1_result = prim::moreh_nll_loss_step1(
            target_tensor,
            weight_tensor,
            ignore_index,
            reduction,
            output_tensor.has_value() ? output_tensor.value().dtype() : input_tensor.dtype(),
            input_tensor.logical_shape()[1],
            memory_config,
            compute_kernel_config_val);

        operations::sum_with_moreh_shape(
            step1_result,
            operations::get_dim(std::nullopt, step1_result.logical_shape().rank()),
            false,
            divisor_tensor,
            memory_config,
            compute_kernel_config_val);

        const Tensor& step2_result = prim::moreh_nll_loss_step2(
            input_tensor,
            target_tensor,
            reduction,
            weight_tensor,
            divisor_tensor,
            output_tensor,
            ignore_index,
            memory_config,
            compute_kernel_config_val);
        return operations::sum_with_moreh_shape(
            step2_result,
            operations::get_dim(std::nullopt, step2_result.logical_shape().rank()),
            false,
            output_tensor,
            memory_config,
            compute_kernel_config_val);
    }
    if (reduction == SUM) {
        const Tensor& step2_result = prim::moreh_nll_loss_step2(
            input_tensor,
            target_tensor,
            reduction,
            weight_tensor,
            std::nullopt,
            output_tensor,
            ignore_index,
            memory_config,
            compute_kernel_config_val);
        return operations::sum_with_moreh_shape(
            step2_result,
            operations::get_dim(std::nullopt, step2_result.logical_shape().rank()),
            false,
            output_tensor,
            memory_config,
            compute_kernel_config_val);
    }

    return prim::moreh_nll_loss_step2(
        input_tensor,
        target_tensor,
        reduction,
        weight_tensor,
        std::nullopt,
        output_tensor,
        ignore_index,
        memory_config,
        compute_kernel_config_val);
}

}  // namespace ttnn

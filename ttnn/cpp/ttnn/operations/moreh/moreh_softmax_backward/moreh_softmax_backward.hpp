// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "ttnn/operations/moreh/moreh_softmax_backward/device/moreh_softmax_backward_device_operation.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/types.hpp"

namespace ttnn {

[[deprecated(
    "moreh_softmax_backward is deprecated and will be removed. For the last dimension, use "
    "ttml::metal::softmax_backward from tt-train.")]]
Tensor moreh_softmax_backward(
    const Tensor& output_tensor,
    const Tensor& output_grad_tensor,
    uint32_t dim,
    const std::optional<Tensor>& input_grad_tensor = std::nullopt,
    ttnn::operations::moreh::moreh_softmax_backward::MorehSoftmaxBackwardOp op =
        ttnn::operations::moreh::moreh_softmax_backward::MorehSoftmaxBackwardOp::SOFTMAX,
    ttnn::operations::moreh::moreh_softmax_backward::MorehSoftmaxBackwardOpParallelizationStrategy strategy =
        ttnn::operations::moreh::moreh_softmax_backward::MorehSoftmaxBackwardOpParallelizationStrategy::NONE,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config = std::nullopt);

[[deprecated(
    "moreh_softmin_backward is deprecated and will be removed. For the last dimension, negate "
    "ttml::metal::softmax_backward from tt-train.")]]
Tensor moreh_softmin_backward(
    const Tensor& output_tensor,
    const Tensor& output_grad_tensor,
    uint32_t dim,
    const std::optional<Tensor>& input_grad_tensor = std::nullopt,
    ttnn::operations::moreh::moreh_softmax_backward::MorehSoftmaxBackwardOp op =
        ttnn::operations::moreh::moreh_softmax_backward::MorehSoftmaxBackwardOp::SOFTMIN,
    ttnn::operations::moreh::moreh_softmax_backward::MorehSoftmaxBackwardOpParallelizationStrategy strategy =
        ttnn::operations::moreh::moreh_softmax_backward::MorehSoftmaxBackwardOpParallelizationStrategy::NONE,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config = std::nullopt);

[[deprecated(
    "moreh_logsoftmax_backward is deprecated and will be removed. Use ttml::ops::log_softmax from tt-train, whose "
    "autograd backward computes this gradient.")]]
Tensor moreh_logsoftmax_backward(
    const Tensor& output_tensor,
    const Tensor& output_grad_tensor,
    uint32_t dim,
    const std::optional<Tensor>& input_grad_tensor = std::nullopt,
    ttnn::operations::moreh::moreh_softmax_backward::MorehSoftmaxBackwardOp op =
        ttnn::operations::moreh::moreh_softmax_backward::MorehSoftmaxBackwardOp::LOGSOFTMAX,
    ttnn::operations::moreh::moreh_softmax_backward::MorehSoftmaxBackwardOpParallelizationStrategy strategy =
        ttnn::operations::moreh::moreh_softmax_backward::MorehSoftmaxBackwardOpParallelizationStrategy::NONE,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config = std::nullopt);

}  // namespace ttnn

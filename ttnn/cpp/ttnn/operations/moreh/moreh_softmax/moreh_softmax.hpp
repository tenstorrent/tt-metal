// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "ttnn/operations/moreh/moreh_softmax/device/moreh_softmax_device_operation.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/types.hpp"

namespace ttnn {

[[deprecated("moreh_softmax is deprecated and will be removed. Use ttnn::softmax.")]]
Tensor moreh_softmax(
    const Tensor& input_tensor,
    uint32_t dim,
    const std::optional<Tensor>& output_tensor = std::nullopt,
    operations::moreh::moreh_softmax::MorehSoftmaxOp op = operations::moreh::moreh_softmax::MorehSoftmaxOp::SOFTMAX,
    operations::moreh::moreh_softmax::MorehSoftmaxOpParallelizationStrategy strategy =
        operations::moreh::moreh_softmax::MorehSoftmaxOpParallelizationStrategy::NONE,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config = std::nullopt);

[[deprecated("moreh_softmin is deprecated and will be removed. Use ttnn::softmax of the negated input.")]]
Tensor moreh_softmin(
    const Tensor& input_tensor,
    uint32_t dim,
    const std::optional<Tensor>& output_tensor = std::nullopt,
    operations::moreh::moreh_softmax::MorehSoftmaxOp op = operations::moreh::moreh_softmax::MorehSoftmaxOp::SOFTMIN,
    operations::moreh::moreh_softmax::MorehSoftmaxOpParallelizationStrategy strategy =
        operations::moreh::moreh_softmax::MorehSoftmaxOpParallelizationStrategy::NONE,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config = std::nullopt);

[[deprecated("moreh_logsoftmax is deprecated and will be removed. Use ttml::ops::log_softmax from tt-train.")]]
Tensor moreh_logsoftmax(
    const Tensor& input_tensor,
    uint32_t dim,
    const std::optional<Tensor>& output_tensor = std::nullopt,
    operations::moreh::moreh_softmax::MorehSoftmaxOp op = operations::moreh::moreh_softmax::MorehSoftmaxOp::LOGSOFTMAX,
    operations::moreh::moreh_softmax::MorehSoftmaxOpParallelizationStrategy strategy =
        operations::moreh::moreh_softmax::MorehSoftmaxOpParallelizationStrategy::NONE,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config = std::nullopt);

}  // namespace ttnn

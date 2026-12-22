// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/operation.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/tensor/tensor.hpp"

#include <optional>
#include <utility>
#include <vector>

namespace tt::operations::primary {

using namespace tt_metal;

ttnn::Tensor prod_nc(
    const ttnn::Tensor& input,
    const ttnn::Tensor& output,
    ttsl::SmallVector<int64_t>& dims,
    const MemoryConfig& output_mem_config = tt::tt_metal::operation::DEFAULT_OUTPUT_MEMORY_CONFIG,
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config = std::nullopt,
    bool fast_and_approximate_mode = false);

}  // namespace tt::operations::primary

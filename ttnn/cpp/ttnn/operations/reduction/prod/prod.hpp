// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/types.hpp"

namespace ttnn {

Tensor prod(
    const Tensor& input,
    std::optional<int64_t> dim = std::nullopt,
    bool keepdim = false,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config = std::nullopt,
    // When false (default), the product is taken on the SFPU; true selects the faster FPU path.
    bool fast_and_approximate_mode = false);

Tensor prod(
    const Tensor& input,
    const Tensor& output,
    ttsl::SmallVector<int64_t>& dims,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config = std::nullopt,
    bool fast_and_approximate_mode = false);

}  // namespace ttnn

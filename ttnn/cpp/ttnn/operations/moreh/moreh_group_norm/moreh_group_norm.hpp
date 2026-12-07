// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/types.hpp"

namespace ttnn {

[[deprecated("moreh_group_norm is deprecated and will be removed after 2026-12-30. Use ttnn::group_norm instead.")]]
std::vector<std::optional<Tensor>> moreh_group_norm(
    const Tensor& input,
    uint32_t num_groups,
    float eps = 1e-5f,
    const std::optional<const Tensor>& gamma = std::nullopt,
    const std::optional<const Tensor>& beta = std::nullopt,
    const std::vector<bool>& are_required_outputs = {true, false, false},
    const std::optional<const Tensor>& output = std::nullopt,
    const std::optional<const Tensor>& mean = std::nullopt,
    const std::optional<const Tensor>& rstd = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<MemoryConfig>& mean_memory_config = std::nullopt,
    const std::optional<MemoryConfig>& rstd_memory_config = std::nullopt,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config = std::nullopt);

}  // namespace ttnn

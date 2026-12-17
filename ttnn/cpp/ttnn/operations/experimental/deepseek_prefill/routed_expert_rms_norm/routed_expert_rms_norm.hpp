// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Per-expert output RMSNorm over the routed experts' shared output buffer, in place:
//
//   y[r] <- y[r] / sqrt(mean_j(y[r][j]^2) + epsilon) * gammas[e]
//
// for every row r of local expert e's region. Each device reads
//   g = global_expert_idx_table[e], expert_region_offsets[g], expert_token_counts[g]
// from its own DRAM and normalizes only the ceil_tile(count) tile-rows starting at the
// region offset, so the work follows the real token count with no host sync. Rows outside
// those tile-rows are left untouched. Returns y.

#pragma once

#include <optional>
#include <vector>

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::routed_expert_rms_norm {

ttnn::Tensor routed_expert_rms_norm(
    const ttnn::Tensor& y,
    const ttnn::Tensor& expert_region_offsets,
    const ttnn::Tensor& expert_token_counts,
    const ttnn::Tensor& global_expert_idx_table,
    const std::vector<ttnn::Tensor>& gammas,
    float epsilon,
    const std::optional<const ttnn::DeviceComputeKernelConfig>& compute_kernel_config = std::nullopt);

}  // namespace ttnn::operations::experimental::deepseek_prefill::routed_expert_rms_norm

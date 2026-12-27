// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <vector>

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::experimental::kda {

std::vector<ttnn::Tensor> prepare_chunk_recurrence(
    const ttnn::Tensor& q,
    const ttnn::Tensor& k,
    const ttnn::Tensor& v,
    const ttnn::Tensor& g,
    const ttnn::Tensor& beta,
    uint32_t num_heads,
    const std::optional<ttnn::MemoryConfig>& memory_config = std::nullopt,
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config = std::nullopt,
    uint32_t output_bf16_mask = 0,
    const std::optional<Tensor>& actual_start = std::nullopt,
    const std::optional<Tensor>& actual_end = std::nullopt,
    uint32_t sequence_parallel_axis = 0,
    float gate_scale = 1.0F,
    uint32_t beta_logits_column_offset = 0,
    uint32_t output_l1_mask = 0,
    uint32_t updates_per_token = 1,
    uint32_t heads_per_group = 1);

}  // namespace ttnn::experimental::kda

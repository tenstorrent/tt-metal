// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <vector>

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::experimental::kda {

std::vector<ttnn::Tensor> recurrent_chunk_scan(
    const ttnn::Tensor& v_beta,
    const ttnn::Tensor& kd,
    const ttnn::Tensor& q_decay,
    const ttnn::Tensor& intra,
    const ttnn::Tensor& k_dec_t,
    const ttnn::Tensor& final_decay,
    const ttnn::Tensor& t_inv,
    const ttnn::Tensor& group_entry_states,
    const ttnn::Tensor& actual_start,
    const ttnn::Tensor& tail_entry_states,
    uint32_t groups_per_head = 1,
    const std::optional<ttnn::MemoryConfig>& memory_config = std::nullopt,
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config = std::nullopt,
    uint32_t sequence_parallel_axis = 0,
    const std::optional<Tensor>& actual_end = std::nullopt);

std::vector<ttnn::Tensor> summarize_chunk_recurrence(
    const ttnn::Tensor& v_beta,
    const ttnn::Tensor& kd,
    const ttnn::Tensor& q_decay,
    const ttnn::Tensor& intra,
    const ttnn::Tensor& k_dec_t,
    const ttnn::Tensor& final_decay,
    const ttnn::Tensor& t_inv,
    const ttnn::Tensor& actual_start,
    uint32_t groups_per_head = 1,
    const std::optional<ttnn::MemoryConfig>& memory_config = std::nullopt,
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config = std::nullopt,
    uint32_t sequence_parallel_axis = 0,
    const std::optional<Tensor>& actual_end = std::nullopt,
    bool tail = false,
    bool init = true,
    bool emit_outputs = false,
    const std::optional<ttnn::MemoryConfig>& emit_memory_config = std::nullopt,
    bool parallel_paths = false,
    bool share_state_storage = false);

}  // namespace ttnn::experimental::kda

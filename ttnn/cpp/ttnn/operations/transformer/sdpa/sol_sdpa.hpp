// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/ccl_host_types.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/transformer/sdpa_config.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::transformer {

// Unified single-device Sol-Attn (arXiv:2607.24027v1, Algorithm 1):
// Lightweight block pooling & query-dependent threshold prep followed by a single-pass
// on-the-fly routing + proxy-score-reuse sparse attention kernel (zero O(N_b^2) DRAM mask).
ttnn::Tensor sol_sdpa(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const ttnn::Tensor& input_tensor_v,
    float tau = 1.0f,
    const std::string& thresh_type = "diag",
    std::optional<float> scale = std::nullopt,
    std::optional<std::size_t> logical_n = std::nullopt,
    const std::optional<ttnn::Tensor>& logical_n_tensor = std::nullopt,
    int32_t band = 1,
    uint32_t sink_tokens = 0,
    const std::optional<std::vector<std::pair<uint32_t, uint32_t>>>& sink_ranges = std::nullopt,
    bool dense_prefix_queries = false,
    const std::optional<ttnn::Tensor>& exact_block_mask = std::nullopt,
    uint32_t block_size = 64,
    const std::optional<operations::transformer::SDPAProgramConfig>& program_config = std::nullopt,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config = std::nullopt,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config = std::nullopt,
    const std::optional<ttnn::Tensor>& density_stats = std::nullopt);

// Unified sequence-parallel ring Sol-Attn (SP > 1) with fused ring all-gather of K/V:
// Pools local Q/K/V, all-gathers compact pooled KC/VC across cluster_axis, computes
// query-dependent thresholds (diag Eq. 15 or exact Eq. 5), then runs the unified
// on-the-fly routing + proxy-score-reuse kernel overlapped with the K/V ring all-gather.
ttnn::Tensor sol_ring_sdpa(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const ttnn::Tensor& input_tensor_v,
    ttnn::Tensor& persistent_output_buffer_k,
    ttnn::Tensor& persistent_output_buffer_v,
    std::size_t logical_n,
    operations::transformer::SDPAProgramConfig program_config,
    int32_t dim,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    uint32_t num_links,
    uint32_t cluster_axis,
    const MeshDevice& mesh_device,
    ttnn::ccl::Topology topology,
    std::optional<tt::tt_metal::SubDeviceId> subdevice_id,
    CoreCoord ccl_core_grid_offset,
    std::optional<float> scale = std::nullopt,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config = std::nullopt,
    ttnn::ccl::CoreAllocationStrategy core_allocation_strategy = ttnn::ccl::CoreAllocationStrategy::ROW_MAJOR,
    float tau = 1.0f,
    const std::string& thresh_type = "diag",
    int32_t band = 1,
    uint32_t sink_tokens = 0,
    const std::optional<std::vector<std::pair<uint32_t, uint32_t>>>& sink_ranges = std::nullopt,
    bool dense_prefix_queries = false,
    const std::optional<ttnn::Tensor>& exact_block_mask = std::nullopt,
    const std::optional<ttnn::Tensor>& logical_n_tensor = std::nullopt,
    uint32_t block_size = 64,
    const std::optional<std::vector<GlobalSemaphore>>& pooled_ag_semaphores = std::nullopt,
    const std::optional<ttnn::Tensor>& density_stats = std::nullopt);

}  // namespace ttnn::transformer

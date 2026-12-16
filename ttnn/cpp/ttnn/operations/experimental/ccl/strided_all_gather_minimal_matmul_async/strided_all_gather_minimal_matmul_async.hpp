// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/vocabulary/core_coord.hpp>
#include "ttnn/operations/experimental/ccl/strided_all_gather_minimal_matmul_async/device/strided_all_gather_minimal_matmul_async_op.hpp"
#include "ttnn/operations/experimental/minimal_matmul/device/minimal_matmul_device_operation.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_utils.hpp"
#include "ttnn/distributed/api.hpp"

namespace ttnn::experimental {

std::vector<ttnn::Tensor> strided_all_gather_minimal_matmul_async(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& weight_tensor,
    const std::optional<ttnn::Tensor>& persistent_output_buffer,
    uint32_t dim,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    CoreCoord strided_all_gather_core_grid_offset,
    uint32_t num_links = 1,
    const std::optional<ttnn::MemoryConfig>& memory_config_ag = std::nullopt,
    ttnn::ccl::Topology topology = ttnn::ccl::Topology::Ring,
    std::optional<uint32_t> cluster_axis = std::nullopt,
    const std::optional<const Tensor>& bias = std::nullopt,
    const std::optional<operations::unary::UnaryWithParam>& fused_activation = std::nullopt,
    const std::optional<const ttnn::experimental::prim::MinimalMatmulConfig>& config = std::nullopt,
    const std::optional<ttnn::MemoryConfig>& memory_config_mm = std::nullopt,
    std::optional<const ttnn::DeviceComputeKernelConfig> compute_kernel_config = std::nullopt,
    std::optional<uint32_t> num_workers_per_link = std::nullopt,
    std::optional<uint32_t> num_buffers_per_channel = std::nullopt,
    std::optional<bool> read_local_slice_from_input = std::nullopt,
    const std::optional<const Tensor>& fused_ternary_input_a = std::nullopt,
    const std::optional<const Tensor>& fused_ternary_input_b = std::nullopt,
    std::optional<float> fused_ternary_scalar = std::nullopt,
    int32_t chunks = 1,
    ttnn::experimental::prim::MMSignalAggregatorMode mm_signal_aggregator_mode =
        ttnn::experimental::prim::MMSignalAggregatorMode::Auto,
    // Fused SwiGLU: the weight is a tile-pair-interleaved [gate|up] matrix of width 2N; the matmul
    // emits silu(gate) * up, so the output width is N. Mutually exclusive with fused_activation
    // and the fused ternary (addcmul) inputs.
    bool fuse_swiglu = false,
    // Gather in1 instead of in0: weight_tensor is then a shard of in1, [K / n, N] or with transpose_b its
    // transpose, [N, K / n] and input_tensor is the whole in0, [M, K].
    bool gather_in1 = false,
    bool transpose_b = false);

}  // namespace ttnn::experimental

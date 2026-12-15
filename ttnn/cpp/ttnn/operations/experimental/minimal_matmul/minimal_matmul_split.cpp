// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "minimal_matmul_split.hpp"
#include "device/minimal_matmul_device_operation.hpp"
#include <tt-metalium/math.hpp>
#include <tt-metalium/tt_metal.hpp>
#include <tt-metalium/constants.hpp>
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"

using namespace tt::tt_metal;
using namespace tt::constants;

namespace ttnn::experimental {

std::vector<ttnn::Tensor> minimal_matmul_split(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& weight_tensor,
    int32_t chunks,
    int32_t dim,
    const std::optional<ttnn::Tensor>& bias_tensor,
    std::optional<ttnn::operations::unary::UnaryWithParam> fused_activation,
    const std::optional<const ttnn::experimental::prim::MinimalMatmulConfig>& config,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<const DataType> dtype,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config,
    bool fuse_swiglu,
    const std::optional<ttnn::Tensor>& residual_tensor,
    const std::optional<ttnn::Tensor>& norm_weight,
    float norm_eps,
    std::optional<const DataType> norm_output_dtype) {
    const bool fuse_rmsnorm = norm_weight.has_value();
    const int32_t eff_chunks = fuse_rmsnorm ? 1 : chunks;
    const int32_t eff_dim = fuse_rmsnorm ? -1 : dim;

    // Validate chunks
    TT_FATAL(eff_chunks >= 1, "minimal_matmul_split requires chunks >= 1, got chunks={}", eff_chunks);

    // Validate dim: -1 for standard split, or dim < -1 (-H) for fused split-heads [B, H, Tp, N/(chunks*H)]
    TT_FATAL(eff_dim <= -1, "minimal_matmul_split currently only supports dim<=-1, got dim={}", eff_dim);

    // Validate that N is divisible by chunks
    const auto& weight_shape = weight_tensor.logical_shape();
    const uint32_t N = weight_shape[-1];
    TT_FATAL(N % eff_chunks == 0, "Output width N={} must be divisible by chunks={}", N, eff_chunks);

    // Validate that each chunk is tile-aligned (N/chunks must be multiple of TILE_WIDTH=32)
    const uint32_t N_per_chunk = N / eff_chunks;
    TT_FATAL(
        N_per_chunk % tt::constants::TILE_WIDTH == 0,
        "Each chunk size N/chunks={} must be a multiple of TILE_WIDTH={}",
        N_per_chunk,
        tt::constants::TILE_WIDTH);

    // Call the unified minimal_matmul device operation with chunks and dim parameters
    return ttnn::prim::minimal_matmul(
        input_tensor,
        weight_tensor,
        bias_tensor,
        std::move(fused_activation),
        config,
        memory_config,
        dtype,
        compute_kernel_config,
        eff_chunks,
        eff_dim,
        /*fused_ternary_scalar=*/std::nullopt,
        /*fused_ternary_input_a=*/residual_tensor,
        /*fused_ternary_input_b=*/std::nullopt,
        fuse_swiglu,
        /*optional_input_tensor=*/std::nullopt,
        fuse_rmsnorm,
        norm_weight,
        norm_eps,
        norm_output_dtype);
}

}  // namespace ttnn::experimental

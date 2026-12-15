// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <tuple>

#include "ttnn/operations/conv/conv2d/device/conv2d_device_operation_types.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn {

using Conv1dConfig = ttnn::prim::Conv2dConfig;
using Conv1dSliceConfig = ttnn::prim::Conv2dSliceConfig;

using OutputLength = uint32_t;
using Conv1dResult = std::variant<
    ttnn::Tensor,
    std::tuple<ttnn::Tensor, OutputLength>,
    std::tuple<ttnn::Tensor, std::tuple<ttnn::Tensor, std::optional<ttnn::Tensor>>>,
    std::tuple<ttnn::Tensor, OutputLength, std::tuple<ttnn::Tensor, std::optional<ttnn::Tensor>>>>;

// Conv1d is a wrapper around conv2d to handle 1D convolutions.
// It uses the same logic as conv2d but with 1D-specific parameters.
// The input and weight tensors are reshaped to 4D tensors before invoking conv2d.
Conv1dResult conv1d(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& weight_tensor,
    MeshDevice* device,
    uint32_t in_channels,
    uint32_t out_channels,
    uint32_t batch_size,
    uint32_t input_length,
    uint32_t kernel_size,
    uint32_t stride = 1,
    std::variant<std::array<uint32_t, 2>, uint32_t> padding = uint32_t{0},
    uint32_t dilation = 1,
    uint32_t groups = 1,
    const std::optional<const DataType>& dtype = std::nullopt,
    const std::optional<const ttnn::Tensor>& bias_tensor = std::nullopt,
    const std::optional<const Conv1dConfig>& conv_config = std::nullopt,
    const std::optional<const DeviceComputeKernelConfig>& compute_config = std::nullopt,
    const std::optional<const MemoryConfig>& memory_config = std::nullopt,
    const std::optional<const Conv1dSliceConfig>& slice_config = std::nullopt,
    bool return_output_dim = true,
    bool return_weights_and_bias = true);

ttnn::Tensor fused_glu_dwconv1d_silu(
    const ttnn::Tensor& a,
    const ttnn::Tensor& b,
    const ttnn::Tensor& row_mask,
    const ttnn::Tensor& dw_w,
    const ttnn::Tensor& dw_b,
    const ttnn::Tensor& shift_mats,
    const std::optional<DataType>& output_dtype = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt);

ttnn::Tensor fused_subsampler_conv0_dw0(
    const ttnn::Tensor& mel,
    const ttnn::Tensor& w0_b0,
    const ttnn::Tensor& dw0_w,
    const ttnn::Tensor& dw0_b,
    const ttnn::Tensor& dw_shift_mats,
    const ttnn::Tensor& sub_lens,
    const std::optional<DataType>& output_dtype = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt);

ttnn::Tensor fused_subsampler_dw1(
    const ttnn::Tensor& x_in,
    const ttnn::Tensor& dw1_w,
    const ttnn::Tensor& dw1_b,
    const ttnn::Tensor& dw1_shift_mats,
    const ttnn::Tensor& sub_lens,
    const std::optional<MemoryConfig>& memory_config = std::nullopt);

std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor> fused_qkv_split_norm_rope(
    const ttnn::Tensor& qkv,
    const ttnn::Tensor& q_norm_w,
    const ttnn::Tensor& k_norm_w,
    const ttnn::Tensor& cos,
    const ttnn::Tensor& sin,
    const ttnn::Tensor& trans_mat,
    uint32_t num_heads,
    float eps,
    const std::optional<DataType>& output_dtype = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<ttnn::Tensor>& k_in = std::nullopt);

ttnn::Tensor fused_rmsnorm(
    const ttnn::Tensor& x,
    const ttnn::Tensor& weight,
    float eps = 1e-5f,
    const std::optional<DataType>& output_dtype = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt);

ttnn::Tensor fused_cross_kv_norm_fill(
    const ttnn::Tensor& ckv,
    const ttnn::Tensor& k_norm_w,
    const ttnn::Tensor& bidx,
    const ttnn::Tensor& k_pool,
    const ttnn::Tensor& v_pool,
    uint32_t num_heads = 8,
    float eps = 1e-5f,
    uint32_t blocks_per_chunk = 0);

ttnn::Tensor fused_dec_concat_heads(
    const ttnn::Tensor& x,
    uint32_t num_heads = 8,
    const std::optional<MemoryConfig>& memory_config = std::nullopt);

ttnn::Tensor fused_dec_tiled_argmax(
    const ttnn::Tensor& logits,
    const ttnn::Tensor& out_tok);

std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor> fused_dec_self_qkv_norm_rope(
    const ttnn::Tensor& q_lin,
    const ttnn::Tensor& k_lin,
    const ttnn::Tensor& v_lin,
    const ttnn::Tensor& q_norm_w,
    const ttnn::Tensor& k_norm_w,
    const ttnn::Tensor& pos_i32,
    const ttnn::Tensor& cos_tab,
    const ttnn::Tensor& sin_tab,
    const ttnn::Tensor& trans_mat,
    const MemoryConfig& q_mem,
    uint32_t num_heads = 8,
    uint32_t num_kv_heads = 4,
    float eps = 1e-5f,
    const std::optional<ttnn::Tensor>& k_pool = std::nullopt,
    const std::optional<ttnn::Tensor>& v_pool = std::nullopt,
    uint32_t blocks_per_user = 0,
    const std::optional<ttnn::Tensor>& slot_idx = std::nullopt);

ttnn::Tensor fused_dec_cross_q_norm(
    const ttnn::Tensor& cq_lin,
    const ttnn::Tensor& cq_norm_w,
    const MemoryConfig& q_mem,
    uint32_t num_heads = 8,
    float eps = 1e-5f);

ttnn::Tensor fused_subsampler_repack(
    const ttnn::Tensor& x,
    const ttnn::Tensor& sub_lens,
    uint32_t Tp = 448,
    const std::optional<MemoryConfig>& memory_config = std::nullopt);

ttnn::Tensor fused_dec_cross_sdpa(
    const ttnn::Tensor& q,
    const ttnn::Tensor& k_pool,
    const ttnn::Tensor& v_pool,
    const ttnn::Tensor& slot_idx,
    const ttnn::Tensor& valid_pos,
    uint32_t blocks_per_chunk = 14,
    float scale = 0.08838834764831845f,
    const std::optional<MemoryConfig>& memory_config = std::nullopt);

}  // namespace ttnn

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal {

// The fused grouped dynamic causal convolution (one device op per direction and output), for blocks that lie inside
// one 32-row tile (32 % block_size == 0) and group_size dividing 32. Tensors are TILE bf16 in DRAM:
//   input [B, 1, S, C], dynamic_kernel [B, 1, S, K * Gp] (Gp = C / group_size rounded up to 32), base_kernel [1, 1, K,
//   C].
// `constants` holds the op's constant tiles (grouped_dynamic_conv_constants).
ttnn::Tensor grouped_dynamic_conv_constants(uint32_t kernel_size, uint32_t block_size, uint32_t group_size);

ttnn::Tensor grouped_dynamic_conv_fw(
    const ttnn::Tensor& input,
    const ttnn::Tensor& dynamic_kernel,
    const ttnn::Tensor& base_kernel,
    const ttnn::Tensor& constants,
    uint32_t block_size,
    uint32_t group_size);

// Gradients of the forward for grad_output = d out: d input, d dynamic_kernel and d base_kernel, each its own op.
ttnn::Tensor grouped_dynamic_conv_grad_input(
    const ttnn::Tensor& grad_output,
    const ttnn::Tensor& input,
    const ttnn::Tensor& dynamic_kernel,
    const ttnn::Tensor& base_kernel,
    const ttnn::Tensor& constants,
    uint32_t block_size,
    uint32_t group_size);
ttnn::Tensor grouped_dynamic_conv_grad_dynamic(
    const ttnn::Tensor& grad_output,
    const ttnn::Tensor& input,
    const ttnn::Tensor& dynamic_kernel,
    const ttnn::Tensor& base_kernel,
    const ttnn::Tensor& constants,
    uint32_t block_size,
    uint32_t group_size);
ttnn::Tensor grouped_dynamic_conv_grad_base(
    const ttnn::Tensor& grad_output,
    const ttnn::Tensor& input,
    const ttnn::Tensor& dynamic_kernel,
    const ttnn::Tensor& base_kernel,
    const ttnn::Tensor& constants,
    uint32_t block_size,
    uint32_t group_size);

}  // namespace ttml::metal

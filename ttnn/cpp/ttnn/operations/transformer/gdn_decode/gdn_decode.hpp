// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::transformer {

/**
 * One fused T=1 gated delta rule decode step. q and k arrive raw; the op l2-normalizes both and scales q:
 *
 *   q, k  <- q / |q| * scale, k / |k|      (|x| = sqrt(x . x + eps))
 *   delta = v - exp(g) * (k @ h)
 *   o     = exp(g) * (q @ h) + beta * (q . k) * delta
 *   h     = exp(g) * h + k^T (beta * delta)
 *
 *   q, k  [B, 1, H, K]   raw
 *   v     [B, 1, H, V]
 *   beta  [B, 1, H]
 *   g     [B, 1, H]      log-space decay
 *   state [B, H, K, V]   updated in place
 *   mask  [B, 1, 1]      optional: 0 leaves user b's state unwritten (a user that does not take the step)
 *
 * All inputs fp32, TILE, interleaved. Returns o [B, 1, H, V] fp32 in memory_config (default: v's).
 */
ttnn::Tensor gdn_decode(
    const ttnn::Tensor& q,
    const ttnn::Tensor& k,
    const ttnn::Tensor& v,
    const ttnn::Tensor& beta,
    const ttnn::Tensor& g,
    const ttnn::Tensor& state,
    float scale,
    float eps,
    const std::optional<ttnn::MemoryConfig>& memory_config = std::nullopt,
    const std::optional<ttnn::Tensor>& mask = std::nullopt);

/**
 * gdn_decode with q, k and v read straight from the decode conv output (gdn_conv_decode), so no slices, head
 * repeats, reshapes or typecasts run before the op:
 *
 *   qkv   [1, B, C]      bf16, C = q (Nk * K) | k (Nk * K) | v (H * V); value head j uses key head j / (H / Nk)
 *   beta, g, state, mask as gdn_decode (Nk from C, H, K and V)
 *
 * With dt_bias and neg_exp_A, beta and g are the raw input projections b and a, and the op makes the gates itself
 * (no sigmoid, softplus, multiply or typecast ops before it):
 *
 *   beta = sigmoid(b)                          b, a       [1, B, H]  bf16, user b in row b
 *   g    = neg_exp_A * softplus(a + dt_bias)   dt_bias    [1, 1, H]  fp32
 *                                              neg_exp_A  [1, 1, H]  fp32, -exp(A_log)
 *
 * Returns o [B, 1, H, V] fp32 in memory_config (default: qkv's), as gdn_decode.
 */
ttnn::Tensor gdn_decode_qkv(
    const ttnn::Tensor& qkv,
    const ttnn::Tensor& beta,
    const ttnn::Tensor& g,
    const ttnn::Tensor& state,
    float scale,
    float eps,
    const std::optional<ttnn::MemoryConfig>& memory_config = std::nullopt,
    const std::optional<ttnn::Tensor>& mask = std::nullopt,
    const std::optional<ttnn::Tensor>& dt_bias = std::nullopt,
    const std::optional<ttnn::Tensor>& neg_exp_A = std::nullopt);

}  // namespace ttnn::transformer

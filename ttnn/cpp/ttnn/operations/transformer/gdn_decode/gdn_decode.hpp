// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::transformer {

/**
 * One fused T=1 gated delta rule decode step:
 *
 *   delta = v - exp(g) * (k @ h)
 *   o     = exp(g) * (q @ h) + beta * (q . k) * delta
 *   h     = exp(g) * h + k^T (beta * delta)
 *
 *   q, k  [B, 1, H, K]   l2-normalized, q already scaled
 *   v     [B, 1, H, V]
 *   beta  [B, 1, H]
 *   g     [B, 1, H]      log-space decay
 *   state [B, H, K, V]   updated in place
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
    const std::optional<ttnn::MemoryConfig>& memory_config = std::nullopt);

}  // namespace ttnn::transformer

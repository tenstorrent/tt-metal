// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::transformer {

/**
 * The GDN decode output: the gated RMS norm of the recurrence output, per head, in one op:
 *
 *   out[b, j * V + c] = o[b, j, c] / sqrt(mean_c(o[b, j, :]^2) + eps) * weight[c] * sigmoid(z[b, j * V + c])
 *
 *   o       [B, 1, H, V]  fp32, the recurrence output (gdn_decode / gdn_decode_qkv)
 *   z       [1, B, H * V] bf16, the gate input
 *   weight  [1, 32, V]    fp32, the norm weight in every row (made once, at load; the same for every head)
 *
 * TILE, interleaved; B <= 32. Returns out [1, B, H * V] fp32 in memory_config (default: z's), the input of the
 * output projection.
 */
ttnn::Tensor gdn_rms_norm_gated(
    const ttnn::Tensor& o,
    const ttnn::Tensor& z,
    const ttnn::Tensor& weight,
    float eps,
    const std::optional<ttnn::MemoryConfig>& memory_config = std::nullopt);

}  // namespace ttnn::transformer

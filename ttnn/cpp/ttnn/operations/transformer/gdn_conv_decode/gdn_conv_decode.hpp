// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <vector>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::transformer {

/**
 * One decode step of the GDN causal conv: the window shift, the depthwise conv over the K taps and the SiLU in one
 * op. The window holds the last K conv inputs of every user (tap K-1 the newest); the step shifts it in place and
 * convolves the shifted window:
 *
 *   tap j <- tap j + 1 (j < K-1),  tap K-1 <- x
 *   out   = silu( sum_j  weights[j] * tap j )
 *
 *   x        [1, B, C]      the step's conv input (the qkv projection)
 *   window   K x [1, B, C]  updated in place
 *   weights  K x [1, 1, C]  the depthwise conv weight of each tap
 *   mask     [1, B, 1]      optional: 0 leaves user b's window unwritten (a user that does not take the step)
 *
 * All BFLOAT16, TILE, interleaved; B <= 32. Returns out [1, B, C] BFLOAT16 in memory_config (default: x's).
 */
ttnn::Tensor gdn_conv_decode(
    const ttnn::Tensor& x,
    const std::vector<ttnn::Tensor>& window,
    const std::vector<ttnn::Tensor>& weights,
    const std::optional<ttnn::Tensor>& mask = std::nullopt,
    const std::optional<ttnn::MemoryConfig>& memory_config = std::nullopt);

}  // namespace ttnn::transformer

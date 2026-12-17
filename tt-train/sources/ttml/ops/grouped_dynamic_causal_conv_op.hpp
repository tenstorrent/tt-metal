// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "autograd/tensor.hpp"

namespace ttml::ops {

// Grouped dynamic causal convolution, with autograd for all three inputs. Over independent blocks of `block_size`
// consecutive rows:
//
//   out[t, c] = sum_{o < K} (base_kernel[o, c] + dynamic_kernel[t, o * G + c / group_size]) * input[t - o, c],   G = C
//   / group_size
//
// where input[t - o] is zero when row t - o lies before t's block: the convolution never reads across a block
// boundary. `dynamic_kernel` varies per row (typically a linear projection of the rows) and `base_kernel` is shared
// by every row.
//
// input   [B, 1, S, C]     TILE; S a multiple of block_size. [1, 1, blocks * block_size, C] avoids tile padding
//                          when block_size < 32 (b blocks of 8 rows as [b, 1, 8, C] pad every block to 32 rows).
// dynamic_kernel [B, 1, S, K * Gp] TILE, Gp = G rounded up to a multiple of 32; column o * Gp + g is offset o's
//                          kernel value for group g (a row-major [K, G] layout when G is a multiple of 32).
//                          Columns g >= G of each offset are padding and reach no channel.
// base_kernel    [1, 1, K, C]     TILE; K <= block_size.
// Returns [B, 1, S, C].
autograd::TensorPtr grouped_dynamic_causal_conv(
    const autograd::TensorPtr& input,
    const autograd::TensorPtr& dynamic_kernel,
    const autograd::TensorPtr& base_kernel,
    uint32_t block_size,
    uint32_t group_size);

}  // namespace ttml::ops

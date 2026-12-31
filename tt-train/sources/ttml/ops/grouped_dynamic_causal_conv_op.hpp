// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "autograd/tensor.hpp"

namespace ttml::ops {

// Grouped dynamic causal convolution, with autograd for all three inputs. With G = C / group_size groups and Gp = G
// rounded up to a multiple of 32 (each offset's column count in dynamic_kernel), over independent blocks of
// `block_size` consecutive rows:
//
//   out[t, c] = sum_{o < K} (base_kernel[o, c] + dynamic_kernel[t, o * Gp + c / group_size]) * input[t - o, c]
//
// where input[t - o] is zero when row t - o lies before t's block: the convolution never reads across a block
// boundary. `dynamic_kernel` varies per row (typically a linear projection of the rows) and `base_kernel` is shared
// by every row.
//
// All three inputs are bf16 or fp32 TILE device tensors. fp32 values are read at autograd's bf16 precision, so the
// output and the gradients are bf16 either way:
// input   [B, 1, S, C]     S a multiple of block_size. [1, 1, blocks * block_size, C] avoids tile padding
//                          when block_size < 32 (b blocks of 8 rows as [b, 1, 8, C] pad every block to 32 rows).
// dynamic_kernel [B, 1, S, K * Gp]  column o * Gp + g is offset o's kernel value for group g (a row-major [K, G]
//                          layout when G is a multiple of 32). Columns g >= G of each offset are padding: they reach
//                          no channel and get a zero gradient.
// base_kernel    [1, 1, K, C]     K <= block_size.
// Returns [B, 1, S, C].
//
// It runs the fused device op (metal/ops/grouped_dynamic_conv) when the inputs are interleaved in DRAM, S is a multiple
// of 32, block_size and group_size divide 32, and the op's circular buffers fit in L1; otherwise it runs
// grouped_dynamic_causal_conv_composite.
autograd::TensorPtr grouped_dynamic_causal_conv(
    const autograd::TensorPtr& input,
    const autograd::TensorPtr& dynamic_kernel,
    const autograd::TensorPtr& base_kernel,
    uint32_t block_size,
    uint32_t group_size);

// The same op as a composite of ttnn ops, for any shape and memory layout grouped_dynamic_causal_conv accepts.
autograd::TensorPtr grouped_dynamic_causal_conv_composite(
    const autograd::TensorPtr& input,
    const autograd::TensorPtr& dynamic_kernel,
    const autograd::TensorPtr& base_kernel,
    uint32_t block_size,
    uint32_t group_size);

}  // namespace ttml::ops

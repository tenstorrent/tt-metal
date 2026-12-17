// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "autograd/tensor.hpp"

namespace ttml::ops {

// Fused implementation using custom sdpa_fw and sdpa_bw kernels (default)
// When no mask is provided, uses on-device causal mask generation. With a (1, 1, Sq, Sk) mask, the key/value
// sequence may be longer or shorter than the query's (for example a shared context plus the queries' own rows).
// When a gate is provided, the output is sdpa(Q, K, V) * sigmoid(gate); gate has the output's
// shape (B, H, S, Dv) and receives its own gradient in backward. To save memory, when the gate requires grad
// backward overwrites the output's value with grad_gate: don't read it after backward, and don't run backward
// twice over a retained graph (it throws).
// high_precision: a mode for very large attention scores (raw scores ~1e4 in a peaked softmax, where the default
// kernels' TF32 operand reads and fast exp skew the gradients). The forward forms score - max in FP32 with the accurate
// exp, and without a gate writes the output in FP32 for the backward; the backward
// reads lse, u and dP - u at full FP32 and corrects each row of dS to sum to zero. Costs step time, L1 and, without a
// gate, an FP32 copy of the output.
autograd::TensorPtr scaled_dot_product_attention(
    const autograd::TensorPtr& query,
    const autograd::TensorPtr& key,
    const autograd::TensorPtr& value,
    const std::optional<autograd::TensorPtr>& mask = std::nullopt,
    float dropout_probability = 0.0F,
    const std::optional<autograd::TensorPtr>& gate = std::nullopt,
    bool high_precision = false);

// Composite implementation using individual TTNN ops (fallback)
// Requires a mask: unlike the fused op it does not generate a causal one, and attending to every key would
// include future tokens and unwritten KV-cache slots. Pass an all-ones mask for full (non-causal) attention.
autograd::TensorPtr scaled_dot_product_attention_composite(
    const autograd::TensorPtr& query,
    const autograd::TensorPtr& key,
    const autograd::TensorPtr& value,
    const std::optional<autograd::TensorPtr>& mask);

autograd::TensorPtr scaled_sigmoid_dot_product_attention(
    const autograd::TensorPtr& query,
    const autograd::TensorPtr& key,
    const autograd::TensorPtr& value,
    const std::optional<autograd::TensorPtr>& mask = std::nullopt);

}  // namespace ttml::ops

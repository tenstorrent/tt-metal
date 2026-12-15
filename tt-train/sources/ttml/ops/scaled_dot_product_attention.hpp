// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

#include "autograd/tensor.hpp"

namespace ttml::ops {

// Fused implementation using custom sdpa_fw and sdpa_bw kernels (default)
// When no mask is provided, uses on-device causal mask generation. With a (1, 1, Sq, Sk) mask, the key/value
// sequence may be longer or shorter than the query's (for example a shared context plus the queries' own rows).
// When `key_tile_ranges` is provided (4 values per query tile: [start0, end0, start1, end1) in key tiles), the fused
// kernels visit only those key tiles while still applying `mask` to every visited tile, and the KV backward balances
// per-key-row work across cores via LPT units. Every token row in a query tile with a restricted range must have at
// least one unmasked key inside its range; for a query tile containing a fully masked token row, cover [0, Kt).
// When a gate is provided, the output is sdpa(Q, K, V) * sigmoid(gate); gate has the output's
// shape (B, H, S, Dv) and receives its own gradient in backward. To save memory, when the gate requires grad
// backward overwrites the output's value with grad_gate: don't read it after backward, and don't run backward
// twice over a retained graph (it throws).
autograd::TensorPtr scaled_dot_product_attention(
    const autograd::TensorPtr& query,
    const autograd::TensorPtr& key,
    const autograd::TensorPtr& value,
    const std::optional<autograd::TensorPtr>& mask = std::nullopt,
    float dropout_probability = 0.0F,
    const std::optional<autograd::TensorPtr>& gate = std::nullopt,
    const std::vector<uint32_t>& key_tile_ranges = {});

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

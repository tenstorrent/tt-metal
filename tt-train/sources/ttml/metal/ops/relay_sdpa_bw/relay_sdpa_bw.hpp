// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>

#include "metal/common/const_utils.hpp"
#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal {

// Multi-head SDPA backward on the row-packet relay, causal (AttentionMaskType::Causal) or full
// (AttentionMaskType::None); Blackhole only. AttentionMaskType::Arbitrary is not supported.
// Query, grad_output and attn_output are (B, H, S, d) bf16 with d % 32 == 0; key and value are (B, Hk, S, d), H a
// multiple of Hk; intermediates is sdpa_fw's logsumexp, (B, H, S, 32) fp32. S must be 2 * C * block_tiles * 32 with C
// >= 2 cores per head, or C * block_tiles * 32 with C >= 3 when full; block_tiles is 1, 2 or 4, and nullopt picks the
// largest block_tiles whose core layout fits L1 and the grid. Returns [grad_Q, grad_K, grad_V] in FLOAT32, shaped like
// query, key and value.
std::array<ttnn::Tensor, 3> relay_sdpa_bw(
    const ttnn::Tensor& grad_output,
    const ttnn::Tensor& attn_output,
    const ttnn::Tensor& query,
    const ttnn::Tensor& key,
    const ttnn::Tensor& value,
    const ttnn::Tensor& intermediates,
    std::optional<uint32_t> block_tiles = std::nullopt,
    AttentionMaskType mask_type = AttentionMaskType::Causal);

// Why relay_sdpa_bw cannot run on these inputs, or nullopt when it can.
std::optional<std::string> relay_sdpa_bw_unsupported_reason(
    const ttnn::Tensor& query,
    const ttnn::Tensor& key,
    const ttnn::Tensor& value,
    AttentionMaskType mask_type = AttentionMaskType::Causal);

}  // namespace ttml::metal

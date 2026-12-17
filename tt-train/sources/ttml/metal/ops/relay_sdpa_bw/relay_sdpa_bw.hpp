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
// Query, grad_output and attn_output are (B, H, S, d) bf16 with S and d multiples of 32; key and value are
// (B, Hk, S, d), H a multiple of Hk; intermediates is sdpa_fw's logsumexp, (B, H, S, 32) fp32. When one core group
// covers S (N <= 2C causal, N <= C full), the head runs in a single pass; longer sequences or narrower groups run
// multi-pass strips of 2C-block diagonals and K-stationary linear-stream sweeps, with rows past S zero-padded on
// device. block_tiles is 1 to S / 32 and its circular buffers must fit L1; nullopt picks the block_tiles in 1 to 5
// and group width C >= 2 with the least modeled busiest-group time. Returns [grad_Q, grad_K, grad_V] in FLOAT32,
// shaped like query, key and value.
std::array<ttnn::Tensor, 3> relay_sdpa_bw(
    const ttnn::Tensor& grad_output,
    const ttnn::Tensor& attn_output,
    const ttnn::Tensor& query,
    const ttnn::Tensor& key,
    const ttnn::Tensor& value,
    const ttnn::Tensor& intermediates,
    std::optional<uint32_t> block_tiles = std::nullopt,
    AttentionMaskType mask_type = AttentionMaskType::Causal,
    std::optional<tt::tt_metal::CoreRange> sub_core_grid = std::nullopt);

// Why relay_sdpa_bw cannot run on these inputs, or nullopt when it can.
std::optional<std::string> relay_sdpa_bw_unsupported_reason(
    const ttnn::Tensor& query,
    const ttnn::Tensor& key,
    const ttnn::Tensor& value,
    AttentionMaskType mask_type = AttentionMaskType::Causal,
    std::optional<tt::tt_metal::CoreRange> sub_core_grid = std::nullopt);

}  // namespace ttml::metal

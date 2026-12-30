// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "metal/common/const_utils.hpp"
#include "metal/common/kv_tile_ranges.hpp"
#include "metal/ops/sdpa_fw/sdpa_fw_program_config.hpp"
#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal {

std::vector<std::optional<ttnn::Tensor>> sdpa_fw(
    const ttnn::Tensor& query,
    const ttnn::Tensor& key,
    const ttnn::Tensor& value,
    AttentionMaskType mask_type = AttentionMaskType::Causal,
    const std::optional<ttnn::Tensor>& mask = std::nullopt,  // only used when mask_type == Arbitrary
    const float dropout_probability = 0.0F,
    const bool return_intermediates = false,
    // Gate tensor for gated attention mechanism (optional). It contains pre-sigmoid values.
    // out = sdpa(Q, K, V) * sigmoid(gate); gate shape (B, Hq, S, Dv)
    const std::optional<ttnn::Tensor>& gate = std::nullopt,
    const SDPAForwardProgramConfig& program_config = {},
    // Key-tile ranges per query tile (see SDPAForwardParams::key_tile_ranges); empty visits every key tile.
    const DeviceTileRanges& key_tile_ranges = {});

}  // namespace ttml::metal

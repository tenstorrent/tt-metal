// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "metal/common/const_utils.hpp"
#include "metal/common/kv_tile_ranges.hpp"
#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal::ops::sdpa_bw::device::kv {

// Which outputs to produce. grad_K needs u_scaler; grad_V does not.
struct SDPABackwardKVOutputs {
    bool grad_key{true};
    bool grad_value{true};
};

struct SDPABackwardKVParams {
    AttentionMaskType mask_type{AttentionMaskType::Arbitrary};
    float dropout_probability{0.0F};
    SDPABackwardKVOutputs outputs{};
    // K/V rows per dK/dV work item; 0 = the program factory's pick (SDPABackwardProgramConfig::kv_rows_per_item).
    uint32_t kv_rows_per_item{0};
    // Optional query tiles each key tile is visited by: the forward's key_tile_ranges transposed
    // (transpose_tile_ranges), so 4 values per key tile. Hashed like the forward's.
    DeviceTileRanges query_tile_ranges{};
    // With query_tile_ranges, the partial sums per KV head the op writes (pick_kv_partial_slots). 1: the gradients
    // themselves. More: fp32 partial sums, [B, kNH * partial_slots, S, D], which sdpa_bw sums.
    uint32_t partial_slots{1};
};

struct SDPABackwardKVInputs {
    const ttnn::Tensor& grad_output;               // Gradient w.r.t. output
    const ttnn::Tensor& query;                     // Input Q (needed for gradients)
    const ttnn::Tensor& key;                       // Input K (needed for gradients)
    const ttnn::Tensor& value;                     // Input V (needed for gradients)
    const std::optional<ttnn::Tensor>& attn_mask;  // attention mask
    const ttnn::Tensor& intermediates;             // From forward pass (FP32 logsumexp per row)
    // Precomputed rowsum(dO * O) from Q kernel. Only dK uses it (through dS), so it is absent when only dV is needed.
    std::optional<ttnn::Tensor> u_scaler;

    // Preallocated gradient tensors (optional)
    std::optional<ttnn::Tensor> preallocated_grad_key;
    std::optional<ttnn::Tensor> preallocated_grad_value;
};

using operation_attributes_t = SDPABackwardKVParams;
using tensor_args_t = SDPABackwardKVInputs;

// [grad_K, grad_V]; an output is nullopt when its outputs flag is false.
using tensor_return_value_t = std::tuple<std::optional<ttnn::Tensor>, std::optional<ttnn::Tensor>>;

using spec_return_value_t =
    std::tuple<std::optional<tt::tt_metal::TensorSpec>, std::optional<tt::tt_metal::TensorSpec>>;

}  // namespace ttml::metal::ops::sdpa_bw::device::kv

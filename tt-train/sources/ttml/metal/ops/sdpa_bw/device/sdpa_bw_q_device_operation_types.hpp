// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "metal/common/const_utils.hpp"
#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal::ops::sdpa_bw::device::q {

// Which outputs to produce. The gate outputs default off because they need a gate; ttnn::prim::ttml_sdpa_q_bw turns
// them on for a gated call that leaves its `outputs` unset.
struct SDPABackwardQOutputs {
    bool grad_query{true};
    bool u_scaler{true};
    bool grad_gate{false};
    bool gated_grad_output{false};
};

struct SDPABackwardQParams {
    AttentionMaskType mask_type{AttentionMaskType::Arbitrary};
    float dropout_probability{0.0F};
    bool has_gate{false};
    // Ring SDPA builds these params with only the mask type and dropout set and relies on the defaults.
    SDPABackwardQOutputs outputs{};
    // Optional tile ranges, 4 values per row: [start0, end0, start1, end1) of key tiles for each query tile (see
    // SDPAForwardParams::kv_tile_ranges). Runtime arguments: compute_program_hash keys only on whether they are given.
    std::vector<uint32_t> tile_ranges{};
    // High-precision mode for very large attention scores (see sdpa_bw.hpp): lse read at full FP32, the accurate exp,
    // u = rowsum(dO * O) and dP - u formed exactly, and each row of dS corrected to sum to zero.
    bool high_precision{false};
};

struct SDPABackwardQInputs {
    const ttnn::Tensor& grad_output;               // Gradient w.r.t. output
    const ttnn::Tensor& attn_output;               // sdpa forward output (needed for gradients)
    const ttnn::Tensor& query;                     // Input Q (needed for gradients)
    const ttnn::Tensor& key;                       // Input K (needed for gradients)
    const ttnn::Tensor& value;                     // Input V (needed for gradients)
    const std::optional<ttnn::Tensor>& attn_mask;  // attention mask (only for Arbitrary)
    const ttnn::Tensor& intermediates;             // From forward pass (max_val,1/sum_exp values)

    // Preallocated gradient tensor (optional)
    std::optional<ttnn::Tensor> preallocated_grad_query;
    // Preallocated u_scaler tensor for sharing with KV kernel (optional)
    std::optional<ttnn::Tensor> preallocated_u_scaler;

    const std::optional<ttnn::Tensor>& gate;  // Optional gate tensor
    // Preallocated gate gradient tensor (optional)
    std::optional<ttnn::Tensor> preallocated_grad_gate;
};

using operation_attributes_t = SDPABackwardQParams;
using tensor_args_t = SDPABackwardQInputs;

// [grad_Q, u_scaler, grad_gate, gated_grad_output]; an output is nullopt when its outputs flag is false.
using tensor_return_value_t = std::tuple<
    std::optional<ttnn::Tensor>,
    std::optional<ttnn::Tensor>,
    std::optional<ttnn::Tensor>,
    std::optional<ttnn::Tensor>>;

using spec_return_value_t = std::tuple<
    std::optional<tt::tt_metal::TensorSpec>,
    std::optional<tt::tt_metal::TensorSpec>,
    std::optional<tt::tt_metal::TensorSpec>,
    std::optional<tt::tt_metal::TensorSpec>>;

}  // namespace ttml::metal::ops::sdpa_bw::device::q

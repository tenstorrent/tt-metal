// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <tuple>

#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal::ops::relay_sdpa_bw::device {

struct RelaySDPABackwardParams {
    // Rows per block in tiles, one of {1, 2, 4}; nullopt picks the largest fitting block_tiles.
    std::optional<uint32_t> block_tiles{};
};

struct RelaySDPABackwardInputs {
    const ttnn::Tensor& query;        // (B, H, S, d) bf16
    const ttnn::Tensor& key;          // (B, Hk, S, d) bf16, H a multiple of Hk
    const ttnn::Tensor& value;        // (B, Hk, S, d) bf16
    const ttnn::Tensor& grad_output;  // (B, H, S, d) bf16
    const ttnn::Tensor& score_seed;   // -(L + 0.5 * ln(d)) * sqrt(d): (B, H, S, 32) fp32, value in column 0
    const ttnn::Tensor& row_scalar;   // D = rowsum(dO * O): (B, H, S, 1) fp32 padded to 32, value in column 0
    // Partial dQ, dK, dV between a gradient's visits stay fp32; the outputs receive only the final bf16 values.
    const ttnn::Tensor& grad_query_partial;  // (B, H, S, d) fp32
    const ttnn::Tensor& grad_key_partial;    // (B, Hk, S, d) fp32
    const ttnn::Tensor& grad_value_partial;  // (B, Hk, S, d) fp32

    std::optional<ttnn::Tensor> preallocated_grad_query;
    std::optional<ttnn::Tensor> preallocated_grad_key;
    std::optional<ttnn::Tensor> preallocated_grad_value;
};

using operation_attributes_t = RelaySDPABackwardParams;
using tensor_args_t = RelaySDPABackwardInputs;

// [grad_Q, grad_K, grad_V]
using tensor_return_value_t = std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor>;
using spec_return_value_t = std::tuple<tt::tt_metal::TensorSpec, tt::tt_metal::TensorSpec, tt::tt_metal::TensorSpec>;

}  // namespace ttml::metal::ops::relay_sdpa_bw::device

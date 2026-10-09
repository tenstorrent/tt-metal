// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/quasar/transformer/nlp_create_qkv_heads/nlp_create_qkv_heads.hpp"
#include "ttnn/operations/experimental/quasar/transformer/nlp_create_qkv_heads/device/nlp_create_qkv_heads_device_operation.hpp"

#include <tt-metalium/constants.hpp>
#include <cstdint>

namespace ttnn::operations::experimental::quasar {

std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor> nlp_create_qkv_heads(
    const Tensor& input_tensor_q,
    const std::optional<Tensor>& input_tensor_kv,
    std::uint32_t num_q_heads,
    std::optional<std::uint32_t> num_kv_heads,
    bool transpose_k_heads,
    bool kv_tied,
    const std::optional<MemoryConfig>& memory_config) {
    TT_FATAL(!input_tensor_kv.has_value(), "quasar nlp_create_qkv_heads: input_kv tensor is not supported");
    TT_FATAL(!transpose_k_heads, "quasar nlp_create_qkv_heads: transpose_k_heads must be False");
    TT_FATAL(!kv_tied, "quasar nlp_create_qkv_heads: kv_tied is not supported");
    TT_FATAL(num_q_heads > 0, "quasar nlp_create_qkv_heads: num_heads must be greater than 0");
    const std::uint32_t num_kv_heads_val = num_kv_heads.value_or(num_q_heads);
    TT_FATAL(
        num_kv_heads_val == num_q_heads || num_kv_heads_val == 0,
        "quasar nlp_create_qkv_heads: num_kv_heads ({}) must be None, equal to num_heads ({}) or 0",
        num_kv_heads_val,
        num_q_heads);

    const auto& padded_shape = input_tensor_q.padded_shape();
    const std::uint32_t width = padded_shape[padded_shape.rank() - 1];
    const std::uint32_t num_sections = num_q_heads + 2 * num_kv_heads_val;
    TT_FATAL(
        width % num_sections == 0,
        "quasar nlp_create_qkv_heads: width ({}) must be divisible by num_heads + 2 * num_kv_heads ({})",
        width,
        num_sections);
    const std::uint32_t head_dim = width / num_sections;
    TT_FATAL(
        head_dim % tt::constants::TILE_WIDTH == 0,
        "quasar nlp_create_qkv_heads: head_dim ({}) must be a multiple of {}",
        head_dim,
        tt::constants::TILE_WIDTH);

    return ttnn::prim::qsr::nlp_create_qkv_heads(
        input_tensor_q, num_q_heads, num_kv_heads_val, head_dim, memory_config);
}

}  // namespace ttnn::operations::experimental::quasar

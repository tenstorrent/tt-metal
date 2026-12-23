// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "qkv_decode.hpp"

#include "device/qkv_decode_device_operation_types.hpp"

namespace ttnn::prim {
std::vector<ttnn::Tensor> mla_qkv_decode(
    const ttnn::operations::experimental::deepseek::mla::qkv_decode::operation_attributes_t& attributes,
    const ttnn::operations::experimental::deepseek::mla::qkv_decode::tensor_args_t& tensor_args);
}  // namespace ttnn::prim

namespace ttnn::experimental::deepseek::mla {

std::vector<ttnn::Tensor> qkv_decode(
    const ttnn::Tensor& x,
    const ttnn::Tensor& w_qkv_a,
    const ttnn::Tensor& w_q_b,
    const ttnn::Tensor& kv_gamma,
    const ttnn::Tensor& cos,
    const ttnn::Tensor& sin,
    const ttnn::Tensor& trans_mat,
    const ttnn::Tensor& kv_cache,
    const ttnn::Tensor& cache_pos,
    uint32_t q_lora_rank,
    uint32_t kv_lora_rank,
    uint32_t rope_dim,
    uint32_t num_heads,
    uint32_t qk_head_dim,
    float epsilon,
    bool precomputed_qkv_a,
    bool q_heads_tiled,
    const std::optional<ttnn::Tensor>& q_nope_out,
    const std::optional<ttnn::Tensor>& q_rope_out,
    const std::optional<ttnn::Tensor>& idx_wq_b,
    uint32_t idx_q_heads,
    uint32_t idx_head_dim,
    const std::optional<ttnn::Tensor>& idx_k_norm,
    const std::optional<ttnn::Tensor>& idx_key_cache,
    const std::optional<ttnn::Tensor>& idx_page_table,
    const std::optional<ttnn::Tensor>& idx_w_out,
    uint32_t idx_w_heads,
    float idx_k_eps,
    const std::optional<ttnn::Tensor>& idx_q_replica,
    uint32_t cluster_axis,
    bool qkv_a_split,
    const std::optional<ttnn::Tensor>& w_uk,
    uint32_t num_tokens,
    const std::optional<ttnn::Tensor>& mqa_picks,
    const std::optional<ttnn::Tensor>& mqa_page_table,
    const std::optional<ttnn::Tensor>& mqa_rows,
    uint32_t mqa_s_blocks) {
    using namespace ttnn::operations::experimental::deepseek::mla::qkv_decode;
    return ttnn::prim::mla_qkv_decode(
        operation_attributes_t{
            .q_lora_rank = q_lora_rank,
            .kv_lora_rank = kv_lora_rank,
            .rope_dim = rope_dim,
            .num_heads = num_heads,
            .qk_head_dim = qk_head_dim,
            .epsilon = epsilon,
            .precomputed_qkv_a = precomputed_qkv_a,
            .q_heads_tiled = q_heads_tiled,
            .idx_q_heads = idx_q_heads,
            .idx_head_dim = idx_head_dim,
            .idx_key = idx_key_cache.has_value(),
            .idx_w_heads = idx_w_heads,
            .idx_k_eps = idx_k_eps,
            .idx_gather = idx_q_replica.has_value(),
            .qkv_a_split = qkv_a_split,
            .cluster_axis = cluster_axis,
            .absorb = w_uk.has_value(),
            .num_tokens = num_tokens,
            .mqa_s_blocks = mqa_s_blocks},
        tensor_args_t{
            .x = x,
            .w_qkv_a = precomputed_qkv_a ? std::nullopt : std::optional<ttnn::Tensor>(w_qkv_a),
            .w_q_b = w_q_b,
            .kv_gamma = kv_gamma,
            .cos = cos,
            .sin = sin,
            .trans_mat = trans_mat,
            .kv_cache = kv_cache,
            .cache_pos = cache_pos,
            .idx_wq_b = idx_wq_b,
            .idx_k_norm = idx_k_norm,
            .idx_key_cache = idx_key_cache,
            .idx_page_table = idx_page_table,
            .idx_w_out = idx_w_out,
            .idx_q_replica = idx_q_replica,
            .q_nope_out = q_nope_out,
            .q_rope_out = q_rope_out,
            .w_uk = w_uk,
            .mqa_picks = mqa_picks,
            .mqa_page_table = mqa_page_table,
            .mqa_rows = mqa_rows});
}

}  // namespace ttnn::experimental::deepseek::mla

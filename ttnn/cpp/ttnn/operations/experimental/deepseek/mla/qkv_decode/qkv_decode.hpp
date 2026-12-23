// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <vector>

#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::deepseek::mla {

// DeepSeek-V3-style MLA decode attention up to the attention op, for one token, as one program per chip
// (GLM-5.3: q_lora 2048, kv_lora 512, rope 64, qk_head_dim 256):
//
//   [q_a | c | k_rope] = x @ w_qkv_a
//   s_q   = rsqrt(mean(q_a^2) + eps),   s_kv = rsqrt(mean(c^2) + eps)
//   q     = rope(s_q * (q_a @ w_q_b))               w_q_b = diag(q_a_layernorm.weight) @ q_b_proj^T;
//                                                    rope on each head's trailing rope_dim channels
//   kv_cache[cache_pos] = [s_kv * c * kv_gamma | rope(k_rope)]
//
// Returns {q [1, 1, 1, heads * qk_head_dim], q_a [1, 1, 1, q_lora]}, see qkv_decode_nanobind.cpp for the per-head q
// tiles and the fused DSA indexer outputs (q_a unnormalized: the DSA indexer's query
// is wq_b(q_resid), and its top-k does not change under q_resid's positive RMSNorm scale).
//
// RoPE rotates each interleaved pair (x_2p, x_2p+1) in place. HF's apply_rotary_pos_emb_interleave returns the same
// values de-interleaved (all first elements, then all second); q and the cached k_rope share the in-place order, so
// q . k -- and the attention output -- are the same.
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
    bool precomputed_qkv_a = false,
    bool q_heads_tiled = false,
    const std::optional<ttnn::Tensor>& q_nope_out = std::nullopt,
    const std::optional<ttnn::Tensor>& q_rope_out = std::nullopt,
    const std::optional<ttnn::Tensor>& idx_wq_b = std::nullopt,
    uint32_t idx_q_heads = 0,
    uint32_t idx_head_dim = 0,
    const std::optional<ttnn::Tensor>& idx_k_norm = std::nullopt,
    const std::optional<ttnn::Tensor>& idx_key_cache = std::nullopt,
    const std::optional<ttnn::Tensor>& idx_page_table = std::nullopt,
    const std::optional<ttnn::Tensor>& idx_w_out = std::nullopt,
    uint32_t idx_w_heads = 0,
    float idx_k_eps = 1e-6F,
    const std::optional<ttnn::Tensor>& idx_q_replica = std::nullopt,
    uint32_t cluster_axis = 0,
    bool qkv_a_split = false,
    const std::optional<ttnn::Tensor>& w_uk = std::nullopt,
    uint32_t num_tokens = 1,
    const std::optional<ttnn::Tensor>& mqa_picks = std::nullopt,
    const std::optional<ttnn::Tensor>& mqa_page_table = std::nullopt,
    const std::optional<ttnn::Tensor>& mqa_rows = std::nullopt,
    uint32_t mqa_s_blocks = 0);

}  // namespace ttnn::experimental::deepseek::mla

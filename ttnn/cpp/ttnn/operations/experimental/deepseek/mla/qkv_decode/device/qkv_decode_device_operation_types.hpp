// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <vector>

#include "ttnn/tensor/tensor.hpp"
#include <tt-metalium/base_types.hpp>

namespace ttnn::operations::experimental::deepseek::mla::qkv_decode {

struct operation_attributes_t {
    uint32_t q_lora_rank{};   // q_a width (GLM-5.3: 2048)
    uint32_t kv_lora_rank{};  // latent width (512)
    uint32_t rope_dim{};      // qk_rope_head_dim (64)
    uint32_t num_heads{};     // this chip's query heads
    uint32_t qk_head_dim{};   // qk_nope_head_dim + qk_rope_head_dim (256)
    float epsilon{};          // RMSNorm epsilon of both norms
    // x is already the [q_a | c | k_rope] row (computed column-split over a TP group and all-gathered): phase 1 is
    // skipped and w_qkv_a is not read; the q_a output is not written (slice the row).
    bool precomputed_qkv_a{false};
    // q comes out per head as tiles: q_nope [1, heads, 1, qk_head_dim - rope] and q_rope [1, heads, 1, rope] TILE
    // (row 0 of each head's tiles written) instead of the [1, 1, 1, heads * qk_head_dim] row.
    bool q_heads_tiled{false};
    // DSA indexer fused into the epilogue (precomputed_qkv_a only), see tensor_args_t:
    uint32_t idx_q_heads{0};   // > 0: this chip's indexer query heads, q_idx = rope_lead(s_q * (q_a @ idx_wq_b))
    uint32_t idx_head_dim{0};  // indexer head dim (128)
    bool idx_key{false};       // the token's indexer key and head weights from the row (columns after k_rope)
    uint32_t idx_w_heads{0};   // indexer heads: the head-weight columns after the key (32)
    float idx_k_eps{1e-6F};    // the key LayerNorm's epsilon
};

struct tensor_args_t {
    const Tensor& x;          // [1, 1, 1, K] bf16 ROW_MAJOR DRAM: the token's hidden state
    const Tensor& w_qkv_a;    // [K, q_lora + kv_lora + rope] TILE DRAM: [q_a_proj | kv_a_proj_with_mqa]^T
    const Tensor& w_q_b;      // [q_lora, heads * qk_head_dim] TILE DRAM: diag(q_a_layernorm.weight) @ q_b_proj^T
    const Tensor& kv_gamma;   // [32, kv_lora] bf16 TILE DRAM, row 0 = kv_a_layernorm.weight
    const Tensor& cos;        // [32, rope] bf16 TILE DRAM, row 0 = this position's cos, each angle on its pair
    const Tensor& sin;        // [32, rope] bf16 TILE DRAM, row 0 = this position's sin, likewise
    const Tensor& trans_mat;  // [32, 32] bf16 TILE DRAM: x @ trans_mat swaps each pair (x0, x1) -> (-x1, x0)
    const Tensor& kv_cache;   // [..., S, kv_lora + rope] bf16 ROW_MAJOR DRAM, one page per row; row cache_pos written
    const Tensor& cache_pos;  // [1] int32 ROW_MAJOR DRAM, read on device
    // idx_q_heads > 0: [q_lora, idx_q_heads * idx_head_dim] TILE DRAM (w_q_b's dtype), q_a_layernorm.weight folded in
    std::optional<Tensor> idx_wq_b;
    // idx_key: [32, 2 * idx_head_dim] bf16 TILE DRAM, row 0 = [k_norm.weight | k_norm.bias]
    std::optional<Tensor> idx_k_norm;
    // idx_key: [pages, 1, block, idx_head_dim] bf16 TILE DRAM (paged), the token's key written at cache_pos
    std::optional<Tensor> idx_key_cache;
    // idx_key: [1, pages] int32 ROW_MAJOR DRAM, logical block -> page
    std::optional<Tensor> idx_page_table;
    // idx_key: [cores, 1, 1, idx_w_heads] bf16 ROW_MAJOR L1 HEIGHT_SHARDED over the whole worker grid (one row per
    // core, row-major order): every core gets the token's head weights
    std::optional<Tensor> idx_w_out;
    // q_heads_tiled: preallocated q_nope / q_rope outputs (only row 0 of each head's tiles is written)
    std::optional<Tensor> q_nope_out;
    std::optional<Tensor> q_rope_out;
};

// {q [1, 1, 1, heads * qk_head_dim] (q_heads_tiled: q_nope), q_a [1, 1, 1, q_lora]} + {q_rope} (q_heads_tiled)
// + {q_idx [1, 1, 1, idx_q_heads * idx_head_dim]} (idx_q_heads > 0); rows bf16 ROW_MAJOR DRAM.
using tensor_return_value_t = std::vector<Tensor>;
using spec_return_value_t = std::vector<tt::tt_metal::TensorSpec>;

}  // namespace ttnn::operations::experimental::deepseek::mla::qkv_decode

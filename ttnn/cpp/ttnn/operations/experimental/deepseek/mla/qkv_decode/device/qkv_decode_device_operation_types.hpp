// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <vector>

#include "ttnn/tensor/tensor.hpp"
#include <tt-metalium/workload/specification/compute_modes.hpp>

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
    // idx_q_replica given: the indexer query of every chip along cluster_axis (a line, idx_q_heads heads each, in
    // ring order) is gathered over the fabric into every core's replica, instead of the q_idx output row.
    bool idx_gather{false};
    // x is the normed token row and w_qkv_a this chip's [K, per] column slice of [q_a | c | k_rope (| k | w) | 0]:
    // each chip computes its per columns and the row is gathered over the fabric along cluster_axis (chip r's
    // columns at [r * per, (r + 1) * per)), the one projection row every chip then reads as if precomputed.
    bool qkv_a_split{false};
    uint32_t cluster_axis{0};  // the line both fabric gathers run along
    // w_uk given (q_heads_tiled): the MLA absorb in-op. q comes out as the MQA query [1, 1, heads, kv_lora + rope]
    // TILE, row h = [q_nope_h @ W_uk_h | q_rope_h] (rows past heads not written), and there is no q_rope output.
    bool absorb{false};
    // > 1: num_tokens consecutive tokens (a speculative verify step: positions cache_pos .. cache_pos + T - 1) in one
    // call, qkv_a_split + absorb only. x is [1, 1, T, K] bf16 TILE in [T, 32] tiles; every row tile of the projection
    // is a [T, 32] tile; phase 2 carries token t in row t of its 32x32 tiles (both norms per row); the MQA query's
    // row t * heads + h is token t's head h; kv rows / indexer key rows go to cache_pos + t; idx_w_out holds [T, Hi]
    // and idx_q_replica [T * ring * idx_q_heads, D] (token-major) per core.
    uint32_t num_tokens{1};
    uint32_t mqa_s_blocks{0};  // mqa_rows: flash_mqa_decode's num_s_blocks
};

struct tensor_args_t {
    const Tensor& x;  // [1, 1, 1, K] bf16 ROW_MAJOR DRAM: the token's hidden state (num_tokens > 1: see there)
    // [K, q_lora + kv_lora + rope] TILE DRAM: [q_a_proj | kv_a_proj_with_mqa]^T; absent with precomputed_qkv_a (not
    // read then, and the caller may pass the row itself, which would alias x)
    std::optional<Tensor> w_qkv_a;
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
    // idx_gather: [cores, ring * idx_q_heads, 1, idx_head_dim] bf16 ROW_MAJOR L1 HEIGHT_SHARDED over the whole worker
    // grid, one [ring * idx_q_heads, idx_head_dim] replica per core: every chip's indexer query heads land in it
    std::optional<Tensor> idx_q_replica;
    // q_heads_tiled: preallocated q_nope / q_rope outputs (only row 0 of each head's tiles is written)
    std::optional<Tensor> q_nope_out;
    std::optional<Tensor> q_rope_out;
    // absorb: [1, 1, qk_head_dim - rope, heads * kv_lora] TILE DRAM, head h's W_uk at columns [h * kv_lora, ...)
    std::optional<Tensor> w_uk;
    // The kv rows flash_mqa_decode attends next, fetched while this op runs: its picks, page table and kv_rows buffer.
    std::optional<Tensor> mqa_picks;
    std::optional<Tensor> mqa_page_table;
    std::optional<Tensor> mqa_rows;
};

// {q [1, 1, 1, heads * qk_head_dim] (q_heads_tiled: q_nope; absorb: the MQA query), q_a [1, 1, 1, q_lora]}
// + {q_rope} (q_heads_tiled, not absorb)
// + {q_idx [1, 1, 1, idx_q_heads * idx_head_dim]} (idx_q_heads > 0); rows bf16 ROW_MAJOR DRAM.
using tensor_return_value_t = std::vector<Tensor>;
using spec_return_value_t = std::vector<tt::tt_metal::TensorSpec>;

}  // namespace ttnn::operations::experimental::deepseek::mla::qkv_decode

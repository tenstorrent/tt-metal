// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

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
};

// {q [1, 1, 1, heads * qk_head_dim], q_a [1, 1, 1, q_lora]}, both bf16 ROW_MAJOR DRAM.
using tensor_return_value_t = std::vector<Tensor>;
using spec_return_value_t = std::vector<tt::tt_metal::TensorSpec>;

}  // namespace ttnn::operations::experimental::deepseek::mla::qkv_decode

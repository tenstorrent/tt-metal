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
    float epsilon) {
    using namespace ttnn::operations::experimental::deepseek::mla::qkv_decode;
    return ttnn::prim::mla_qkv_decode(
        operation_attributes_t{
            .q_lora_rank = q_lora_rank,
            .kv_lora_rank = kv_lora_rank,
            .rope_dim = rope_dim,
            .num_heads = num_heads,
            .qk_head_dim = qk_head_dim,
            .epsilon = epsilon},
        tensor_args_t{
            .x = x,
            .w_qkv_a = w_qkv_a,
            .w_q_b = w_q_b,
            .kv_gamma = kv_gamma,
            .cos = cos,
            .sin = sin,
            .trans_mat = trans_mat,
            .kv_cache = kv_cache,
            .cache_pos = cache_pos});
}

}  // namespace ttnn::experimental::deepseek::mla

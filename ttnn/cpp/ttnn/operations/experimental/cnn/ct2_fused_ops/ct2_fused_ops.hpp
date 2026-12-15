// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <tuple>
#include <vector>
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::experimental {

ttnn::Tensor ct2_swiglu(
    const Tensor& g_raw,
    const Tensor& u,
    bool fused_gu = false,
    bool out_bfp8 = false,
    bool in_place = false,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& bias_g = std::nullopt,
    const std::optional<Tensor>& bias_u = std::nullopt,
    bool mul_only = false);

ttnn::Tensor ct2_glu_mask(
    const Tensor& a,
    const Tensor& b_raw,
    const Tensor& lengths,
    uint32_t batch_size,
    uint32_t seq_len,
    uint32_t len_offset = 0,
    bool fused_ab = false,
    const std::optional<MemoryConfig>& memory_config = std::nullopt);

ttnn::Tensor ct2_add_rms_norm(
    const Tensor& x,
    const Tensor& delta,
    const Tensor& weight,
    float eps = 1e-6f,
    bool out_bfp8 = false,
    const std::optional<MemoryConfig>& memory_config = std::nullopt);

ttnn::Tensor ct2_sub_dw1(
    const Tensor& input,
    const Tensor& lengths,
    const Tensor& w_packed,
    const Tensor& e_sel,
    const Tensor& pw1_w,
    const Tensor& pw1_b,
    uint32_t batch_size,
    uint32_t input_height,
    const std::optional<MemoryConfig>& memory_config = std::nullopt);

ttnn::Tensor ct2_scatter_kv(
    const Tensor& src,
    const Tensor& dst,
    const Tensor& slots);

std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor> ct2_qkv_norm_rope(
    const Tensor& qkv,
    const Tensor& qn_w,
    const Tensor& kn_w,
    const Tensor& cos,
    const Tensor& sin,
    const Tensor& trans_mat,
    uint32_t batch_size,
    uint32_t num_heads,
    uint32_t seq_len,
    float eps = 1e-6f,
    bool out_bfp8 = false,
    const std::optional<MemoryConfig>& memory_config = std::nullopt);

std::vector<ttnn::Tensor> ct2_dec_qkv_norm_rope_shard(
    const Tensor& qkv,
    const Tensor& qn_w,
    const Tensor& kn_w,
    const Tensor& cos,
    const Tensor& sin,
    const Tensor& trans_mat,
    uint32_t batch_size,
    uint32_t num_heads,
    uint32_t num_kv_heads,
    bool use_rope,
    float eps,
    const MemoryConfig& memory_config,
    const std::optional<Tensor>& self_k_cache = std::nullopt,
    const std::optional<Tensor>& self_v_cache = std::nullopt,
    const std::optional<Tensor>& cur_pos = std::nullopt);

ttnn::Tensor ct2_dec_concat_heads(
    const Tensor& attn,
    uint32_t batch_size,
    uint32_t num_heads,
    const std::optional<MemoryConfig>& memory_config = std::nullopt);

std::tuple<ttnn::Tensor, ttnn::Tensor> ct2_cross_kv_norm_scatter(
    const Tensor& kv,
    const Tensor& k_norm_w,
    const Tensor& slots,
    const Tensor& cross_k_cache,
    const Tensor& cross_v_cache,
    uint32_t batch_size,
    uint32_t num_heads,
    uint32_t seq_len,
    float eps = 1e-6f,
    const std::optional<MemoryConfig>& memory_config = std::nullopt);

ttnn::Tensor ct2_argmax_feedback(
    const Tensor& logits,
    const Tensor& toks_out,
    const Tensor& cur_pos,
    const Tensor& rope_idx,
    const Tensor& row_indices,
    uint32_t batch_size,
    bool update_pos = true,
    bool use_row_indices = false);

ttnn::Tensor ct2_enc_concat_heads(
    const Tensor& attn,
    const std::optional<MemoryConfig>& memory_config = std::nullopt);

ttnn::Tensor ct2_build_enc_masks(
    const Tensor& lengths,
    const Tensor& row_mask,
    const Tensor& attn_mask_small,
    uint32_t batch_size,
    uint32_t seq_len,
    uint32_t len_offset = 0);

std::vector<ttnn::Tensor> ct2_pf_qkv_norm_rope_scatter(
    const Tensor& qkv,
    const Tensor& qn_w,
    const Tensor& kn_w,
    const Tensor& cos,
    const Tensor& sin,
    const Tensor& trans_mat,
    uint32_t batch_size,
    uint32_t num_heads,
    uint32_t num_kv_heads = 0,
    bool use_rope = true,
    float eps = 1e-6f,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& slots = std::nullopt,
    const std::optional<Tensor>& self_k_cache = std::nullopt,
    const std::optional<Tensor>& self_v_cache = std::nullopt);

std::vector<uint32_t> ct2_read_u32_direct(const Tensor& tensor);
void ct2_write_host_direct(uint64_t src_ptr, size_t num_bytes, const Tensor& dst_tensor, uint32_t cq_id = 0);
void ct2_write_host_pcie(uint64_t src_ptr, size_t num_bytes, const Tensor& dst_tensor);

ttnn::Tensor ct2_sdpa_decode(
    const Tensor& q,
    const Tensor& k_cache,
    const Tensor& v_cache,
    const Tensor& cur_pos,
    uint32_t batch_size,
    uint32_t num_heads,
    uint32_t num_kv_heads,
    float scale,
    uint32_t k_chunk_size = 128,
    const std::optional<MemoryConfig>& memory_config = std::nullopt);

}  // namespace ttnn::experimental

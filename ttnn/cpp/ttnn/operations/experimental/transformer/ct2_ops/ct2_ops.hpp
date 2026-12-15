// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::transformer {

// Fused conv0 (3x3 s=2, 1->256 + bias + SiLU + m0 mask) + sub_dw0 (3x3 s=2, groups=256 + bias) [+ optional pw0 + SiLU].
Tensor ct2_conv0_dw0(
    const Tensor& mel,
    const Tensor& w0_mat,
    const Tensor& wd0,
    const Tensor& bd0,
    const Tensor& s_kw,
    const Tensor& l0_lens,
    bool out_bfp8 = true,
    std::optional<Tensor> wp0 = std::nullopt,
    std::optional<Tensor> bp0 = std::nullopt);

// Fused m1 mask + sub_dw1 (3x3 s=2, groups=256 + bias) [+ optional pw1 + SiLU] from TILE -> TILE.
Tensor ct2_sub_dw1(
    const Tensor& y_in,
    const Tensor& wd1,
    const Tensor& bd1,
    const Tensor& s_kw1,
    const Tensor& l1_lens,
    uint32_t B,
    uint32_t H1,
    bool out_bfp8 = true,
    std::optional<Tensor> wp1 = std::nullopt,
    std::optional<Tensor> bp1 = std::nullopt);

// Fused row_mask + depthwise 1D conv (K=9, pad=4) + bias + SiLU in L1 TILE layout [1,1,B*Tp,d].
Tensor ct2_dw_conv1d_k9_silu(
    const Tensor& x_in,
    const Tensor& w_dw,
    const Tensor& b_dw,
    const Tensor& p_shift,
    const Tensor& t_valids,
    uint32_t B,
    uint32_t Tp,
    bool out_bfp8 = true);

// Fused decoder self-attention: split QKV heads + QK RMSNorm + Llama RoPE + height-shard on B_dec cores.
std::tuple<Tensor, Tensor, Tensor> ct2_dec_qkv_qknorm_rope_shard(
    const Tensor& qkv,
    const Tensor& sqn,
    const Tensor& skn,
    const Tensor& cos_tbl,
    const Tensor& sin_tbl,
    const Tensor& tm_one,
    const Tensor& pos_dev,
    float eps,
    uint32_t B_dec,
    uint32_t H = 8,
    uint32_t KV = 4);

// Fused decoder cross-attention Q: split Q heads + Q RMSNorm + height-shard on B_dec cores.
Tensor ct2_dec_q_qnorm_shard(
    const Tensor& cq,
    const Tensor& cqn,
    float eps,
    uint32_t B_dec,
    uint32_t H = 8);

// Fused decoder head concatenation: [1, B_dec, 32, 128] L1 TILE -> [1, 1, B_pad, H*128] L1 TILE.
Tensor ct2_dec_concat_heads(
    const Tensor& o_in,
    uint32_t B_dec,
    uint32_t H = 8);

// Fused activation + multiply in L1 TILE BF16: mode=0 => silu(a)*b, mode=1 => a*sigmoid(b).
Tensor ct2_act_mul(
    const Tensor& a,
    const Tensor& b,
    uint32_t mode = 0);

// Multi-core L1 TILE BF16 argmax along vocab dim V: [1,1,B_pad,V_pad] -> [1,B_pad] L1 RM UINT32.
// Optional on-device decode state update: increments pos_dev[b] (or masks pos_dev[b]=cpos_dev[b]=-1 on EOS / max_pos).
Tensor ct2_tile_argmax(
    const Tensor& logits,
    uint32_t B_dec,
    uint32_t V,
    std::optional<Tensor> pos_dev = std::nullopt,
    std::optional<Tensor> cpos_dev = std::nullopt,
    uint32_t eos_id = 0xffffffffu,
    uint32_t max_pos = 0xffffffffu);

// Fused in-place residual add (x += res) + RMSNorm(x, w, eps) -> h_out (L1 TILE BF16 or BFP8).
Tensor ct2_add_rmsnorm(
    const Tensor& x,
    const Tensor& res,
    const Tensor& w,
    float eps,
    bool out_bfp8 = false);

// Fused tile-aligned encoder QKV head-split + QK RMSNorm + Llama RoPE: [1,1,B*Tp,3*d] -> (q, k, v) [B,H,Tp,96].
std::tuple<Tensor, Tensor, Tensor> ct2_enc_qkv_qknorm_rope(
    const Tensor& qkv,
    const Tensor& qn,
    const Tensor& kn,
    const Tensor& cos,
    const Tensor& sin,
    const Tensor& tm_one,
    float eps,
    uint32_t B,
    uint32_t Tp,
    uint32_t H = 8,
    bool out_bfp8 = false,
    bool skip_v = false);

// Fused encoder cross-KV head-split + K RMSNorm + BFP4/BFP8 paged cache fill [optional (ck_4d, cv_4d) DRAM BF16].
std::tuple<Tensor, Tensor> ct2_enc_cross_kv_norm_fill(
    const Tensor& ck,
    const Tensor& cv,
    const Tensor& ckn,
    const Tensor& cross_k_cache,
    const Tensor& cross_v_cache,
    const Tensor& cross_pt,
    float eps,
    uint32_t B,
    uint32_t Tp,
    uint32_t H = 8,
    bool skip_4d = false);

// Fused batched prompt self-KV BF16->BFP8 paged cache fill for all B sequences in 1 launch.
Tensor ct2_batched_paged_fill_bfp8(
    const Tensor& pk,
    const Tensor& pv,
    const Tensor& self_k_cache,
    const Tensor& self_v_cache,
    const Tensor& self_pt,
    uint32_t B,
    uint32_t KV = 4);

// Fused decoder self-attention QKV split + QK RMSNorm + Llama RoPE + direct BFP8 paged self-KV cache update -> q_rot.
Tensor ct2_dec_qkv_rope_cache_update(
    const Tensor& qkv,
    const Tensor& sqn,
    const Tensor& skn,
    const Tensor& cos_tbl,
    const Tensor& sin_tbl,
    const Tensor& tm_one,
    const Tensor& pos_dev,
    const Tensor& self_k_cache,
    const Tensor& self_v_cache,
    const Tensor& self_pt,
    float eps,
    uint32_t B_dec,
    uint32_t H = 8,
    uint32_t KV = 4);

// Fused pure TILE-to-TILE subsampler reshape + row masking: [1,1,B*Tp*16,256] DRAM -> [1,1,B*Tp,4096] L1.
Tensor ct2_sub_reshape_mask(
    const Tensor& y_pw,
    const Tensor& tv_lens,
    uint32_t B,
    uint32_t Tp);

// Dual-NOC single-shot exact FP32-DST decoder attention (cross & GQA self, optional fused Q-norm) + fused head concat -> [1,1,B_pad,H*128] L1 TILE.
Tensor ct2_dec_cross_sdpa(
    const Tensor& cq_sh,
    const Tensor& cross_k,
    const Tensor& cross_v,
    const Tensor& cross_pt,
    const Tensor& cpos_dev,
    float scale,
    uint32_t B_dec,
    uint32_t H = 8,
    uint32_t KV = 8,
    bool lofi = false,
    std::optional<Tensor> cqn_scaled = std::nullopt,
    float eps = 1e-6f);

// 110-core single-shot encoder self-attention (pre-scaled Q, tv_lens mask, direct V from qkv) + fused head concat.
Tensor ct2_enc_sdpa_concat(
    const Tensor& q,
    const Tensor& k,
    const Tensor& qkv_or_v,
    const Tensor& tv_lens,
    uint32_t B,
    uint32_t Tp,
    uint32_t H = 8,
    bool v_from_qkv = true,
    bool out_bfp8 = false,
    bool fp32_acc = false);

// B*H-core fused prompt cross-attention: Q-norm + dual-NOC BFP4/BFP8 paged cross-KV SDPA + head concat -> [1,1,B*32,H*128] L1 BF16.
Tensor ct2_p6_cross_sdpa(
    const Tensor& pcq,
    const Tensor& cqn_scaled,
    const Tensor& cross_k,
    const Tensor& cross_v,
    const Tensor& cross_pt,
    const Tensor& tv_lens,
    float eps,
    uint32_t B,
    uint32_t H = 8,
    uint32_t S_p = 6,
    bool lofi = true);

// B*KV-core fused prompt self-attention: QKV split + QK-norm + Llama RoPE + BFP8 paged self-KV fill + causal SDPA + head concat -> [1,1,B*32,H*128] L1 BF16.
Tensor ct2_p6_self_sdpa_fill(
    const Tensor& pqkv,
    const Tensor& sqn,
    const Tensor& skn,
    const Tensor& p_cos,
    const Tensor& p_sin,
    const Tensor& p_tm,
    const Tensor& self_k_cache,
    const Tensor& self_v_cache,
    const Tensor& self_pt,
    float eps,
    float scale,
    uint32_t B,
    uint32_t H = 8,
    uint32_t KV = 4,
    uint32_t S_p = 6);

// 32-core fast L1 TILE row gather: [1,1,B*32,D] -> [1,1,32,D] taking row row_idx from each tile-row b=0..B-1.
Tensor ct2_gather_tile_row(
    const Tensor& x,
    uint32_t B,
    uint32_t row_idx);

}  // namespace ttnn::operations::experimental::transformer

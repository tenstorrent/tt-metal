// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ct2_ops_nanobind.hpp"

#include <nanobind/nanobind.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "ct2_ops.hpp"

namespace ttnn::operations::experimental::transformer::detail {

void bind_ct2_ops(nb::module_& mod) {
    ttnn::bind_function<"ct2_conv0_dw0">(
        mod,
        "Fused CT2 subsampler conv0 + SiLU + m0 mask + dw0 [+ optional pw0 + SiLU].",
        &ttnn::operations::experimental::transformer::ct2_conv0_dw0,
        nb::arg("mel").noconvert(),
        nb::arg("w0_mat").noconvert(),
        nb::arg("wd0").noconvert(),
        nb::arg("bd0").noconvert(),
        nb::arg("s_kw").noconvert(),
        nb::arg("l0_lens").noconvert(),
        nb::arg("out_bfp8") = true,
        nb::arg("wp0") = nb::none(),
        nb::arg("bp0") = nb::none());

    ttnn::bind_function<"ct2_sub_dw1">(
        mod,
        "Fused CT2 subsampler m1 mask + dw1 [+ optional pw1 + SiLU] (TILE -> TILE).",
        &ttnn::operations::experimental::transformer::ct2_sub_dw1,
        nb::arg("y_in").noconvert(),
        nb::arg("wd1").noconvert(),
        nb::arg("bd1").noconvert(),
        nb::arg("s_kw1").noconvert(),
        nb::arg("l1_lens").noconvert(),
        nb::arg("B"),
        nb::arg("H1"),
        nb::arg("out_bfp8") = true,
        nb::arg("wp1") = nb::none(),
        nb::arg("bp1") = nb::none());

    ttnn::bind_function<"ct2_dw_conv1d_k9_silu">(
        mod,
        "Fused CT2 Conformer row_mask + depthwise 1D conv (K=9) + bias + SiLU (L1 TILE -> L1 TILE).",
        &ttnn::operations::experimental::transformer::ct2_dw_conv1d_k9_silu,
        nb::arg("x_in").noconvert(),
        nb::arg("w_dw").noconvert(),
        nb::arg("b_dw").noconvert(),
        nb::arg("p_shift").noconvert(),
        nb::arg("t_valids").noconvert(),
        nb::arg("B"),
        nb::arg("Tp"),
        nb::arg("out_bfp8") = true);

    ttnn::bind_function<"ct2_dec_qkv_qknorm_rope_shard">(
        mod,
        "Fused CT2 decoder QKV split + QK RMSNorm + Llama RoPE + height-shard.",
        &ttnn::operations::experimental::transformer::ct2_dec_qkv_qknorm_rope_shard,
        nb::arg("qkv").noconvert(),
        nb::arg("sqn").noconvert(),
        nb::arg("skn").noconvert(),
        nb::arg("cos_tbl").noconvert(),
        nb::arg("sin_tbl").noconvert(),
        nb::arg("tm_one").noconvert(),
        nb::arg("pos_dev").noconvert(),
        nb::arg("eps"),
        nb::arg("B_dec"),
        nb::arg("H") = 8,
        nb::arg("KV") = 4);

    ttnn::bind_function<"ct2_dec_q_qnorm_shard">(
        mod,
        "Fused CT2 decoder cross-attention Q split + Q RMSNorm + height-shard.",
        &ttnn::operations::experimental::transformer::ct2_dec_q_qnorm_shard,
        nb::arg("cq").noconvert(),
        nb::arg("cqn").noconvert(),
        nb::arg("eps"),
        nb::arg("B_dec"),
        nb::arg("H") = 8);

    ttnn::bind_function<"ct2_dec_concat_heads">(
        mod,
        "Fused CT2 decoder head concatenation (L1 TILE -> L1 TILE).",
        &ttnn::operations::experimental::transformer::ct2_dec_concat_heads,
        nb::arg("o_in").noconvert(),
        nb::arg("B_dec"),
        nb::arg("H") = 8);

    ttnn::bind_function<"ct2_act_mul">(
        mod,
        "Fused activation + multiply in L1 TILE BF16 (mode=0: silu(a)*b, mode=1: a*sigmoid(b)).",
        &ttnn::operations::experimental::transformer::ct2_act_mul,
        nb::arg("a").noconvert(),
        nb::arg("b").noconvert(),
        nb::arg("mode") = 0);

    ttnn::bind_function<"ct2_tile_argmax">(
        mod,
        "Multi-core L1 TILE BF16 argmax over vocab dim V -> [1, B_pad] L1 RM UINT32.",
        &ttnn::operations::experimental::transformer::ct2_tile_argmax,
        nb::arg("logits").noconvert(),
        nb::arg("B_dec"),
        nb::arg("V"),
        nb::arg("pos_dev") = nb::none(),
        nb::arg("cpos_dev") = nb::none(),
        nb::arg("eos_id") = 0xffffffffu,
        nb::arg("max_pos") = 0xffffffffu);

    ttnn::bind_function<"ct2_add_rmsnorm">(
        mod,
        "Fused in-place residual add (x += res) + RMSNorm(x, w, eps) -> h_out.",
        &ttnn::operations::experimental::transformer::ct2_add_rmsnorm,
        nb::arg("x").noconvert(),
        nb::arg("res").noconvert(),
        nb::arg("w").noconvert(),
        nb::arg("eps"),
        nb::arg("out_bfp8") = false);

    ttnn::bind_function<"ct2_enc_qkv_qknorm_rope">(
        mod,
        "Fused tile-aligned encoder QKV head-split + QK RMSNorm + Llama RoPE.",
        &ttnn::operations::experimental::transformer::ct2_enc_qkv_qknorm_rope,
        nb::arg("qkv").noconvert(),
        nb::arg("qn").noconvert(),
        nb::arg("kn").noconvert(),
        nb::arg("cos").noconvert(),
        nb::arg("sin").noconvert(),
        nb::arg("tm_one").noconvert(),
        nb::arg("eps"),
        nb::arg("B"),
        nb::arg("Tp"),
        nb::arg("H") = 8,
        nb::arg("out_bfp8") = false,
        nb::arg("skip_v") = false);

    ttnn::bind_function<"ct2_enc_cross_kv_norm_fill">(
        mod,
        "Fused encoder cross-KV head-split + K RMSNorm + BFP4/BFP8 paged cache fill.",
        &ttnn::operations::experimental::transformer::ct2_enc_cross_kv_norm_fill,
        nb::arg("ck").noconvert(),
        nb::arg("cv").noconvert(),
        nb::arg("ckn").noconvert(),
        nb::arg("cross_k_cache").noconvert(),
        nb::arg("cross_v_cache").noconvert(),
        nb::arg("cross_pt").noconvert(),
        nb::arg("eps"),
        nb::arg("B"),
        nb::arg("Tp"),
        nb::arg("H") = 8,
        nb::arg("skip_4d") = false);

    ttnn::bind_function<"ct2_batched_paged_fill_bfp8">(
        mod,
        "Fused batched prompt self-KV BF16->BFP8 paged cache fill.",
        &ttnn::operations::experimental::transformer::ct2_batched_paged_fill_bfp8,
        nb::arg("pk").noconvert(),
        nb::arg("pv").noconvert(),
        nb::arg("self_k_cache").noconvert(),
        nb::arg("self_v_cache").noconvert(),
        nb::arg("self_pt").noconvert(),
        nb::arg("B"),
        nb::arg("KV") = 4);

    ttnn::bind_function<"ct2_dec_qkv_rope_cache_update">(
        mod,
        "Fused decoder QKV split + QK RMSNorm + Llama RoPE + direct BFP8 paged self-KV cache update -> q_rot.",
        &ttnn::operations::experimental::transformer::ct2_dec_qkv_rope_cache_update,
        nb::arg("qkv").noconvert(),
        nb::arg("sqn").noconvert(),
        nb::arg("skn").noconvert(),
        nb::arg("cos_tbl").noconvert(),
        nb::arg("sin_tbl").noconvert(),
        nb::arg("tm_one").noconvert(),
        nb::arg("pos_dev").noconvert(),
        nb::arg("self_k_cache").noconvert(),
        nb::arg("self_v_cache").noconvert(),
        nb::arg("self_pt").noconvert(),
        nb::arg("eps"),
        nb::arg("B_dec"),
        nb::arg("H") = 8,
        nb::arg("KV") = 4);

    ttnn::bind_function<"ct2_sub_reshape_mask">(
        mod,
        "Fused TILE-to-TILE subsampler reshape + tv row masking -> L1 BF16.",
        &ttnn::operations::experimental::transformer::ct2_sub_reshape_mask,
        nb::arg("y_pw").noconvert(),
        nb::arg("tv_lens").noconvert(),
        nb::arg("B"),
        nb::arg("Tp"));

    ttnn::bind_function<"ct2_dec_cross_sdpa">(
        mod,
        "Dual-NOC single-shot exact FP32-DST decoder attention (cross & GQA self, optional fused Q-norm) + fused head concat -> L1 BF16.",
        &ttnn::operations::experimental::transformer::ct2_dec_cross_sdpa,
        nb::arg("cq_sh").noconvert(),
        nb::arg("cross_k").noconvert(),
        nb::arg("cross_v").noconvert(),
        nb::arg("cross_pt").noconvert(),
        nb::arg("cpos_dev").noconvert(),
        nb::arg("scale"),
        nb::arg("B_dec"),
        nb::arg("H") = 8,
        nb::arg("KV") = 8,
        nb::arg("lofi") = false,
        nb::arg("cqn_scaled") = std::nullopt,
        nb::arg("eps") = 1e-6f);

    ttnn::bind_function<"ct2_enc_sdpa_concat">(
        mod,
        "110-core single-shot encoder SDPA (pre-scaled Q, tv_lens mask, direct V from qkv) + fused head concat.",
        &ttnn::operations::experimental::transformer::ct2_enc_sdpa_concat,
        nb::arg("q").noconvert(),
        nb::arg("k").noconvert(),
        nb::arg("qkv_or_v").noconvert(),
        nb::arg("tv_lens").noconvert(),
        nb::arg("B"),
        nb::arg("Tp"),
        nb::arg("H") = 8,
        nb::arg("v_from_qkv") = true,
        nb::arg("out_bfp8") = false,
        nb::arg("fp32_acc") = false);

    ttnn::bind_function<"ct2_p6_cross_sdpa">(
        mod,
        "B*H-core fused prompt cross-attention from paged BFP4/BFP8 cross-KV + head concat -> L1 BF16.",
        &ttnn::operations::experimental::transformer::ct2_p6_cross_sdpa,
        nb::arg("pcq").noconvert(),
        nb::arg("cqn_scaled").noconvert(),
        nb::arg("cross_k").noconvert(),
        nb::arg("cross_v").noconvert(),
        nb::arg("cross_pt").noconvert(),
        nb::arg("tv_lens").noconvert(),
        nb::arg("eps"),
        nb::arg("B"),
        nb::arg("H") = 8,
        nb::arg("S_p") = 6,
        nb::arg("lofi") = true);

    ttnn::bind_function<"ct2_p6_self_sdpa_fill">(
        mod,
        "B*KV-core fused prompt self-attention (QK-norm + RoPE + BFP8 self-KV fill + causal SDPA + head concat) -> L1 BF16.",
        &ttnn::operations::experimental::transformer::ct2_p6_self_sdpa_fill,
        nb::arg("pqkv").noconvert(),
        nb::arg("sqn").noconvert(),
        nb::arg("skn").noconvert(),
        nb::arg("p_cos").noconvert(),
        nb::arg("p_sin").noconvert(),
        nb::arg("p_tm").noconvert(),
        nb::arg("self_k_cache").noconvert(),
        nb::arg("self_v_cache").noconvert(),
        nb::arg("self_pt").noconvert(),
        nb::arg("eps"),
        nb::arg("scale"),
        nb::arg("B"),
        nb::arg("H") = 8,
        nb::arg("KV") = 4,
        nb::arg("S_p") = 6);

    ttnn::bind_function<"ct2_gather_tile_row">(
        mod,
        "32-core fast L1 TILE row gather: [1,1,B*32,D] -> [1,1,32,D] taking row row_idx from each tile-row b=0..B-1.",
        &ttnn::operations::experimental::transformer::ct2_gather_tile_row,
        nb::arg("x").noconvert(),
        nb::arg("B"),
        nb::arg("row_idx"));
}

}  // namespace ttnn::operations::experimental::transformer::detail

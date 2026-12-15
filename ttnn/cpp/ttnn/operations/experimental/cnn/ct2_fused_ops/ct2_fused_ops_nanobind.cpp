// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ct2_fused_ops_nanobind.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "ct2_fused_ops.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::experimental::cnn::detail {

void bind_ct2_fused_ops(nb::module_& mod) {
    ttnn::bind_function<"ct2_swiglu", "ttnn.experimental.">(
        mod,
        "Fused SwiGLU silu(g_raw + bias_g) * (u + bias_u) on tiled BF16/BFP8 L1/DRAM tensors.",
        &ttnn::experimental::ct2_swiglu,
        nb::arg("g_raw"),
        nb::arg("u"),
        nb::kw_only(),
        nb::arg("fused_gu") = false,
        nb::arg("out_bfp8") = false,
        nb::arg("in_place") = false,
        nb::arg("memory_config") = nb::none(),
        nb::arg("bias_g") = nb::none(),
        nb::arg("bias_u") = nb::none(),
        nb::arg("mul_only") = false);

    ttnn::bind_function<"ct2_glu_mask", "ttnn.experimental.">(
        mod,
        "Fused GLU sigmoid(b_raw) * a with length-based row zero-masking on tiled BF16 tensors.",
        &ttnn::experimental::ct2_glu_mask,
        nb::arg("a"),
        nb::arg("b_raw"),
        nb::arg("lengths"),
        nb::kw_only(),
        nb::arg("batch_size"),
        nb::arg("seq_len"),
        nb::arg("len_offset") = 0,
        nb::arg("fused_ab") = false,
        nb::arg("memory_config") = nb::none());

    ttnn::bind_function<"ct2_add_rms_norm", "ttnn.experimental.">(
        mod,
        "Fused in-place residual add (x += delta) + RMSNorm(x, weight, eps) on tiled BF16 tensors.",
        &ttnn::experimental::ct2_add_rms_norm,
        nb::arg("x"),
        nb::arg("delta"),
        nb::arg("weight"),
        nb::kw_only(),
        nb::arg("eps") = 1e-6f,
        nb::arg("out_bfp8") = false,
        nb::arg("memory_config") = nb::none());

    ttnn::bind_function<"ct2_sub_dw1", "ttnn.experimental.">(
        mod,
        "Fused subsampler m1 + dw1 (3x3 s=2, groups=256) + pw1 (256->256 + bias + silu) + m2.",
        &ttnn::experimental::ct2_sub_dw1,
        nb::arg("input"),
        nb::arg("lengths"),
        nb::arg("w_packed"),
        nb::arg("e_sel"),
        nb::arg("pw1_w"),
        nb::arg("pw1_b"),
        nb::kw_only(),
        nb::arg("batch_size"),
        nb::arg("input_height"),
        nb::arg("memory_config") = nb::none());

    ttnn::bind_function<"ct2_scatter_kv", "ttnn.experimental.">(
        mod,
        "In-place batched KV cache scatter from [B_enc, H, T_src, 128] into [B_dec, H, T_dst, 128] using slots tensor.",
        &ttnn::experimental::ct2_scatter_kv,
        nb::arg("src"),
        nb::arg("dst"),
        nb::arg("slots"));

    ttnn::bind_function<"ct2_qkv_norm_rope", "ttnn.experimental.">(
        mod,
        "Fused QKV head split + Q/K RMSNorm + interleaved Llama RoPE returning (qr, kr, v) [B, H, Tp, hd].",
        &ttnn::experimental::ct2_qkv_norm_rope,
        nb::arg("qkv"),
        nb::arg("qn_w"),
        nb::arg("kn_w"),
        nb::arg("cos"),
        nb::arg("sin"),
        nb::arg("trans_mat"),
        nb::kw_only(),
        nb::arg("batch_size"),
        nb::arg("num_heads"),
        nb::arg("seq_len"),
        nb::arg("eps") = 1e-6f,
        nb::arg("out_bfp8") = false,
        nb::arg("memory_config") = nb::none());

    ttnn::bind_function<"ct2_dec_qkv_norm_rope_shard", "ttnn.experimental.">(
        mod,
        "Fused decode QKV head split + Q/K RMSNorm + Llama RoPE + transpose + HEIGHT_SHARDED output.",
        &ttnn::experimental::ct2_dec_qkv_norm_rope_shard,
        nb::arg("qkv"),
        nb::arg("qn_w"),
        nb::arg("kn_w"),
        nb::arg("cos"),
        nb::arg("sin"),
        nb::arg("trans_mat"),
        nb::kw_only(),
        nb::arg("batch_size"),
        nb::arg("num_heads"),
        nb::arg("num_kv_heads") = 0,
        nb::arg("use_rope") = true,
        nb::arg("eps") = 1e-6f,
        nb::arg("memory_config"),
        nb::arg("self_k_cache") = nb::none(),
        nb::arg("self_v_cache") = nb::none(),
        nb::arg("cur_pos") = nb::none());

    ttnn::bind_function<"ct2_dec_concat_heads", "ttnn.experimental.">(
        mod,
        "Fused decode transpose(1,2) + nlp_concat_heads from [1, B, H, hd] to [1, 1, B, H*hd].",
        &ttnn::experimental::ct2_dec_concat_heads,
        nb::arg("attn"),
        nb::kw_only(),
        nb::arg("batch_size"),
        nb::arg("num_heads"),
        nb::arg("memory_config") = nb::none());

    ttnn::bind_function<"ct2_cross_kv_norm_scatter", "ttnn.experimental.">(
        mod,
        "Fused cross-KV head split + K-RMSNorm + BFP8 pack + KV cache scatter returning (k_out, v_out).",
        &ttnn::experimental::ct2_cross_kv_norm_scatter,
        nb::arg("kv"),
        nb::arg("k_norm_w"),
        nb::arg("slots"),
        nb::arg("cross_k_cache"),
        nb::arg("cross_v_cache"),
        nb::kw_only(),
        nb::arg("batch_size"),
        nb::arg("num_heads"),
        nb::arg("seq_len"),
        nb::arg("eps") = 1e-6f,
        nb::arg("memory_config") = nb::none());

    ttnn::bind_function<"ct2_argmax_feedback", "ttnn.experimental.">(
        mod,
        "Dual-RISC multicore argmax over BF16 tiled logits + in-place toks_out/cur_pos/rope_idx update.",
        &ttnn::experimental::ct2_argmax_feedback,
        nb::arg("logits"),
        nb::arg("toks_out"),
        nb::arg("cur_pos"),
        nb::arg("rope_idx"),
        nb::arg("row_indices"),
        nb::kw_only(),
        nb::arg("batch_size"),
        nb::arg("update_pos") = true,
        nb::arg("use_row_indices") = false);

    ttnn::bind_function<"ct2_enc_concat_heads", "ttnn.experimental.">(
        mod,
        "Dual-RISC pure-dataflow head concatenation [B, H, T, hd] -> [1, 1, B*T, H*hd] (BF16 or BFP8_B).",
        &ttnn::experimental::ct2_enc_concat_heads,
        nb::arg("attn"),
        nb::kw_only(),
        nb::arg("memory_config") = nb::none());

    ttnn::bind_function<"ct2_build_enc_masks", "ttnn.experimental.">(
        mod,
        "In-place dual-RISC on-device builder for encoder row_mask_dev and attn_mask_small from sub_lengths_dev.",
        &ttnn::experimental::ct2_build_enc_masks,
        nb::arg("lengths"),
        nb::arg("row_mask"),
        nb::arg("attn_mask_small"),
        nb::kw_only(),
        nb::arg("batch_size"),
        nb::arg("seq_len"),
        nb::arg("len_offset") = 0);

    ttnn::bind_function<"ct2_pf_qkv_norm_rope_scatter", "ttnn.experimental.">(
        mod,
        "Fused decoder prompt-prefill QKV split + QK-RMSNorm + Llama RoPE + direct BFP8 KV cache scatter.",
        &ttnn::experimental::ct2_pf_qkv_norm_rope_scatter,
        nb::arg("qkv"),
        nb::arg("qn_w"),
        nb::arg("kn_w"),
        nb::arg("cos"),
        nb::arg("sin"),
        nb::arg("trans_mat"),
        nb::kw_only(),
        nb::arg("batch_size"),
        nb::arg("num_heads"),
        nb::arg("num_kv_heads") = 0,
        nb::arg("use_rope") = true,
        nb::arg("eps") = 1e-6f,
        nb::arg("memory_config") = nb::none(),
        nb::arg("slots") = nb::none(),
        nb::arg("self_k_cache") = nb::none(),
        nb::arg("self_v_cache") = nb::none());

    mod.def(
        "ct2_read_u32_direct",
        &ttnn::experimental::ct2_read_u32_direct,
        nb::arg("tensor"),
        "Direct PCIe read of a 1x1-submesh device uint32 buffer without command-queue prefetch stall.");

    mod.def(
        "ct2_write_host_direct",
        &ttnn::experimental::ct2_write_host_direct,
        nb::arg("src_ptr"),
        nb::arg("num_bytes"),
        nb::arg("dst_tensor"),
        nb::arg("cq_id") = 0,
        "Zero-copy non-blocking H2D write from a host pointer into a 1x1-submesh device tensor on cq_id.");

    mod.def(
        "ct2_write_host_pcie",
        &ttnn::experimental::ct2_write_host_pcie,
        nb::arg("src_ptr"),
        nb::arg("num_bytes"),
        nb::arg("dst_tensor"),
        "Bank-coalesced direct UMD PCIe DRAM write bypassing CQ0 for 100% overlapped double-buffered uploads.");

    ttnn::bind_function<"ct2_sdpa_decode", "ttnn.experimental.">(
        mod,
        "Dual-RISC (NoC 0 K + NoC 1 V) Flash-Decoding SDPA supporting B=110 and B=220 with local sharded Q.",
        &ttnn::experimental::ct2_sdpa_decode,
        nb::arg("q"),
        nb::arg("k_cache"),
        nb::arg("v_cache"),
        nb::arg("cur_pos"),
        nb::kw_only(),
        nb::arg("batch_size"),
        nb::arg("num_heads"),
        nb::arg("num_kv_heads"),
        nb::arg("scale"),
        nb::arg("k_chunk_size") = 128,
        nb::arg("memory_config") = nb::none());
}

}  // namespace ttnn::operations::experimental::cnn::detail

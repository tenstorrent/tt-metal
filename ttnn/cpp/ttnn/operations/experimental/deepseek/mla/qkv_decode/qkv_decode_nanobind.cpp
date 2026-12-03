// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "qkv_decode_nanobind.hpp"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "qkv_decode.hpp"

namespace ttnn::operations::experimental::deepseek::mla::detail {

void bind_qkv_decode(nb::module_& mod) {
    ttnn::bind_function<"qkv_decode", "ttnn.experimental.deepseek.mla.">(
        mod,
        R"doc(
        DeepSeek-V3-style MLA decode attention up to the attention op, for one token, as one program per chip
        (GLM-5.3 shapes: q_lora 2048, kv_lora 512, rope 64, qk_head_dim 256). Wormhole and Blackhole.

            [q_a | c | k_rope] = x @ w_qkv_a
            q   = rope(rsqrt(mean(q_a^2) + eps) * (q_a @ w_q_b))      rope on each head's trailing rope_dim
            kv_cache[cache_pos] = [rsqrt(mean(c^2) + eps) * c * kv_gamma | rope(k_rope)]

        The q_a RMSNorm weight is folded into w_q_b on the host: ``w_q_b = diag(q_a_layernorm.weight) @ q_b_proj^T``.
        RoPE rotates each interleaved pair in place; HF returns the same values de-interleaved, which q . k does not
        see (q and the cached k_rope share the order).

        Every core of the grid computes some of the ``[q_a | c | k_rope]`` columns (one ``[K, 32]`` weight column
        each) and multicasts its row to all cores; then 2 q tiles per core and one kv tile per core finish the
        epilogue from that row.

        Args:
            x: ``[1, 1, 1, K]`` bf16 ROW_MAJOR DRAM, the token's hidden state.
            w_qkv_a: ``[K, q_lora + kv_lora + rope]`` TILE DRAM (bf16 or bfloat8_b).
            w_q_b: ``[q_lora, heads * qk_head_dim]`` TILE DRAM (bf16 or bfloat8_b), the q_a gamma folded in.
            kv_gamma: ``[32, kv_lora]`` bf16 TILE DRAM, row 0 the kv_a_layernorm weight.
            cos, sin: ``[32, rope]`` bf16 TILE DRAM, row 0 this position's angles, each on both of its pair.
            trans_mat: ``[32, 32]`` bf16 TILE DRAM, ``x @ trans_mat`` maps each pair (x0, x1) to (-x1, x0).
            kv_cache: ``[..., S, kv_lora + rope]`` bf16 ROW_MAJOR DRAM; row ``cache_pos`` is overwritten.
            cache_pos: ``[1]`` int32 ROW_MAJOR DRAM, read on device.
            precomputed_qkv_a: ``x`` is already the ``[1, 1, 1, q_lora + kv_lora + rope]`` row ``[q_a | c | k_rope]``
                (e.g. computed column-split over a tensor-parallel group and all-gathered): the ``x @ w_qkv_a`` phase is
                skipped and ``w_qkv_a`` is not read (pass any DRAM tensor, e.g. ``x``). The q_a output is then not
                written: slice it from the row.

            q_heads_tiled: q comes out per head as bf16 TILE ``q_nope [1, heads, 1, qk_head_dim - rope]`` and
                ``q_rope [1, heads, 1, rope]`` (only row 0 of each head's tiles is written: pass zeroed
                ``q_nope_out`` / ``q_rope_out`` buffers to keep the padding rows zero).
            idx_wq_b, idx_q_heads, idx_head_dim: the DSA indexer query of this chip's ``idx_q_heads`` heads,
                ``q_idx = rope(rsqrt(mean(q_a^2) + eps) * (q_a @ idx_wq_b))`` with RoPE on each head's LEADING rope
                columns; ``idx_wq_b`` ``[q_lora, idx_q_heads * idx_head_dim]`` TILE DRAM (w_q_b's dtype), the
                q_a_layernorm weight folded in. precomputed_qkv_a only.
            idx_k_norm, idx_key_cache, idx_page_table, idx_w_out, idx_w_heads, idx_k_eps: the DSA indexer key and head
                weights, read from x's row after ``[q_a | c | k_rope]`` as ``[k (idx_head_dim) | w (idx_w_heads)]``.
                ``k = rope(LayerNorm(k))`` (``idx_k_norm`` bf16 TILE ``[32, 2 * idx_head_dim]``, row 0
                ``[weight | bias]``) is written into row ``cache_pos`` of ``idx_key_cache`` (bf16 TILE
                ``[pages, 1, block, idx_head_dim]``, paged by ``idx_page_table``, int32 ROW_MAJOR ``[1, pages]``);
                every core copies ``w`` into its shard of ``idx_w_out`` (bf16 ROW_MAJOR ``[cores, 1, 1,
                idx_w_heads]`` HEIGHT_SHARDED in L1 over the whole worker grid). precomputed_qkv_a only.

        Returns:
            [q ``[1, 1, 1, heads * qk_head_dim]`` (q_heads_tiled: q_nope), q_a ``[1, 1, 1, q_lora]`` (unnormalized;
            not written with precomputed_qkv_a)], then q_rope (q_heads_tiled), then q_idx
            ``[1, 1, 1, idx_q_heads * idx_head_dim]`` (idx_q_heads > 0). Rows bf16 ROW_MAJOR DRAM.
        )doc",
        &ttnn::experimental::deepseek::mla::qkv_decode,
        nb::arg("x"),
        nb::arg("w_qkv_a"),
        nb::arg("w_q_b"),
        nb::arg("kv_gamma"),
        nb::arg("cos"),
        nb::arg("sin"),
        nb::arg("trans_mat"),
        nb::arg("kv_cache"),
        nb::arg("cache_pos"),
        nb::kw_only(),
        nb::arg("q_lora_rank"),
        nb::arg("kv_lora_rank"),
        nb::arg("rope_dim"),
        nb::arg("num_heads"),
        nb::arg("qk_head_dim"),
        nb::arg("epsilon") = 1e-5f,
        nb::arg("precomputed_qkv_a") = false,
        nb::arg("q_heads_tiled") = false,
        nb::arg("q_nope_out") = nb::none(),
        nb::arg("q_rope_out") = nb::none(),
        nb::arg("idx_wq_b") = nb::none(),
        nb::arg("idx_q_heads") = 0,
        nb::arg("idx_head_dim") = 0,
        nb::arg("idx_k_norm") = nb::none(),
        nb::arg("idx_key_cache") = nb::none(),
        nb::arg("idx_page_table") = nb::none(),
        nb::arg("idx_w_out") = nb::none(),
        nb::arg("idx_w_heads") = 0,
        nb::arg("idx_k_eps") = 1e-6f);
}

}  // namespace ttnn::operations::experimental::deepseek::mla::detail

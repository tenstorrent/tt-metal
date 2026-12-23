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
            qkv_a_split, cluster_axis: x is the normed token row and ``w_qkv_a`` this chip's ``[K, per]`` column slice of
                ``[q_a | c | k_rope (| k | w) | zeros]`` (``per`` a multiple of 32): each chip computes its ``per``
                columns and the row is gathered over the fabric along ``cluster_axis`` (the mesh must be that line;
                chip r's columns land at ``[r * per, (r + 1) * per)``), then everything runs as with
                ``precomputed_qkv_a`` (which it excludes). Only that row crosses chips.
            idx_q_replica, cluster_axis: gather the indexer query of every chip on the line along
                ``cluster_axis`` (the mesh must be that line; chip r computes heads ``[r * idx_q_heads, (r + 1) *
                idx_q_heads)``) over the fabric into ``idx_q_replica``, bf16 ROW_MAJOR ``[cores, ring * idx_q_heads, 1,
                idx_head_dim]`` HEIGHT_SHARDED in L1, one whole replica on every core of the worker grid (the select
                op's query input). The q_idx output is then not written.
            w_uk: the MLA absorb in-op (q_heads_tiled): ``[1, 1, qk_head_dim - rope, heads * kv_lora]`` TILE DRAM, head
                h's ``W_uk`` (its ``kv_b_proj`` k_nope rows, transposed) at columns ``[h * kv_lora, (h + 1) * kv_lora)``.
                q then comes out as the MQA query ``[1, 1, heads, kv_lora + rope]`` bf16 TILE, row h =
                ``[q_nope_h @ W_uk_h | q_rope_h]`` (``q_nope_out`` may preallocate it; rows past ``heads`` are not
                written), and there is no q_rope output.
            num_tokens: ``T`` > 1 runs T consecutive tokens (a speculative verify step) in one call, with
                ``qkv_a_split`` and ``w_uk`` only. x is ``[1, 1, T, K]`` bf16 TILE DRAM in ``[T, 32]`` tiles (one tile
                row, token t in row t); cos / sin hold position ``cache_pos + t``'s angles in row t. Token t's kv row
                and indexer key go to row ``cache_pos + t``; the MQA query is ``[1, 1, T * heads, kv_lora + rope]``
                (row ``t * heads + h``: token t, head h); ``idx_w_out`` is ``[cores, 1, T, idx_w_heads]`` and
                ``idx_q_replica`` ``[cores, T * ring * idx_q_heads, 1, idx_head_dim]`` (token t's heads at rows
                ``[t * ring * idx_q_heads, ...)``): fused_lightning_select_kv's Sq = T inputs.
            mqa_picks, mqa_page_table, mqa_rows, mqa_s_blocks: fetch the kv rows flash_mqa_decode attends next while
                this op runs (num_tokens > 1, no indexer key: the picks must be there before the op). ``mqa_picks`` /
                ``mqa_page_table`` are its ``picks`` / ``page_table`` and ``mqa_rows`` its ``kv_rows``: ROW_MAJOR
                bfloat16 HEIGHT_SHARDED in L1, each core's chunks of 64 rows one after another. A row this call writes
                may arrive with its old value; flash_mqa_decode re-reads each token's last num_tokens rows.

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
        nb::arg("idx_k_eps") = 1e-6f,
        nb::arg("idx_q_replica") = nb::none(),
        nb::arg("cluster_axis") = 0,
        nb::arg("qkv_a_split") = false,
        nb::arg("w_uk") = nb::none(),
        nb::arg("num_tokens") = 1,
        nb::arg("mqa_picks") = nb::none(),
        nb::arg("mqa_page_table") = nb::none(),
        nb::arg("mqa_rows") = nb::none(),
        nb::arg("mqa_s_blocks") = 0);
}

}  // namespace ttnn::operations::experimental::deepseek::mla::detail

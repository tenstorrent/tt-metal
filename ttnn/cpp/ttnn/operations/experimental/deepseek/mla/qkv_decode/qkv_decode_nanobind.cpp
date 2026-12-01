// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "qkv_decode_nanobind.hpp"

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

        Returns:
            [q ``[1, 1, 1, heads * qk_head_dim]``, q_a ``[1, 1, 1, q_lora]`` (unnormalized)], bf16 ROW_MAJOR DRAM.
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
        nb::arg("epsilon") = 1e-5f);
}

}  // namespace ttnn::operations::experimental::deepseek::mla::detail

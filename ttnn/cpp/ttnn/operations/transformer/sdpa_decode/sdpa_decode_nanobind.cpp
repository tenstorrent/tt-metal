// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sdpa_decode_nanobind.hpp"

#include <cstdint>
#include <optional>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/variant.h>

#include "sdpa_decode.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::transformer {

void bind_sdpa_decode(nb::module_& mod) {
    const auto* const doc =
        R"doc(
        A version of scaled dot product attention specifically for decode.
        The implementation is Flash-Decode and it currently only supports MQA on decoding single token.


        Accepts a `SDPAMultiCoreProgramConfig` which specifies the grid size and chunk tiles in the K/V/Mask sequence lengths (Q chunk tiles is not used). The op parallelizes over `b` and K/V/Mask's `s` dimension.


        Shape identifiers used below: `b` is the batch size, `nh` the number of Q heads on this device
        (`pnh` the same count padded up to the tile height), `nkv` the number of KV heads, `s` the KV
        sequence length and `dh` the head dimension.


        Args:
            input_tensor_q (ttnn.Tensor): the input tensor [1 x b x nh x dh]
            input_tensor_k (ttnn.Tensor): the input tensor [b x nkv x   s x dh]
            input_tensor_v (ttnn.Tensor): the input tensor [b x nkv x   s x dh]


        Keyword args:
            is_causal (bool): whether the attention is is_causal. Defaults to `True`.
            attn_mask (ttnn.Tensor, optional): the input tensor [1 x b x nh x s]; `nh` must match Q's.
                `s` must be a multiple of `k_chunk_size`: unpaged decode defaults it to
                `min(512, largest power-of-two divisor of s)`. Paged decode uses 32 when `program_config`
                is omitted; a custom config for paged non-causal attention must set a positive
                `k_chunk_size`. Only valid with `is_causal=False`. Defaults to `None`.
            cur_pos (List of int, optional): list of integers of length b. Defaults to `None`.
            memory_config (ttnn.MemoryConfig, optional): Memory configuration for the operation. Defaults to `None`.
            cur_pos_tensor (ttnn.Tensor, optional): [b] tensor of integers of length b. Defaults to `None`.
            scale (float, optional): Defaults to `None`.
            program_config (SDPAProgramConfig, optional): Defaults to `None`.
            compute_kernel_config (ttnn.DeviceComputeKernelConfig, optional): Defaults to `None`.
            sliding_window_size (int, optional): The size of sliding window for sliding window attention. Defaults to `None`.
            share_cache (bool, optional): KV cache sharing across batch for decode. `True` enables, `False` disables. Defaults to `None` (distinct program-cache key from explicit `False`).
            spec_multi_pos_tiles (int, optional): paged decode only. `Tg` > 0 folds `Tg` speculative candidates onto each
                batch row (Q [1 x b x Tg*32 x dh], cur_pos_tensor [b*Tg], ascending within each group). Defaults to `0`.
            spec_pack_heads (int, optional): paged decode only, with `spec_multi_pos_tiles`. `nh` > 0 packs a group's `Tg`
                candidates x `nh` valid q rows into one q tile (per-row causal mask); the valid output rows are
                bit-identical to the unpacked call and the padding rows are not written. Defaults to `0`.


        Returns:
            ttnn.Tensor: the output tensor [1 x b x pnh x dh].


        "Accepts a `SDPAMultiCoreProgramConfig` which specifies the grid size and chunk tiles in the K/V/Mask sequence lengths (Q chunk tiles is not used). The op parallelizes over `b` and K/V/Mask's `s` dimension."
        "If a position is given as (-1), compute for the corresponding index in the batch is skipped."
        )doc";

    ttnn::bind_function<"scaled_dot_product_attention_decode", "ttnn.transformer.">(
        mod,
        doc,
        &ttnn::transformer::scaled_dot_product_attention_decode,
        nb::arg("input_tensor_q").noconvert(),
        nb::arg("input_tensor_k").noconvert(),
        nb::arg("input_tensor_v").noconvert(),
        nb::kw_only(),
        nb::arg("is_causal").noconvert() = true,
        nb::arg("attn_mask") = nb::none(),
        nb::arg("cur_pos") = nb::cast(std::vector<uint32_t>()),
        nb::arg("cur_pos_tensor") = nb::none(),
        nb::arg("attention_sink") = nb::none(),
        nb::arg("scale") = nb::none(),
        nb::arg("sliding_window_size") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("program_config") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("share_cache") = nb::none());

    ttnn::bind_function<"paged_scaled_dot_product_attention_decode", "ttnn.transformer.">(
        mod,
        doc,
        &ttnn::transformer::paged_scaled_dot_product_attention_decode,
        nb::arg("input_tensor_q").noconvert(),
        nb::arg("input_tensor_k").noconvert(),
        nb::arg("input_tensor_v").noconvert(),
        nb::arg("page_table_tensor").noconvert(),
        nb::kw_only(),
        nb::arg("is_causal") = true,
        nb::arg("attn_mask") = nb::none(),
        nb::arg("cur_pos_tensor") = nb::none(),
        nb::arg("attention_sink") = nb::none(),
        nb::arg("scale") = nb::none(),
        nb::arg("sliding_window_size") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("program_config") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none(),
        // Read the K/V cache through a different (block_size, num_kv_heads, head_dim) view
        // than its declared shape; needed for vLLM's shared kv-cache groups. Same type as
        // chunked prefill SDPA. See ttnn.PagedCacheGeometryOverride.
        nb::arg("paged_cache_geometry") = nb::none(),
        // cache_position_modulo (in tokens) treats the cache as a circular buffer:
        // every page_table lookup uses cur_pos % cache_position_modulo. Required when
        // the cache is sized for sliding-window-only allocation (vLLM
        // SlidingWindowSpec); without it, positions past the bounded capacity collapse
        // onto physical block 0 and silently corrupt the cache. Must be a multiple of
        // (effective) block_size and >= sliding_window_size. Paged-mode only.
        nb::arg("cache_position_modulo") = nb::none(),
        // spec_multi_pos_tiles = Tg (0 = off) folds Tg speculative-decode candidates that
        // share one KV cache onto a single batch row, so that row's KV is read from DRAM
        // once instead of Tg times. Q is [1, B, Tg*32, DH] (batch b's row-tile j is
        // candidate b*Tg + j, its valid q-heads in rows j*32..), page_table has B rows, and
        // cur_pos_tensor holds B*Tg positions, ascending within each group of Tg; candidate
        // b*Tg+j attends to [0, cur_pos[b*Tg+j]] inclusive. Output is [1, B, Tg*32, DH] —
        // byte-identical to the legacy B*Tg-row output [1, B*Tg, 32, DH]. Requires causal +
        // paged + num_kv_heads==1, unsharded bf16 TILE Q, no sliding window, no MLA.
        nb::arg("spec_multi_pos_tiles") = 0u,
        // spec_pack_heads = NH (0 = off; needs spec_multi_pos_tiles = Tg): pack each group's
        // Tg candidates x NH valid q rows into ONE q tile (candidate j on rows [j*S, j*S+NH),
        // S = NH rounded up to even), so each KV chunk runs one q row-tile instead of Tg, with a
        // per-row causal mask. Same KV chunking, core split and reduction order as the unpacked
        // call, so rows [0, NH) of every output row-tile are bit-identical to it; the padding
        // rows NH..31 are not written. Needs Tg * S <= 32 and an interleaved output.
        nb::arg("spec_pack_heads") = 0u);

    const auto* const with_stats_doc =
        R"doc(
        paged_scaled_dot_product_attention_decode plus the softmax statistics needed to merge
        partial attentions computed over disjoint key sets. Same arguments as
        ``ttnn.transformer.paged_scaled_dot_product_attention_decode``; the output tensor is
        bit-identical to that op's output for the same inputs.

        Returns:
            tuple[ttnn.Tensor, ttnn.Tensor]: ``(output, stats)``.

            ``stats`` is BFLOAT16, TILE layout, DRAM interleaved, logical shape ``[1, b, nh, 64]``
            (padded ``[1, b, pnh, 64]``). For batch row ``b`` and q head ``h``:

            - ``stats[0, b, h, 0]``  = ``M`` = max_j s_j, the row max of the RAW (unscaled) logits
              ``s_j = q . k_j`` as the kernel keeps it;
            - ``stats[0, b, h, 32]`` = ``L`` = sum_j exp(scale * (s_j - M)).

            Both are the final values after the cross-core reduction, before normalisation and
            EXCLUDING the attention sink (when one is given). ``LSE = scale * M + ln(L)``. Only
            columns 0 and 32 are meaningful; rows of skipped users (cur_pos == -1) and padded
            head rows are not written. Merging two calls A, B over disjoint keys:
            ``lse = logaddexp(lse_A, lse_B)``, ``out = exp(lse_A - lse) * out_A + exp(lse_B - lse) * out_B``.

            Supported: interleaved (non-sharded) output, TILE Q, no MLA, no spec_multi_pos_tiles.
        )doc";

    ttnn::bind_function<"paged_scaled_dot_product_attention_decode_with_stats", "ttnn.transformer.">(
        mod,
        with_stats_doc,
        &ttnn::transformer::paged_scaled_dot_product_attention_decode_with_stats,
        nb::arg("input_tensor_q").noconvert(),
        nb::arg("input_tensor_k").noconvert(),
        nb::arg("input_tensor_v").noconvert(),
        nb::arg("page_table_tensor").noconvert(),
        nb::kw_only(),
        nb::arg("is_causal") = true,
        nb::arg("attn_mask") = nb::none(),
        nb::arg("cur_pos_tensor") = nb::none(),
        nb::arg("attention_sink") = nb::none(),
        nb::arg("scale") = nb::none(),
        nb::arg("sliding_window_size") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("program_config") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("paged_cache_geometry") = nb::none(),
        nb::arg("cache_position_modulo") = nb::none(),
        nb::arg("spec_multi_pos_tiles") = 0u);

    ttnn::bind_function<"flash_multi_latent_attention_decode", "ttnn.transformer.">(
        mod,
        doc,
        &ttnn::transformer::flash_multi_latent_attention_decode,
        nb::arg("input_tensor_q").noconvert(),
        nb::arg("input_tensor_k").noconvert(),
        nb::arg("input_tensor_v") = nb::none(),
        nb::arg("head_dim_v").noconvert(),
        nb::kw_only(),
        nb::arg("is_causal").noconvert() = true,
        nb::arg("attn_mask") = nb::none(),
        nb::arg("cur_pos") = nb::cast(std::vector<uint32_t>()),
        nb::arg("cur_pos_tensor") = nb::none(),
        nb::arg("attention_sink") = nb::none(),
        nb::arg("scale") = nb::none(),
        nb::arg("sliding_window_size") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("program_config") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none());

    ttnn::bind_function<"paged_flash_multi_latent_attention_decode", "ttnn.transformer.">(
        mod,
        doc,
        &ttnn::transformer::paged_flash_multi_latent_attention_decode,
        nb::arg("input_tensor_q").noconvert(),
        nb::arg("input_tensor_k").noconvert(),
        nb::arg("input_tensor_v") = nb::none(),
        nb::arg("head_dim_v").noconvert(),
        nb::arg("page_table_tensor").noconvert(),
        nb::kw_only(),
        nb::arg("is_causal").noconvert() = true,
        nb::arg("attn_mask") = nb::none(),
        nb::arg("cur_pos_tensor") = nb::none(),
        nb::arg("attention_sink") = nb::none(),
        nb::arg("scale") = nb::none(),
        nb::arg("sliding_window_size") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("program_config") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none());
}
}  // namespace ttnn::operations::transformer

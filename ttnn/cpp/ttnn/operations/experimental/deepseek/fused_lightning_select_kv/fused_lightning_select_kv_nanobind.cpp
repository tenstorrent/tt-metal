// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "fused_lightning_select_kv_nanobind.hpp"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn/operations/experimental/deepseek/fused_lightning_select_kv/fused_lightning_select_kv.hpp"

namespace ttnn::operations::experimental::deepseek::fused_lightning_select_kv::detail {

void bind_fused_lightning_select_kv(nb::module_& mod) {
    ttnn::bind_function<"fused_lightning_select_kv", "ttnn.experimental.deepseek.">(
        mod,
        R"doc(
        Fused lightning indexer select for DeepSeek V4-Flash CSA.

        Scores the indexer key cache, keeps the top-k positions, and gathers those
        rows from the paged attention KV cache::

            scores[j][t] = sum_h ReLU(q_jh . key_cache[t]) * w_jh
            indices[j]   = topk_large_indices(scores[j], k, valid_length_tensor)
            out[j]       = kv_cache gathered at indices[j] through page_table_tensor

        One user (``B == 1``) and ``Sq`` in [1, 32] query rows, e.g. consecutive positions of
        a speculative-decode step. Each row has its own position and top-k, exactly as ``Sq``
        single-row calls would give, but the key cache is read and scored once for all rows,
        the rows' selects share every cross-core round, and a ``kv_cache`` row selected by
        several rows is read once.

        ``query`` ``[num_cores, Sq * Hi, 1, D]`` and ``head_weights`` ``[num_cores, 1, Sq, Hi]``
        are ROW_MAJOR HEIGHT_SHARDED in L1 with one full replica per core (shards
        ``[Sq * Hi, D]``, row j's heads at shard rows ``[j * Hi, (j + 1) * Hi)``, and
        ``[Sq, Hi]``), the ``matmul_decode`` rm_hs layout; the op runs on their shared shard
        grid. ``key_cache`` is ``[1, 1, T, D]``. ``kv_cache`` is a block pool
        ``[num_blocks, Hkv, block_size, Dh]`` read through ``page_table_tensor``
        ``[1, max_blocks_per_user]`` INT32, the same layout
        ``paged_scaled_dot_product_attention_decode`` takes. ``cur_pos_tensor`` ``[Sq]``
        INT32 holds each row's current (inclusive) position; keys past it are never selected
        for that row. The result is ``[Sq, Hkv, k, Dh]`` with the dtype and layout of
        ``kv_cache``, so each row can be passed as K and V to SDPA when K == V. Rows are in
        ascending key order, not score order (SDPA does not depend on key order).

        Args:
            query (ttnn.Tensor): indexer query, ``[num_cores, Sq * Hi, 1, D]`` ROW_MAJOR
                HEIGHT_SHARDED in L1, one full ``[Sq * Hi, D]`` replica per core. The op runs
                on the query's shard grid.
            key_cache (ttnn.Tensor): indexer key cache, ``[1, 1, T, D]``.
            head_weights (ttnn.Tensor): folded head scales, ``[num_cores, 1, Sq, Hi]``
                ROW_MAJOR HEIGHT_SHARDED in L1 on the query's shard grid, one full
                ``[Sq, Hi]`` replica per core. Its ``Sq`` sets the number of query rows.
            kv_cache (ttnn.Tensor): paged attention KV pool, ``[num_blocks, Hkv, block_size, Dh]``.
            page_table_tensor (ttnn.Tensor): block ids, ``[1, max_blocks_per_user]`` INT32.
            cur_pos_tensor (ttnn.Tensor): current position of each query row, ``[Sq]`` INT32.
            k (int): number of selected rows per query row.

        Keyword Args:
            valid_length_tensor (Optional[ttnn.Tensor]): 1-element uint32 tensor.
                Score columns at or past this length are not selectable.
            memory_config (Optional[ttnn.MemoryConfig]): memory config of the gathered
                rows. Must be interleaved; defaults to interleaved L1.
            compute_kernel_config (Optional[ttnn.DeviceComputeKernelConfig]): score
                compute settings. Defaults to HiFi4 / fp32 dest acc.
            output_tensor (Optional[ttnn.Tensor]): preallocated kv output
                ``[1, Hkv, rows, Dh]``, row-major interleaved, same dtype as ``kv_cache``.
                Only query row j's rows ``[output_row_offset + j * output_row_stride, ... + k)``
                are written. ``memory_config`` is ignored when it is given.
            output_row_offset (int): output row that query row 0's first selected row is written
                to, e.g. ``sliding_window`` to keep the ring rows in front. Requires ``output_tensor``.
            output_row_stride (Optional[int]): output rows between consecutive query rows'
                selections, default ``k``; at least ``k`` when ``Sq`` > 1.
            new_kv_row (Optional[ttnn.Tensor]): ``[1, 1, n, Dh]`` row-major rows (1 <= n <= 32)
                written into ``kv_cache`` at logical rows ``new_kv_row_index`` (through the page
                table) before the gather, so this step's closing entries are selectable.
            new_kv_row_index (Optional[ttnn.Tensor]): ``[n]`` INT32 logical rows of
                ``new_kv_row``. Given together with it.
            num_keys_tensor (Optional[ttnn.Tensor]): ``[Sq]`` INT32 number of selectable keys of
                each query row, replacing ``(cur_pos + 1) // 4``. A candidate-pool consumer passes
                the source's ``pool_count``.
            candidate_topk_blocks (int): candidate source mode when > 0 (with
                ``candidate_block_size``): besides its own top-k, the op scores each block of
                ``candidate_block_size`` keys by its best key and keeps the
                ``candidate_topk_blocks`` best blocks, always including the newest key's block.
            candidate_block_size (int): keys per candidate block. Divides 32 and the page block size.
                With Sq query rows every row keeps its own blocks (its own newest block pinned).
            candidate_blocks_output (Optional[ttnn.Tensor]): preallocated ``[Sq, candidate_topk_blocks]``
                INT32 row-major interleaved candidate block output, row j's blocks in row j.
            pool_count_output (Optional[ttnn.Tensor]): preallocated ``[Sq]`` INT32 row-major
                interleaved pool count output, one count per query row.
            num_parts (int): key split across devices when > 1. The page blocks holding the
                selectable keys split into ``num_parts`` contiguous ranges; this device scores range
                ``part_index_tensor[0]`` and returns its local top-k candidates instead of gathering
                rows. ``ttnn.all_gather`` of the candidates followed by ``merge_select_kv`` gives the
                rows the unsplit op would gather. In candidate source mode the candidates also carry
                this part's best blocks, and ``merge_select_kv`` writes the candidate blocks and pool
                count (so ``candidate_blocks_output`` / ``pool_count_output`` are not given here).
            part_index_tensor (Optional[ttnn.Tensor]): ``[1]`` INT32 part this device scores, e.g.
                a ``[num_parts]`` tensor sharded over the mesh. Given exactly when ``num_parts`` > 1.
            row_table (Optional[ttnn.Tensor]): ``[1, max_blocks_per_user * block_size]`` INT32
                ``kv_cache`` row of each key, replacing the page-table mapping for the gather. A
                candidate-pool consumer passes ``build_candidate_pool``'s rows and the source's
                ``kv_cache``. ``new_kv_row_index`` is then a ``kv_cache`` row, since
                ``page_table_tensor`` maps the pool.
            page_table_row_tensor (Optional[ttnn.Tensor]): ``[1]`` INT32 session row, read on
                device. Without ``row_table`` the page table may be
                ``[num_sessions, max_blocks_per_user]`` and this row of it is used; with
                ``row_table`` it selects the ``kv_page_table`` row.
            kv_page_table (Optional[ttnn.Tensor]): ``[num_sessions, max_blocks]`` INT32
                ``kv_cache`` page table. With ``row_table`` and ``new_kv_row``,
                ``new_kv_row_index`` is then a logical row mapped through it.
            row_mask_table (Optional[ttnn.Tensor]): ``[1, n]`` INT32, with ``row_table``: bit j of entry
                i says whether query row j may select keys ``[i * g, (i + 1) * g)``, ``g = max_keys / n``
                (``build_candidate_pool``'s ``pool_masks`` of a pool several rows share). A row's other
                keys are not selectable (their scores read as 0xFFFFFFFF bits).

            indexer_qkv_row, indexer_wq_b, indexer_k_norm, indexer_cos, indexer_sin, indexer_trans
                (Optional[ttnn.Tensor]): the fused DSA indexer (Wormhole, one query row, the plain select),
                given together. The op then first computes this step's indexer query, head weights and key
                and writes them into ``query`` (every core's replica), ``head_weights`` and row ``cur_pos[0]``
                of ``key_cache``: with ``q_a = qkv_row[:q_lora]``, ``k = qkv_row[key_col : key_col + D]`` and
                the ``Hi`` head weights after it,
                ``query = RoPE(rsqrt(mean(q_a^2) + q_eps) * (q_a @ wq_b))`` (RoPE on each head's leading
                ``rope`` columns) and ``key = RoPE(LayerNorm(k, k_eps) * weight + bias)``.
                ``qkv_row`` is ``[1, 1, 32, W]`` TILE (row 0) or ``[1, 1, 1, W]`` ROW_MAJOR bf16, ``wq_b``
                ``[q_lora, Hi * D]`` TILE (q_a_layernorm's weight folded in), ``k_norm`` ``[32, 2D]`` TILE with
                row 0 ``[weight | bias]``, ``cos`` / ``sin`` ``[32, rope]`` TILE (row 0) and ``trans`` the
                ``[32, 32]`` interleaved-pair rotation.
            indexer_q_lora_rank, indexer_key_col, indexer_rope_dim (int), indexer_q_eps, indexer_k_eps (float):
                the fused indexer's sizes and epsilons.
            picks_output (Optional[ttnn.Tensor]): ``[num_cores, 1, Sq, 4 + k]`` UINT32 ROW_MAJOR HEIGHT_SHARDED L1
                tensor on the query's grid, filled on every core with each query row's
                {keys selected, 3 unused words, the keys in ascending order}: ``gather_picked_kv_rows``'s ``picks``.

        Returns:
            List[ttnn.Tensor]: ``[kv_rows, scores]``, plus ``[candidate_blocks, pool_count]`` in
            candidate source mode with ``num_parts`` == 1. With ``num_parts`` > 1, ``kv_rows`` is
            instead the candidates ``[1, 1, Sq, 2k + 16 + 2 * candidate_topk_blocks]`` INT32, one page per
            query row: the
            selected keys' ``kv_cache`` rows in key order, their order keys, 16 header words
            {keys selected, blocks selected, selectable keys, 0...}, then in candidate source mode
            the selected blocks in ascending order and their order keys. Otherwise ``kv_rows`` is
            ``[Sq, Hkv, k, Dh]`` (or
            ``output_tensor`` when given);
            ``scores`` is the fp32 ROW_MAJOR index score ``[1, 1, Sq, max_blocks_per_user * block_size]``,
            row j valid for its first ``(cur_pos[j] + 1) // 4`` keys. ``candidate_blocks`` row j holds row j's
            kept blocks in ascending order (the first ``min(candidate_topk_blocks, number of blocks)`` entries,
            zero after them) and ``pool_count[j]`` the keys they hold.
        )doc",
        &ttnn::experimental::deepseek::fused_lightning_select_kv,
        nb::arg("query"),
        nb::arg("key_cache"),
        nb::arg("head_weights"),
        nb::arg("kv_cache"),
        nb::arg("page_table_tensor"),
        nb::arg("cur_pos_tensor"),
        nb::arg("k"),
        nb::kw_only(),
        nb::arg("valid_length_tensor") = std::nullopt,
        nb::arg("memory_config") = std::nullopt,
        nb::arg("compute_kernel_config") = std::nullopt,
        nb::arg("output_tensor") = std::nullopt,
        nb::arg("output_row_offset") = 0,
        nb::arg("output_row_stride") = std::nullopt,
        nb::arg("new_kv_row") = std::nullopt,
        nb::arg("new_kv_row_index") = std::nullopt,
        nb::arg("num_keys_tensor") = std::nullopt,
        nb::arg("candidate_topk_blocks") = 0,
        nb::arg("candidate_block_size") = 0,
        nb::arg("candidate_blocks_output") = std::nullopt,
        nb::arg("pool_count_output") = std::nullopt,
        nb::arg("num_parts") = 1,
        nb::arg("part_index_tensor") = std::nullopt,
        nb::arg("row_table") = std::nullopt,
        nb::arg("page_table_row_tensor") = std::nullopt,
        nb::arg("kv_page_table") = std::nullopt,
        nb::arg("row_mask_table") = std::nullopt,
        nb::arg("indexer_qkv_row") = std::nullopt,
        nb::arg("indexer_wq_b") = std::nullopt,
        nb::arg("indexer_k_norm") = std::nullopt,
        nb::arg("indexer_cos") = std::nullopt,
        nb::arg("indexer_sin") = std::nullopt,
        nb::arg("indexer_trans") = std::nullopt,
        nb::arg("indexer_q_lora_rank") = 0,
        nb::arg("indexer_key_col") = 0,
        nb::arg("indexer_rope_dim") = 0,
        nb::arg("indexer_q_eps") = 1e-6F,
        nb::arg("indexer_k_eps") = 1e-6F,
        nb::arg("picks_output") = std::nullopt);

    ttnn::bind_function<"gather_picked_kv_rows", "ttnn.experimental.deepseek.">(
        mod,
        R"doc(
        Gathers the rows a ``fused_lightning_select_kv`` call picked (its ``picks_output``) from another cache with
        the same logical rows: a layer that reuses an earlier layer's selection, without scoring or selecting again.

        Query row j's picks go, in ascending key order, to rows ``[output_row_offset + j * output_row_stride, ...)``
        of ``output_tensor``, exactly where the select would put them. The picks are split evenly over the picks'
        cores, and a row picked by several query rows is read once.

        Args:
            picks (ttnn.Tensor): ``[num_cores, 1, Sq, 4 + k]`` UINT32 ROW_MAJOR HEIGHT_SHARDED in L1.
            kv_cache (ttnn.Tensor): ``[num_blocks, 1, block_size, Dh]`` ROW_MAJOR interleaved.
            page_table_tensor (ttnn.Tensor): ``[1, max_blocks]`` INT32 ROW_MAJOR interleaved.
            output_tensor (ttnn.Tensor): ``[1, 1, rows, Dh]`` ROW_MAJOR interleaved, the cache's dtype.

        Keyword Args:
            output_row_offset (int): output row of query row 0's first pick.
            output_row_stride (Optional[int]): output rows between consecutive query rows' picks, default ``k``.

        Returns:
            ttnn.Tensor: ``output_tensor``.
        )doc",
        &ttnn::experimental::deepseek::gather_picked_kv_rows,
        nb::arg("picks"),
        nb::arg("kv_cache"),
        nb::arg("page_table_tensor"),
        nb::arg("output_tensor"),
        nb::kw_only(),
        nb::arg("output_row_offset") = 0,
        nb::arg("output_row_stride") = std::nullopt);
}

}  // namespace ttnn::operations::experimental::deepseek::fused_lightning_select_kv::detail

namespace ttnn::operations::experimental::deepseek::detail {

void bind_fused_lightning_select_kv(::nanobind::module_& mod) {
    fused_lightning_select_kv::detail::bind_fused_lightning_select_kv(mod);
}

}  // namespace ttnn::operations::experimental::deepseek::detail

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <vector>

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::experimental::deepseek {

// Fused lightning indexer select for DeepSeek V4-Flash CSA decode.
//
// Replaces ``indexer_score_dsa`` + ``topk_large_indices`` plus the gather that
// ``sparse_sdpa`` does from the index list, and returns the selected attention
// KV rows so a dense SDPA can consume them directly (K == V).
//
//     scores[j][t] = sum_h ReLU(q_jh . key_cache[t]) * w_jh
//     indices[j]   = topk_large_indices(scores[j], k, valid_length_tensor)
//     out[j]       = kv_cache gathered at indices[j] through page_table   [Sq, Hkv, k, Dh]
//
// One user (B == 1) and Sq in [1, 32] query rows, e.g. the tokens at consecutive positions of a
// speculative-decode step. Each row j has its own position and selects its own top-k, exactly as
// Sq single-row calls would, but the key cache is read and scored once for all rows, the rows'
// top-k selects share every cross-core round, and a kv_cache row selected by several rows is read
// once.
//
// ``query`` ``[num_cores, Sq * Hi, 1, D]`` and ``head_weights`` ``[num_cores, 1, Sq, Hi]``
// are ROW_MAJOR HEIGHT_SHARDED in L1 with one full replica per core (shards
// ``[Sq * Hi, D]``, row j's heads at shard rows ``[j * Hi, (j + 1) * Hi)``, and ``[Sq, Hi]``),
// the ``matmul_decode`` rm_hs layout. The op runs on their shared shard grid. ``key_cache`` is
// the indexer key cache ``[1, 1, T, D]``.
//
// ``kv_cache`` is a paged block pool ``[num_blocks, Hkv, block_size, Dh]``, read
// through ``page_table_tensor`` ``[1, max_blocks_per_user]`` INT32, the same
// layout ``paged_scaled_dot_product_attention_decode`` takes. ``cur_pos_tensor``
// ``[Sq]`` INT32 holds each row's current (inclusive) position on that axis; keys past a
// row's position are never selected for it.
//
// The output keeps ``kv_cache``'s dtype and layout; its shape is ``[Sq, Hkv, k, Dh]``.
//
// Args:
//   query:             indexer query, ``[num_cores, Sq * Hi, 1, D]`` replicated rm_hs.
//   key_cache:         indexer key cache, ``[1, 1, T, D]``.
//   head_weights:      folded head scales, ``[num_cores, 1, Sq, Hi]`` replicated rm_hs.
//   kv_cache:          paged attention KV pool, ``[num_blocks, Hkv, block_size, Dh]``.
//   page_table_tensor: block ids, ``[1, max_blocks_per_user]`` INT32.
//   cur_pos_tensor:    current position of each query row, ``[Sq]`` INT32.
//   k:                 number of selected rows per query row.
//
// Keyword Args:
//   valid_length_tensor: optional 1-element uint32 tensor. Score columns at or
//                    past this length are not selectable, matching ``topk_large_indices``.
//   memory_config: output memory config. Defaults to interleaved DRAM.
//   compute_kernel_config: compute settings for the score. Defaults to HiFi4
//                    with fp32 destination accumulation.
//   output_tensor:   optional preallocated kv output ``[1, Hkv, rows, Dh]``, row-major
//                    interleaved, same dtype as ``kv_cache`` (e.g. a CSA layer's combined
//                    sliding-ring + compressed buffer). Rows outside the selected range are
//                    left untouched. ``memory_config`` is ignored when it is given.
//   output_row_offset: output row that query row 0's first selected row is written to, e.g.
//                    ``sliding_window`` to skip the ring. Needs ``output_tensor``.
//   output_row_stride: output rows between consecutive query rows' selections (default ``k``);
//                    query row j writes rows ``[output_row_offset + j * output_row_stride, ... + k)``,
//                    which must fit in ``output_tensor``. At least ``k`` when Sq > 1.
//   new_kv_row:      optional ``[1, 1, n, Dh]`` row-major rows (1 <= n <= 32), same dtype as
//                    ``kv_cache``, written into ``kv_cache`` at logical rows ``new_kv_row_index``
//                    (through ``page_table_tensor``) before any row is gathered, so keys closing at
//                    this step can be selected in the same call.
//   new_kv_row_index: ``[n]`` INT32 logical rows of ``new_kv_row``. Given together with it.
//   num_keys_tensor: optional ``[Sq]`` INT32 number of selectable keys of each query row, replacing
//                    ``(cur_pos + 1) / 4``. A candidate-pool consumer passes the source's pool count.
//   candidate_topk_blocks, candidate_block_size: candidate source mode when both are > 0 (per query row). Besides
//                    its own top-k, the op scores each block of ``candidate_block_size`` keys by its
//                    best key and keeps the ``candidate_topk_blocks`` best blocks, always including
//                    the block of the newest key.
//   candidate_blocks_output, pool_count_output: optional preallocated candidate source outputs.
//   row_mask_table:  optional ``[1, n]`` INT32 with ``row_table``: bit j of entry i lets query row j select
//                    keys ``[i * max_keys / n, (i + 1) * max_keys / n)``; a pool several rows share.
//   num_parts:       key split across devices when > 1. The page blocks holding the selectable keys
//                    split into ``num_parts`` contiguous ranges; this device scores range
//                    ``part_index_tensor[0]`` and returns its local top-k as candidates instead of
//                    gathering rows. Gathering every device's candidates and passing them to
//                    ``merge_select_kv`` gives the rows the unsplit op would gather. In candidate
//                    source mode the candidates also carry this part's best candidate blocks, and
//                    ``merge_select_kv`` writes the candidate blocks and pool count instead.
//   part_index_tensor: ``[1]`` INT32 part this device scores. Given exactly when ``num_parts`` > 1.
//   row_table:       optional ``[1, max_blocks_per_user * block_size]`` INT32 ``kv_cache`` row of each
//                    key, replacing the page-table mapping for the gather. A candidate-pool consumer
//                    passes the pool's rows so it gathers straight from the source's ``kv_cache``.
//                    ``new_kv_row_index`` is then a ``kv_cache`` row, since ``page_table_tensor``
//                    maps the pool.
//   page_table_row_tensor: optional ``[1]`` INT32 session row. Without ``row_table`` the page table
//                    may then be ``[num_sessions, max_blocks_per_user]`` and this row is read; with
//                    ``row_table`` it selects the ``kv_page_table`` row. Read on device, so one traced
//                    call serves whichever session the tensor names.
//   max_selectable_keys: the most selectable keys any call of the program sees (0: the page table's whole width);
//                    sizes the per-core score and candidate buffers, which otherwise cover every key the table
//                    addresses. A larger num_keys than the bound overruns them.
//   query_row_tensor: optional ``[1]`` INT32, a row split (one query row per device, e.g. a batch step's
//                    rows over the TP ranks): ``query`` / ``head_weights`` hold Sq rows (Sq sessions' rows),
//                    this device selects only row ``query_row_tensor[0]``. ``cur_pos_tensor``,
//                    ``num_keys_tensor`` and ``page_table_row_tensor`` hold Sq entries (row r's at r) or one
//                    (this device's own). The op returns that row's candidates page ``[1, 1, 1, 2k + 16]``,
//                    the num_parts > 1 page over the whole key range; gathering every device's page and
//                    ``merge_select_kv`` with ``num_queries`` = Sq gives every device every row's rows. In
//                    candidate source mode the row's candidate blocks and pool count are written here, to
//                    ``candidate_blocks_output`` / ``pool_count_output`` (``[1, candidate_topk_blocks]`` /
//                    ``[1]``). Not with ``num_parts`` > 1, ``output_tensor``, ``new_kv_row``,
//                    ``row_mask_table`` or ``valid_length_tensor``.
//   kv_page_table:   optional ``[num_sessions, max_blocks]`` INT32 ``kv_cache`` page table. With
//                    ``row_table`` and ``new_kv_row``, ``new_kv_row_index`` is a logical row mapped
//                    through its ``page_table_row_tensor`` row instead of a ``kv_cache`` row.
//
// Returns: ``[kv_rows, scores]``, plus ``[candidate_blocks, pool_count]`` in candidate source mode
// with ``num_parts`` == 1.
//   kv_rows: selected KV rows, ``[Sq, Hkv, k, Dh]``, same dtype and layout as ``kv_cache``,
//            or ``output_tensor`` when given. With ``num_parts`` > 1, the candidates instead, one page per
//            query row: ``[1, 1, Sq, 2k + 16 + 2 * candidate_topk_blocks]`` INT32, the selected keys'
//            ``kv_cache`` rows in key order, then their order keys (fp32 score bits mapped so
//            unsigned order is score order), then 16 header words {keys selected, blocks selected,
//            selectable keys, 0...}; in candidate source mode then the selected blocks in ascending
//            order and their order keys (the newest block's is 0xFFFFFFFF). Unused entries are zero.
//   scores:  index scores, ``[1, 1, Sq, max_blocks_per_user * block_size]`` fp32 ROW_MAJOR, one row
//            per query row. Every row's first ``div_up(max_j (cur_pos[j] + 1) / 4, block_size) *
//            block_size`` entries are written; row j's are valid for its first ``(cur_pos[j] + 1) / 4``.
//   candidate_blocks: ``[Sq, candidate_topk_blocks]`` INT32, row j's kept blocks in ascending order in
//            the first ``min(candidate_topk_blocks, number of blocks)`` entries, zero after them.
//   pool_count: ``[Sq]`` INT32, the keys row j's kept blocks hold (its newest block may be partial).
std::vector<Tensor> fused_lightning_select_kv(
    const Tensor& query,
    const Tensor& key_cache,
    const Tensor& head_weights,
    const Tensor& kv_cache,
    const Tensor& page_table_tensor,
    const Tensor& cur_pos_tensor,
    uint32_t k,
    const std::optional<Tensor>& valid_length_tensor = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    std::optional<const DeviceComputeKernelConfig> compute_kernel_config = std::nullopt,
    const std::optional<Tensor>& output_tensor = std::nullopt,
    uint32_t output_row_offset = 0,
    std::optional<uint32_t> output_row_stride = std::nullopt,
    const std::optional<Tensor>& new_kv_row = std::nullopt,
    const std::optional<Tensor>& new_kv_row_index = std::nullopt,
    const std::optional<Tensor>& num_keys_tensor = std::nullopt,
    uint32_t candidate_topk_blocks = 0,
    uint32_t candidate_block_size = 0,
    const std::optional<Tensor>& candidate_blocks_output = std::nullopt,
    const std::optional<Tensor>& pool_count_output = std::nullopt,
    uint32_t num_parts = 1,
    const std::optional<Tensor>& part_index_tensor = std::nullopt,
    const std::optional<Tensor>& row_table = std::nullopt,
    const std::optional<Tensor>& page_table_row_tensor = std::nullopt,
    const std::optional<Tensor>& kv_page_table = std::nullopt,
    const std::optional<Tensor>& row_mask_table = std::nullopt,
    const std::optional<Tensor>& query_row_tensor = std::nullopt,
    uint32_t max_selectable_keys = 0);

}  // namespace ttnn::experimental::deepseek

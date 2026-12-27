# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Qwen Sparse Attention for Qwen3.8-Flash-Next at TP=4 or TP=8 (``tp.TP_SIZE``, from ``MESH_DEVICE``).

24 query heads are sharded across the devices; the two K/V heads are group-replicated (``KV_GROUP`` consecutive
copies each, then sharded: ``[kv0, kv0, kv1, kv1]`` at TP=4); the four 128-wide index queries are sharded one per
index-head device, scored with :func:`ttnn.experimental.indexer_score_dsa` and summed over TP. Four-token compressed
blocks expand back to token indices with the incomplete causal tail appended unscored, and ``sparse_sdpa`` reads
``q=[zeros(256)|Q(256)]`` against ``kv=[V(256)|K(256)]``. ``sparse_sdpa`` needs a row-major cache, so tokens go
through a 32-token staging tile written with ``update_padded_kv_cache``. The decode, the MTP verify rows and the
lanes (batched decode) share the one-row machinery; the KV and the index caches are either per-lane flat caches or
shared vLLM page pools addressed through block tables (:class:`Qwen38LanePaging`). States are metadata views over
shared append-only caches: bytes past ``next_position`` / ``compressed_blocks`` are ignored and overwritten on
replay, so old views stay valid for rollback; callers that retain an input state must pass ``retain_input_state``.
"""

from __future__ import annotations

import functools
import math
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen36.tt.attention.rope_tp import apply_partial_rope_prefill
from models.demos.blackhole.qwen38_flash_next.checkpoint import INDEX_SHA256, Qwen38Checkpoint
from models.demos.blackhole.qwen38_flash_next.config import Qwen38Placement
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import (
    CHUNK_ROW_COUNTS,
    CHUNK_ROWS,
    LONG_CHUNK_ROWS,
    MAX_LANES,
    MESH_SHAPE,
    POSITION_INDEX_ROW_SHAPE,
    TP_SIZE,
    Qwen38MeshContract,
    TensorPlacement,
    chunk_row_tiles,
    is_slab_rows,
    replicate_tensor_2d_mesh_mapper,
    require_lane_count,
    same_buffer,
    slab_l1_memory_config,
    tensor_metadata,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import (
    dense_dtype_tag,
    dense_math_fidelity_name,
    dense_weight_name,
    dram_sharded_matmul_configs,
    dram_sharded_row_tiles,
    dram_sharded_weight_memory_config,
    prefill_matmul_program_config,
    qsa_out_pipeline,
    qsa_proj_readers,
    validate_decode_dram_workers,
    validate_dram_sharded_weight,
    weight_layout_tag,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import mm_stream as fused_mm_stream
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import slab_qsa
from models.demos.blackhole.qwen38_flash_next.ttnn.prefill_dense import Qwen38TTNNPrefillDense, slab_working_set_bytes

# The slab scores and selects its blocks in row blocks of this many query rows: the score all-reduce's [4, rows,
# blocks] transient stays at 32 MB per block at 32k (256 MB at 256k) instead of four times that.
SLAB_SCORE_BLOCK_ROWS = 512
TP_AXIS = 1
STAGING_AXIS = 0  # the admitted mesh is 1x4, so this axis has extent one

HIDDEN_SIZE = 2560
QUERY_HEADS = 24
QUERY_HEADS_PER_DEVICE = QUERY_HEADS // TP_SIZE
KV_HEADS = 2
EXPANDED_KV_HEADS = TP_SIZE
KV_GROUP = TP_SIZE // KV_HEADS
HEAD_DIM = 256
ROPE_DIM = 64
QUERY_WIDTH = QUERY_HEADS * HEAD_DIM
LOCAL_QUERY_WIDTH = QUERY_WIDTH // TP_SIZE

INDEX_QUERY_HEADS = 4
INDEX_QUERY_HEADS_PER_DEVICE = 1
INDEX_HEAD_STRIDE = TP_SIZE // INDEX_QUERY_HEADS
INDEX_KV_HEADS = 1
INDEX_HEAD_DIM = 128
COMPRESS_RATIO = 4
# The step of a lane verify's narrower scored context (a context-width set): 8192 compressed blocks, one top-k segment
LANE_CONTEXT_STEP = 32768
TOKEN_BUDGET = 2048
BLOCK_TOPK = TOKEN_BUDGET // COMPRESS_RATIO
# topk_large_indices' fused K' 512 body takes rows of at most 32 chunks of 512; a wider row takes Classic.
TOPK_FUSED_MAX_BLOCKS = 32 * 512

# QWEN38_QSA_TAILS_ONE=0: the decode row's index and main tails stay two programs (qsa_block.index_tail, main_tail)
TAILS_ONE_ENV = "QWEN38_QSA_TAILS_ONE"
# The served fused decode path runs one token's five K = 2560 projections as one DRAM-sharded linear against a merged
# weight: device d's columns are [index_q_d | index_k | qg_d | k_pair_d | v_pair_d] (index_k is the same on every
# device), and the fused tails read their windows of the one L1 output shard by first tile.  The five separate
# weights stay for the composed chain and the prefill chunk path.
PROJECTION_COLUMNS = (
    ("index_q", INDEX_QUERY_HEADS_PER_DEVICE * INDEX_HEAD_DIM),
    ("index_k", INDEX_HEAD_DIM),
    ("qg", 2 * LOCAL_QUERY_WIDTH),
    ("k", HEAD_DIM),
    ("v", HEAD_DIM),
)
PROJECTIONS_WIDTH = sum(width for _, width in PROJECTION_COLUMNS)  # 3840
# K tiles per streamed block of the decode step's merged and output projections (decode_matmul in0_block_w; every
# value is bitwise). The merged projection keeps 5 (in the model 10 ran 42.2 vs 37.8 µs per call)
QSA_PROJ_K_BLOCK = int(os.environ.get("QWEN38_QSA_PROJ_K_BLOCK", "5"))
QSA_OUT_K_BLOCK = 6
PROJECTION_FIRST_TILE = {
    name: sum(width for _, width in PROJECTION_COLUMNS[:index]) // ttnn.TILE_SIZE
    for index, (name, _) in enumerate(PROJECTION_COLUMNS)
}  # index_q 0, index_k 4, qg 8, k 104, v 112

MAX_CONTEXT = 262144
MAX_COMPRESSED_BLOCKS = MAX_CONTEXT // COMPRESS_RATIO
# The fused block-score gather moves the score row as pages of this many bf16 columns (2 KB): ttnn.all_gather's
# kernel headers refuse a page of 65,536 bytes or more (the whole row is 65,536 bytes at a 131072-token context).
SCORE_GATHER_PAGE = 1024
SCORE_ROW_PAGE_LIMIT = 65536  # bytes: the largest all_gather page is one less
SCORE_ROW_PAGES_ENV = "QWEN38_QSA_SCORE_ROW_PAGES"  # 0: the decode step gathers its score row as 2 KB pages
CACHE_WRITE_ROWS = 32
QSA_CACHE_CAPACITY_ALIGNMENT = COMPRESS_RATIO * CACHE_WRITE_ROWS
MIN_QSA_CACHE_CAPACITY = max(QSA_CACHE_CAPACITY_ALIGNMENT, BLOCK_TOPK * COMPRESS_RATIO)
MAX_SPECULATIVE_STEPS = 4
MASKED_INDEX = 0xFFFFFFFF

# Regular QSA needs TOKEN_BUDGET plus at most COMPRESS_RATIO-1 tail tokens.
# Reusing a frozen MTP selection can extend that tail by four draft positions.
MAX_REUSE_TAIL = COMPRESS_RATIO - 1 + MAX_SPECULATIVE_STEPS
MAX_SELECTED_TOKENS = TOKEN_BUDGET + MAX_REUSE_TAIL
SPARSE_INDEX_CAPACITY = math.ceil(MAX_SELECTED_TOKENS / ttnn.TILE_SIZE) * ttnn.TILE_SIZE

# Position-generic decode derives every position-dependent quantity on device from a UINT32 position scalar, so one
# graph serves every position. The query is row 0 of its own tile and the fixed indexer window is the tile past the
# last resident block, so every resident column is unmasked for that row; blocks at or past the complete-block count
# are hidden by adding the most negative finite BF16 value to their scores.
INDEXER_MASK_VALUE = -3.3895313892515355e38
# The slab's score exchange at TP=8 (measured on the TP=8 reference: top-1 160/160 against HF) masks every device's
# local scores, sums them with a reduce-scatter over the block's rows (hop order, BF16), ranks each device's rows and
# all-gathers the block ids: a third of the score payload crosses the line. At TP=4 the slab keeps the all-reduce and
# the local device-order sum. -2^100 is exact in BF16, absorbs any score (|s| < 2^92 rounds away) and sums over the
# devices to a value below every visible score sum; TP INDEXER_MASK_VALUE terms would overflow.
SLAB_SCORES_RS_AG = TP_SIZE >= 8
SLAB_SCORES_RS_MASK_VALUE = -(2.0**100)
# What a hidden block's score gains in the slab's selection: added before the reduce-scatter's sum, or after the
# all-reduce's.
SLAB_SCORES_MASK_VALUE = SLAB_SCORES_RS_MASK_VALUE if SLAB_SCORES_RS_AG else INDEXER_MASK_VALUE
TOPK_BOUND_ENV = "QWEN38_QSA_TOPK_BOUND"  # 0: the decode step scores and ranks the whole allocated block row
# 0: the verify rows run the five separate projection linears (else the decode step's merged one, read by window)
VERIFY_MERGED_ENV = "QWEN38_QSA_VERIFY_MERGED"
# 0: the verify rows' sparse attention multiplies the sparse query's zero half too (else QK^T skips it)
VERIFY_QSKIP_ENV = "QWEN38_QSA_VERIFY_QSKIP"
# 0: the verify rows' masks and sparse rows by the op chain (else the lane rows of one fused position derive program)
VERIFY_LANE_DERIVE_ENV = "QWEN38_QSA_VERIFY_LANE_DERIVE"
# 0: the verify's block scores are gathered, merged and ranked on the whole 32-row tile (else on its R real rows only;
# the padding rows then take row R - 1's block ids)
VERIFY_REAL_ROWS_ENV = "QWEN38_QSA_VERIFY_REAL_ROWS"
# 0: sparse_sdpa attends all 32 rows of the verify tile (else the R real rows; the padding rows get zeros)
VERIFY_SDPA_REAL_ROWS_ENV = "QWEN38_QSA_VERIFY_SDPA_REAL_ROWS"
# sparse_sdpa's k_tilize_helpers on the verify rows (0: each real row's core gathers and tilizes its own K chunks;
# 1: an idle core per row does; 2 or 4: also that many cores per row, each for its share of the V columns; + 8: two
# idle cores per row gather alternate chunks; the same results)
VERIFY_SDPA_HELPERS_ENV = "QWEN38_QSA_VERIFY_SDPA_HELPERS"
# last: the padding rows of the real-rows block ids copy row R - 1's ids (else they are padded with zero rows)
VERIFY_PAD_IDS_ENV = "QWEN38_QSA_VERIFY_PAD_IDS"
# 0: the verify selection program builds all 32 rows of the sparse ids from padded block ids (else, when sparse_sdpa
# attends the R real rows only, it builds those R rows and leaves the others unwritten)
VERIFY_SELECTION_REAL_ROWS_ENV = "QWEN38_QSA_VERIFY_SELECTION_REAL_ROWS"
# 0: the verify's index query and pooled index keys take the partial RoPE as slice, rotary_embedding_hf, slice and concat
# (else one program rotating the first 64 columns of the normalized tile in place, qsa_block.rope64_inplace)
VERIFY_ROPE_INPLACE_ENV = "QWEN38_QSA_VERIFY_ROPE_INPLACE"
# 0: the verify's local block scores are sliced to the tile's 32 rows, then to the R real rows (else to the R rows at once)
VERIFY_SCORE_SLICE_ENV = "QWEN38_QSA_VERIFY_SCORE_SLICE"
# 0: the verify's pooled index keys land in the compressed cache by a one-hot pick, a move and paged_update_cache per
# block (else one data-movement program writes both rows, qsa_block.compressed_rows_write)
VERIFY_COMPRESSED_WRITE_ENV = "QWEN38_QSA_VERIFY_COMPRESSED_WRITE"
# 1: the verify's output partial is reduce-scattered by row_ccl's reduce-scatter of the R rows, summed in fp32 in rank
# order and rounded once (else as fp32 by ttnn: move, typecast, reduce_scatter, typecast)
VERIFY_ROW_RS_ENV = "QWEN38_QSA_VERIFY_ROW_RS"
# 0: the verify's index chain (window moves, norms, RoPEs, raw copy, pooling, compressed rows) as separate programs
# (else one program on a core pair, qsa_block.index_verify; needs the merged projection)
VERIFY_INDEX_PROGRAM_ENV = "QWEN38_QSA_VERIFY_INDEX_PROGRAM"
# 0: the verify inputs keep the chain KV write's staging inputs even when every consumer runs the fused rows form
VERIFY_LEAN_DERIVE_ENV = "QWEN38_QSA_VERIFY_LEAN_DERIVE"
LEAN_DERIVE_OMITS = ("kv_block_start_next", "kv_read_indices", "stage_keep", "stage_a_select", "stage_b_select")
# 0: the lean derive's KV block start, block indices and pool select by ttnn ops instead of one program (verify_scalars)
VERIFY_SCALARS_ENV = "QWEN38_QSA_VERIFY_SCALARS"
# 0: the verify rows score and rank the whole allocated block row (else only the last row's complete blocks, the bound
# verify_scalars derives)
VERIFY_BOUND_ENV = "QWEN38_QSA_VERIFY_BOUND"
# 0: the bounded verify score rows are sliced and all-gathered at the allocated width (else the indexer's rows go
# straight to a line gather of the pages under the bound, row_ccl.score_gather)
VERIFY_SCORE_GATHER_ENV = "QWEN38_QSA_VERIFY_SCORE_GATHER"
# 0: the lane verify runs the separate ttnn ops (else the fused lane programs, ttnn/fused/qsa_lanes)
LANES_ROWS_ENV = "QWEN38_QSA_LANES_ROWS"
KV_ROW_MASK = CACHE_WRITE_ROWS - 1
KV_BLOCK_START_MASK = 0xFFFFFFFF ^ KV_ROW_MASK
ALL_ONES_U32 = 0xFFFFFFFF


def _row_reduce_call(partial, *, cluster_axis, memory_config):
    """The fp32 output reduce-scatter: the row-packed ``fused.row_reduce`` program (one row) or the
    stock ``ttnn.reduce_scatter``."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused.row_reduce import row_reduce_or_reduce_scatter

    return row_reduce_or_reduce_scatter(partial, cluster_axis=cluster_axis, memory_config=memory_config)


def validate_qsa_cache_capacity(allocated_context: int) -> int:
    """Validate physical cache capacity without changing model semantics."""

    if isinstance(allocated_context, bool) or not isinstance(allocated_context, int):
        raise TypeError(f"QSA allocated context must be an integer, got {allocated_context!r}")
    if not MIN_QSA_CACHE_CAPACITY <= allocated_context <= MAX_CONTEXT:
        raise ValueError(
            f"QSA allocated context must be in [{MIN_QSA_CACHE_CAPACITY}, {MAX_CONTEXT}], " f"got {allocated_context}"
        )
    if allocated_context % QSA_CACHE_CAPACITY_ALIGNMENT:
        raise ValueError(
            f"QSA allocated context must be aligned to {QSA_CACHE_CAPACITY_ALIGNMENT} tokens, "
            f"got {allocated_context}"
        )
    return allocated_context


# Each expansion gather reads half the budget: the pinned runtime's ROW_MAJOR
# gather is exact only through its 1920-element single-core factory (the
# multi-core one past that width misplaces every slice not 64-byte aligned),
# and 4 KiB halves keep the joining concat on its aligned single-launch path.
EXPANSION_GATHER_WIDTH = TOKEN_BUDGET // 2


def qsa_row_constants() -> dict[str, torch.Tensor]:
    """Host values of the module's replicated UINT32 ROW_MAJOR rows, ``[1, 1, 1, width]`` int64.

    ``rep_index_lo`` / ``rep_index_hi`` gather each of the ``BLOCK_TOPK`` block starts four times (the two-gather form
    of a last-dim ``repeat_interleave``) and ``block_offsets`` adds the offset inside each block; ``sentinel_pad``
    completes the sparse row. The two step rows are twice ``SPARSE_INDEX_CAPACITY`` wide so one slice yields the mask
    row for any count. ``slot_zero`` is the metadata slot the generic body hands ``update_padded_kv_cache``.
    """

    ones = torch.full((SPARSE_INDEX_CAPACITY,), MASKED_INDEX)
    zeros = torch.zeros(SPARSE_INDEX_CAPACITY, dtype=torch.int64)
    rep_index = torch.arange(BLOCK_TOPK).repeat_interleave(COMPRESS_RATIO)
    rows = {
        "slot_zero": torch.zeros(1, dtype=torch.int64),
        "block_offsets": torch.arange(COMPRESS_RATIO).repeat(BLOCK_TOPK),
        "rep_index_lo": rep_index[:EXPANSION_GATHER_WIDTH],
        "rep_index_hi": rep_index[EXPANSION_GATHER_WIDTH:],
        "sentinel_pad": torch.full((SPARSE_INDEX_CAPACITY - TOKEN_BUDGET,), MASKED_INDEX),
        "arange_row": torch.arange(SPARSE_INDEX_CAPACITY),
        "keep_step": torch.cat([ones, zeros]),
        "sentinel_step": torch.cat([zeros, ones]),
    }
    return {name: values.to(torch.int64).reshape(1, 1, 1, -1) for name, values in rows.items()}


QSA_ROW_WIDTHS = {name: int(values.shape[-1]) for name, values in qsa_row_constants().items()}
# Eager per-token rows kept per mesh before the oldest is released.
SHARED_ROW_CACHE = 8
# Regime split: while the budget covers every complete block, scoring only orders the row, so the natural-order row
# could replace it. Off: the order changes the sparse_sdpa accumulation and the bf16 output moves past one ulp. The
# constructor's regime_split overrides the default per layer.
QSA_INDEXER_REGIME_SPLIT = False


def qsa_natural_row_regime(complete_blocks: int, *, regime_split: bool = QSA_INDEXER_REGIME_SPLIT) -> bool:
    """True when the row is every causal token in natural order and no block is scored.

    Without a complete block that is the only row; with the split on it also covers ``complete_blocks <= BLOCK_TOPK``,
    where the oracle selects every block and only the order inside the row differs.
    """

    if isinstance(complete_blocks, bool) or not isinstance(complete_blocks, int) or complete_blocks < 0:
        raise ValueError(f"complete block count must be a non-negative integer, got {complete_blocks!r}")
    return complete_blocks == 0 or (regime_split and complete_blocks <= BLOCK_TOPK)


def emulate_block_expansion(starts: torch.Tensor) -> torch.Tensor:
    """Host form of the device expansion of ``BLOCK_TOPK`` block starts, ``[TOKEN_BUDGET]`` int64.

    Two gathers of the start row with the half ``rep_index`` rows, their
    concat, and the UINT32 add of ``block_offsets``.
    """

    rows = {name: values.reshape(-1) for name, values in qsa_row_constants().items()}
    starts = starts.reshape(-1).to(torch.int64)
    if starts.numel() != BLOCK_TOPK:
        raise ValueError(f"block expansion takes {BLOCK_TOPK} starts, got {starts.numel()}")
    repeated = torch.cat([starts[rows["rep_index_lo"]], starts[rows["rep_index_hi"]]])
    return (repeated + rows["block_offsets"]) & MASKED_INDEX


def emulate_step_window(step: torch.Tensor, count: int) -> torch.Tensor:
    """Host form of the one-slice mask row: ``count`` leading entries of the step's first half."""

    if not 0 <= count <= SPARSE_INDEX_CAPACITY:
        raise ValueError(f"step window count must be in [0, {SPARSE_INDEX_CAPACITY}], got {count}")
    return step[..., SPARSE_INDEX_CAPACITY - count : 2 * SPARSE_INDEX_CAPACITY - count]


def emulate_sparse_row(
    expanded: torch.Tensor | None, *, complete_token_count: int, tail_start: int, context_length: int
) -> torch.Tensor:
    """Host form of the materialized sparse row, ``[SPARSE_INDEX_CAPACITY]`` int64.

    ``expanded`` is the ``TOKEN_BUDGET``-wide expansion of the top-k slots
    (``None`` selects every causal token in natural order).  The device
    builds the same bytes from the template ``[expanded | sentinel_pad]``,
    the keep window and the tail-and-sentinel row.
    """

    rows = {name: values.reshape(-1) for name, values in qsa_row_constants().items()}
    if expanded is None:
        if tail_start or complete_token_count:
            raise ValueError("a natural-order row has no scored blocks")
        return rows["arange_row"] | emulate_step_window(rows["sentinel_step"], context_length)
    valid_count = complete_token_count + context_length - tail_start
    template = torch.cat([expanded.reshape(-1).to(torch.int64), rows["sentinel_pad"]])
    keep = emulate_step_window(rows["keep_step"], complete_token_count)
    tail_ids = rows["arange_row"] + (tail_start - complete_token_count)
    tail = tail_ids & emulate_step_window(rows["sentinel_step"], complete_token_count)
    return (template & keep) | tail | emulate_step_window(rows["sentinel_step"], valid_count)


def _shape(tensor) -> tuple[int, ...]:
    return tuple(int(item) for item in tensor.shape)


def _tensor_key(tensor) -> tuple[str, int]:
    tensor_id = getattr(tensor, "tensor_id", None)
    if callable(tensor_id):
        tensor_id = tensor_id()
    return ("ttnn", int(tensor_id)) if tensor_id is not None else ("python", id(tensor))


TOPK_CLASSIC_MAX_WIDTH = (
    16384  # topk_large_indices runs its one-core-per-row Classic body past this width (32 chunks of 512)
)
TOPK_SEG_DEFAULT_WIDTH = 8192
LOCAL_SEGMENT_LOG2 = 9  # log2(BLOCK_TOPK)


def _topk_seg_width(width: int, k: int) -> int:
    """Segment width of the two-stage top-k for a score row of ``width`` blocks, or 0 when the single-stage call is used
    (a width within the one-core Classic body, or a k other than BLOCK_TOPK).  The width depends on ``width`` and ``k``
    only (never on the row count), so a row's result does not depend on the batch."""

    if width <= TOPK_CLASSIC_MAX_WIDTH or k != BLOCK_TOPK:
        return 0
    seg = int(os.environ.get("QWEN38_TOPK_SEG_W", str(TOPK_SEG_DEFAULT_WIDTH)))
    # power of two (the global id is local | seg << log2(seg width)), divides the row, holds k, and the stage-2 row
    # (width / seg * k candidates) must itself fit the fused body (<= 32 chunks of k) so its ties follow candidate order
    if seg < k or seg & (seg - 1) or width % seg or (width // seg) * k > TOPK_CLASSIC_MAX_WIDTH:
        return 0
    return seg


def _verify_dtopk_width(blocks: int, tp: int, k: int = BLOCK_TOPK) -> int:
    """Per-device column slice width of the distributed verify top-k for a score row of ``blocks`` blocks, or 0 when
    it does not apply (the all-reduce and the full-row top-k then run).  Each slice must fit one fused top-k body and
    hold k, and the tp * k candidates must fit one too.
    """

    if tp <= 0 or blocks % (tp * ttnn.TILE_SIZE):
        return 0
    width = blocks // tp
    if width < k or width & (width - 1) or width > TOPK_CLASSIC_MAX_WIDTH or tp * k > TOPK_CLASSIC_MAX_WIDTH:
        return 0
    return width


def _release_reshaped(source, result) -> None:
    """Free ``source`` after ttnn.reshape unless the reshape returned a view of it (same buffer)."""

    if source is not result and source.buffer_address() != result.buffer_address():
        ttnn.deallocate(source)


def qsa_topk_block_ids(scores, *, k: int = BLOCK_TOPK, **kwargs):
    """The QSA block top-k: UINT32 ROW_MAJOR block ids [..., k], sorted by descending score.

    With a width <= 16384 this IS ``ttnn.experimental.topk_large_indices(scores, k=k, **kwargs)``, the same call, same
    arguments.  With a width W > 16384 (the one-core Classic body) it runs two stages:

    1. the rows are viewed as [rows * NS, SW] (NS = W / SW segments, SW = 8192) and each segment's top-k is taken
       (many short rows, so the fused body and the row split apply, spread over many cores);
    2. the candidates [rows, NS * k] (segment-major per row, values gathered at the stage-1 ids) go through a second
       top-k; its ids index the candidate row, and the global block id is local id | (candidate // k) * SW.

    No valid_length / valid_length_tensor reaches either stage: the masked blocks already carry INDEXER_MASK_VALUE
    (-3.39e38 after score_merge / the unfused add), so they rank below every live block, and the slots past the live
    count are overwritten by the callers' row_keep_bits / row_fill exactly as for the bounded call.  Ties: the candidate
    row order is segment-major and the stage widths depend on W only, so a row's result does not depend on how many
    rows share the call; ties may still differ from the single-stage Classic body (whose tie order is not index order).
    """

    shape = tuple(int(d) for d in scores.shape)
    width = shape[-1]
    seg = _topk_seg_width(width, k)
    if seg == 0:
        return ttnn.experimental.topk_large_indices(scores, k=k, **kwargs)

    dram = ttnn.DRAM_MEMORY_CONFIG
    segments = width // seg
    rows = 1
    for dim in shape[:-1]:
        rows *= dim
    flat = ttnn.reshape(scores, (1, 1, rows * segments, seg))  # [rows*NS, SW]: row r, segment s -> row r*NS + s
    local_ids = ttnn.experimental.topk_large_indices(flat, k=k)  # [1,1,rows*NS,k] UINT32, segment-local ids
    local_values = ttnn.gather(flat, 3, local_ids, memory_config=dram)  # [1,1,rows*NS,k] BF16
    cand_values = ttnn.reshape(local_values, (1, 1, rows, segments * k))  # segment-major per row
    _release_reshaped(local_values, cand_values)
    cand_ids = ttnn.reshape(local_ids, (1, 1, rows, segments * k))
    _release_reshaped(local_ids, cand_ids)
    picked = ttnn.experimental.topk_large_indices(cand_values, k=k)  # [1,1,rows,k] UINT32 candidate positions
    _deallocate(cand_values)
    local_of_picked = ttnn.gather(cand_ids, 3, picked, memory_config=dram)
    _deallocate(cand_ids)
    seg_base = ttnn.bitwise_left_shift(
        ttnn.bitwise_right_shift(picked, LOCAL_SEGMENT_LOG2, memory_config=dram),
        seg.bit_length() - 1,
        memory_config=dram,
    )
    _deallocate(picked)
    ids = ttnn.bitwise_or(local_of_picked, seg_base, memory_config=dram)
    _deallocate(local_of_picked, seg_base)
    return ttnn.reshape(ids, shape[:-1] + (k,)) if len(shape) != 4 else ids


def _idx_kc() -> int:
    """QWEN38_IDX_KC (default 1, capped at 8): key tiles per indexer work unit (k_chunk_size = 32 * KC).  KC > 1 batches
    the unit's K reads, matmuls and output writes (one barrier per unit); the per-key math is the same."""
    try:
        return max(1, min(8, int(os.environ.get("QWEN38_IDX_KC", "1"))))
    except ValueError:
        return 1


def _idx_kc_kwargs() -> dict:
    """The indexer call's ``program_config`` for QWEN38_IDX_KC > 1, else nothing (the op's default config)."""
    kc = _idx_kc()
    if kc <= 1:
        return {}
    return {"program_config": ttnn.IndexerScoreProgramConfig(k_chunk_size=ttnn.TILE_SIZE * kc)}


def _idx_rowwrite_kwargs(consumed_rows: int, lane_rows: int = 0) -> dict:
    """The indexer writes only the score rows the caller reads (``consumed_rows`` per key tile: rows lane *
    consumed_rows ... when ``lane_rows`` > 0, else rows 0 ...); the other rows are left unwritten.
    """
    kwargs = {"consumed_rows": consumed_rows}
    if lane_rows:
        kwargs["valid_length_lane_rows"] = lane_rows
    return kwargs


def _deallocate(*tensors) -> None:
    seen: set[tuple[str, int]] = set()
    for tensor in tensors:
        if tensor is None:
            continue
        key = _tensor_key(tensor)
        if key in seen:
            continue
        seen.add(key)
        ttnn.deallocate(tensor)


def _cache_dir(
    root: str | Path,
    checkpoint: Qwen38Checkpoint,
    mesh_contract: Qwen38MeshContract,
    tt_metal_sha: str,
    source_kind: str,
    layer_index: int,
) -> Path:
    if layer_index < 0:
        raise ValueError("QSA layer index must be nonnegative")
    if source_kind not in ("backbone", "mtp"):
        raise ValueError(f"unknown QSA checkpoint source {source_kind!r}")
    if len(tt_metal_sha) != 40 or any(character not in "0123456789abcdef" for character in tt_metal_sha):
        raise ValueError(f"tt_metal_sha must be a lowercase 40-hex revision, got {tt_metal_sha!r}")
    physical = "-".join(str(value) for value in mesh_contract.physical_ids)
    path = (
        Path(root).resolve()
        / "qsa"
        / f"index-{INDEX_SHA256}"
        / f"config-{checkpoint.config.config_sha256}"
        / f"tt-metal-{tt_metal_sha}"
        / f"mesh-1x{TP_SIZE}-physical-{physical}"
        / source_kind
        / f"layer-{layer_index:02d}"
    )
    path.mkdir(parents=True, exist_ok=True)
    return path


def _require_shape(tensor, expected: tuple[int, ...], label: str) -> None:
    if _shape(tensor) != expected:
        raise RuntimeError(f"{label} shape must be {list(expected)}, got {tensor_metadata(tensor)}")


def _upload_uint32(mesh_device, mesh_contract: Qwen38MeshContract, values: torch.Tensor, *, layout) -> Any:
    tensor = ttnn.from_torch(
        values.to(torch.int64).to(torch.uint32),
        dtype=ttnn.uint32,
        layout=layout,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
    )
    mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)
    return tensor


def _retag_tensor(tensor, *, reference, shard_dim: int | None) -> None:
    """Update mesh metadata after a local-only reshape/transpose/typecast.

    No bytes move here.  Every call follows an operation whose per-coordinate
    values and local shape were checked by the caller.  ``shard_dim=None`` means
    full-shape per-device values (replicated shape metadata); otherwise the
    second axis of the exact 1x4 mesh shards ``shard_dim``.
    """

    topology = reference.tensor_topology()
    placements = [ttnn.PlacementReplicate()]
    placements.append(ttnn.PlacementReplicate() if shard_dim is None else ttnn.PlacementShard(shard_dim))
    tensor.update_tensor_topology(
        ttnn.TensorTopology(topology.distribution_shape(), placements, topology.mesh_coords())
    )


def _canonicalize_zero_allocation_topology(tensor, mesh_contract: Qwen38MeshContract) -> None:
    """Give a ``ttnn.zeros`` result the canonical replicated ``(1, 4)`` topology without moving bytes.

    The host fill reports the four workers as one distribution axis while keeping their 2-D mesh coordinates: accept
    only that exact flat representation and relabel it. The device fill (TILE bfloat16/float32 of at least 128 KiB
    per device) already reports the canonical form, which the replicated contract checks exactly.
    """

    topology = tensor.tensor_topology()
    raw_coordinates = tuple(topology.mesh_coords())
    distribution = tuple(int(value) for value in topology.distribution_shape())
    if distribution == (TP_SIZE,):
        coordinates = tuple(tuple(int(value) for value in coordinate) for coordinate in raw_coordinates)
        placements = tuple(type(value).__name__ for value in topology.placements())
        expected_coordinates = tuple((0, column) for column in range(TP_SIZE))
        if coordinates != expected_coordinates or placements != ("PlacementReplicate",):
            raise RuntimeError(
                "device zero allocation topology is not the exact flat replicated TP4 form: "
                f"distribution={distribution} coordinates={coordinates} placements={placements}"
            )
        tensor.update_tensor_topology(
            ttnn.TensorTopology(
                ttnn.MeshShape(*mesh_contract.mesh_shape),
                [ttnn.PlacementReplicate(), ttnn.PlacementReplicate()],
                raw_coordinates,
            )
        )
    mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)


def _expanded_pair_kv(weight: torch.Tensor) -> torch.Tensor:
    """Return checkpoint rows as ``KV_GROUP`` consecutive copies of each KV head (``[kv0, kv0, kv1, kv1]`` at TP=4).

    The resulting ``TP_SIZE``-head tensor can be sharded over TP.  Device d then
    owns an independent copy of KV head ``d // KV_GROUP``.  This is
    intentional group replication and is represented as a sharded topology.
    """

    if tuple(weight.shape) != (KV_HEADS * HEAD_DIM, HIDDEN_SIZE):
        raise ValueError(f"QSA K/V checkpoint weight has unexpected shape {tuple(weight.shape)}")
    heads = weight.reshape(KV_HEADS, HEAD_DIM, HIDDEN_SIZE)
    return heads.repeat_interleave(KV_GROUP, dim=0).reshape(EXPANDED_KV_HEADS * HEAD_DIM, HIDDEN_SIZE)


def _index_q_per_device(index_q: torch.Tensor) -> torch.Tensor:
    """Checkpoint index-q rows as ``TP_SIZE`` device blocks: device d holds index head ``d // INDEX_HEAD_STRIDE`` when
    ``d % INDEX_HEAD_STRIDE == 0`` and zeros otherwise (a zero query scores exactly 0 after the norm, so the TP sum is
    unchanged)."""

    heads = index_q.reshape(INDEX_QUERY_HEADS, INDEX_HEAD_DIM, HIDDEN_SIZE)
    blocks = [
        (
            heads[device // INDEX_HEAD_STRIDE]
            if device % INDEX_HEAD_STRIDE == 0
            else torch.zeros_like(heads[device // INDEX_HEAD_STRIDE])
        )
        for device in range(TP_SIZE)
    ]
    return torch.stack(blocks, dim=0).reshape(TP_SIZE * INDEX_HEAD_DIM, HIDDEN_SIZE)


def _merged_projection_readers(mesh_device) -> int:
    """Readers per DRAM bank of the merged projection: ``qsa_proj_readers`` at TP=4, one at the other TP sizes (their
    linear, fused.mm_stream, reads the one-reader bank shard)."""

    return qsa_proj_readers(mesh_device) if TP_SIZE == 4 else 1


def _merged_projections(
    qg: torch.Tensor, k: torch.Tensor, v: torch.Tensor, index_q: torch.Tensor, index_k: torch.Tensor
) -> torch.Tensor:
    """The merged projection weight ``[1, 1, HIDDEN_SIZE, TP_SIZE * PROJECTIONS_WIDTH]`` from the checkpoint tensors
    (``[out, in]`` rows).  Under the same dim-3 shard as the separate weights, device d's ``PROJECTIONS_WIDTH`` columns
    are ``[index_q_d | index_k | qg_d | k_pair_d | v_pair_d]`` in ``PROJECTION_COLUMNS`` order, each block the device's
    block of that separate weight (``index_k`` whole on every device), so the linear against it computes exactly the
    five separate linears' columns side by side."""

    per_device = {
        "index_q": _index_q_per_device(index_q).transpose(0, 1).reshape(HIDDEN_SIZE, TP_SIZE, -1),
        "qg": qg.transpose(0, 1).reshape(HIDDEN_SIZE, TP_SIZE, -1),
        "k": _expanded_pair_kv(k).transpose(0, 1).reshape(HIDDEN_SIZE, TP_SIZE, HEAD_DIM),
        "v": _expanded_pair_kv(v).transpose(0, 1).reshape(HIDDEN_SIZE, TP_SIZE, HEAD_DIM),
    }
    replicated = {"index_k": index_k.transpose(0, 1)}
    blocks = []
    for device in range(TP_SIZE):
        for name, width in PROJECTION_COLUMNS:
            block = replicated[name] if name in replicated else per_device[name][:, device]
            if tuple(block.shape) != (HIDDEN_SIZE, width):
                raise ValueError(
                    f"merged projection block {name} is {tuple(block.shape)}, expected ({HIDDEN_SIZE}, {width})"
                )
            blocks.append(block)
    return torch.cat(blocks, dim=1).reshape(1, 1, HIDDEN_SIZE, TP_SIZE * PROJECTIONS_WIDTH)


@dataclass(frozen=True)
class Qwen38QSASelectionGeometry:
    context_length: int
    complete_blocks: int
    selected_blocks: int
    complete_token_count: int
    tail_start: int
    tail_count: int


def qsa_selection_geometry(context_length: int) -> Qwen38QSASelectionGeometry:
    """Pure geometry used by both runtime guards and no-device tests."""

    if not 1 <= context_length <= MAX_CONTEXT:
        raise ValueError(f"QSA context length must be in [1, {MAX_CONTEXT}], got {context_length}")
    complete_blocks, tail_count = divmod(context_length, COMPRESS_RATIO)
    selected_blocks = min(BLOCK_TOPK, complete_blocks)
    return Qwen38QSASelectionGeometry(
        context_length=context_length,
        complete_blocks=complete_blocks,
        selected_blocks=selected_blocks,
        complete_token_count=selected_blocks * COMPRESS_RATIO,
        tail_start=complete_blocks * COMPRESS_RATIO,
        tail_count=tail_count,
    )


@dataclass(frozen=True)
class Qwen38TTNNQSAWeights:
    """Static BF16 QSA tensors with exact TP4 placement."""

    source_kind: str
    layer_index: int
    qg: Any
    k_pair_grouped: Any
    v_pair_grouped: Any
    out: Any
    q_norm: Any
    k_norm: Any
    index_q: Any
    index_k: Any
    index_q_norm: Any
    index_k_norm: Any
    # The six projection weights' dtype (QWEN38_DENSE_WEIGHT_DTYPE); the norms stay BF16.
    weight_dtype: Any = ttnn.bfloat16
    # the served fused path's merged [index_q | index_k | qg | k | v] weight (None in a container built without it,
    # which runs the five separate linears)
    projections: Any = None

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: Qwen38Checkpoint,
        placement: Qwen38Placement,
        mesh_device,
        mesh_contract: Qwen38MeshContract,
        cache_root: str | Path,
        *,
        layer_index: int,
        tt_metal_sha: str,
        weight_dtype=None,
        _mtp: bool = False,
    ) -> "Qwen38TTNNQSAWeights":
        mesh_contract.validate_mesh(mesh_device)
        if weight_dtype is None:
            weight_dtype = ttnn.bfloat16  # the production path
        dense_dtype_tag(weight_dtype)
        config = checkpoint.config
        if placement.config.config_sha256 != config.config_sha256:
            raise ValueError("placement and checkpoint configurations differ")
        if tuple(placement.mesh_shape) != MESH_SHAPE:
            raise ValueError(f"placement mesh {placement.mesh_shape} is not the pinned {MESH_SHAPE}")
        if tuple(placement.physical_ids) != mesh_contract.physical_ids:
            raise ValueError(
                f"placement physical order {placement.physical_ids} differs from admitted "
                f"{mesh_contract.physical_ids}"
            )
        if _mtp:
            if not 0 <= layer_index < config.mtp_layers:
                raise ValueError(f"MTP QSA layer index is outside [0, {config.mtp_layers}): {layer_index}")
            source_kind = "mtp"
            prefix = f"mtp.layers.{layer_index}.self_attn."
        else:
            if not 0 <= layer_index < config.num_hidden_layers:
                raise ValueError(f"QSA layer index is outside [0, {config.num_hidden_layers}): {layer_index}")
            if config.layer_types[layer_index] != "full_attention":
                raise ValueError(f"layer {layer_index} is {config.layer_types[layer_index]!r}, not full_attention")
            source_kind = "backbone"
            prefix = f"model.language_model.layers.{layer_index}.self_attn."
        pinned = (
            config.hidden_size,
            config.qsa_query_heads,
            config.qsa_kv_heads,
            config.qsa_head_dim,
            config.qsa_rope_dim,
            config.index_query_heads,
            config.index_kv_heads,
            config.index_head_dim,
            config.index_budget,
            config.index_compress_ratio,
            config.max_position_embeddings,
        )
        expected = (
            HIDDEN_SIZE,
            QUERY_HEADS,
            KV_HEADS,
            HEAD_DIM,
            ROPE_DIM,
            INDEX_QUERY_HEADS,
            INDEX_KV_HEADS,
            INDEX_HEAD_DIM,
            TOKEN_BUDGET,
            COMPRESS_RATIO,
            MAX_CONTEXT,
        )
        if pinned != expected:
            raise ValueError(f"checkpoint QSA geometry {pinned} does not match pinned target {expected}")
        if config.rms_norm_eps != 1e-6:
            raise ValueError(f"pinned QSA RMS epsilon must be 1e-6, got {config.rms_norm_eps}")

        def load(name: str, expected_shape: tuple[int, ...]) -> torch.Tensor:
            value = checkpoint.tensor(prefix + name)
            if tuple(value.shape) != expected_shape or value.dtype != torch.bfloat16:
                raise ValueError(
                    f"{prefix}{name} must be BF16 {expected_shape}, got {value.dtype} {tuple(value.shape)}"
                )
            return value

        qg = load("q_proj.weight", (2 * QUERY_WIDTH, HIDDEN_SIZE))
        k = load("k_proj.weight", (KV_HEADS * HEAD_DIM, HIDDEN_SIZE))
        v = load("v_proj.weight", (KV_HEADS * HEAD_DIM, HIDDEN_SIZE))
        out = load("o_proj.weight", (HIDDEN_SIZE, QUERY_WIDTH))
        q_norm = load("q_norm.weight", (HEAD_DIM,))
        k_norm = load("k_norm.weight", (HEAD_DIM,))
        index_qk = load(
            "indexer.index_qk_proj.weight",
            ((INDEX_QUERY_HEADS + INDEX_KV_HEADS) * INDEX_HEAD_DIM, HIDDEN_SIZE),
        )
        index_q_norm = load("indexer.q_layernorm.weight", (INDEX_HEAD_DIM,))
        index_k_norm = load("indexer.k_layernorm.weight", (INDEX_HEAD_DIM,))

        cache = _cache_dir(
            cache_root,
            checkpoint,
            mesh_contract,
            tt_metal_sha,
            source_kind,
            layer_index,
        )
        output_mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 3))
        input_mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 2))
        replicate_mapper = replicate_tensor_2d_mesh_mapper(mesh_device)

        def upload(value: torch.Tensor, name: str, mapper, memory_config, dtype=ttnn.bfloat16):
            # a matmul weight of another dtype packs on the host (bf16 -> bfp8 / bfp4) into a tagged tensorbin
            return ttnn.as_tensor(
                value.to(torch.bfloat16).contiguous(),
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=memory_config,
                mesh_mapper=mapper,
                cache_file_name=cache / dense_weight_name(name, dtype),
            )

        # Projection weights are DRAM width-sharded for the decode matmul program, under tensorbin names no interleaved
        # cache uses.
        qg_tt = upload(
            qg.transpose(0, 1).reshape(1, 1, HIDDEN_SIZE, 2 * QUERY_WIDTH),
            "qg_dram_sharded",
            output_mapper,
            dram_sharded_weight_memory_config(mesh_device, HIDDEN_SIZE, 2 * LOCAL_QUERY_WIDTH),
            dtype=weight_dtype,
        )
        k_tt = upload(
            _expanded_pair_kv(k).transpose(0, 1).reshape(1, 1, HIDDEN_SIZE, TP_SIZE * HEAD_DIM),
            "k_pair_grouped_dram_sharded",
            output_mapper,
            dram_sharded_weight_memory_config(mesh_device, HIDDEN_SIZE, HEAD_DIM),
            dtype=weight_dtype,
        )
        v_tt = upload(
            _expanded_pair_kv(v).transpose(0, 1).reshape(1, 1, HIDDEN_SIZE, TP_SIZE * HEAD_DIM),
            "v_pair_grouped_dram_sharded",
            output_mapper,
            dram_sharded_weight_memory_config(mesh_device, HIDDEN_SIZE, HEAD_DIM),
            dtype=weight_dtype,
        )
        out_tt = upload(
            out.transpose(0, 1).reshape(1, 1, QUERY_WIDTH, HIDDEN_SIZE),
            "out_dram_sharded",
            input_mapper,
            dram_sharded_weight_memory_config(mesh_device, LOCAL_QUERY_WIDTH, HIDDEN_SIZE),
            dtype=weight_dtype,
        )

        index_q = index_qk[: INDEX_QUERY_HEADS * INDEX_HEAD_DIM]
        index_k = index_qk[INDEX_QUERY_HEADS * INDEX_HEAD_DIM :]
        index_q_tt = upload(
            _index_q_per_device(index_q).transpose(0, 1).reshape(1, 1, HIDDEN_SIZE, TP_SIZE * INDEX_HEAD_DIM),
            "index_q_dram_sharded",
            output_mapper,
            dram_sharded_weight_memory_config(mesh_device, HIDDEN_SIZE, INDEX_QUERY_HEADS_PER_DEVICE * INDEX_HEAD_DIM),
            dtype=weight_dtype,
        )
        index_k_tt = upload(
            index_k.transpose(0, 1).reshape(1, 1, HIDDEN_SIZE, INDEX_HEAD_DIM),
            "index_k_dram_sharded",
            replicate_mapper,
            dram_sharded_weight_memory_config(mesh_device, HIDDEN_SIZE, INDEX_HEAD_DIM),
            dtype=weight_dtype,
        )
        # The served fused path's one-linear form of the five projections above: the same device blocks side by side.
        proj_readers = _merged_projection_readers(mesh_device)
        projections_tt = upload(
            _merged_projections(qg, k, v, index_q, index_k),
            "qsa_proj_dram_sharded"
            + weight_layout_tag(mesh_device, HIDDEN_SIZE, PROJECTIONS_WIDTH, num_workers_per_dram_bank=proj_readers),
            output_mapper,
            dram_sharded_weight_memory_config(
                mesh_device, HIDDEN_SIZE, PROJECTIONS_WIDTH, num_workers_per_dram_bank=proj_readers
            ),
            dtype=weight_dtype,
        )

        # Qwen4Exp norms are zero-centred: the checkpoint stores delta-gamma.
        # Norm vectors are elementwise operands, not matmul weights: interleaved DRAM.
        def norm(value: torch.Tensor, name: str):
            return upload((value.float() + 1.0).reshape(1, 1, 1, -1), name, replicate_mapper, ttnn.DRAM_MEMORY_CONFIG)

        q_norm_tt = norm(q_norm, "q_norm_offset")
        k_norm_tt = norm(k_norm, "k_norm_offset")
        index_q_norm_tt = norm(index_q_norm, "index_q_norm_offset")
        index_k_norm_tt = norm(index_k_norm, "index_k_norm_offset")

        mesh_contract.validate_tensor(qg_tt, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
        mesh_contract.validate_tensor(k_tt, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=3)
        mesh_contract.validate_tensor(v_tt, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=3)
        mesh_contract.validate_tensor(out_tt, placement=TensorPlacement.HEAD_SHARDED, shard_dim=2)
        mesh_contract.validate_tensor(index_q_tt, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
        mesh_contract.validate_tensor(projections_tt, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
        for value in (index_k_tt, q_norm_tt, k_norm_tt, index_q_norm_tt, index_k_norm_tt):
            mesh_contract.validate_tensor(value, placement=TensorPlacement.REPLICATED)
        result = cls(
            source_kind=source_kind,
            layer_index=layer_index,
            qg=qg_tt,
            k_pair_grouped=k_tt,
            v_pair_grouped=v_tt,
            out=out_tt,
            q_norm=q_norm_tt,
            k_norm=k_norm_tt,
            index_q=index_q_tt,
            index_k=index_k_tt,
            index_q_norm=index_q_norm_tt,
            index_k_norm=index_k_norm_tt,
            weight_dtype=weight_dtype,
            projections=projections_tt,
        )
        result.validate(mesh_contract)
        return result

    @classmethod
    def from_mtp_checkpoint(
        cls,
        checkpoint: Qwen38Checkpoint,
        placement: Qwen38Placement,
        mesh_device,
        mesh_contract: Qwen38MeshContract,
        cache_root: str | Path,
        *,
        mtp_layer_index: int = 0,
        tt_metal_sha: str,
        weight_dtype=None,
    ) -> "Qwen38TTNNQSAWeights":
        """Load the checkpoint's real MTP QSA tensors with the same TP contract."""

        return cls.from_checkpoint(
            checkpoint,
            placement,
            mesh_device,
            mesh_contract,
            cache_root,
            layer_index=mtp_layer_index,
            tt_metal_sha=tt_metal_sha,
            weight_dtype=weight_dtype,
            _mtp=True,
        )

    def validate(self, mesh_contract: Qwen38MeshContract) -> None:
        if self.source_kind not in ("backbone", "mtp"):
            raise RuntimeError(f"unknown QSA weight source {self.source_kind!r}")
        expected = (
            ("qg", self.qg, TensorPlacement.HEAD_SHARDED, 3, (1, 1, HIDDEN_SIZE, 2 * LOCAL_QUERY_WIDTH)),
            ("k", self.k_pair_grouped, TensorPlacement.KV_PAIR_GROUPED, 3, (1, 1, HIDDEN_SIZE, HEAD_DIM)),
            ("v", self.v_pair_grouped, TensorPlacement.KV_PAIR_GROUPED, 3, (1, 1, HIDDEN_SIZE, HEAD_DIM)),
            ("out", self.out, TensorPlacement.HEAD_SHARDED, 2, (1, 1, LOCAL_QUERY_WIDTH, HIDDEN_SIZE)),
            ("index_q", self.index_q, TensorPlacement.HEAD_SHARDED, 3, (1, 1, HIDDEN_SIZE, INDEX_HEAD_DIM)),
        )
        if self.projections is not None:
            # a dim-3 shard like qg is the topology the contract checks; the column windows inside keep their own
            # placements (index_k replicated, k/v pair-grouped), which _merged_projections fixes at assembly
            expected += (
                (
                    "projections",
                    self.projections,
                    TensorPlacement.HEAD_SHARDED,
                    3,
                    (1, 1, HIDDEN_SIZE, PROJECTIONS_WIDTH),
                ),
            )
        for name, tensor, placement, shard_dim, shape in expected:
            mesh_contract.validate_tensor(tensor, placement=placement, shard_dim=shard_dim)
            _require_shape(tensor, shape, f"QSA {name} weight")
            if tensor.dtype != self.weight_dtype:
                raise RuntimeError(f"QSA {name} weight must be {self.weight_dtype}, got {tensor.dtype}")
        for name, tensor, width in (
            ("q_norm", self.q_norm, HEAD_DIM),
            ("k_norm", self.k_norm, HEAD_DIM),
            ("index_k", self.index_k, INDEX_HEAD_DIM),
            ("index_q_norm", self.index_q_norm, INDEX_HEAD_DIM),
            ("index_k_norm", self.index_k_norm, INDEX_HEAD_DIM),
        ):
            mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)
            expected_shape = (1, 1, HIDDEN_SIZE, width) if name == "index_k" else (1, 1, 1, width)
            _require_shape(tensor, expected_shape, f"QSA {name} weight")
            expected_dtype = self.weight_dtype if name == "index_k" else ttnn.bfloat16  # index_k is a matmul weight
            if tensor.dtype != expected_dtype:
                raise RuntimeError(f"QSA {name} weight must be {expected_dtype}, got {tensor.dtype}")

    def deallocate(self) -> None:
        """Release all resident weights owned by this container."""

        _deallocate(
            self.qg,
            self.k_pair_grouped,
            self.v_pair_grouped,
            self.out,
            self.q_norm,
            self.k_norm,
            self.index_q,
            self.index_k,
            self.index_q_norm,
            self.index_k_norm,
            self.projections,
        )


@dataclass(frozen=True)
class Qwen38TTNNQSASelection:
    """Selected complete blocks plus one materialized sparse-kernel row.

    ``complete_indices`` is the ``TOKEN_BUDGET``-wide expansion of the top-k block slots in score order (the first
    ``complete_token_count`` are real); it excludes the incomplete tail so an MTP caller can reuse the frozen block
    choice and append in-flight positions from ``tail_start``. ``None``: no block was scored and the row is every
    causal token in natural order. ``sparse_indices`` is released with the view unless ``owns_sparse_indices`` is false
    (a per-token row the layers share).
    """

    layer_index: int
    epoch: int
    source_view_id: int
    source_position: int
    tail_start: int
    complete_indices: Any | None
    complete_token_count: int
    owns_complete_indices: bool
    sparse_indices: Any
    valid_token_count: int
    owns_sparse_indices: bool = True


@dataclass
class _SharedRow:
    """A per-token UINT32 row built once per mesh and read by every QSA layer at that position."""

    mesh_device: Any
    tensor: Any
    retained: bool  # owned by a module's trace-retained inputs; released with them, never evicted


@dataclass(frozen=True)
class Qwen38TTNNQSAState:
    """Append-only QSA decode state with rollback-safe length metadata."""

    layer_index: int
    epoch: int
    view_id: int
    next_position: int
    compressed_blocks: int
    raw_tail_count: int
    raw_index_tail: Any | None
    packed_kv_cache: Any
    compressed_index_cache: Any
    kv_staging: Any
    kv_staging_owned: bool
    last_selection: Qwen38TTNNQSASelection | None = None


@dataclass(frozen=True)
class Qwen38TTNNQSAResult:
    hidden_sharded: Any
    state: Qwen38TTNNQSAState
    selection: Qwen38TTNNQSASelection


@dataclass(frozen=True)
class Qwen38TTNNQSAPositionConstants:
    """Replicated UINT32 constants shared by every QSA layer of one model.

    ``arange32_col`` is TILE so the row one-hots compare against a TILE view
    of the position and stay TILE for the in-place staging/ring selects; the
    row constants are ROW_MAJOR like the UINT32 index rows they combine with.
    """

    allocated_compressed_blocks: int
    arange32_col: Any
    arange_blocks: Any
    arange_row: Any
    all_ones: Any
    high27_mask: Any

    @classmethod
    def build(
        cls,
        mesh_device,
        mesh_contract: Qwen38MeshContract,
        allocated_compressed_blocks: int,
    ) -> "Qwen38TTNNQSAPositionConstants":
        mesh_contract.validate_mesh(mesh_device)
        blocks = validate_qsa_cache_capacity(allocated_compressed_blocks * COMPRESS_RATIO) // COMPRESS_RATIO

        def upload(values: torch.Tensor, layout=ttnn.ROW_MAJOR_LAYOUT):
            return _upload_uint32(mesh_device, mesh_contract, values, layout=layout)

        return cls(
            allocated_compressed_blocks=blocks,
            arange32_col=upload(torch.arange(ttnn.TILE_SIZE).reshape(1, 1, ttnn.TILE_SIZE, 1), ttnn.TILE_LAYOUT),
            arange_blocks=upload(torch.arange(blocks).reshape(1, 1, 1, blocks)),
            arange_row=upload(torch.arange(SPARSE_INDEX_CAPACITY).reshape(1, 1, 1, SPARSE_INDEX_CAPACITY)),
            all_ones=upload(torch.full((1, 1, 1, 1), ALL_ONES_U32)),
            high27_mask=upload(torch.full((1, 1, 1, 1), KV_BLOCK_START_MASK)),
        )

    def deallocate(self) -> None:
        _deallocate(self.arange32_col, self.arange_blocks, self.arange_row, self.all_ones, self.high27_mask)


@dataclass(frozen=True)
class Qwen38TTNNQSAPositionInputs:
    """Per-token device tensors derived from the position; shared by all QSA layers.

    Integer rows are UINT32 ROW_MAJOR, the row one-hots BF16 TILE ``[1,1,32,1]``
    (exact 0.0/1.0 multiply masks), ``block_index_i32`` INT32 ``[1]`` for
    ``paged_update_cache``.
    """

    kv_block_start: Any
    kv_row_hit: Any
    kv_row_keep: Any
    ring_hit: Any
    ring_keep: Any
    block_index_i32: Any
    indexer_neg_mask: Any
    row_keep_bits: Any
    row_fill: Any
    # uint32 [1,1,1,1] max(complete blocks, 1), the block top-k's on-device search length (fused derive only)
    selection_bound: Any = None

    def deallocate(self) -> None:
        _deallocate(
            self.kv_block_start,
            self.kv_row_hit,
            self.kv_row_keep,
            self.ring_hit,
            self.ring_keep,
            self.block_index_i32,
            self.indexer_neg_mask,
            self.row_keep_bits,
            self.row_fill,
            self.selection_bound,
        )


_SCORE_GATHER_LOGGED = False


def _log_score_gather() -> None:
    global _SCORE_GATHER_LOGGED
    _SCORE_GATHER_LOGGED = True
    logger.info("QWEN38 score_gather on: verify score pages gathered under the selection bound")


def _selection_bound(position: Qwen38TTNNQSAPositionInputs):
    """The decode step's on-device block bound for the score and the top-k (both or neither), or None."""

    if os.environ.get(TOPK_BOUND_ENV, "1") == "0":
        return None
    return position.selection_bound


def derive_qsa_position_inputs(
    position_scalar, constants: Qwen38TTNNQSAPositionConstants
) -> Qwen38TTNNQSAPositionInputs:
    """Derive table rows 4-17 of the position spec with exact UINT32 device ops.

    ``position_scalar`` is the replicated UINT32 ROW_MAJOR ``[1,1,1,1]`` counter
    ``P``.  No value is read back to the host and no integer passes through a
    float stage: the only casts are the 0/1 masks to BF16 and the block index
    to INT32.
    """

    _require_shape(position_scalar, (1, 1, 1, 1), "QSA position scalar")
    if position_scalar.dtype != ttnn.uint32 or position_scalar.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise RuntimeError(f"QSA position scalar must be UINT32 ROW_MAJOR, got {tensor_metadata(position_scalar)}")
    dram = ttnn.DRAM_MEMORY_CONFIG
    u32 = ttnn.uint32

    def one_hot(position_tiled, modulus_mask: int):
        # eq() writes 0/1 UINT32; the typecast is exact and rsub(x, 1.0) is
        # exact on {0.0, 1.0}.  Padded tile columns are never read: every
        # consumer broadcasts column 0.
        remainder = ttnn.bitwise_and(position_tiled, modulus_mask, memory_config=dram)
        hit_bits = ttnn.eq(constants.arange32_col, remainder, dtype=u32, memory_config=dram)
        hit = ttnn.typecast(hit_bits, ttnn.bfloat16, memory_config=dram)
        keep = ttnn.rsub(hit, 1.0, memory_config=dram)
        _deallocate(remainder, hit_bits)
        return hit, keep

    position_tiled = ttnn.to_layout(position_scalar, ttnn.TILE_LAYOUT, memory_config=dram)
    kv_row_hit, kv_row_keep = one_hot(position_tiled, KV_ROW_MASK)
    ring_hit, ring_keep = one_hot(position_tiled, COMPRESS_RATIO - 1)
    _deallocate(position_tiled)

    kv_block_start = ttnn.bitwise_and(position_scalar, constants.high27_mask, memory_config=dram)
    block_index = ttnn.bitwise_right_shift(position_scalar, 2, memory_config=dram)
    block_index_i32 = ttnn.reshape(ttnn.typecast(block_index, ttnn.int32, memory_config=dram), (1,))
    _deallocate(block_index)

    # context_length = P + 1; complete_blocks = context_length // 4 (qsa_selection_geometry).
    context_length = ttnn.add(position_scalar, 1, memory_config=dram)
    complete_blocks = ttnn.bitwise_right_shift(context_length, 2, memory_config=dram)
    valid_bits = ttnn.lt(constants.arange_blocks, complete_blocks, dtype=u32, memory_config=dram)
    valid = ttnn.typecast(valid_bits, ttnn.bfloat16, memory_config=dram)
    invalid = ttnn.rsub(valid, 1.0, memory_config=dram)
    indexer_neg_mask = ttnn.multiply(invalid, INDEXER_MASK_VALUE, memory_config=dram)
    _deallocate(valid_bits, valid, invalid)

    # lo = 4 * min(BLOCK_TOPK, complete_blocks) expanded tokens, then the
    # causal tail [lo, hi) of absolute ids, then sentinels; the tail ids and
    # the sentinels occupy disjoint slots, so one OR'd row carries both.
    selected_blocks = ttnn.minimum(complete_blocks, BLOCK_TOPK, memory_config=dram)
    lo = ttnn.bitwise_left_shift(selected_blocks, 2, memory_config=dram)
    tail_count = ttnn.bitwise_and(context_length, COMPRESS_RATIO - 1, memory_config=dram)
    hi = ttnn.add(lo, tail_count, memory_config=dram)
    before_lo = ttnn.lt(constants.arange_row, lo, dtype=u32, memory_config=dram)
    row_keep_bits = ttnn.multiply(before_lo, constants.all_ones, memory_config=dram)
    skipped_blocks = ttnn.subtract(complete_blocks, selected_blocks, memory_config=dram)
    tail_shift = ttnn.bitwise_left_shift(skipped_blocks, 2, memory_config=dram)
    tail_ids = ttnn.add(constants.arange_row, tail_shift, memory_config=dram)
    from_lo = ttnn.ge(constants.arange_row, lo, dtype=u32, memory_config=dram)
    before_hi = ttnn.lt(constants.arange_row, hi, dtype=u32, memory_config=dram)
    tail_bits = ttnn.multiply(from_lo, before_hi, memory_config=dram)
    row_tail_fill = ttnn.multiply(tail_ids, tail_bits, memory_config=dram)
    from_hi = ttnn.ge(constants.arange_row, hi, dtype=u32, memory_config=dram)
    row_sentinel_bits = ttnn.multiply(from_hi, constants.all_ones, memory_config=dram)
    row_fill = ttnn.bitwise_or(row_tail_fill, row_sentinel_bits, memory_config=dram)
    _deallocate(
        context_length,
        complete_blocks,
        selected_blocks,
        lo,
        tail_count,
        hi,
        before_lo,
        skipped_blocks,
        tail_shift,
        tail_ids,
        from_lo,
        before_hi,
        tail_bits,
        row_tail_fill,
        from_hi,
        row_sentinel_bits,
    )
    return Qwen38TTNNQSAPositionInputs(
        kv_block_start=kv_block_start,
        kv_row_hit=kv_row_hit,
        kv_row_keep=kv_row_keep,
        ring_hit=ring_hit,
        ring_keep=ring_keep,
        block_index_i32=block_index_i32,
        indexer_neg_mask=indexer_neg_mask,
        row_keep_bits=row_keep_bits,
        row_fill=row_fill,
    )


def emulate_qsa_position_inputs(position: int, *, allocated_compressed_blocks: int) -> dict[str, torch.Tensor]:
    """Torch reference of :func:`derive_qsa_position_inputs` (same names, shapes, dtypes).

    UINT32 values are ``torch.int64`` in ``[0, 2**32)``; the BF16 one-hot masks match bit for bit.
    ``indexer_neg_mask`` is a select, not the device's ``(1.0 - valid) * INDEXER_MASK_VALUE``: the device's BF16
    multiply of ``0.0`` by a negative scalar returns ``+0.0`` (torch gives ``-0.0``), so visible blocks are ``+0.0``.
    """

    if isinstance(position, bool) or not isinstance(position, int) or not 0 <= position < MAX_CONTEXT:
        raise ValueError(f"QSA position must be an integer in [0, {MAX_CONTEXT}), got {position!r}")
    blocks = validate_qsa_cache_capacity(allocated_compressed_blocks * COMPRESS_RATIO) // COMPRESS_RATIO
    geometry = qsa_selection_geometry(position + 1)
    lo = geometry.complete_token_count
    hi = lo + geometry.tail_count
    one = torch.tensor(1.0, dtype=torch.bfloat16)

    def one_hot(row: int) -> tuple[torch.Tensor, torch.Tensor]:
        hit = (torch.arange(CACHE_WRITE_ROWS) == row).to(torch.bfloat16).reshape(1, 1, CACHE_WRITE_ROWS, 1)
        return hit, one - hit

    kv_row_hit, kv_row_keep = one_hot(position % CACHE_WRITE_ROWS)
    ring_hit, ring_keep = one_hot(position % COMPRESS_RATIO)
    valid = (torch.arange(blocks) < geometry.complete_blocks).to(torch.bfloat16).reshape(1, 1, 1, blocks)
    slots = torch.arange(SPARSE_INDEX_CAPACITY, dtype=torch.int64).reshape(1, 1, 1, SPARSE_INDEX_CAPACITY)
    return {
        "kv_block_start": torch.full((1, 1, 1, 1), position & KV_BLOCK_START_MASK, dtype=torch.int64),
        "kv_row_hit": kv_row_hit,
        "kv_row_keep": kv_row_keep,
        "ring_hit": ring_hit,
        "ring_keep": ring_keep,
        "block_index_i32": torch.tensor([position // COMPRESS_RATIO], dtype=torch.int32),
        "indexer_neg_mask": torch.where(
            valid.bool(), torch.zeros_like(valid), torch.full_like(valid, INDEXER_MASK_VALUE)
        ),
        "row_keep_bits": (slots < lo).to(torch.int64) * ALL_ONES_U32,
        "row_fill": (slots + (geometry.tail_start - lo)) * ((slots >= lo) & (slots < hi)).to(torch.int64)
        | (slots >= hi).to(torch.int64) * ALL_ONES_U32,
    }


# --------------------------------------------------------------------------- prefill chunk (32 or 128 rows)
# One chunk holds ``rows`` positions P .. P + rows - 1 with P % 32 == 0. Every per-row quantity is the 1-row derivation
# on a same-shape template whose row j carries j, so the only broadcast is the scalar P. The 128-row form runs the
# row-shaped ops on four tiles at once and the DRAM-sharded linears and the indexer once per tile.

CHUNK_BLOCKS = CHUNK_ROWS // COMPRESS_RATIO


# The slab constants only the composed block selection reads (Qwen38TTNNQSAChunkConstants.build, fused_slab)
SLAB_COMPOSED_CONSTANTS = (
    "row_index_slots",
    "arange_slots_rows",
    "all_ones_rows",
    "block_offsets_rows",
    "sentinel_pad_rows",
    "arange_blocks_row",
)


def chunk_blocks(rows: int) -> int:
    """Complete compressed blocks of one chunk form (8 or 32)."""

    return chunk_row_tiles(rows) * CHUNK_BLOCKS


def qsa_chunk_constant_rows(allocated_compressed_blocks: int, rows: int = CHUNK_ROWS) -> dict[str, torch.Tensor]:
    """Host images of the chunk constants (UINT32 rows as int64; the two bf16 select tiles as float).

    ``pool_select`` ``[32, rows]`` row i holds 0.25 at columns 4i .. 4i+3, so ``pool_select @ raw_keys`` is the block
    mean of the raw index keys (exact power-of-two products, one bf16 rounding: the decode ring's value).
    ``row_select[i]`` picks row i, so block i's compressed row becomes the one-row input of ``paged_update_cache``.
    """

    blocks = validate_qsa_cache_capacity(allocated_compressed_blocks * COMPRESS_RATIO) // COMPRESS_RATIO
    tiles = chunk_row_tiles(rows)
    block_count = chunk_blocks(rows)
    slab = is_slab_rows(rows)
    # The slab's block starts span several lane tiles (512 blocks at 2048 rows); the chunk forms one.
    block_tiles = -(-block_count // CHUNK_ROWS)
    row_index = torch.arange(rows, dtype=torch.int64).reshape(1, 1, rows, 1)
    lanes = torch.arange(block_tiles * CHUNK_ROWS, dtype=torch.int64)
    block_start_lanes = torch.where(lanes < block_count, lanes * COMPRESS_RATIO, torch.zeros_like(lanes))
    pool_select = torch.zeros(block_tiles * CHUNK_ROWS, rows)
    for block in range(block_count):
        pool_select[block, block * COMPRESS_RATIO : (block + 1) * COMPRESS_RATIO] = 1.0 / COMPRESS_RATIO
    row_selects = torch.zeros(0 if slab else block_count, CHUNK_ROWS, CHUNK_ROWS)
    for block in range(0 if slab else block_count):
        row_selects[block, 0, block] = 1.0
    if slab:
        # The slab derives its block mask by a broadcast comparison of the block index row against the per-row
        # complete-block column (no [rows, blocks] templates) and writes its compressed tiles through a page table.
        return {
            "arange32_lanes": torch.arange(rows, dtype=torch.int64).reshape(1, 1, tiles, CHUNK_ROWS),
            "block_start_lanes": block_start_lanes.reshape(1, 1, block_tiles, CHUNK_ROWS),
            "row_index_col": row_index,
            "arange_blocks_row": torch.arange(blocks, dtype=torch.int64).reshape(1, 1, 1, blocks),
            "page_offsets": torch.arange(block_tiles, dtype=torch.int64).reshape(1, 1, 1, block_tiles),
            "row_index_slots": row_index.expand(1, 1, rows, SPARSE_INDEX_CAPACITY).contiguous(),
            "arange_slots_rows": torch.arange(SPARSE_INDEX_CAPACITY, dtype=torch.int64)
            .reshape(1, 1, 1, SPARSE_INDEX_CAPACITY)
            .expand(1, 1, rows, SPARSE_INDEX_CAPACITY)
            .contiguous(),
            "all_ones_rows": torch.full((1, 1, rows, SPARSE_INDEX_CAPACITY), ALL_ONES_U32, dtype=torch.int64),
            "block_offsets_rows": qsa_row_constants()["block_offsets"].expand(1, 1, rows, TOKEN_BUDGET).contiguous(),
            "sentinel_pad_rows": qsa_row_constants()["sentinel_pad"]
            .expand(1, 1, rows, SPARSE_INDEX_CAPACITY - TOKEN_BUDGET)
            .contiguous(),
            "pool_select": pool_select.reshape(1, 1, block_tiles * CHUNK_ROWS, rows),
            "row_selects": row_selects.reshape(0, 1, 1, CHUNK_ROWS, CHUNK_ROWS),
        }
    return {
        "arange32_lanes": torch.arange(rows, dtype=torch.int64).reshape(1, 1, tiles, CHUNK_ROWS),
        "block_start_lanes": block_start_lanes.reshape(1, 1, 1, CHUNK_ROWS),
        "row_index_blocks": row_index.expand(1, 1, rows, blocks).contiguous(),
        "arange_blocks_rows": torch.arange(blocks, dtype=torch.int64)
        .reshape(1, 1, 1, blocks)
        .expand(1, 1, rows, blocks)
        .contiguous(),
        "row_index_slots": row_index.expand(1, 1, rows, SPARSE_INDEX_CAPACITY).contiguous(),
        "arange_slots_rows": torch.arange(SPARSE_INDEX_CAPACITY, dtype=torch.int64)
        .reshape(1, 1, 1, SPARSE_INDEX_CAPACITY)
        .expand(1, 1, rows, SPARSE_INDEX_CAPACITY)
        .contiguous(),
        "all_ones_rows": torch.full((1, 1, rows, SPARSE_INDEX_CAPACITY), ALL_ONES_U32, dtype=torch.int64),
        "block_offsets_rows": qsa_row_constants()["block_offsets"].expand(1, 1, rows, TOKEN_BUDGET).contiguous(),
        "sentinel_pad_rows": qsa_row_constants()["sentinel_pad"]
        .expand(1, 1, rows, SPARSE_INDEX_CAPACITY - TOKEN_BUDGET)
        .contiguous(),
        "pool_select": pool_select.reshape(1, 1, CHUNK_ROWS, rows),
        "row_selects": row_selects.reshape(block_count, 1, 1, CHUNK_ROWS, CHUNK_ROWS),
    }


# The slab keeps at most this many bytes of hoisted QSA block masks (rows / 512 masks of [512, blocks] BF16: 32 MiB at
# a 32k context, 256 MiB at 256k); past it, or when the free DRAM after the build would not hold the masks plus the
# slab's working set, the slab derives the masks per layer instead. 256 MiB at TP=8, main's 64 MiB at TP=4.
HOISTED_MASK_BYTES_MAX = (256 if TP_SIZE >= 8 else 64) << 20


def _mib(value: int) -> str:
    return f"{value / 2**20:.1f} MiB"


def hoisted_mask_bytes(rows: int, blocks: int) -> int:
    """The bytes of a slab's hoisted block masks: one BF16 ``[512, blocks]`` mask per 512-row score block."""

    return (rows // SLAB_SCORE_BLOCK_ROWS) * SLAB_SCORE_BLOCK_ROWS * blocks * 2


@dataclass(frozen=True)
class Qwen38HoistedMaskAdmission:
    """Whether a slab hoists its QSA block masks (derived once per slab) and the numbers the decision was taken
    on: the masks' bytes against ``HOISTED_MASK_BYTES_MAX``, and the free DRAM per device after the build against the
    masks plus the slab's working set (``prefill_dense.slab_working_set_bytes``, the dense admission's term).  ``hoist``
    False leaves the masks to the per-layer derivation; ``reason`` says why either way."""

    hoist: bool
    rows: int
    blocks: int
    mask_bytes: int
    limit_bytes: int
    free_bytes_per_device: int | None
    slab_working_set_bytes: int | None
    reason: str


def admit_hoisted_masks(
    rows: int,
    blocks: int,
    *,
    free_bytes_per_device: int | None = None,
    slab_working_set: int | None = None,
    limit: int | None = None,
) -> Qwen38HoistedMaskAdmission:
    """The hoist admission on numbers alone (no device): the masks fit the cap and, when the free DRAM is given, the
    free bytes hold the masks plus the slab's working set; otherwise the per-layer form, with the numbers."""

    mib = _mib
    limit = HOISTED_MASK_BYTES_MAX if limit is None else limit
    mask_bytes = hoisted_mask_bytes(rows, blocks)
    numbers = dict(
        rows=rows,
        blocks=blocks,
        mask_bytes=mask_bytes,
        limit_bytes=limit,
        free_bytes_per_device=free_bytes_per_device,
        slab_working_set_bytes=slab_working_set,
    )
    masks = f"{mib(mask_bytes)} of hoisted QSA block masks per slab ({rows} rows, {blocks} blocks)"
    if mask_bytes > limit:
        return Qwen38HoistedMaskAdmission(
            hoist=False,
            reason=f"{masks} exceed the {mib(limit)} cap (HOISTED_MASK_BYTES_MAX): the masks are derived per layer",
            **numbers,
        )
    if free_bytes_per_device is not None:
        if slab_working_set is None:
            raise ValueError("the hoist admission on free DRAM needs the slab's working-set term")
        needed = mask_bytes + slab_working_set
        if free_bytes_per_device < needed:
            return Qwen38HoistedMaskAdmission(
                hoist=False,
                reason=(
                    f"{masks} plus the slab's {mib(slab_working_set)} working set = {mib(needed)} exceed the "
                    f"{mib(free_bytes_per_device)} of DRAM free per device after the build: the masks are derived "
                    "per layer"
                ),
                **numbers,
            )
        return Qwen38HoistedMaskAdmission(
            hoist=True,
            reason=(
                f"{masks} within the {mib(limit)} cap; {mib(free_bytes_per_device)} free per device hold them plus "
                f"the slab's {mib(slab_working_set)} working set"
            ),
            **numbers,
        )
    return Qwen38HoistedMaskAdmission(hoist=True, reason=f"{masks} within the {mib(limit)} cap", **numbers)


def slab_hoisted_mask_admission(mesh_device, rows: int, blocks: int) -> Qwen38HoistedMaskAdmission | None:
    """The slab's hoist decision, taken once when its QSA chunk constants are built (after the build, before the
    slab runs): None when the rows are not a slab's, else :func:`admit_hoisted_masks` on the allocator's free DRAM
    per device at that point and the slab's working-set term.  Every slab of the process then follows the one
    decision (the trace never branches on it)."""

    if not is_slab_rows(rows):
        return None
    view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM)
    free = int(view.total_bytes_free_per_bank) * int(view.num_banks)
    admission = admit_hoisted_masks(
        rows, blocks, free_bytes_per_device=free, slab_working_set=slab_working_set_bytes(rows)
    )
    logger.info(
        "prefill slab QSA block masks {}: {}", "hoisted" if admission.hoist else "derived per layer", admission.reason
    )
    return admission


@dataclass(frozen=True)
class Qwen38TTNNQSAChunkConstants:
    """Replicated constants of one chunk form, one set per model per row count.

    UINT32 ROW_MAJOR: the lane rows added to the position's index row for the RoPE lookups, the ``[1,1,rows,blocks]``
    and ``[1,1,rows,2080]`` same-shape templates of the per-row geometry and the 1-row index rows repeated per row.
    BF16 TILE: ``pool_select``, the ``row_selects`` (see :func:`qsa_chunk_constant_rows`) and the zero V half of the
    sparse_sdpa query rows.
    """

    allocated_compressed_blocks: int
    rows: int
    arange32_lanes: Any
    block_start_lanes: Any
    row_index_blocks: Any
    arange_blocks_rows: Any
    row_index_slots: Any
    arange_slots_rows: Any
    all_ones_rows: Any
    block_offsets_rows: Any
    sentinel_pad_rows: Any
    pool_select: Any
    row_selects: tuple[Any, ...]
    zero_value_half_rows: Any
    # The slab's mask operands (UINT32 TILE ``[1,1,1,blocks]`` and ROW_MAJOR ``[1,1,rows,1]``) and its page-table
    # offsets (``[1,1,1,btiles]`` ROW_MAJOR); None for the chunk forms, whose ``row_index_blocks`` /
    # ``arange_blocks_rows`` templates are None for the slab.
    arange_blocks_row: Any = None
    row_index_col: Any = None
    page_offsets: Any = None
    # The slab's hoist decision for its QSA block masks, taken once here by slab_hoisted_mask_admission; None for
    # the chunk forms.  derive_qsa_chunk_inputs hoists the masks when it says so and leaves them to the layers
    # otherwise.
    hoist_masks: Qwen38HoistedMaskAdmission | None = None
    # The slab's padded-pass row mask (UINT32 ROW_MAJOR ``[1,1,rows,1]``, host-written by ``write_chunk_pad``: 1 for a real
    # row, 0 for a pad row; all ones on a full pass).  A pad row's complete-block count is zeroed, so every block of its
    # score row is hidden (exactly the mask value, whatever the pad row's query) and its top-k block ids are the same for
    # every pad content: the block-shared attention kernel builds one block union per tile of queries, so a real row of the
    # boundary tile would otherwise see the pad rows' content-dependent selections through the union's chunking.
    pad_rows_col: Any = None
    # The slab on the fused selection and attention (ttnn/fused/slab_qsa): the per-head score gates ``[1,1,rows / TP,4]``
    # and rows / 4 as a UINT32 scalar; the masks and the sparse index rows of the composed form are not built. None: composed.
    index_gates: Any = None
    slab_blocks: Any = None

    @property
    def block_tiles(self) -> int:
        """Lane tiles of the block starts (1 for the chunk forms, 16 at 2048 rows)."""

        return int(_shape(self.block_start_lanes)[2])

    @classmethod
    def build(
        cls,
        mesh_device,
        mesh_contract: Qwen38MeshContract,
        allocated_compressed_blocks: int,
        *,
        rows: int = CHUNK_ROWS,
        fused_slab: bool = False,
    ) -> "Qwen38TTNNQSAChunkConstants":
        """A slab's hoist admission is taken here; ``fused_slab`` builds the slab for the fused selection and attention
        (unpaged caches only) and none of the composed form's row templates."""

        mesh_contract.validate_mesh(mesh_device)
        host = qsa_chunk_constant_rows(allocated_compressed_blocks, rows)
        slab = is_slab_rows(rows)
        blocks = int((host["arange_blocks_row"] if slab else host["row_index_blocks"]).shape[-1])
        fused_slab = fused_slab and slab
        hoist_masks = slab_hoisted_mask_admission(mesh_device, rows, blocks) if slab and not fused_slab else None
        if fused_slab:
            for name in SLAB_COMPOSED_CONSTANTS:
                host.pop(name)
        uploaded: list[Any] = []

        def upload_uint32(name: str, layout=ttnn.ROW_MAJOR_LAYOUT):
            if name not in host:
                return None
            tensor = _upload_uint32(mesh_device, mesh_contract, host[name], layout=layout)
            uploaded.append(tensor)
            return tensor

        def upload_bf16(values: torch.Tensor, label: str):
            tensor = ttnn.from_torch(
                values.to(torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
            )
            uploaded.append(tensor)
            _require_shape(tensor, tuple(values.shape), label)
            mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)
            return tensor

        try:
            return cls(
                allocated_compressed_blocks=blocks,
                rows=rows,
                arange32_lanes=upload_uint32("arange32_lanes"),
                block_start_lanes=upload_uint32("block_start_lanes"),
                row_index_blocks=upload_uint32("row_index_blocks"),
                arange_blocks_rows=upload_uint32("arange_blocks_rows"),
                row_index_slots=upload_uint32("row_index_slots"),
                arange_slots_rows=upload_uint32("arange_slots_rows"),
                all_ones_rows=upload_uint32("all_ones_rows"),
                block_offsets_rows=upload_uint32("block_offsets_rows"),
                sentinel_pad_rows=upload_uint32("sentinel_pad_rows"),
                pool_select=upload_bf16(host["pool_select"], "QSA chunk pool select"),
                row_selects=tuple(
                    upload_bf16(host["row_selects"][block], f"QSA chunk row select {block}")
                    for block in range(0 if slab else chunk_blocks(rows))
                ),
                zero_value_half_rows=(
                    None
                    if fused_slab
                    else upload_bf16(
                        torch.zeros(1, QUERY_HEADS_PER_DEVICE, rows, HEAD_DIM), "QSA chunk zero value half rows"
                    )
                ),
                index_gates=(
                    upload_bf16(
                        torch.full((1, 1, rows // TP_SIZE, INDEX_QUERY_HEADS), INDEX_HEAD_DIM**-0.5),
                        "QSA slab index gates",
                    )
                    if fused_slab
                    else None
                ),
                slab_blocks=(
                    _upload_uint32(
                        mesh_device,
                        mesh_contract,
                        torch.full((1, 1, 1, 1), rows // COMPRESS_RATIO),
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                    )
                    if fused_slab
                    else None
                ),
                arange_blocks_row=upload_uint32("arange_blocks_row", ttnn.TILE_LAYOUT),
                row_index_col=upload_uint32("row_index_col"),
                page_offsets=upload_uint32("page_offsets"),
                hoist_masks=hoist_masks,
                pad_rows_col=(
                    _upload_uint32(mesh_device, mesh_contract, torch.ones(1, 1, rows, 1), layout=ttnn.ROW_MAJOR_LAYOUT)
                    if slab
                    else None
                ),
            )
        except BaseException:
            _deallocate(*uploaded)
            raise

    def deallocate(self) -> None:
        _deallocate(
            *(
                tensor
                for tensor in (
                    self.pad_rows_col,
                    self.index_gates,
                    self.slab_blocks,
                    self.arange32_lanes,
                    self.block_start_lanes,
                    self.row_index_blocks,
                    self.arange_blocks_rows,
                    self.row_index_slots,
                    self.arange_slots_rows,
                    self.all_ones_rows,
                    self.block_offsets_rows,
                    self.sentinel_pad_rows,
                    self.pool_select,
                    *self.row_selects,
                    self.zero_value_half_rows,
                    self.arange_blocks_row,
                    self.row_index_col,
                    self.page_offsets,
                )
                if tensor is not None
            )
        )


@dataclass(frozen=True)
class Qwen38TTNNQSAChunkInputs:
    """Per-chunk device tensors derived from the position; shared by all QSA layers.

    ``kv_block_start`` UINT32 ``[1,1,1,1]`` (= P), ``block_index_i32`` rows / 4 INT32 ``[1]`` (P/4 + i; the 32-row
    forms, one ``paged_update_cache`` per compressed block), ``compressed_tile_i32`` INT32 ``[1,1]`` (= P / 128; the
    128-row chunk's page table: its 32 compressed rows are one tile-aligned block of the cache, written by one
    ``paged_fill_cache``), ``indexer_neg_mask`` BF16 ROW_MAJOR ``[1,1,rows,blocks]`` and the UINT32 ROW_MAJOR
    ``[1,1,rows,2080]`` ``row_keep_bits`` / ``row_fill``: row j is the 1-row input at position P + j.
    """

    rows: int
    kv_block_start: Any
    block_index_i32: tuple[Any, ...]
    indexer_neg_mask: Any
    row_keep_bits: Any
    row_fill: Any
    compressed_tile_i32: Any = None
    # The slab: per row j the complete-block count (P + j + 1) // 4 as a UINT32 TILE column ``[1,1,rows,1]``; its
    # block mask is derived from it per score block (``indexer_neg_mask`` is None).
    complete_blocks_col: Any = None
    # The slab when its hoist is admitted: the causal block mask of every SLAB_SCORE_BLOCK_ROWS-row score block, BF16
    # ROW_MAJOR ``[1,1,512,blocks]``, derived once from ``complete_blocks_col`` and read by every QSA layer.
    block_masks: tuple[Any, ...] = ()
    # The fused slab: P / 4 + rows / 4, the compressed blocks its queries rank (UINT32 ``[1,1,1,1]``); of the other inputs
    # it carries ``kv_block_start`` and ``compressed_tile_i32`` only.
    valid_blocks: Any = None

    def deallocate(self) -> None:
        _deallocate(
            self.valid_blocks,
            self.kv_block_start,
            *self.block_index_i32,
            self.indexer_neg_mask,
            self.row_keep_bits,
            self.row_fill,
            self.compressed_tile_i32,
            self.complete_blocks_col,
            *self.block_masks,
        )


def _derive_fused_slab_inputs(
    position_scalar, high27_mask, chunk: Qwen38TTNNQSAChunkConstants
) -> Qwen38TTNNQSAChunkInputs:
    """The fused slab's inputs: P, the compressed tiles' page table (as :func:`_derive_slab_tile_inputs`) and the ranked
    block count; the programs of ttnn/fused/slab_qsa derive everything per row from P."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    tile_index = ttnn.bitwise_right_shift(position_scalar, 7, memory_config=dram)
    tile_indices = ttnn.add(chunk.page_offsets, tile_index, memory_config=dram)
    compressed_tile_i32 = ttnn.reshape(
        ttnn.typecast(tile_indices, ttnn.int32, memory_config=dram), (1, chunk.block_tiles)
    )
    complete = ttnn.bitwise_right_shift(position_scalar, 2, memory_config=dram)
    valid_blocks = ttnn.add(complete, chunk.slab_blocks, memory_config=dram)
    _deallocate(tile_index, tile_indices, complete)
    return Qwen38TTNNQSAChunkInputs(
        rows=chunk.rows,
        kv_block_start=ttnn.bitwise_and(position_scalar, high27_mask, memory_config=dram),
        block_index_i32=(),
        indexer_neg_mask=None,
        row_keep_bits=None,
        row_fill=None,
        compressed_tile_i32=compressed_tile_i32,
        valid_blocks=valid_blocks,
    )


def _derive_slab_tile_inputs(position_scalar, chunk: Qwen38TTNNQSAChunkConstants):
    """The slab's page table and complete-block column: P % 128 == 0 makes its rows / 4 compressed rows the cache's
    tiles P / 128 .. P / 128 + btiles - 1 (one ``paged_fill_cache`` page table, INT32 ``[1, btiles]``); the per-row
    complete-block count (P + j + 1) // 4 as a UINT32 TILE column ``[1,1,rows,1]`` for the broadcast block mask (the
    same exact UINT32 ops as the chunk forms' templates, on the ``[rows, 1]`` column, then one tilize)."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    tile_index = ttnn.bitwise_right_shift(position_scalar, 7, memory_config=dram)
    tile_indices = ttnn.add(chunk.page_offsets, tile_index, memory_config=dram)
    compressed_tile_i32 = ttnn.reshape(
        ttnn.typecast(tile_indices, ttnn.int32, memory_config=dram), (1, chunk.block_tiles)
    )
    _deallocate(tile_index, tile_indices)
    context_rows = ttnn.add(chunk.row_index_col, position_scalar, memory_config=dram)
    context_rows_plus = ttnn.add(context_rows, 1, memory_config=dram)
    complete_rows_rm = ttnn.bitwise_right_shift(context_rows_plus, 2, memory_config=dram)
    pad_rows_col = getattr(chunk, "pad_rows_col", None)
    if pad_rows_col is not None:
        # A padded pass's pad rows complete no block (x * 1 is exact on every real row of a full pass).
        masked_rows = ttnn.multiply(complete_rows_rm, pad_rows_col, memory_config=dram)
        _deallocate(complete_rows_rm)
        complete_rows_rm = masked_rows
    complete_blocks_col = ttnn.to_layout(complete_rows_rm, ttnn.TILE_LAYOUT, memory_config=dram)
    _deallocate(context_rows, context_rows_plus, complete_rows_rm)
    return compressed_tile_i32, complete_blocks_col


def slab_block_mask(complete_blocks_col, arange_blocks_row, start: int, value: float):
    """The causal block mask of the SLAB_SCORE_BLOCK_ROWS-row score block at ``start``: block b of row j is hidden when
    b >= complete(j), by a broadcast comparison bitwise equal to the chunk forms' row templates; ``value`` is what a
    hidden block's score gains. The per-layer and per-slab derivations share this function, so they agree bitwise."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    # A one-block slab has no sub-range: ttnn.slice over a full extent returns its input, so the column is the block.
    one_block = _shape(complete_blocks_col)[2] == SLAB_SCORE_BLOCK_ROWS
    complete_col = (
        complete_blocks_col
        if one_block
        else ttnn.slice(
            complete_blocks_col, (0, 0, start, 0), (1, 1, start + SLAB_SCORE_BLOCK_ROWS, 1), memory_config=dram
        )
    )
    invalid_bits = ttnn.ge(arange_blocks_row, complete_col, dtype=ttnn.uint32, memory_config=dram)
    invalid = ttnn.typecast(invalid_bits, ttnn.bfloat16, memory_config=dram)
    mask_tiled = ttnn.multiply(invalid, value, memory_config=dram)
    mask = ttnn.to_layout(mask_tiled, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
    _deallocate(None if one_block else complete_col, invalid_bits, invalid, mask_tiled)
    return mask


def derive_qsa_chunk_inputs(
    position_scalar,
    constants: Qwen38TTNNQSAPositionConstants,
    chunk: Qwen38TTNNQSAChunkConstants,
    *,
    completed_blocks: int | None = None,
    lane_rows: tuple[Any, Any, Any] | None = None,
    position_scalars: tuple[Any, tuple[Any, ...]] | None = None,
) -> Qwen38TTNNQSAChunkInputs:
    """:func:`derive_qsa_position_inputs` for the rows of a chunk: the same exact UINT32 ops on the
    same-shape templates, with ``P`` the only broadcast operand (``pos = row_index + P``).  The staging
    and ring one-hots have no chunk form: the slab and the compressed blocks are written whole.
    ``completed_blocks`` is the number of compressed block indices derived (P // 4 + i): the chunk's (eight at 32
    rows, 32 at 128 rows: the default), or the two a verify pass can complete.  A slab's block masks are derived
    here, once, when the chunk constants' hoist admission says so (``chunk.hoist_masks``). ``position_scalars`` (the
    verify rows: ``kv_block_start`` and the block indices of position_derive.verify_scalars) replaces their ops."""

    _require_shape(position_scalar, (1, 1, 1, 1), "QSA position scalar")
    if position_scalar.dtype != ttnn.uint32 or position_scalar.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise RuntimeError(f"QSA position scalar must be UINT32 ROW_MAJOR, got {tensor_metadata(position_scalar)}")
    dram = ttnn.DRAM_MEMORY_CONFIG
    u32 = ttnn.uint32
    blocks = chunk.allocated_compressed_blocks
    rows = chunk.rows
    if blocks != constants.allocated_compressed_blocks:
        raise ValueError(
            f"QSA chunk constants were built for {blocks} blocks, "
            f"the position constants for {constants.allocated_compressed_blocks}"
        )

    if getattr(chunk, "slab_blocks", None) is not None:  # (the verify rows' constants have none)
        return _derive_fused_slab_inputs(position_scalar, constants.high27_mask, chunk)

    # A prefill chunk derives its own block count (8 or 32) on its own templates; the verify rows (R <= 32, not a
    # chunk form) name theirs and read the 32-row chunk templates clamped to R rows.
    chunk_form = rows in CHUNK_ROW_COUNTS or is_slab_rows(rows)
    template_rows = rows if chunk_form else CHUNK_ROWS
    max_blocks = chunk_blocks(rows) if chunk_form else CHUNK_BLOCKS
    if completed_blocks is None:
        completed_blocks = max_blocks
    if (
        isinstance(completed_blocks, bool)
        or type(completed_blocks) is not int
        or not 1 <= completed_blocks <= max_blocks
    ):
        raise ValueError(f"QSA chunk inputs derive 1..{max_blocks} block indices, got {completed_blocks!r}")
    if position_scalars is not None:
        if chunk_form or len(position_scalars[1]) != completed_blocks:
            raise ValueError(f"precomputed position scalars serve the verify rows' {completed_blocks} block indices")
        kv_block_start = position_scalars[0]
    else:
        kv_block_start = ttnn.bitwise_and(position_scalar, constants.high27_mask, memory_config=dram)
    block_indices_i32 = []
    compressed_tile_i32 = None
    complete_blocks_col = None
    slab = is_slab_rows(template_rows)
    block_masks: tuple[Any, ...] = ()
    if slab:
        compressed_tile_i32, complete_blocks_col = _derive_slab_tile_inputs(position_scalar, chunk)
        admission = chunk.hoist_masks
        if admission is not None and admission.hoist:
            # The masks depend on P and the row index only, so they are derived once per slab (bitwise the per-layer
            # derivation: the same function on the same operands) and read by all QSA layers.  The admission
            # (slab_hoisted_mask_admission, taken once with the chunk constants) leaves them to the layers past the
            # byte cap or without the DRAM headroom.
            if (admission.rows, admission.blocks) != (template_rows, blocks):
                raise ValueError(
                    f"the hoist admission was taken for {admission.rows} rows x {admission.blocks} blocks, the slab "
                    f"derives {template_rows} x {blocks}"
                )
            block_masks = tuple(
                slab_block_mask(complete_blocks_col, chunk.arange_blocks_row, start, SLAB_SCORES_MASK_VALUE)
                for start in range(0, template_rows, SLAB_SCORE_BLOCK_ROWS)
            )
    elif template_rows == LONG_CHUNK_ROWS:
        # P % 128 == 0: the chunk's 32 compressed rows are the cache's tile P / 128, one paged_fill_cache page.
        tile_index = ttnn.bitwise_right_shift(position_scalar, 7, memory_config=dram)
        compressed_tile_i32 = ttnn.reshape(ttnn.typecast(tile_index, ttnn.int32, memory_config=dram), (1, 1))
        _deallocate(tile_index)
    elif position_scalars is not None:
        block_indices_i32 = list(position_scalars[1])
    else:
        block_index = ttnn.bitwise_right_shift(position_scalar, 2, memory_config=dram)
        for block in range(completed_blocks):
            shifted = block_index if block == 0 else ttnn.add(block_index, block, memory_config=dram)
            block_indices_i32.append(ttnn.reshape(ttnn.typecast(shifted, ttnn.int32, memory_config=dram), (1,)))
            if block:
                _deallocate(shifted)
        _deallocate(block_index)

    # Per row j: context = P + j + 1, complete = context // 4; blocks at or past complete are masked (the slab
    # masks per score block from complete_blocks_col instead).
    indexer_neg_mask = None
    if lane_rows is not None:
        # the rows' 1-row derivations at P + j, already made (verify rows: the fused lane derive)
        indexer_neg_mask, row_keep_bits, row_fill = lane_rows
    elif not slab:
        context_blocks = ttnn.add(chunk.row_index_blocks, position_scalar, memory_config=dram)
        context_blocks_plus = ttnn.add(context_blocks, 1, memory_config=dram)
        complete_blocks_rows = ttnn.bitwise_right_shift(context_blocks_plus, 2, memory_config=dram)
        valid_bits = ttnn.lt(chunk.arange_blocks_rows, complete_blocks_rows, dtype=u32, memory_config=dram)
        valid = ttnn.typecast(valid_bits, ttnn.bfloat16, memory_config=dram)
        invalid = ttnn.rsub(valid, 1.0, memory_config=dram)
        indexer_neg_mask = ttnn.multiply(invalid, INDEXER_MASK_VALUE, memory_config=dram)
        _deallocate(context_blocks, context_blocks_plus, complete_blocks_rows, valid_bits, valid, invalid)

    if lane_rows is None:
        # The sparse row per row j, as the 1-row chain on [1,1,32,2080] operands.
        positions = ttnn.add(chunk.row_index_slots, position_scalar, memory_config=dram)
        context_length = ttnn.add(positions, 1, memory_config=dram)
        complete_blocks = ttnn.bitwise_right_shift(context_length, 2, memory_config=dram)
        selected_blocks = ttnn.minimum(complete_blocks, BLOCK_TOPK, memory_config=dram)
        lo = ttnn.bitwise_left_shift(selected_blocks, 2, memory_config=dram)
        tail_count = ttnn.bitwise_and(context_length, COMPRESS_RATIO - 1, memory_config=dram)
        hi = ttnn.add(lo, tail_count, memory_config=dram)
        before_lo = ttnn.lt(chunk.arange_slots_rows, lo, dtype=u32, memory_config=dram)
        row_keep_bits = ttnn.multiply(before_lo, chunk.all_ones_rows, memory_config=dram)
        skipped_blocks = ttnn.subtract(complete_blocks, selected_blocks, memory_config=dram)
        tail_shift = ttnn.bitwise_left_shift(skipped_blocks, 2, memory_config=dram)
        tail_ids = ttnn.add(chunk.arange_slots_rows, tail_shift, memory_config=dram)
        from_lo = ttnn.ge(chunk.arange_slots_rows, lo, dtype=u32, memory_config=dram)
        before_hi = ttnn.lt(chunk.arange_slots_rows, hi, dtype=u32, memory_config=dram)
        tail_bits = ttnn.multiply(from_lo, before_hi, memory_config=dram)
        row_tail_fill = ttnn.multiply(tail_ids, tail_bits, memory_config=dram)
        from_hi = ttnn.ge(chunk.arange_slots_rows, hi, dtype=u32, memory_config=dram)
        row_sentinel_bits = ttnn.multiply(from_hi, chunk.all_ones_rows, memory_config=dram)
        row_fill = ttnn.bitwise_or(row_tail_fill, row_sentinel_bits, memory_config=dram)
        _deallocate(
            positions,
            context_length,
            complete_blocks,
            selected_blocks,
            lo,
            tail_count,
            hi,
            before_lo,
            skipped_blocks,
            tail_shift,
            tail_ids,
            from_lo,
            before_hi,
            tail_bits,
            row_tail_fill,
            from_hi,
            row_sentinel_bits,
        )
    inputs = Qwen38TTNNQSAChunkInputs(
        rows=template_rows,
        kv_block_start=kv_block_start,
        block_index_i32=tuple(block_indices_i32),
        indexer_neg_mask=indexer_neg_mask,
        row_keep_bits=row_keep_bits,
        row_fill=row_fill,
        compressed_tile_i32=compressed_tile_i32,
        complete_blocks_col=complete_blocks_col,
        block_masks=block_masks,
    )
    for name, tensor, shape, dtype, layout in (
        ("kv_block_start", kv_block_start, (1, 1, 1, 1), u32, ttnn.ROW_MAJOR_LAYOUT),
        *(
            (
                (
                    "indexer_neg_mask",
                    indexer_neg_mask,
                    (1, 1, template_rows, blocks),
                    ttnn.bfloat16,
                    ttnn.ROW_MAJOR_LAYOUT,
                ),
            )
            if indexer_neg_mask is not None
            else (("complete_blocks_col", complete_blocks_col, (1, 1, template_rows, 1), u32, ttnn.TILE_LAYOUT),)
        ),
        *(
            (f"block_masks[{i}]", mask, (1, 1, SLAB_SCORE_BLOCK_ROWS, blocks), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
            for i, mask in enumerate(block_masks)
        ),
        ("row_keep_bits", row_keep_bits, (1, 1, template_rows, SPARSE_INDEX_CAPACITY), u32, ttnn.ROW_MAJOR_LAYOUT),
        ("row_fill", row_fill, (1, 1, template_rows, SPARSE_INDEX_CAPACITY), u32, ttnn.ROW_MAJOR_LAYOUT),
        *(
            (f"block_index_i32[{i}]", t, (1,), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
            for i, t in enumerate(block_indices_i32)
        ),
        *(
            (
                (
                    "compressed_tile_i32",
                    compressed_tile_i32,
                    (1, chunk.block_tiles if slab else 1),
                    ttnn.int32,
                    ttnn.ROW_MAJOR_LAYOUT,
                ),
            )
            if compressed_tile_i32 is not None
            else ()
        ),
    ):
        _require_shape(tensor, shape, f"QSA chunk input {name}")
        if tensor.dtype != dtype or tensor.layout != layout:
            raise RuntimeError(
                f"QSA chunk input {name} must be {dtype} {layout} {list(shape)}, got {tensor_metadata(tensor)}"
            )
    return inputs


def emulate_qsa_chunk_inputs(
    position: int, *, allocated_compressed_blocks: int, rows: int = CHUNK_ROWS
) -> dict[str, torch.Tensor]:
    """Torch reference of :func:`derive_qsa_chunk_inputs`: row j is :func:`emulate_qsa_position_inputs` at P + j."""

    if isinstance(position, bool) or not isinstance(position, int) or position % CHUNK_ROWS:
        raise ValueError(f"QSA chunk position must be an integer multiple of {CHUNK_ROWS}, got {position!r}")
    per_row = [
        emulate_qsa_position_inputs(position + row, allocated_compressed_blocks=allocated_compressed_blocks)
        for row in range(rows)
    ]
    slab = is_slab_rows(rows)
    long = rows == LONG_CHUNK_ROWS or slab
    inputs = {
        "kv_block_start": per_row[0]["kv_block_start"],
        # The 128-row chunk and the slab write their compressed rows as tiles (the page table below), not block by
        # block.
        "block_index_i32": tuple(
            torch.tensor([position // COMPRESS_RATIO + block], dtype=torch.int32)
            for block in range(0 if long else chunk_blocks(rows))
        ),
        "indexer_neg_mask": None if slab else torch.cat([row["indexer_neg_mask"] for row in per_row], dim=2),
        "row_keep_bits": torch.cat([row["row_keep_bits"] for row in per_row], dim=2),
        "row_fill": torch.cat([row["row_fill"] for row in per_row], dim=2),
    }
    if slab:
        block_tiles = -(-chunk_blocks(rows) // CHUNK_ROWS)
        inputs["compressed_tile_i32"] = (
            torch.arange(block_tiles, dtype=torch.int32) + position // LONG_CHUNK_ROWS
        ).reshape(1, block_tiles)
        # (P + j + 1) // 4 per row: the slab's mask operand (its mask per row j is the 1-row mask at P + j).
        inputs["complete_blocks_col"] = (
            (torch.arange(rows, dtype=torch.int64) + position + 1) // COMPRESS_RATIO
        ).reshape(1, 1, rows, 1)
    elif long:
        inputs["compressed_tile_i32"] = torch.tensor([[position // LONG_CHUNK_ROWS]], dtype=torch.int32)
    return inputs


def kept_tile_select(mesh_device, rows: int, tile: int, *, device: bool = True):
    """``[1, 1, 32, rows]`` bf16: the exact 0/1 rows ``32 tile .. 32 tile + 31`` of a ``rows``-row kept buffer; a host tensor
    with ``device=False``."""

    if not 0 <= tile < rows // CHUNK_ROWS:
        raise ValueError(f"kept tile {tile} of {rows} rows")
    host = torch.zeros(1, 1, CHUNK_ROWS, rows, dtype=torch.bfloat16)
    host[0, 0, :, tile * CHUNK_ROWS : (tile + 1) * CHUNK_ROWS] = torch.eye(CHUNK_ROWS, dtype=torch.bfloat16)
    placed = dict(device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG) if device else {}
    return ttnn.from_torch(
        host,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
        **placed,
    )


def chunk_handoff_ring_select_rows(prefilled: int) -> torch.Tensor:
    """Host image of the BF16 ``[1,1,32,32]`` 0/1 select whose matmul with the last chunk's kept raw keys is the
    raw-key ring at ``P = prefilled``: row j < prefilled % 4 picks kept row (prefilled % 32) - (prefilled % 4) + j,
    the raw key of position (prefilled & ~3) + j; every other row is zero (the ring's rows past the open block)."""

    if isinstance(prefilled, bool) or type(prefilled) is not int or prefilled < 0:
        raise ValueError(f"prefilled position count must be a non-negative int, got {prefilled!r}")
    select = torch.zeros(1, 1, CHUNK_ROWS, CHUNK_ROWS, dtype=torch.bfloat16)
    first = prefilled % CHUNK_ROWS - prefilled % COMPRESS_RATIO
    for row in range(prefilled % COMPRESS_RATIO):
        select[0, 0, row, first + row] = 1.0
    return select


def upload_ring_select_stack(mesh_device, mesh_contract: Qwen38MeshContract):
    """BF16 TILE ``[1,1,32,1024]``, row m (m = 0..3) the flattened :func:`verify_handoff_ring_select_rows` of ``P % 4 = m``
    (rows 4..31 zero): the device hand-off picks row ``P % 4`` with a one-hot matmul."""

    stack = torch.zeros(1, 1, CHUNK_ROWS, CHUNK_ROWS * CHUNK_ROWS, dtype=torch.bfloat16)
    for phase in range(COMPRESS_RATIO):
        stack[0, 0, phase] = verify_handoff_ring_select_rows(phase).reshape(-1)
    tensor = ttnn.from_torch(
        stack,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
    )
    mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)
    return tensor


def verify_handoff_ring_select_rows(position: int) -> torch.Tensor:
    """Host image of the BF16 ``[1,1,32,32]`` 0/1 select whose matmul with a verify state's raw history (rows
    0..2 = the raw keys of positions P - 3 .. P - 1) is the raw-key ring at ``P = position``: ring row j <
    P % 4 picks history row 3 - P % 4 + j, the raw key of position (P & ~3) + j; every other row is zero (the
    form :func:`chunk_handoff_ring_select_rows` leaves)."""

    if isinstance(position, bool) or type(position) is not int or position < 0:
        raise ValueError(f"position must be a non-negative int, got {position!r}")
    select = torch.zeros(1, 1, CHUNK_ROWS, CHUNK_ROWS, dtype=torch.bfloat16)
    open_rows = position % COMPRESS_RATIO
    for row in range(open_rows):
        select[0, 0, row, RAW_HISTORY_ROWS - open_rows + row] = 1.0
    return select


def verify_handoff_ring_select_table() -> torch.Tensor:
    """Host image of the BF16 ``[1,1,4,1024]`` table whose row ``P % 4`` is :func:`verify_handoff_ring_select_rows`
    flattened: the device hand-off looks it up with the device position's residue."""

    return torch.cat(
        [verify_handoff_ring_select_rows(residue).reshape(1, 1, 1, CHUNK_ROWS * CHUNK_ROWS) for residue in range(4)],
        dim=2,
    )


# --------------------------------------------------------------------------- MTP v2 verify (R = k + 1 rows at any P)
# The verify body runs the R rows P .. P + R - 1 of one pass on the chunk path's 32-row operands at an
# arbitrary P (rows R .. 31 of every tile are padding: zero hidden rows, geometry of row R - 1).  Two
# facts bound the state it touches: R <= VERIFY_MAX_ROWS rows complete at most two compressed blocks
# (P // 4 and P // 4 + 1) and span at most two 32-row KV blocks (P & ~31 and the next one).  Both blocks of
# each kind are written every pass, so the op sequence never depends on P.
VERIFY_MAX_ROWS = 6
VERIFY_COMPLETED_BLOCKS = 2
RAW_HISTORY_ROWS = COMPRESS_RATIO - 1
RAW_WINDOW_TILE_ROWS = 2 * CACHE_WRITE_ROWS
STAGE_LANE_BIAS = CACHE_WRITE_ROWS


def qsa_verify_constant_rows(rows: int, allocated_compressed_blocks: int) -> dict[str, torch.Tensor]:
    """Host images of the verify constants of one row count (UINT32 as int64; the bf16 select stack as float).

    The row index templates are clamped to ``rows - 1`` so pad rows take the last real row's geometry (finite attention,
    no position past the pass). ``stage_a_lanes[i, j] = i - j + 32`` / ``stage_b_lanes = i - j + 64`` equal
    ``P % 32 + 32`` exactly where staging row i of the current / next KV block takes new row j. Row ``P % 4`` of
    ``pool_select_stack`` pools blocks P // 4 and P // 4 + 1 from the raw window ``[history tile | new rows tile]``; a
    block that does not complete in the pass pools finite garbage the per-row mask hides until it is rewritten.
    """

    if isinstance(rows, bool) or type(rows) is not int or not 1 <= rows <= VERIFY_MAX_ROWS:
        raise ValueError(f"QSA verify path admits 1..{VERIFY_MAX_ROWS} rows, got {rows!r}")
    blocks = validate_qsa_cache_capacity(allocated_compressed_blocks * COMPRESS_RATIO) // COMPRESS_RATIO
    clamped = torch.arange(CHUNK_ROWS, dtype=torch.int64).clamp(max=rows - 1).reshape(1, 1, CHUNK_ROWS, 1)
    lane = torch.arange(CHUNK_ROWS, dtype=torch.int64)
    offset = lane.reshape(CHUNK_ROWS, 1) - lane.reshape(1, CHUNK_ROWS)  # i - j
    new_row = lane.reshape(1, CHUNK_ROWS) < rows
    stack = torch.zeros(CHUNK_ROWS, CHUNK_ROWS * RAW_WINDOW_TILE_ROWS)
    for remainder in range(COMPRESS_RATIO):
        select = torch.zeros(CHUNK_ROWS, RAW_WINDOW_TILE_ROWS)
        for lane_in_block in range(COMPRESS_RATIO):
            if lane_in_block < remainder:
                select[0, RAW_HISTORY_ROWS - remainder + lane_in_block] = 1.0 / COMPRESS_RATIO
            elif lane_in_block - remainder < rows:
                select[0, CACHE_WRITE_ROWS + lane_in_block - remainder] = 1.0 / COMPRESS_RATIO
            if COMPRESS_RATIO - remainder + lane_in_block < rows:
                select[1, CACHE_WRITE_ROWS + COMPRESS_RATIO - remainder + lane_in_block] = 1.0 / COMPRESS_RATIO
        stack[remainder] = select.reshape(-1)
    return {
        "row_index_blocks": clamped.expand(1, 1, CHUNK_ROWS, blocks).contiguous(),
        "row_index_slots": clamped.expand(1, 1, CHUNK_ROWS, SPARSE_INDEX_CAPACITY).contiguous(),
        "stage_a_lanes": torch.where(new_row, offset + STAGE_LANE_BIAS, torch.zeros_like(offset)).reshape(
            1, 1, CHUNK_ROWS, CHUNK_ROWS
        ),
        "stage_b_lanes": torch.where(new_row, offset + 2 * STAGE_LANE_BIAS, torch.zeros_like(offset)).reshape(
            1, 1, CHUNK_ROWS, CHUNK_ROWS
        ),
        "arange32_row": lane.reshape(1, 1, 1, CHUNK_ROWS),
        "pool_select_stack": stack.reshape(1, 1, CHUNK_ROWS, CHUNK_ROWS * RAW_WINDOW_TILE_ROWS),
        "rows_u32": torch.tensor([[[[rows]]]], dtype=torch.int64),
        "clamped_lanes_row": clamped.reshape(1, 1, 1, CHUNK_ROWS),
        "zero_lanes_row": torch.zeros((1, 1, 1, CHUNK_ROWS), dtype=torch.int64),
    }


# --------------------------------------------------------------------------- batched lanes (32 rows)
# B lanes decode together in one 32-row tile (row u = lane u; the position row carries P_u). The KV cache is one
# [1,1,B*C,512] ROW_MAJOR tensor with lane u at rows [uC, (u+1)C): sparse_sdpa reads one cache by absolute row id, so
# every id of row u carries the offset u*C. The compressed cache is [B,1,blocks+32,128] (user u = lane u); staging and
# the raw-key ring are per-lane slot tiles written by exact 0/1 selection matmuls.

INDEXER_FORMS = ("wide", "per_lane")
LANE_CORE_GRID_WIDTH = 8


@dataclass(frozen=True)
class Qwen38LanePaging:
    """Opt-in PAGED KV of the plain lane body: every QSA layer's lane cache is one pool
    ``[1,1,num_pages*page_size,512]`` and a persistent int32 page table ``[1,1,32,max_blocks]`` (row u = lane u,
    idle rows 0) maps lane-local token ``v`` to pool row ``table[u][v >> log2(page_size)] * page_size + v % page_size``.
    Page 0 is the reserved scratch page (never handed to a lane; the idle rows' writes land there)."""

    page_size: int
    num_pages: int
    max_blocks: int

    def validate(self, allocated_context: int) -> "Qwen38LanePaging":
        for name in ("page_size", "num_pages", "max_blocks"):
            value = getattr(self, name)
            if isinstance(value, bool) or type(value) is not int:
                raise ValueError(f"lane paging {name} must be an int, got {value!r}")
        if self.page_size < ttnn.TILE_SIZE or self.page_size & (self.page_size - 1):
            raise ValueError(f"lane paging page_size must be a power of two >= {ttnn.TILE_SIZE}, got {self.page_size}")
        if self.max_blocks < 8 or self.max_blocks % 8:
            raise ValueError(f"lane paging max_blocks must be a positive multiple of 8, got {self.max_blocks}")
        if self.max_blocks * self.page_size < allocated_context:
            raise ValueError(
                f"lane paging max_blocks {self.max_blocks} x page_size {self.page_size} must cover the allocated "
                f"context {allocated_context}"
            )
        if self.num_pages < 2:
            raise ValueError(f"lane paging num_pages must be >= 2 (page 0 is scratch), got {self.num_pages}")
        return self

    @property
    def pool_rows(self) -> int:
        return self.num_pages * self.page_size


PAGED_INDEX_WINDOW_ROWS = 128


def paged_table_width(allocated_context: int, page_size: int) -> int:
    """Page-table width W = roundup8(ceil((C + 128) / page_size)): W * page_size >= C + 128, so the indexer's window
    tile past the last context tile falls on a padding entry (the scratch page)."""

    blocks = -(-(allocated_context + PAGED_INDEX_WINDOW_ROWS) // page_size)
    return -(-blocks // 8) * 8


def validate_index_paging(paging: Qwen38LanePaging, allocated_context: int) -> Qwen38LanePaging:
    """The paging of the generic chain's KV and index pools: ``page_size`` a power of two in [128, 4096] (one index
    page = ``page_size / 4`` rows, a whole number of tiles), ``max_blocks`` a multiple of 8 covering
    ``allocated_context`` plus the index window."""

    paging.validate(allocated_context)
    if not 128 <= paging.page_size <= 4096:
        raise ValueError(f"index paging page_size must be a power of two in [128, 4096], got {paging.page_size}")
    if paging.max_blocks * paging.page_size < allocated_context + PAGED_INDEX_WINDOW_ROWS:
        raise ValueError(
            f"index paging max_blocks {paging.max_blocks} x page_size {paging.page_size} must cover the allocated "
            f"context {allocated_context} plus {PAGED_INDEX_WINDOW_ROWS} window rows"
        )
    return paging


def lane_kv_offsets(lanes: int, allocated_context: int, *, paged: bool = False) -> list[int]:
    """Row offset of every lane's KV region in the flat cache: ``u * C`` for the active lanes, 0 for idle rows (their
    ids then point into lane 0's region, always in range)."""

    lanes = require_lane_count(lanes, label="QSA lane count")
    capacity = validate_qsa_cache_capacity(allocated_context)
    if paged:  # lane-local ids: the page table carries the lane's region
        return [0] * MAX_LANES
    return [lane * capacity if lane < lanes else 0 for lane in range(MAX_LANES)]


def qsa_lane_constant_rows(lanes: int, allocated_context: int, *, paged: bool = False) -> dict[str, torch.Tensor]:
    """Host images of the lane constants (UINT32 rows as int64; the bf16 select tiles as float).

    ``arange32_tile`` ``[1,1,32,32]`` element ``(r, u) = r``; ``lane_indicator`` ``[1,B,32,32]`` element
    ``(u; r, c) = c == u``; ``kv_offsets_row`` ``[1,1,1,32]`` lane ``u = u*C`` (0 past the active lanes);
    ``block_offsets_lanes`` ``[1,1,32,2048]`` and ``arange_slots_lanes`` ``[1,1,32,2080]``: the chunk's rows plus
    row ``u``'s offset.
    """

    offsets = torch.tensor(lane_kv_offsets(lanes, allocated_context, paged=paged), dtype=torch.int64)
    rows = torch.arange(MAX_LANES, dtype=torch.int64)
    indicator = torch.zeros(1, lanes, MAX_LANES, MAX_LANES)
    for lane in range(lanes):
        indicator[0, lane, :, lane] = 1.0
    return {
        "arange32_tile": rows.reshape(1, 1, MAX_LANES, 1).expand(1, 1, MAX_LANES, MAX_LANES).contiguous(),
        "lane_indicator": indicator,
        "kv_offsets_row": offsets.reshape(1, 1, 1, MAX_LANES),
        "block_offsets_lanes": qsa_row_constants()["block_offsets"].reshape(1, 1, 1, TOKEN_BUDGET)
        + offsets.reshape(1, 1, MAX_LANES, 1),
        "arange_slots_lanes": torch.arange(SPARSE_INDEX_CAPACITY, dtype=torch.int64).reshape(1, 1, 1, -1)
        + offsets.reshape(1, 1, MAX_LANES, 1),
    }


def lane_core_range_set(lanes: int):
    """``lanes`` cores row-wise over an 8-wide grid: one compressed-row user per core for ``paged_update_cache``."""

    lanes = require_lane_count(lanes, label="QSA lane count")
    return ttnn.num_cores_to_corerangeset(
        lanes, ttnn.CoreCoord(LANE_CORE_GRID_WIDTH, -(-lanes // LANE_CORE_GRID_WIDTH)), True
    )


@dataclass(frozen=True)
class Qwen38TTNNQSALaneConstants:
    """Replicated constants of one lane count, one set per model (see :func:`qsa_lane_constant_rows`).

    UINT32 TILE ``arange32_tile``; BF16 TILE ``lane_indicator``; UINT32 ROW_MAJOR ``kv_offsets_row``,
    ``block_offsets_lanes``, ``arange_slots_lanes``; ``compressed_rows_memory_config`` height-shards the
    ``[1,B,1,128]`` compressed rows one user per core; ``indexer_form`` picks the wide or the per-lane indexer.
    PAGED (``paging`` / ``page_table`` / ``page_size``, the plain lane body only): the three offset constants carry
    ZERO lane offsets (lane-local ids) and ``page_table`` (INT32 ROW_MAJOR ``[1,1,32,max_blocks]``, host-written in
    place, fixed address) is the one page table every QSA layer's selection row and KV write read.
    """

    lanes: int
    allocated_context: int
    indexer_form: str
    arange32_tile: Any
    lane_indicator: Any
    kv_offsets_row: Any
    block_offsets_lanes: Any
    arange_slots_lanes: Any
    compressed_rows_memory_config: Any
    paging: Qwen38LanePaging | None = None
    page_table: Any = None
    # False on a bucket view: ``page_table`` is the parent's (shared), so :meth:`deallocate` leaves it.
    owns_page_table: bool = True

    @property
    def page_size(self) -> int:
        return 0 if self.paging is None else self.paging.page_size

    @classmethod
    def build(
        cls,
        mesh_device,
        mesh_contract: Qwen38MeshContract,
        *,
        lanes: int,
        allocated_context: int,
        indexer_form: str = "wide",
        paging: Qwen38LanePaging | None = None,
    ) -> "Qwen38TTNNQSALaneConstants":
        mesh_contract.validate_mesh(mesh_device)
        lanes = require_lane_count(lanes, label="QSA lane count")
        allocated_context = validate_qsa_cache_capacity(allocated_context)
        if indexer_form not in INDEXER_FORMS:
            raise ValueError(f"QSA lane indexer form must be one of {INDEXER_FORMS}, got {indexer_form!r}")
        if paging is not None:
            paging.validate(allocated_context)
        host = qsa_lane_constant_rows(lanes, allocated_context, paged=paging is not None)
        uploaded: list[Any] = []

        def upload_uint32(name: str, layout):
            tensor = _upload_uint32(mesh_device, mesh_contract, host[name], layout=layout)
            uploaded.append(tensor)
            return tensor

        try:
            indicator = ttnn.from_torch(
                host["lane_indicator"].to(torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
            )
            uploaded.append(indicator)
            _require_shape(indicator, (1, lanes, MAX_LANES, MAX_LANES), "QSA lane indicator")
            mesh_contract.validate_tensor(indicator, placement=TensorPlacement.REPLICATED)
            page_table = None
            if paging is not None:
                page_table = ttnn.from_torch(
                    torch.zeros(1, 1, MAX_LANES, paging.max_blocks, dtype=torch.int32),
                    dtype=ttnn.int32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=mesh_device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
                )
                uploaded.append(page_table)
                mesh_contract.validate_tensor(page_table, placement=TensorPlacement.REPLICATED)
            return cls(
                lanes=lanes,
                allocated_context=allocated_context,
                indexer_form=indexer_form,
                arange32_tile=upload_uint32("arange32_tile", ttnn.TILE_LAYOUT),
                lane_indicator=indicator,
                kv_offsets_row=upload_uint32("kv_offsets_row", ttnn.ROW_MAJOR_LAYOUT),
                block_offsets_lanes=upload_uint32("block_offsets_lanes", ttnn.ROW_MAJOR_LAYOUT),
                arange_slots_lanes=upload_uint32("arange_slots_lanes", ttnn.ROW_MAJOR_LAYOUT),
                compressed_rows_memory_config=ttnn.create_sharded_memory_config(
                    (ttnn.TILE_SIZE, INDEX_HEAD_DIM),
                    lane_core_range_set(lanes),
                    ttnn.ShardStrategy.HEIGHT,
                    ttnn.ShardOrientation.ROW_MAJOR,
                    use_height_and_width_as_shard_shape=True,
                ),
                paging=paging,
                page_table=page_table,
            )
        except BaseException:
            _deallocate(*uploaded)
            raise

    @classmethod
    def build_view(
        cls,
        mesh_device,
        mesh_contract: Qwen38MeshContract,
        parent: "Qwen38TTNNQSALaneConstants",
        *,
        lanes: int,
        allocated_context: int | None = None,
    ) -> "Qwen38TTNNQSALaneConstants":
        """Constants of a ``lanes``-lane bucket view over the paged 32-lane ``parent``.

        The view shares the parent's one page table (host writes to it reach every bucket) and does not own it; its
        other constants are built at ``lanes`` lanes with the parent's indexer form and paging, and the parent's context
        or a narrower ``allocated_context`` (a context-width set, a whole number of ``LANE_CONTEXT_STEP``)."""

        context = parent.allocated_context if allocated_context is None else allocated_context
        if parent.paging is None:
            raise ValueError("a QSA lane constants view needs a paged parent")
        if context != parent.allocated_context and (context > parent.allocated_context or context % LANE_CONTEXT_STEP):
            raise ValueError(
                f"a QSA lane constants view context {context} must be a multiple of {LANE_CONTEXT_STEP} within the "
                f"parent's {parent.allocated_context}"
            )
        if parent.lanes > MAX_LANES:
            raise ValueError(
                f"a QSA lane constants view needs a parent of at most {MAX_LANES} lanes, got {parent.lanes}"
            )
        if isinstance(lanes, bool) or type(lanes) is not int or not 1 <= lanes < MAX_LANES or lanes > parent.lanes:
            raise ValueError(
                f"a QSA lane constants view takes 1 <= lanes <= {parent.lanes} (parent lanes) and < {MAX_LANES}, got {lanes!r}"
            )
        built = None
        try:
            built = cls.build(
                mesh_device,
                mesh_contract,
                lanes=lanes,
                allocated_context=context,
                indexer_form=parent.indexer_form,
                paging=parent.paging,
            )
            _deallocate(built.page_table)
            return replace(built, page_table=parent.page_table, owns_page_table=False)
        except BaseException:
            if built is not None:
                built.deallocate()
            raise

    def deallocate(self) -> None:
        _deallocate(
            self.arange32_tile,
            self.lane_indicator,
            self.kv_offsets_row,
            self.block_offsets_lanes,
            self.arange_slots_lanes,
            *(() if self.page_table is None or not self.owns_page_table else (self.page_table,)),
        )


@dataclass(frozen=True)
class Qwen38TTNNQSALaneInputs:
    """Per-step device tensors derived from the position row; shared by all QSA layers.

    Row u of each per-row field is the 1-row input at ``P_u`` (tail ids carrying lane u's KV offset). The KV and ring
    hit tiles / keep columns are the per-lane selection operands; ``kv_block_start`` (``P_u & ~31``, no lane offset)
    and ``kv_row_hit`` are what the fused QSA kernels read, so this object is the ``position`` of the fused lane body
    (:meth:`Qwen38TTNNQSA._forward_decode_lanes_fused`).
    """

    kv_row_start_row: Any
    kv_row_start_lanes: tuple[Any, ...]
    block_index_i32: Any
    kv_hit_tiles: Any
    kv_keep_col: Any
    ring_hit_tiles: Any
    ring_keep_col: Any
    indexer_neg_mask: Any
    row_keep_bits: Any
    row_fill: Any
    kv_block_start: Any
    kv_row_hit: Any

    def deallocate(self) -> None:
        _deallocate(
            self.kv_row_start_row,
            *self.kv_row_start_lanes,
            self.block_index_i32,
            self.kv_hit_tiles,
            self.kv_keep_col,
            self.ring_hit_tiles,
            self.ring_keep_col,
            self.indexer_neg_mask,
            self.row_keep_bits,
            self.row_fill,
            self.kv_block_start,
            self.kv_row_hit,
        )


@dataclass(frozen=True)
class Qwen38TTNNQSAFusedLaneInputs:
    """The fused QSA lane body's position inputs alone (the fused position derive's lane form): the five fields of
    :class:`Qwen38TTNNQSALaneInputs` the six programs read.  ``kv_block_start`` UINT32 ROW_MAJOR ``[1,1,1,32]``
    (P_u & ~31), ``kv_row_hit`` BF16 TILE ``[1,B,32,1]``, ``indexer_neg_mask`` BF16 ROW_MAJOR ``[1,1,32,blocks]``,
    ``row_keep_bits`` / ``row_fill`` UINT32 ROW_MAJOR ``[1,1,32,2080]``.  The lane chain refuses it (it needs the
    selection tiles and scalars)."""

    kv_block_start: Any
    kv_row_hit: Any
    indexer_neg_mask: Any
    row_keep_bits: Any
    row_fill: Any

    def deallocate(self) -> None:
        _deallocate(self.kv_block_start, self.kv_row_hit, self.indexer_neg_mask, self.row_keep_bits, self.row_fill)


FUSED_LANE_INPUT_FIELDS = tuple(Qwen38TTNNQSAFusedLaneInputs.__dataclass_fields__)


def derive_qsa_lane_inputs(
    position_row,
    constants: Qwen38TTNNQSAPositionConstants,
    chunk: Qwen38TTNNQSAChunkConstants,
    lanes: Qwen38TTNNQSALaneConstants,
) -> Qwen38TTNNQSALaneInputs:
    """:func:`derive_qsa_position_inputs` for the lanes of a position row: the chunk's same-shape templates with
    row u = ``P_u`` (the row reshaped to a ``[32,1]`` column and repeated along the width, no arithmetic), then the
    chunk derivation's exact UINT32 ops with lane u's KV offset in the tail ids; the one-hots compare the
    ``arange32_tile`` rows against the row's remainders (row broadcast) and become the per-lane selection tiles
    through the lane indicator (batch broadcast of the one-hot) and the keep columns through a row sum."""

    _require_shape(position_row, POSITION_INDEX_ROW_SHAPE, "QSA position row")
    if position_row.dtype != ttnn.uint32 or position_row.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise RuntimeError(f"QSA position row must be UINT32 ROW_MAJOR, got {tensor_metadata(position_row)}")
    dram = ttnn.DRAM_MEMORY_CONFIG
    u32 = ttnn.uint32
    blocks = chunk.allocated_compressed_blocks
    if blocks != constants.allocated_compressed_blocks:
        raise ValueError(
            f"QSA chunk constants were built for {blocks} blocks, "
            f"the position constants for {constants.allocated_compressed_blocks}"
        )
    if lanes.allocated_context != blocks * COMPRESS_RATIO:
        raise ValueError(
            f"QSA lane constants were built for {lanes.allocated_context} tokens, "
            f"the position constants for {blocks * COMPRESS_RATIO}"
        )
    count = lanes.lanes

    # Lane u's slab row in the flat cache, as one row and as B scalars; its compressed block as B INT32 users.
    # kv_block_start (no lane offset) is kept: the fused kernels read lane u's P_u & ~31 from it.
    kv_block_start = ttnn.bitwise_and(position_row, constants.high27_mask, memory_config=dram)
    kv_row_start_row = ttnn.add(kv_block_start, lanes.kv_offsets_row, memory_config=dram)
    kv_row_start_lanes = tuple(
        ttnn.slice(kv_row_start_row, (0, 0, 0, lane), (1, 1, 1, lane + 1), memory_config=dram) for lane in range(count)
    )
    block_index = ttnn.bitwise_right_shift(position_row, 2, memory_config=dram)
    block_index_lanes = (
        block_index
        if count == MAX_LANES
        else ttnn.slice(block_index, (0, 0, 0, 0), (1, 1, 1, count), memory_config=dram)
    )
    block_index_i32 = ttnn.reshape(ttnn.typecast(block_index_lanes, ttnn.int32, memory_config=dram), (count,))
    _deallocate(block_index, None if block_index_lanes is block_index else block_index_lanes)

    def one_hot(modulus_mask: int):
        # Row broadcast of the [1,1,1,32] remainder row over the [1,1,32,32] arange rows: element (r, u) hits when
        # r == P_u mod (mask + 1).  eq() writes 0/1 UINT32; the typecast is exact.  The lane indicator keeps column
        # u of lane u's copy (the selection tile); its row sum is that column (the hit column), and rsub(x, 1.0) is
        # exact on {0.0, 1.0}.
        remainder = ttnn.bitwise_and(position_row, modulus_mask, memory_config=dram)
        remainder_tiled = ttnn.to_layout(remainder, ttnn.TILE_LAYOUT, memory_config=dram)
        hit_bits = ttnn.eq(lanes.arange32_tile, remainder_tiled, dtype=u32, memory_config=dram)
        hit = ttnn.typecast(hit_bits, ttnn.bfloat16, memory_config=dram)
        hit_tiles = ttnn.multiply(lanes.lane_indicator, hit, memory_config=dram)
        hit_col = ttnn.sum(hit_tiles, dim=3, keepdim=True, memory_config=dram)
        keep_col = ttnn.rsub(hit_col, 1.0, memory_config=dram)
        _deallocate(remainder, remainder_tiled, hit_bits, hit)
        return hit_tiles, keep_col, hit_col

    # The KV hit column (lane u's one-hot of P_u % 32) is kept: it is the fused kernels' kv_row_hit per lane.
    kv_hit_tiles, kv_keep_col, kv_row_hit = one_hot(KV_ROW_MASK)
    ring_hit_tiles, ring_keep_col, ring_hit_col = one_hot(COMPRESS_RATIO - 1)
    _deallocate(ring_hit_col)

    # Column form of the templates: row u carries P_u along the whole width.  The column is a ROW_MAJOR view of
    # the resident row (fresh id, same buffer): never deallocated.
    lane_column = ttnn.reshape(position_row, (1, 1, MAX_LANES, 1))
    context_blocks = ttnn.repeat(lane_column, (1, 1, 1, blocks), memory_config=dram)
    positions = ttnn.repeat(lane_column, (1, 1, 1, SPARSE_INDEX_CAPACITY), memory_config=dram)

    # Per lane u: context = P_u + 1, complete = context // 4; blocks at or past complete are masked.
    context_blocks_plus = ttnn.add(context_blocks, 1, memory_config=dram)
    complete_blocks_rows = ttnn.bitwise_right_shift(context_blocks_plus, 2, memory_config=dram)
    valid_bits = ttnn.lt(chunk.arange_blocks_rows, complete_blocks_rows, dtype=u32, memory_config=dram)
    valid = ttnn.typecast(valid_bits, ttnn.bfloat16, memory_config=dram)
    invalid = ttnn.rsub(valid, 1.0, memory_config=dram)
    indexer_neg_mask = ttnn.multiply(invalid, INDEXER_MASK_VALUE, memory_config=dram)
    _deallocate(context_blocks, context_blocks_plus, complete_blocks_rows, valid_bits, valid, invalid)

    # The sparse row per lane u, as the 1-row chain on [1,1,32,2080] operands (the chunk derivation's ops); the
    # tail ids start from row u's offset arange, so they address lane u's region of the flat cache.
    context_length = ttnn.add(positions, 1, memory_config=dram)
    complete_blocks = ttnn.bitwise_right_shift(context_length, 2, memory_config=dram)
    selected_blocks = ttnn.minimum(complete_blocks, BLOCK_TOPK, memory_config=dram)
    lo = ttnn.bitwise_left_shift(selected_blocks, 2, memory_config=dram)
    tail_count = ttnn.bitwise_and(context_length, COMPRESS_RATIO - 1, memory_config=dram)
    hi = ttnn.add(lo, tail_count, memory_config=dram)
    before_lo = ttnn.lt(chunk.arange_slots_rows, lo, dtype=u32, memory_config=dram)
    row_keep_bits = ttnn.multiply(before_lo, chunk.all_ones_rows, memory_config=dram)
    skipped_blocks = ttnn.subtract(complete_blocks, selected_blocks, memory_config=dram)
    tail_shift = ttnn.bitwise_left_shift(skipped_blocks, 2, memory_config=dram)
    tail_ids = ttnn.add(lanes.arange_slots_lanes, tail_shift, memory_config=dram)
    from_lo = ttnn.ge(chunk.arange_slots_rows, lo, dtype=u32, memory_config=dram)
    before_hi = ttnn.lt(chunk.arange_slots_rows, hi, dtype=u32, memory_config=dram)
    tail_bits = ttnn.multiply(from_lo, before_hi, memory_config=dram)
    row_tail_fill = ttnn.multiply(tail_ids, tail_bits, memory_config=dram)
    from_hi = ttnn.ge(chunk.arange_slots_rows, hi, dtype=u32, memory_config=dram)
    row_sentinel_bits = ttnn.multiply(from_hi, chunk.all_ones_rows, memory_config=dram)
    row_fill = ttnn.bitwise_or(row_tail_fill, row_sentinel_bits, memory_config=dram)
    _deallocate(
        positions,
        context_length,
        complete_blocks,
        selected_blocks,
        lo,
        tail_count,
        hi,
        before_lo,
        skipped_blocks,
        tail_shift,
        tail_ids,
        from_lo,
        before_hi,
        tail_bits,
        row_tail_fill,
        from_hi,
        row_sentinel_bits,
    )
    inputs = Qwen38TTNNQSALaneInputs(
        kv_row_start_row=kv_row_start_row,
        kv_row_start_lanes=kv_row_start_lanes,
        block_index_i32=block_index_i32,
        kv_hit_tiles=kv_hit_tiles,
        kv_keep_col=kv_keep_col,
        ring_hit_tiles=ring_hit_tiles,
        ring_keep_col=ring_keep_col,
        indexer_neg_mask=indexer_neg_mask,
        row_keep_bits=row_keep_bits,
        row_fill=row_fill,
        kv_block_start=kv_block_start,
        kv_row_hit=kv_row_hit,
    )
    for name, tensor, shape, dtype, layout in (
        ("kv_row_start_row", kv_row_start_row, POSITION_INDEX_ROW_SHAPE, u32, ttnn.ROW_MAJOR_LAYOUT),
        *(
            (f"kv_row_start_lanes[{lane}]", scalar, (1, 1, 1, 1), u32, ttnn.ROW_MAJOR_LAYOUT)
            for lane, scalar in enumerate(kv_row_start_lanes)
        ),
        ("block_index_i32", block_index_i32, (count,), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
        ("kv_hit_tiles", kv_hit_tiles, (1, count, MAX_LANES, MAX_LANES), ttnn.bfloat16, ttnn.TILE_LAYOUT),
        ("kv_keep_col", kv_keep_col, (1, count, MAX_LANES, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT),
        ("ring_hit_tiles", ring_hit_tiles, (1, count, MAX_LANES, MAX_LANES), ttnn.bfloat16, ttnn.TILE_LAYOUT),
        ("ring_keep_col", ring_keep_col, (1, count, MAX_LANES, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT),
        ("indexer_neg_mask", indexer_neg_mask, (1, 1, MAX_LANES, blocks), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
        ("row_keep_bits", row_keep_bits, (1, 1, MAX_LANES, SPARSE_INDEX_CAPACITY), u32, ttnn.ROW_MAJOR_LAYOUT),
        ("row_fill", row_fill, (1, 1, MAX_LANES, SPARSE_INDEX_CAPACITY), u32, ttnn.ROW_MAJOR_LAYOUT),
        ("kv_block_start", kv_block_start, POSITION_INDEX_ROW_SHAPE, u32, ttnn.ROW_MAJOR_LAYOUT),
        ("kv_row_hit", kv_row_hit, (1, count, MAX_LANES, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT),
    ):
        _require_shape(tensor, shape, f"QSA lane input {name}")
        if tensor.dtype != dtype or tensor.layout != layout:
            raise RuntimeError(
                f"QSA lane input {name} must be {dtype} {layout} {list(shape)}, got {tensor_metadata(tensor)}"
            )
    return inputs


def emulate_qsa_lane_inputs(positions, *, allocated_compressed_blocks: int, lanes: int) -> dict[str, torch.Tensor]:
    """Torch reference of :func:`derive_qsa_lane_inputs` (same names as its tensor fields): row / user u is
    :func:`emulate_qsa_position_inputs` at ``positions[u]`` (32 lane positions, any residues: the emulation does
    not enforce the residue rule) with lane u's KV offset added to its slab row and its tail ids."""

    values = [int(value) for value in positions]
    if len(values) != MAX_LANES:
        raise ValueError(f"QSA lane emulation needs {MAX_LANES} lane positions, got {len(values)}")
    blocks = validate_qsa_cache_capacity(allocated_compressed_blocks * COMPRESS_RATIO) // COMPRESS_RATIO
    offsets = lane_kv_offsets(lanes, blocks * COMPRESS_RATIO)
    rows = [emulate_qsa_position_inputs(value, allocated_compressed_blocks=blocks) for value in values]
    slots = torch.arange(SPARSE_INDEX_CAPACITY, dtype=torch.int64).reshape(1, 1, 1, SPARSE_INDEX_CAPACITY)
    fills = []
    for lane, (value, row) in enumerate(zip(values, rows)):
        geometry = qsa_selection_geometry(value + 1)
        lo = geometry.complete_token_count
        tail = ((slots >= lo) & (slots < lo + geometry.tail_count)).to(torch.int64)
        fills.append(row["row_fill"] + offsets[lane] * tail)
    indicator = torch.zeros(1, lanes, MAX_LANES, MAX_LANES, dtype=torch.bfloat16)
    for lane in range(lanes):
        indicator[0, lane, :, lane] = 1.0
    hit = {
        name: torch.stack([rows[lane][name][0, 0] for lane in range(lanes)]).reshape(1, lanes, MAX_LANES, 1)
        for name in ("kv_row_hit", "ring_hit")
    }
    return {
        "kv_row_start_row": torch.cat([row["kv_block_start"] for row in rows], dim=3)
        + torch.tensor(offsets, dtype=torch.int64).reshape(1, 1, 1, MAX_LANES),
        "block_index_i32": torch.cat([rows[lane]["block_index_i32"] for lane in range(lanes)]),
        "kv_hit_tiles": hit["kv_row_hit"] * indicator,
        "kv_keep_col": torch.tensor(1.0, dtype=torch.bfloat16) - hit["kv_row_hit"],
        "ring_hit_tiles": hit["ring_hit"] * indicator,
        "ring_keep_col": torch.tensor(1.0, dtype=torch.bfloat16) - hit["ring_hit"],
        "indexer_neg_mask": torch.cat([row["indexer_neg_mask"] for row in rows], dim=2),
        "row_keep_bits": torch.cat([row["row_keep_bits"] for row in rows], dim=2),
        "row_fill": torch.cat(fills, dim=2),
        "kv_block_start": torch.cat([row["kv_block_start"] for row in rows], dim=3),
        "kv_row_hit": hit["kv_row_hit"],
    }


@dataclass(frozen=True)
class Qwen38TTNNQSAVerifyConstants:
    """Replicated constants of the verify path for one row count, beside one set of chunk constants.

    Exposes the six template names :func:`derive_qsa_chunk_inputs` reads (the row index templates clamped to
    ``rows``), so a verify pass's per-row masks and sparse rows are the chunk derivation on the clamped templates; plus
    the staging lane rows and ``pool_select_stack``, read with one exact one-hot matmul per pass.
    """

    rows: int
    chunk: Qwen38TTNNQSAChunkConstants
    row_index_blocks: Any
    row_index_slots: Any
    stage_a_lanes: Any
    stage_b_lanes: Any
    arange32_row: Any
    pool_select_stack: Any
    select_compute_config: Any
    rows_u32: Any = None  # R as a UINT32 ROW_MAJOR [1,1,1,1] scalar: the fused verify rows form reads it on the core
    # UINT32 ROW_MAJOR [1,1,1,32] min(j, R - 1) and zeros: the lane derive's position offsets, KV offsets and shifts
    clamped_lanes_row: Any = None
    zero_lanes_row: Any = None
    # bf16 TILE [1,4,32,64]: block r = the pool select at P % 4 = r, made once by the pass derive's one-hot matmul
    pool_selects: Any = None

    @property
    def allocated_compressed_blocks(self) -> int:
        return self.chunk.allocated_compressed_blocks

    @property
    def arange_blocks_rows(self):
        return self.chunk.arange_blocks_rows

    @property
    def arange_slots_rows(self):
        return self.chunk.arange_slots_rows

    @property
    def all_ones_rows(self):
        return self.chunk.all_ones_rows

    @classmethod
    def build(
        cls, mesh_device, mesh_contract: Qwen38MeshContract, chunk: Qwen38TTNNQSAChunkConstants, *, rows: int
    ) -> "Qwen38TTNNQSAVerifyConstants":
        mesh_contract.validate_mesh(mesh_device)
        host = qsa_verify_constant_rows(rows, chunk.allocated_compressed_blocks)
        uploaded: list[Any] = []

        def upload_uint32(name: str, layout):
            tensor = _upload_uint32(mesh_device, mesh_contract, host[name], layout=layout)
            uploaded.append(tensor)
            return tensor

        try:
            stack = ttnn.from_torch(
                host["pool_select_stack"].to(torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
            )
            uploaded.append(stack)
            _require_shape(stack, (1, 1, CHUNK_ROWS, CHUNK_ROWS * RAW_WINDOW_TILE_ROWS), "QSA verify pool select stack")
            mesh_contract.validate_tensor(stack, placement=TensorPlacement.REPLICATED)
            select_compute_config = ttnn.WormholeComputeKernelConfig(
                math_fidelity=ttnn.MathFidelity.HiFi4,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                packer_l1_acc=False,
            )
            pool_selects = _pool_selects(mesh_device, stack, select_compute_config)
            uploaded.append(pool_selects)
            return cls(
                rows=rows,
                chunk=chunk,
                row_index_blocks=upload_uint32("row_index_blocks", ttnn.ROW_MAJOR_LAYOUT),
                row_index_slots=upload_uint32("row_index_slots", ttnn.ROW_MAJOR_LAYOUT),
                stage_a_lanes=upload_uint32("stage_a_lanes", ttnn.TILE_LAYOUT),
                stage_b_lanes=upload_uint32("stage_b_lanes", ttnn.TILE_LAYOUT),
                arange32_row=upload_uint32("arange32_row", ttnn.TILE_LAYOUT),
                pool_select_stack=stack,
                rows_u32=upload_uint32("rows_u32", ttnn.ROW_MAJOR_LAYOUT),
                clamped_lanes_row=upload_uint32("clamped_lanes_row", ttnn.ROW_MAJOR_LAYOUT),
                zero_lanes_row=upload_uint32("zero_lanes_row", ttnn.ROW_MAJOR_LAYOUT),
                select_compute_config=select_compute_config,
                pool_selects=pool_selects,
            )
        except BaseException:
            _deallocate(*uploaded)
            raise

    def deallocate(self) -> None:
        _deallocate(
            self.row_index_blocks,
            self.row_index_slots,
            self.stage_a_lanes,
            self.stage_b_lanes,
            self.arange32_row,
            self.pool_select_stack,
            self.rows_u32,
            self.clamped_lanes_row,
            self.zero_lanes_row,
            self.pool_selects,
        )


def _pool_selects(mesh_device, stack, select_compute_config):
    """The four pool selects (P % 4 = 0..3) as one bf16 TILE ``[1,4,32,64]``, each by the pass derive's own ops: the
    exact 0/1 one-hot row times ``stack``, relayout to ``[1,1,32,64]``."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    selects = []
    for remainder in range(COMPRESS_RATIO):
        host = torch.zeros((1, 1, 1, CHUNK_ROWS), dtype=torch.bfloat16)
        host[..., remainder] = 1.0
        onehot = ttnn.from_torch(
            host,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=dram,
            mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
        )
        select_flat = ttnn.matmul(onehot, stack, memory_config=dram, compute_kernel_config=select_compute_config)
        selects.append(ttnn.reshape(select_flat, (1, 1, CHUNK_ROWS, RAW_WINDOW_TILE_ROWS)))
        _deallocate(onehot, select_flat)
    table = ttnn.concat(selects, dim=1, memory_config=dram)
    _deallocate(*selects)
    _require_shape(table, (1, COMPRESS_RATIO, CHUNK_ROWS, RAW_WINDOW_TILE_ROWS), "QSA verify pool selects")
    return table


@dataclass(frozen=True)
class Qwen38TTNNQSAVerifyInputs:
    """Per-pass device tensors of the verify path, derived from ``P``; shared by every QSA layer.

    ``chunk`` holds the per-row masks and sparse rows on the clamped templates and the two block indices a pass can
    complete (P // 4, P // 4 + 1). The staging selects place new row j at staging row P % 32 + j of the current / next
    KV block, ``stage_keep`` keeps the committed rows below P % 32, and ``pool_select`` pools the two blocks out of the
    raw window. ``single_row`` (the draft rows) never reaches the next KV or compressed block, so those fields are None.
    ``position`` and ``rows_u32`` are references for the fused verify rows form, not released here.
    """

    chunk: Qwen38TTNNQSAChunkInputs
    kv_block_start_next: Any
    kv_read_indices: Any
    kv_read_row: Any
    stage_keep: Any
    stage_a_select: Any
    stage_b_select: Any
    pool_select: Any
    single_row: bool = False
    position: Any = None
    rows_u32: Any = None
    # The verify rows R (the token and its drafts); 0 when unknown
    rows: int = 0
    # The real rows R and their rows of the chunk's indexer mask [1, 1, R, blocks] (the real-rows score form), or None
    real_rows: int | None = None
    real_rows_mask: Any = None
    # The lane derive's RoPE tiles (cos, sin, block-start cos, block-start sin; row j at P + min(j, R - 1)) when the
    # caller asked for them; the caller takes them over
    lane_rope: tuple[Any, Any, Any, Any] | None = None
    # Without the chain KV write's staging inputs (LEAN_DERIVE_OMITS): every consumer runs the fused rows form
    lean: bool = False
    # The last row's complete blocks (uint32 [1,1,1,1]): the score's and the block top-k's search length, or None
    selection_bound: Any = None

    def deallocate(self) -> None:
        self.chunk.deallocate()
        _deallocate(
            self.selection_bound,
            self.kv_block_start_next,
            self.kv_read_row,
            self.stage_keep,
            self.stage_a_select,
            self.stage_b_select,
            self.pool_select,
            self.real_rows_mask,
            *(self.lane_rope or ()),
        )


def _verify_lane_rows(
    position_scalar, verify: Qwen38TTNNQSAVerifyConstants, rope_tables, rope_shift_row=None, live_rows=CHUNK_ROWS
):
    """The verify rows' indexer masks, keep bits and fills: row j is the 1-row derivation at P + min(j, R - 1), made by
    the fused lane derive (position_derive_lanes). With ``rope_shift_row`` (every lane S) its RoPE tiles are kept and
    returned as a fourth item (else None), its block-start rows those of the chunk's compressed blocks; its KV outputs are
    released. Rows past ``live_rows`` of the masks, keep bits and fills are left unwritten."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import position_derive

    position_row = ttnn.add(verify.clamped_lanes_row, position_scalar, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    cos_table, sin_table = rope_tables
    outs = position_derive.position_derive_lanes(
        position_row,
        verify.zero_lanes_row,
        cos_table,
        sin_table,
        blocks=verify.allocated_compressed_blocks,
        lanes=1,
        rope_shift_row=verify.zero_lanes_row if rope_shift_row is None else rope_shift_row,
        live_rows=live_rows,
        chunk_blocks=rope_shift_row is not None,
    )
    kept = ["indexer_neg_mask", "row_keep_bits", "row_fill"]
    rope_names = ["cos", "sin", "block_start_cos", "block_start_sin"]
    if rope_shift_row is not None:
        kept += rope_names
    _deallocate(position_row, *(outs[name] for name in outs if name not in kept))
    rope = tuple(outs[name] for name in rope_names) if rope_shift_row is not None else None
    return outs["indexer_neg_mask"], outs["row_keep_bits"], outs["row_fill"], rope


LIVE_ROWS_ENVS = (
    VERIFY_REAL_ROWS_ENV,
    VERIFY_SCORE_SLICE_ENV,
    VERIFY_SELECTION_REAL_ROWS_ENV,
    VERIFY_SDPA_REAL_ROWS_ENV,
)


def verify_derive_lean(modules) -> bool:
    """Whether the verify inputs may omit the chain KV write's staging inputs (TP=4): every consuming QSA module runs
    the fused rows form, which writes the KV rows on the core from P and R."""

    return (
        TP_SIZE == 4
        and os.environ.get(VERIFY_LEAN_DERIVE_ENV, "1") != "0"
        and all(getattr(module, "_rows_fused", None) is not None for module in modules)
    )


def derive_qsa_verify_inputs(
    position_scalar,
    constants: Qwen38TTNNQSAPositionConstants,
    verify: Qwen38TTNNQSAVerifyConstants,
    *,
    single_row: bool = False,
    rope_tables: tuple[Any, Any] | None = None,
    rope_shift_row=None,
    lean: bool = False,
) -> Qwen38TTNNQSAVerifyInputs:
    """:func:`derive_qsa_chunk_inputs` on the clamped templates plus the two-block staging selects.

    Exact UINT32 ops on the replicated scalar ``P``; the only casts are the 0/1 selects to BF16 and the pool select
    (one row of a 0.25-valued stack picked by a one-hot matmul). No value is read back to the host. With the model's
    ``rope_tables`` (cos, sin) the per-row masks and sparse rows come from one fused lane derive at P + min(j, R - 1).
    ``lean`` (see :func:`verify_derive_lean`) leaves out LEAN_DERIVE_OMITS.
    """

    lane_rows = lane_rope = None
    if rope_tables is not None and os.environ.get(VERIFY_LANE_DERIVE_ENV, "1") != "0":
        # the fused rows forms read the R real rows of the masks and of the selection only
        real = lean and verify.rows and all(os.environ.get(name, "1") != "0" for name in LIVE_ROWS_ENVS)
        *masks, lane_rope = _verify_lane_rows(
            position_scalar, verify, rope_tables, rope_shift_row, verify.rows if real else CHUNK_ROWS
        )
        lane_rows = tuple(masks)
    scalars = pool_select_scalar = selection_bound = None
    if lean and verify.pool_selects is not None and os.environ.get(VERIFY_SCALARS_ENV, "1") != "0":
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import position_derive

        kv_block_start, block_indices, pool_select_scalar, selection_bound = position_derive.verify_scalars(
            position_scalar,
            verify.pool_selects,
            count=1 if single_row else VERIFY_COMPLETED_BLOCKS,
            rows=1 if single_row else verify.rows or VERIFY_MAX_ROWS,
            blocks=verify.allocated_compressed_blocks,
        )
        scalars = (kv_block_start, block_indices)
        if os.environ.get(VERIFY_BOUND_ENV, "1") == "0":
            _deallocate(selection_bound)
            selection_bound = None
    chunk = derive_qsa_chunk_inputs(
        position_scalar,
        constants,
        verify,
        completed_blocks=1 if single_row else VERIFY_COMPLETED_BLOCKS,
        lane_rows=lane_rows,
        position_scalars=scalars,
    )
    dram = ttnn.DRAM_MEMORY_CONFIG
    u32 = ttnn.uint32
    allocated: list[Any] = [selection_bound]
    try:
        kv_block_start_next = read_row = kv_read_indices = None
        remainder = keep_bits = stage_keep = lane_key = a_bits = stage_a_select = None
        stage_b_select = b_bits = None
        if not single_row and not lean:
            kv_block_start_next = ttnn.add(chunk.kv_block_start, CACHE_WRITE_ROWS, memory_config=dram)
            allocated.append(kv_block_start_next)
        if not lean:
            # The rank-3 index row is a view of the rank-4 add result (a new tensor id over the same buffer, as the
            # device-token embedding's index reshape): the rank-4 row stays alive as the owner and is the one released.
            read_row = ttnn.add(verify.chunk.arange32_lanes, chunk.kv_block_start, memory_config=dram)
            allocated.append(read_row)
            kv_read_indices = ttnn.reshape(read_row, (1, 1, CACHE_WRITE_ROWS))
        position_tiled = None
        if pool_select_scalar is None:
            position_tiled = ttnn.to_layout(position_scalar, ttnn.TILE_LAYOUT, memory_config=dram)
        if not lean:
            remainder = ttnn.bitwise_and(position_tiled, KV_ROW_MASK, memory_config=dram)  # P % 32
            keep_bits = ttnn.lt(constants.arange32_col, remainder, dtype=u32, memory_config=dram)
            stage_keep = ttnn.typecast(keep_bits, ttnn.bfloat16, memory_config=dram)
            allocated.append(stage_keep)
            lane_key = ttnn.add(remainder, STAGE_LANE_BIAS, memory_config=dram)  # P % 32 + 32
            a_bits = ttnn.eq(verify.stage_a_lanes, lane_key, dtype=u32, memory_config=dram)
            stage_a_select = ttnn.typecast(a_bits, ttnn.bfloat16, memory_config=dram)
            allocated.append(stage_a_select)
            if not single_row:
                b_bits = ttnn.eq(verify.stage_b_lanes, lane_key, dtype=u32, memory_config=dram)
                stage_b_select = ttnn.typecast(b_bits, ttnn.bfloat16, memory_config=dram)
                allocated.append(stage_b_select)
        block_remainder = onehot_bits = onehot = select_flat = None
        if pool_select_scalar is not None:
            pool_select = pool_select_scalar
        else:
            block_remainder = ttnn.bitwise_and(position_tiled, COMPRESS_RATIO - 1, memory_config=dram)  # P % 4
            onehot_bits = ttnn.eq(verify.arange32_row, block_remainder, dtype=u32, memory_config=dram)
            onehot = ttnn.typecast(onehot_bits, ttnn.bfloat16, memory_config=dram)
            select_flat = ttnn.matmul(
                onehot, verify.pool_select_stack, memory_config=dram, compute_kernel_config=verify.select_compute_config
            )
            _require_shape(select_flat, (1, 1, 1, CHUNK_ROWS * RAW_WINDOW_TILE_ROWS), "QSA verify pool select row")
            # The last dim changes: a real relayout into a new buffer, not a view of select_flat.
            pool_select = ttnn.reshape(select_flat, (1, 1, CHUNK_ROWS, RAW_WINDOW_TILE_ROWS))
        allocated.append(pool_select)
        real_rows = real_rows_mask = None
        if TP_SIZE == 4 and os.environ.get(VERIFY_REAL_ROWS_ENV, "1") != "0" and chunk.indexer_neg_mask is not None:
            real_rows = verify.rows
            real_rows_mask = ttnn.slice(
                chunk.indexer_neg_mask,
                (0, 0, 0, 0),
                (1, 1, real_rows, verify.allocated_compressed_blocks),
                memory_config=dram,
            )
            allocated.append(real_rows_mask)
        _deallocate(
            position_tiled,
            remainder,
            keep_bits,
            lane_key,
            a_bits,
            b_bits,
            block_remainder,
            onehot_bits,
            onehot,
            select_flat,
        )
    except BaseException:
        chunk.deallocate()
        _deallocate(*allocated)
        raise
    inputs = Qwen38TTNNQSAVerifyInputs(
        chunk=chunk,
        kv_block_start_next=kv_block_start_next,
        kv_read_indices=kv_read_indices,
        kv_read_row=read_row,
        stage_keep=stage_keep,
        stage_a_select=stage_a_select,
        stage_b_select=stage_b_select,
        pool_select=pool_select,
        single_row=single_row,
        position=position_scalar,
        rows_u32=verify.rows_u32,
        rows=verify.rows,
        real_rows=real_rows,
        real_rows_mask=real_rows_mask,
        lane_rope=lane_rope,
        lean=lean,
        selection_bound=selection_bound,
    )
    for name, tensor, shape, dtype, layout in (
        ("kv_block_start_next", kv_block_start_next, (1, 1, 1, 1), u32, ttnn.ROW_MAJOR_LAYOUT),
        ("kv_read_indices", kv_read_indices, (1, 1, CACHE_WRITE_ROWS), u32, ttnn.ROW_MAJOR_LAYOUT),
        ("stage_keep", stage_keep, (1, 1, CACHE_WRITE_ROWS, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT),
        ("stage_a_select", stage_a_select, (1, 1, CACHE_WRITE_ROWS, CHUNK_ROWS), ttnn.bfloat16, ttnn.TILE_LAYOUT),
        ("stage_b_select", stage_b_select, (1, 1, CACHE_WRITE_ROWS, CHUNK_ROWS), ttnn.bfloat16, ttnn.TILE_LAYOUT),
        ("pool_select", pool_select, (1, 1, CHUNK_ROWS, RAW_WINDOW_TILE_ROWS), ttnn.bfloat16, ttnn.TILE_LAYOUT),
    ):
        if tensor is None:
            if single_row and name in ("kv_block_start_next", "stage_b_select") or lean and name in LEAN_DERIVE_OMITS:
                continue
            raise RuntimeError(f"QSA verify input {name} is missing")
        _require_shape(tensor, shape, f"QSA verify input {name}")
        if tensor.dtype != dtype or tensor.layout != layout:
            raise RuntimeError(
                f"QSA verify input {name} must be {dtype} {layout} {list(shape)}, got {tensor_metadata(tensor)}"
            )
    return inputs


def emulate_qsa_verify_inputs(position: int, *, rows: int, allocated_compressed_blocks: int) -> dict[str, torch.Tensor]:
    """Torch reference of :func:`derive_qsa_verify_inputs`: row j of the chunk fields is the 1-row derivation at
    ``P + min(j, rows - 1)``; the staging selects and the pool select are the host constants at ``P``."""

    if isinstance(position, bool) or not isinstance(position, int) or not 0 <= position < MAX_CONTEXT:
        raise ValueError(f"QSA position must be an integer in [0, {MAX_CONTEXT}), got {position!r}")
    host = qsa_verify_constant_rows(rows, allocated_compressed_blocks)
    per_row = [
        emulate_qsa_position_inputs(
            position + min(row, rows - 1), allocated_compressed_blocks=allocated_compressed_blocks
        )
        for row in range(CHUNK_ROWS)
    ]
    remainder = position % CACHE_WRITE_ROWS
    block_start = position & KV_BLOCK_START_MASK
    lane = torch.arange(CHUNK_ROWS, dtype=torch.int64)
    return {
        "chunk": {
            "kv_block_start": per_row[0]["kv_block_start"],
            "block_index_i32": tuple(
                torch.tensor([position // COMPRESS_RATIO + block], dtype=torch.int32)
                for block in range(VERIFY_COMPLETED_BLOCKS)
            ),
            "indexer_neg_mask": torch.cat([row["indexer_neg_mask"] for row in per_row], dim=2),
            "row_keep_bits": torch.cat([row["row_keep_bits"] for row in per_row], dim=2),
            "row_fill": torch.cat([row["row_fill"] for row in per_row], dim=2),
        },
        "kv_block_start_next": torch.full((1, 1, 1, 1), block_start + CACHE_WRITE_ROWS, dtype=torch.int64),
        "kv_read_indices": (lane + block_start).reshape(1, 1, CACHE_WRITE_ROWS),
        "stage_keep": (lane < remainder).to(torch.bfloat16).reshape(1, 1, CACHE_WRITE_ROWS, 1),
        "stage_a_select": (host["stage_a_lanes"] == remainder + STAGE_LANE_BIAS).to(torch.bfloat16),
        "stage_b_select": (host["stage_b_lanes"] == remainder + STAGE_LANE_BIAS).to(torch.bfloat16),
        "pool_select": host["pool_select_stack"][0, 0, position % COMPRESS_RATIO]
        .reshape(1, 1, CHUNK_ROWS, RAW_WINDOW_TILE_ROWS)
        .to(torch.bfloat16),
    }


@dataclass(frozen=True)
class Qwen38TTNNQSAVerifyState:
    """Per-layer verify-path state beside the generic state: ``raw_history`` ``[1,1,32,128]`` BF16 TILE holds
    at rows 0..2 the raw index keys of positions P - 3 .. P - 1 (rows 3..31 exactly zero); ``raw_rows`` holds
    the last pass's raw keys (row j = position P_prev + j) so the next pass can select the history committed
    by that pass.  Both have fixed addresses.  The KV staging of the generic state is not used: the verify
    path reads the resident rows of the current block straight out of the cache."""

    layer_index: int
    epoch: int
    raw_history: Any
    raw_rows: Any


@dataclass(frozen=True)
class Qwen38TTNNQSAChunkState:
    """Per-layer fixed-address sources of the prefill hand-off: the chunk's own ``[v|k]`` slab ``[1,1,rows,256]``
    (the open block's staging when the prompt ends inside it) and its raw index keys ``[1,1,rows,128]`` (the
    ring slots of an incomplete last block).  Written whole by every chunk, read by the eager fix-up (the
    32-row state's; a prompt ending inside a block always ends in a 32-row chunk)."""

    layer_index: int
    epoch: int
    rows: int
    kept_kv: Any
    kept_raw: Any


@dataclass(frozen=True)
class Qwen38TTNNQSAGenericState:
    """Fixed-address QSA state for the position-generic body.

    ``kv_staging`` is BF16 TILE (the pinned runtime rejects a preallocated
    output for ROW_MAJOR binary operands) and is untilized once per token for
    the ROW_MAJOR cache write.  ``raw_key_ring`` rows 4-31 are never written
    and stay exactly zero, so a scaled sum over all 32 rows is the block mean.
    ``compressed_index_cache`` has one tile more than the resident blocks: the
    indexer's fixed query window, never written.
    """

    layer_index: int
    epoch: int
    packed_kv_cache: Any
    compressed_index_cache: Any
    kv_staging: Any
    raw_key_ring: Any
    # PAGED chain (opt-in): ``packed_kv_cache`` / ``compressed_index_cache`` are the SHARED pools of
    # :class:`Qwen38TTNNQSAPagedPools` and ``page_table`` the chain's ``[1,1,32,max_blocks]`` int32 table; the
    # release leaves all three.
    paging: Qwen38LanePaging | None = None
    page_table: Any = None


@dataclass(frozen=True)
class Qwen38TTNNQSAPagedPools:
    """One layer's shared paged pools: ``kv`` ``[1,1,num_pages*page_size,512]`` BF16 ROW_MAJOR and ``index``
    ``[num_pages,1,page_size/4,128]`` BF16 TILE, zero-initialised."""

    kv: Any
    index: Any


@dataclass(frozen=True)
class Qwen38TTNNQSALaneState:
    """Fixed-address QSA state of B decode lanes (the layout of the batched-lanes section).

    ``packed_kv_cache`` ``[1,1,B*C,512]`` BF16 ROW_MAJOR (lane u at rows ``[uC, (u+1)C)``);
    ``compressed_index_cache`` ``[B,1,blocks+32,128]`` BF16 TILE (user u = lane u, the last tile of every user
    the never-written indexer window) and ``compressed_index_cache_flat``, the same buffer viewed
    ``[1,1,B*(blocks+32),128]`` for the wide indexer (a view: released with the cache, never alone);
    ``kv_staging`` ``[1,B,32,512]`` and ``raw_key_ring`` ``[1,B,32,128]`` BF16 TILE, lane u's slot tiles.
    """

    layer_index: int
    epoch: int
    lanes: int
    packed_kv_cache: Any
    compressed_index_cache: Any
    compressed_index_cache_flat: Any
    kv_staging: Any
    raw_key_ring: Any
    # Scratch rows past the last lane's region ([B*C, B*C + kv_scratch_rows)): the MTP lanes verify redirects an
    # inactive lane's two KV block writes there, so no write of a parked lane can land in another lane's region.
    kv_scratch_rows: int = 0
    # PAGED (the plain lane body's page pool): ``packed_kv_cache`` is the pool ``[1,1,pool_rows,512]`` (0: the flat
    # ``[1,1,B*C + kv_scratch_rows,512]`` cache).
    pool_rows: int = 0
    # Lanes of the tensors this state holds.  0 = the state owns ``lanes`` lanes; > ``lanes`` = a bucket view over a
    # parent state of ``storage_lanes`` lanes (lanes 0..lanes-1 used; the tensors belong to the parent).
    storage_lanes: int = 0
    # True: ``packed_kv_cache`` / ``compressed_index_cache`` are the external shared pools (:class:`Qwen38TTNNQSAPagedPools`:
    # kv ``[1,1,NB*page_size,512]``, index ``[NB,1,page_size/4,128]``), owned by the caller and never released with the
    # state; ``compressed_index_cache_flat`` is None and the index ops address the pool through the lane page table.
    pools_shared: bool = False
    # True: a width view (:meth:`Qwen38TTNNQSA.lane_state_view`) whose per-lane fixed tensors (staging, raw-key ring) are
    # lane-prefix aliases of ``lanes`` lanes; the caches are the parent's (flat: aliases too, pooled: the pools unchanged).
    lane_alias: bool = False

    @property
    def stored_lanes(self) -> int:
        return self.storage_lanes or self.lanes

    @property
    def is_view(self) -> bool:
        return self.stored_lanes != self.lanes

    @property
    def lane_prefix(self) -> bool:
        """An MTP lane width view (:meth:`Qwen38TTNNQSA.lane_state_view`): a view of a FLAT parent (not paged: the
        plain bucket views are paged).  ``packed_kv_cache`` is the parent's tensor unchanged (lane u at rows ``u*C``,
        the scratch rows after the parent's last lane); the compressed cache, its flat form, the staging tiles and the
        raw-key ring are lane-prefix aliases shaped for ``lanes`` lanes, where a bucket view keeps the parent's
        tensors at their stored shapes."""

        return self.lane_alias or (self.is_view and not self.pool_rows)


# --------------------------------------------------------------------------- lane verify (B lanes x R rows, one tile)
# B lanes each verify R = k + 1 positions in one lane-major 32-row tile (row u*R + j = lane u's row j). The dense stages
# are the chunk path's row-independent 32-row forms; the per-lane cache writes take lane u's rows out of the tile with
# exact 0/1 selects, at lane u's flat-cache rows (an inactive lane's writes go to the scratch rows past the last lane).
# The wide indexer scores the tile against the flat compressed cache once; row r's window is lane_of(r)'s.


def qsa_lane_verify_constant_rows(
    lanes: int, rows: int, allocated_context: int, storage_lanes: int | None = None, *, paged: bool = False
) -> dict[str, torch.Tensor]:
    """Host images of the lane verify constants (UINT32 rows as int64, the bf16 select tiles as float).

    Rows ``[1,1,1,32]``: ``lane_of_row`` (row r -> lane ``r // R``; pad rows lane 0), ``draft_of_row`` (``r % R``; pad
    rows ``R - 1``: lane 0's last real row's geometry, never read or written into a cache), ``block_lane_of_row`` /
    ``block_offset_row`` (pooled-tile row ``2u + i`` -> lane u, ``4i``; pad rows 0, 0), ``scratch_row`` (``B*C`` on
    every lane: the inactive lane's KV write rows); ``arange_per_lane`` ``[1,1,1,B*32]`` (``u*32 + i -> i``: the
    current-block row lookup).  Templates ``block_offsets_lanes`` ``[1,1,32,2048]`` / ``arange_slots_rows``
    ``[1,1,32,2080]``: the chunk rows' index templates plus ``C * lane_of(r)`` (row r's ids address lane_of(r)'s
    region).  Tiles: ``expand_select`` ``[B*32, 32]`` (row ``u*32 + j`` <- row ``u*R + j``), ``lane_indicator_rows``
    ``[B, 32, 32]`` (``(u; i, c) = [lane_of(c) == u]``, zero on the pad columns), ``pick_pooled`` ``[32, B*32]``
    (``(2u + i, u*32 + i) = 1``), ``pick_users`` ``[2, B, 32, 32]`` (``(i; u; 0, 2u + i) = 1``).

    ``storage_lanes`` (default ``lanes``): the lanes of the flat KV cache the rows address.  An MTP lane width view
    runs ``lanes`` lanes on the parent's ``storage_lanes``-lane flat cache, whose scratch rows start after the
    parent's last lane (``scratch_row = storage_lanes * C``); every other constant depends on ``lanes`` alone.

    ``paged`` (shared pools, lane-local ids): the lane offsets of ``block_offsets_lanes`` / ``arange_slots_rows`` and
    ``scratch_row`` are 0 (:func:`lane_kv_offsets` ``paged=True``); the row page table translates the ids and an
    inactive lane's writes go through its zero table row to block 0.
    """

    lanes = require_lane_count(lanes, label="QSA lane verify lanes")
    stored = (
        lanes if storage_lanes is None else require_lane_count(storage_lanes, label="QSA lane verify storage lanes")
    )
    if stored < lanes:
        raise ValueError(f"QSA lane verify storage lanes {stored} are fewer than its {lanes} lanes")
    if not 1 <= rows <= VERIFY_MAX_ROWS or lanes * rows > CHUNK_ROWS:
        raise ValueError(
            f"QSA lane verify admits 1..{VERIFY_MAX_ROWS} rows per lane and B x R <= {CHUNK_ROWS}, got {lanes} x {rows}"
        )
    capacity = validate_qsa_cache_capacity(allocated_context)
    real = lanes * rows
    lane_of = [row // rows if row < real else 0 for row in range(CHUNK_ROWS)]
    draft_of = [row % rows if row < real else rows - 1 for row in range(CHUNK_ROWS)]
    block_lane_of = [row // 2 if row < 2 * lanes else 0 for row in range(CHUNK_ROWS)]
    block_offset = [COMPRESS_RATIO * (row % 2) if row < 2 * lanes else 0 for row in range(CHUNK_ROWS)]
    offsets = torch.tensor([0 if paged else capacity * lane for lane in lane_of], dtype=torch.int64).reshape(
        1, 1, CHUNK_ROWS, 1
    )
    expand = torch.zeros(lanes * CHUNK_ROWS, CHUNK_ROWS)
    indicator = torch.zeros(lanes, CHUNK_ROWS, CHUNK_ROWS)
    pick_pooled = torch.zeros(CHUNK_ROWS, lanes * CHUNK_ROWS)
    pick_users = torch.zeros(VERIFY_COMPLETED_BLOCKS, lanes, CHUNK_ROWS, CHUNK_ROWS)
    for lane in range(lanes):
        for row in range(rows):
            expand[lane * CHUNK_ROWS + row, lane * rows + row] = 1.0
            indicator[lane, :, lane * rows + row] = 1.0
        for block in range(VERIFY_COMPLETED_BLOCKS):
            pick_pooled[2 * lane + block, lane * CHUNK_ROWS + block] = 1.0
            pick_users[block, lane, 0, 2 * lane + block] = 1.0
    row = lambda values: torch.tensor(values, dtype=torch.int64).reshape(1, 1, 1, CHUNK_ROWS)  # noqa: E731
    return {
        "lane_of_row": row(lane_of),
        "draft_of_row": row(draft_of),
        "block_lane_of_row": row(block_lane_of),
        "block_offset_row": row(block_offset),
        "scratch_row": torch.full((1, 1, 1, CHUNK_ROWS), 0 if paged else stored * capacity, dtype=torch.int64),
        "arange_per_lane": torch.arange(CACHE_WRITE_ROWS, dtype=torch.int64).repeat(lanes).reshape(1, 1, 1, -1),
        "block_offsets_lanes": qsa_row_constants()["block_offsets"].reshape(1, 1, 1, TOKEN_BUDGET) + offsets,
        "arange_slots_rows": torch.arange(SPARSE_INDEX_CAPACITY, dtype=torch.int64).reshape(1, 1, 1, -1) + offsets,
        "expand_select": expand,
        "lane_indicator_rows": indicator,
        "pick_pooled": pick_pooled,
        "pick_users": pick_users,
    }


def verify_row_page_table_host(lane_rows_host, rows_per_lane: int, lanes: int) -> torch.Tensor:
    """The verify's per-row page table image: ``lane_rows_host`` int32 ``[32, W]`` (row u = lane u's block ids, 0 =
    padding) -> int32 ``[1, 1, 32, W]`` whose row r holds lane ``r // rows_per_lane``'s ids; the pad rows (r >=
    lanes * rows_per_lane) hold lane 0's row (the verify constants' ``lane_of_row``)."""

    lanes = require_lane_count(lanes, label="QSA lane verify lanes")
    table = torch.as_tensor(lane_rows_host).to(torch.int32)
    if table.dim() == 4:
        table = table.reshape(table.shape[2], table.shape[3])
    if table.dim() != 2 or table.shape[0] != CHUNK_ROWS:
        raise ValueError(f"the lane page table must be [{CHUNK_ROWS}, W], got {tuple(table.shape)}")
    if not 1 <= rows_per_lane <= VERIFY_MAX_ROWS or lanes * rows_per_lane > CHUNK_ROWS:
        raise ValueError(f"QSA lane verify admits 1..{VERIFY_MAX_ROWS} rows per lane and B x R <= {CHUNK_ROWS}")
    real = lanes * rows_per_lane
    source = [row // rows_per_lane if row < real else 0 for row in range(CHUNK_ROWS)]
    return table[source].reshape(1, 1, CHUNK_ROWS, table.shape[1]).contiguous()


@dataclass(frozen=True)
class Qwen38TTNNQSALaneVerifyConstants:
    """Replicated constants of the lane verify for one ``(lanes, rows, allocated_context)`` (see
    :func:`qsa_lane_verify_constant_rows`); ``lanes_of_rows`` is the host tuple the wide indexer's row windows take.
    UINT32 ROW_MAJOR rows and templates; BF16 TILE selects; ``block_offsets_lanes`` is named as the plain lanes'
    template so :meth:`Qwen38TTNNQSA._materialize_rows_lanes` reads it unchanged (per row here, per lane there).
    PAGED (``paged``, built with ``paging``): the lane offsets are zero (lane-local ids) and ``row_page_table`` (INT32
    ROW_MAJOR ``[1,1,32,max_blocks]``, host-written in place by :meth:`write_row_page_table`, fixed address) holds
    lane ``r // R``'s block ids in row r (:func:`verify_row_page_table_host`)."""

    lanes: int
    rows: int
    allocated_context: int
    lanes_of_rows: tuple[int, ...]
    lane_of_row: Any
    draft_of_row: Any
    block_lane_of_row: Any
    block_offset_row: Any
    scratch_row: Any
    arange_per_lane: Any
    block_offsets_lanes: Any
    arange_slots_rows: Any
    expand_select: Any
    lane_indicator_rows: Any
    pick_pooled: Any
    pick_users: tuple[Any, Any]
    select_compute_config: Any
    # Lanes of the flat KV cache the rows address (0 = ``lanes``): the scratch rows start at ``storage_lanes * C``.
    storage_lanes: int = 0
    paged: bool = False
    page_size: int = 0
    row_page_table: Any = None

    @classmethod
    def build(
        cls,
        mesh_device,
        mesh_contract: Qwen38MeshContract,
        *,
        lanes: int,
        rows: int,
        allocated_context: int,
        storage_lanes: int | None = None,
        paging: Qwen38LanePaging | None = None,
    ) -> "Qwen38TTNNQSALaneVerifyConstants":
        mesh_contract.validate_mesh(mesh_device)
        if paging is not None:
            paging.validate(allocated_context)
        host = qsa_lane_verify_constant_rows(lanes, rows, allocated_context, storage_lanes, paged=paging is not None)
        uploaded: list[Any] = []

        def upload_uint32(name: str):
            tensor = _upload_uint32(mesh_device, mesh_contract, host[name], layout=ttnn.ROW_MAJOR_LAYOUT)
            uploaded.append(tensor)
            return tensor

        def upload_bf16(values: torch.Tensor, label: str):
            tensor = ttnn.from_torch(
                values.to(torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
            )
            uploaded.append(tensor)
            _require_shape(tensor, tuple(values.shape), label)
            mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)
            return tensor

        try:
            row_page_table = None
            if paging is not None:
                row_page_table = ttnn.from_torch(
                    torch.zeros(1, 1, CHUNK_ROWS, paging.max_blocks, dtype=torch.int32),
                    dtype=ttnn.int32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=mesh_device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
                )
                uploaded.append(row_page_table)
                mesh_contract.validate_tensor(row_page_table, placement=TensorPlacement.REPLICATED)
            return cls(
                lanes=lanes,
                rows=rows,
                allocated_context=validate_qsa_cache_capacity(allocated_context),
                lanes_of_rows=tuple(int(value) for value in host["lane_of_row"].reshape(-1).tolist()),
                lane_of_row=upload_uint32("lane_of_row"),
                draft_of_row=upload_uint32("draft_of_row"),
                block_lane_of_row=upload_uint32("block_lane_of_row"),
                block_offset_row=upload_uint32("block_offset_row"),
                scratch_row=upload_uint32("scratch_row"),
                arange_per_lane=upload_uint32("arange_per_lane"),
                block_offsets_lanes=upload_uint32("block_offsets_lanes"),
                arange_slots_rows=upload_uint32("arange_slots_rows"),
                expand_select=upload_bf16(
                    host["expand_select"].reshape(1, 1, lanes * CHUNK_ROWS, CHUNK_ROWS), "QSA lane verify expand"
                ),
                lane_indicator_rows=upload_bf16(
                    host["lane_indicator_rows"].reshape(1, lanes, CHUNK_ROWS, CHUNK_ROWS), "QSA lane row indicator"
                ),
                pick_pooled=upload_bf16(
                    host["pick_pooled"].reshape(1, 1, CHUNK_ROWS, lanes * CHUNK_ROWS), "QSA lane pooled pick"
                ),
                pick_users=tuple(
                    upload_bf16(
                        host["pick_users"][block].reshape(1, lanes, CHUNK_ROWS, CHUNK_ROWS),
                        f"QSA lane users pick {block}",
                    )
                    for block in range(VERIFY_COMPLETED_BLOCKS)
                ),
                select_compute_config=ttnn.WormholeComputeKernelConfig(
                    math_fidelity=ttnn.MathFidelity.HiFi4,
                    math_approx_mode=False,
                    fp32_dest_acc_en=True,
                    packer_l1_acc=False,
                ),
                storage_lanes=0 if storage_lanes is None or storage_lanes == lanes else int(storage_lanes),
                paged=paging is not None,
                page_size=0 if paging is None else paging.page_size,
                row_page_table=row_page_table,
            )
        except BaseException:
            _deallocate(*uploaded)
            raise

    def write_row_page_table(self, mesh_device, lane_rows_host, keep: list | None = None) -> None:
        """Host upload of the row page table, in place (outside any trace): ``lane_rows_host`` int32 ``[32, W]`` (row u
        = lane u's block ids, 0 = padding) expanded by :func:`verify_row_page_table_host`.  ``keep`` collects the host
        tensor of the upload (it must outlive a replay enqueued without blocking)."""

        if self.row_page_table is None:
            raise ValueError("the QSA lane verify constants are not paged")
        host = verify_row_page_table_host(lane_rows_host, self.rows, self.lanes)
        width = tuple(self.row_page_table.shape)[3]
        if host.shape[3] != width:
            raise ValueError(f"the lane page table is {host.shape[3]} wide, the row page table {width}")
        host_table = ttnn.from_torch(
            host,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
        )
        ttnn.copy_host_to_device_tensor(host_table, self.row_page_table)
        if keep is not None:
            keep.append(host_table)

    def deallocate(self) -> None:
        _deallocate(
            self.row_page_table,
            self.lane_of_row,
            self.draft_of_row,
            self.block_lane_of_row,
            self.block_offset_row,
            self.scratch_row,
            self.arange_per_lane,
            self.block_offsets_lanes,
            self.arange_slots_rows,
            self.expand_select,
            self.lane_indicator_rows,
            self.pick_pooled,
            *self.pick_users,
        )


@dataclass(frozen=True)
class Qwen38TTNNQSALaneVerifyInputs:
    """Per-pass device tensors of the lane verify, derived from the lane position row (lane u = P_u), the active
    mask and the lane-major row positions (row r = P_{lane_of(r)} + draft_of(r)); shared by every QSA layer.

    The per-row fields are the chunk derivation's forms (tail ids carrying lane_of(r)'s offset). The per-lane fields
    are the two block indices, the current / next block row starts (redirected to the scratch rows when inactive), the
    current block's read rows, and the staging keep / select and pool select tiles.
    """

    lanes: int
    indexer_neg_mask: Any
    row_keep_bits: Any
    row_fill: Any
    block_index_i32: tuple[Any, Any]
    kv_row_start_lanes: tuple[Any, ...]
    kv_row_start_next_lanes: tuple[Any, ...]  # () in the single-row form
    kv_read_indices: Any
    kv_read_row: Any
    stage_keep: Any
    stage_a_select: Any
    stage_b_select: Any  # None in the single-row form
    pool_select: Any
    single_row: bool = False
    # BF16 ROW_MAJOR [1,1,32,blocks], -2^100 hidden / 0.0 visible; built when the distributed verify top-k applies (_verify_dtopk_width)
    indexer_rs_mask: Any = None
    # The pass's lane positions and active flags (UINT32 ROW_MAJOR [1,1,1,32]) for the fused lane programs: borrowed
    # from the caller, never released here.
    position_row: Any = None
    active_row: Any = None

    @classmethod
    def rows_only(cls, lanes: int, position_row, active_row) -> "Qwen38TTNNQSALaneVerifyInputs":
        """The inputs of a pass whose QSA layers all run the fused lane programs: the two borrowed rows."""

        nothing = {name: None for name in cls.__dataclass_fields__}
        nothing.update(block_index_i32=(), kv_row_start_lanes=(), kv_row_start_next_lanes=(), single_row=False)
        return cls(**{**nothing, "lanes": lanes, "position_row": position_row, "active_row": active_row})

    def deallocate(self) -> None:
        _deallocate(
            self.indexer_neg_mask,
            self.indexer_rs_mask,
            self.row_keep_bits,
            self.row_fill,
            *self.block_index_i32,
            *self.kv_row_start_lanes,
            *self.kv_row_start_next_lanes,
            self.kv_read_row,
            self.stage_keep,
            self.stage_a_select,
            self.stage_b_select,
            self.pool_select,
        )  # ``_deallocate`` skips None (the single-row form's next-block select)


def derive_qsa_lane_verify_inputs(
    position_row,
    active_row,
    inactive_row,
    row_positions,
    constants: Qwen38TTNNQSAPositionConstants,
    chunk: Qwen38TTNNQSAChunkConstants,
    verify: Qwen38TTNNQSAVerifyConstants,
    lanes: Qwen38TTNNQSALaneConstants,
    lane_verify: Qwen38TTNNQSALaneVerifyConstants,
    *,
    single_row: bool = False,
) -> Qwen38TTNNQSALaneVerifyInputs:
    """The lane verify's per-pass inputs from the UINT32 ROW_MAJOR ``[1,1,1,32]`` rows ``position_row``,
    ``active_row`` / ``inactive_row`` and ``row_positions``: exact UINT32 ops and 0/1 selects, no host readback.
    ``single_row`` (the draft rows) leaves out the next KV block and the second compressed block, which a lane's one
    row never reaches."""

    for name, tensor in (
        ("position row", position_row),
        ("active row", active_row),
        ("inactive row", inactive_row),
        ("row positions", row_positions),
    ):
        _require_shape(tensor, POSITION_INDEX_ROW_SHAPE, f"QSA lane verify {name}")
        if tensor.dtype != ttnn.uint32 or tensor.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(f"QSA lane verify {name} must be UINT32 ROW_MAJOR, got {tensor_metadata(tensor)}")
    if verify.rows != lane_verify.rows or lanes.lanes != lane_verify.lanes:
        raise ValueError(
            f"QSA lane verify constants are {lane_verify.lanes} x {lane_verify.rows}, the verify constants have "
            f"{verify.rows} rows and the lane constants {lanes.lanes} lanes"
        )
    # a context-width set's chunk constants are narrower than the position constants (only high27_mask is read here)
    if chunk.rows != CHUNK_ROWS or chunk.allocated_compressed_blocks > constants.allocated_compressed_blocks:
        raise ValueError("QSA lane verify needs 32-row chunk constants within the position constants' blocks")
    if lanes.allocated_context != lane_verify.allocated_context:
        raise ValueError("QSA lane and lane verify constants were built for different contexts")
    paged = lanes.page_table is not None
    if paged != lane_verify.paged:
        raise ValueError("QSA lane verify: the lane constants and the verify constants must both be paged or both flat")
    dram = ttnn.DRAM_MEMORY_CONFIG
    u32 = ttnn.uint32
    count, blocks = lanes.lanes, chunk.allocated_compressed_blocks
    allocated: list[Any] = []

    def keep(tensor):
        allocated.append(tensor)
        return tensor

    try:
        # Per lane: the flat-cache rows of the current block (redirected to the scratch rows when inactive), the
        # next block, the current block's row lookup and the two compressed block indices.
        kv_block_start = ttnn.bitwise_and(position_row, constants.high27_mask, memory_config=dram)
        temporaries = [kv_block_start]
        if paged:
            # Shared pools: lane u's physical start of its current and of the next block through the lane page table
            # (an inactive lane's start is 0 -> block 0); a 32-row block never crosses a page (page_size >= 128).
            from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_block

            def page_starts(block_start):
                return tuple(
                    keep(start)
                    for start in qsa_block.paged_lane_row_starts_composed(
                        block_start, lanes.page_table, lanes.page_size, count, active_row=active_row
                    )
                )

            kv_row_start_lanes = page_starts(kv_block_start)
            if single_row:
                kv_row_start_next_lanes = ()
            else:
                next_block_start = ttnn.add(kv_block_start, CACHE_WRITE_ROWS, memory_config=dram)
                temporaries.append(next_block_start)
                kv_row_start_next_lanes = page_starts(next_block_start)
            if count == 1:
                starts = kv_row_start_lanes[0]
            else:
                starts = ttnn.concat(list(kv_row_start_lanes), dim=3, memory_config=dram)
                temporaries.append(starts)
        else:
            own_rows = ttnn.add(kv_block_start, lanes.kv_offsets_row, memory_config=dram)
            active_rows = ttnn.multiply(own_rows, active_row, memory_config=dram)
            scratch_rows = ttnn.multiply(lane_verify.scratch_row, inactive_row, memory_config=dram)
            row_start = ttnn.add(active_rows, scratch_rows, memory_config=dram)
            row_start_next = ttnn.add(row_start, CACHE_WRITE_ROWS, memory_config=dram)
            kv_row_start_lanes = tuple(
                keep(ttnn.slice(row_start, (0, 0, 0, lane), (1, 1, 1, lane + 1), memory_config=dram))
                for lane in range(count)
            )
            kv_row_start_next_lanes = tuple(
                keep(ttnn.slice(row_start_next, (0, 0, 0, lane), (1, 1, 1, lane + 1), memory_config=dram))
                for lane in (() if single_row else range(count))
            )
            starts = ttnn.slice(row_start, (0, 0, 0, 0), (1, 1, 1, count), memory_config=dram)
            temporaries += [own_rows, active_rows, scratch_rows, row_start_next, starts]
        repeated = ttnn.repeat_interleave(starts, repeats=CACHE_WRITE_ROWS, dim=3, memory_config=dram)
        temporaries.append(repeated)
        kv_read_row = keep(ttnn.add(repeated, lane_verify.arange_per_lane, memory_config=dram))
        kv_read_indices = ttnn.reshape(kv_read_row, (1, 1, count * CACHE_WRITE_ROWS))
        block_index = ttnn.bitwise_right_shift(position_row, 2, memory_config=dram)
        block_next = ttnn.add(block_index, 1, memory_config=dram)
        block_index_i32 = []
        for source in (block_index,) if single_row else (block_index, block_next):
            first = ttnn.slice(source, (0, 0, 0, 0), (1, 1, 1, count), memory_config=dram)
            block_index_i32.append(keep(ttnn.reshape(ttnn.typecast(first, ttnn.int32, memory_config=dram), (count,))))
            _deallocate(first)
        _deallocate(*temporaries, block_next)

        # Per lane one-hots over the 32 rows (the lane derive's form): column u of ``arange32_tile op remainder`` kept
        # by the lane indicator, then the row sum; the pool one-hot goes on as the matmul row of the stack.
        def lane_columns(remainder_row, compare):
            remainder_tiled = ttnn.to_layout(remainder_row, ttnn.TILE_LAYOUT, memory_config=dram)
            bits = compare(lanes.arange32_tile, remainder_tiled, dtype=u32, memory_config=dram)
            hit = ttnn.typecast(bits, ttnn.bfloat16, memory_config=dram)
            per_lane = ttnn.multiply(lanes.lane_indicator, hit, memory_config=dram)
            column = ttnn.sum(per_lane, dim=3, keepdim=True, memory_config=dram)
            _deallocate(remainder_tiled, bits, hit, per_lane)
            return column

        remainder32 = ttnn.bitwise_and(position_row, KV_ROW_MASK, memory_config=dram)
        stage_keep = keep(lane_columns(remainder32, ttnn.lt))
        remainder4 = ttnn.bitwise_and(position_row, COMPRESS_RATIO - 1, memory_config=dram)
        pool_column = lane_columns(remainder4, ttnn.eq)
        pool_onehot = ttnn.transpose(pool_column, 2, 3, memory_config=dram)
        _require_shape(pool_onehot, (1, count, 1, CHUNK_ROWS), "QSA lane verify pool one-hot row")
        select_flat = ttnn.matmul(
            pool_onehot,
            verify.pool_select_stack,
            memory_config=dram,
            compute_kernel_config=verify.select_compute_config,
        )
        _require_shape(select_flat, (1, count, 1, CHUNK_ROWS * RAW_WINDOW_TILE_ROWS), "QSA lane verify pool select row")
        pool_select = keep(ttnn.reshape(select_flat, (1, count, CHUNK_ROWS, RAW_WINDOW_TILE_ROWS)))
        _deallocate(remainder32, remainder4, pool_column, pool_onehot, select_flat)

        # Per row: the staging row ``P_row[r] % 32`` in lane_of(r)'s current block (``P_row[r] & ~31 == P_u & ~31``)
        # or next block, kept on lane_of(r)'s batch by the row indicator.
        row_mod = ttnn.bitwise_and(row_positions, KV_ROW_MASK, memory_config=dram)
        row_mod_tiled = ttnn.to_layout(row_mod, ttnn.TILE_LAYOUT, memory_config=dram)
        hit_bits = ttnn.eq(lanes.arange32_tile, row_mod_tiled, dtype=u32, memory_config=dram)
        hit_rows = ttnn.typecast(hit_bits, ttnn.bfloat16, memory_config=dram)
        row_block = ttnn.bitwise_and(row_positions, constants.high27_mask, memory_config=dram)
        base_block_lanes = ttnn.bitwise_and(position_row, constants.high27_mask, memory_config=dram)
        base_block = ttnn.gather(base_block_lanes, 3, lane_verify.lane_of_row, memory_config=dram)
        current_bits = ttnn.eq(row_block, base_block, dtype=u32, memory_config=dram)
        current_tiled = ttnn.to_layout(current_bits, ttnn.TILE_LAYOUT, memory_config=dram)
        current = ttnn.typecast(current_tiled, ttnn.bfloat16, memory_config=dram)
        following = ttnn.rsub(current, 1.0, memory_config=dram)
        hit_current = ttnn.multiply(hit_rows, current, memory_config=dram)
        hit_next = ttnn.multiply(hit_rows, following, memory_config=dram)
        stage_a_select = keep(ttnn.multiply(hit_current, lane_verify.lane_indicator_rows, memory_config=dram))
        stage_b_select = (
            None if single_row else keep(ttnn.multiply(hit_next, lane_verify.lane_indicator_rows, memory_config=dram))
        )
        _deallocate(
            row_mod,
            row_mod_tiled,
            hit_bits,
            hit_rows,
            row_block,
            base_block_lanes,
            base_block,
            current_bits,
            current_tiled,
            current,
            following,
            hit_current,
            hit_next,
        )

        # Per row: the indexer mask and the sparse row at P_row[r], the tail ids from lane_of(r)'s offset arange (the
        # lane derive's column form on the row positions).
        lane_column = ttnn.reshape(row_positions, (1, 1, MAX_LANES, 1))
        context_blocks = ttnn.repeat(lane_column, (1, 1, 1, blocks), memory_config=dram)
        positions = ttnn.repeat(lane_column, (1, 1, 1, SPARSE_INDEX_CAPACITY), memory_config=dram)
        context_blocks_plus = ttnn.add(context_blocks, 1, memory_config=dram)
        complete_blocks_rows = ttnn.bitwise_right_shift(context_blocks_plus, 2, memory_config=dram)
        valid_bits = ttnn.lt(chunk.arange_blocks_rows, complete_blocks_rows, dtype=u32, memory_config=dram)
        valid = ttnn.typecast(valid_bits, ttnn.bfloat16, memory_config=dram)
        invalid = ttnn.rsub(valid, 1.0, memory_config=dram)
        indexer_neg_mask = keep(ttnn.multiply(invalid, INDEXER_MASK_VALUE, memory_config=dram))
        indexer_rs_mask = (
            keep(ttnn.multiply(invalid, SLAB_SCORES_RS_MASK_VALUE, memory_config=dram))
            if _verify_dtopk_width(blocks, TP_SIZE)
            else None
        )
        _deallocate(context_blocks, context_blocks_plus, complete_blocks_rows, valid_bits, valid, invalid)
        context_length = ttnn.add(positions, 1, memory_config=dram)
        complete_blocks = ttnn.bitwise_right_shift(context_length, 2, memory_config=dram)
        selected_blocks = ttnn.minimum(complete_blocks, BLOCK_TOPK, memory_config=dram)
        lo = ttnn.bitwise_left_shift(selected_blocks, 2, memory_config=dram)
        tail_count = ttnn.bitwise_and(context_length, COMPRESS_RATIO - 1, memory_config=dram)
        hi = ttnn.add(lo, tail_count, memory_config=dram)
        before_lo = ttnn.lt(chunk.arange_slots_rows, lo, dtype=u32, memory_config=dram)
        row_keep_bits = keep(ttnn.multiply(before_lo, chunk.all_ones_rows, memory_config=dram))
        skipped_blocks = ttnn.subtract(complete_blocks, selected_blocks, memory_config=dram)
        tail_shift = ttnn.bitwise_left_shift(skipped_blocks, 2, memory_config=dram)
        tail_ids = ttnn.add(lane_verify.arange_slots_rows, tail_shift, memory_config=dram)
        from_lo = ttnn.ge(chunk.arange_slots_rows, lo, dtype=u32, memory_config=dram)
        before_hi = ttnn.lt(chunk.arange_slots_rows, hi, dtype=u32, memory_config=dram)
        tail_bits = ttnn.multiply(from_lo, before_hi, memory_config=dram)
        row_tail_fill = ttnn.multiply(tail_ids, tail_bits, memory_config=dram)
        from_hi = ttnn.ge(chunk.arange_slots_rows, hi, dtype=u32, memory_config=dram)
        row_sentinel_bits = ttnn.multiply(from_hi, chunk.all_ones_rows, memory_config=dram)
        row_fill = keep(ttnn.bitwise_or(row_tail_fill, row_sentinel_bits, memory_config=dram))
        _deallocate(
            positions,
            context_length,
            complete_blocks,
            selected_blocks,
            lo,
            tail_count,
            hi,
            before_lo,
            skipped_blocks,
            tail_shift,
            tail_ids,
            from_lo,
            before_hi,
            tail_bits,
            row_tail_fill,
            from_hi,
            row_sentinel_bits,
        )
    except BaseException:
        _deallocate(*allocated)
        raise
    inputs = Qwen38TTNNQSALaneVerifyInputs(
        lanes=count,
        indexer_neg_mask=indexer_neg_mask,
        row_keep_bits=row_keep_bits,
        row_fill=row_fill,
        block_index_i32=tuple(block_index_i32),
        kv_row_start_lanes=kv_row_start_lanes,
        kv_row_start_next_lanes=kv_row_start_next_lanes,
        kv_read_indices=kv_read_indices,
        kv_read_row=kv_read_row,
        stage_keep=stage_keep,
        stage_a_select=stage_a_select,
        stage_b_select=stage_b_select,
        pool_select=pool_select,
        single_row=single_row,
        indexer_rs_mask=indexer_rs_mask,
        position_row=position_row,
        active_row=active_row,
    )
    for name, tensor, shape, dtype, layout in (
        ("indexer_neg_mask", indexer_neg_mask, (1, 1, MAX_LANES, blocks), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
        *(
            ()
            if indexer_rs_mask is None
            else (
                ("indexer_rs_mask", indexer_rs_mask, (1, 1, MAX_LANES, blocks), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
            )
        ),
        ("row_keep_bits", row_keep_bits, (1, 1, MAX_LANES, SPARSE_INDEX_CAPACITY), u32, ttnn.ROW_MAJOR_LAYOUT),
        ("row_fill", row_fill, (1, 1, MAX_LANES, SPARSE_INDEX_CAPACITY), u32, ttnn.ROW_MAJOR_LAYOUT),
        *(
            (f"block_index_i32[{i}]", t, (count,), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
            for i, t in enumerate(block_index_i32)
        ),
        *(
            (f"kv_row_start_lanes[{i}]", t, (1, 1, 1, 1), u32, ttnn.ROW_MAJOR_LAYOUT)
            for i, t in enumerate(kv_row_start_lanes)
        ),
        ("kv_read_indices", kv_read_indices, (1, 1, count * CACHE_WRITE_ROWS), u32, ttnn.ROW_MAJOR_LAYOUT),
        ("stage_keep", stage_keep, (1, count, CACHE_WRITE_ROWS, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT),
        ("stage_a_select", stage_a_select, (1, count, CACHE_WRITE_ROWS, CHUNK_ROWS), ttnn.bfloat16, ttnn.TILE_LAYOUT),
        *(
            ()
            if single_row
            else (
                (
                    "stage_b_select",
                    stage_b_select,
                    (1, count, CACHE_WRITE_ROWS, CHUNK_ROWS),
                    ttnn.bfloat16,
                    ttnn.TILE_LAYOUT,
                ),
            )
        ),
        ("pool_select", pool_select, (1, count, CHUNK_ROWS, RAW_WINDOW_TILE_ROWS), ttnn.bfloat16, ttnn.TILE_LAYOUT),
    ):
        _require_shape(tensor, shape, f"QSA lane verify input {name}")
        if tensor.dtype != dtype or tensor.layout != layout:
            raise RuntimeError(
                f"QSA lane verify input {name} must be {dtype} {layout} {list(shape)}, got {tensor_metadata(tensor)}"
            )
    return inputs


def emulate_qsa_lane_verify_inputs(
    positions: Sequence[int],
    active: Sequence[int],
    *,
    lanes: int,
    rows: int,
    allocated_compressed_blocks: int,
    single_row: bool = False,
    storage_lanes: int | None = None,
) -> dict[str, torch.Tensor]:
    """Torch reference of :func:`derive_qsa_lane_verify_inputs` (the tensor fields' names): row r's chunk fields
    are the 1-row derivation at ``P_{lane_of(r)} + draft_of(r)`` with lane_of(r)'s KV offset on its tail ids; the
    per-lane fields are the host constants at ``P_u``; an inactive lane's KV rows are the scratch rows."""

    if len(positions) != lanes or len(active) != lanes:
        raise ValueError(f"lane verify emulation needs {lanes} positions and active flags")
    capacity = allocated_compressed_blocks * COMPRESS_RATIO
    host = qsa_lane_verify_constant_rows(lanes, rows, capacity, storage_lanes)
    scratch_start = (lanes if storage_lanes is None else storage_lanes) * capacity
    verify_host = qsa_verify_constant_rows(rows, allocated_compressed_blocks)
    lane_of = host["lane_of_row"].reshape(-1).tolist()
    draft_of = host["draft_of_row"].reshape(-1).tolist()
    row_positions = [positions[lane_of[row]] + draft_of[row] for row in range(CHUNK_ROWS)]
    per_row = [
        emulate_qsa_position_inputs(position, allocated_compressed_blocks=allocated_compressed_blocks)
        for position in row_positions
    ]
    offsets = [capacity * lane for lane in lane_of]
    row_fill = torch.cat([row["row_fill"] for row in per_row], dim=2)
    row_keep_bits = torch.cat([row["row_keep_bits"] for row in per_row], dim=2)
    sentinel = row_fill == ALL_ONES_U32
    tail = (row_keep_bits == 0) & ~sentinel
    row_fill = torch.where(
        tail, row_fill + torch.tensor(offsets, dtype=torch.int64).reshape(1, 1, CHUNK_ROWS, 1), row_fill
    )
    lane_index = torch.arange(CHUNK_ROWS, dtype=torch.int64)
    stage_keep = torch.zeros(1, lanes, CHUNK_ROWS, 1)
    stage_a = torch.zeros(1, lanes, CHUNK_ROWS, CHUNK_ROWS)
    stage_b = torch.zeros(1, lanes, CHUNK_ROWS, CHUNK_ROWS)
    pool_select = torch.zeros(1, lanes, CHUNK_ROWS, RAW_WINDOW_TILE_ROWS)
    kv_row_start, kv_row_start_next = [], []
    for lane in range(lanes):
        position = positions[lane]
        stage_keep[0, lane, :, 0] = (lane_index < position % CACHE_WRITE_ROWS).float()
        for column in range(lanes * rows):
            if lane_of[column] != lane:
                continue
            row_position = row_positions[column]
            same_block = (row_position & KV_BLOCK_START_MASK) == (position & KV_BLOCK_START_MASK)
            target = stage_a if same_block else stage_b
            target[0, lane, row_position % CACHE_WRITE_ROWS, column] = 1.0
        pool_select[0, lane] = verify_host["pool_select_stack"][0, 0, position % COMPRESS_RATIO].reshape(
            CHUNK_ROWS, RAW_WINDOW_TILE_ROWS
        )
        start = lane * capacity + (position & KV_BLOCK_START_MASK) if active[lane] else scratch_start
        kv_row_start.append(start)
        kv_row_start_next.append(start + CACHE_WRITE_ROWS)
    return {
        "row_positions": torch.tensor(row_positions, dtype=torch.int64).reshape(1, 1, 1, CHUNK_ROWS),
        "indexer_neg_mask": torch.cat([row["indexer_neg_mask"] for row in per_row], dim=2),
        "row_keep_bits": row_keep_bits,
        "row_fill": row_fill,
        "block_index_i32": tuple(
            torch.tensor([position // COMPRESS_RATIO + block for position in positions], dtype=torch.int32)
            for block in range(1 if single_row else VERIFY_COMPLETED_BLOCKS)
        ),
        "kv_row_start_lanes": torch.tensor(kv_row_start, dtype=torch.int64),
        "kv_row_start_next_lanes": torch.tensor([] if single_row else kv_row_start_next, dtype=torch.int64),
        "kv_read_indices": torch.cat(
            [torch.arange(CACHE_WRITE_ROWS, dtype=torch.int64) + start for start in kv_row_start]
        ).reshape(1, 1, lanes * CACHE_WRITE_ROWS),
        "stage_keep": stage_keep.to(torch.bfloat16),
        "stage_a_select": stage_a.to(torch.bfloat16),
        "stage_b_select": None if single_row else stage_b.to(torch.bfloat16),
        "pool_select": pool_select.to(torch.bfloat16),
    }


def _lane_score_rows_of_composed(local_scores, lanes_of_rows, lanes: int, cache_rows: int, blocks: int):
    """Row r of the wide indexer's scores ``[1,1,32,B*cache_rows]`` windowed to lane ``lanes_of_rows[r]``'s columns:
    the chain form (one slice per row and their concat) that ttnn/fused/qsa_block.lane_score_rows_of replaces."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    windows = [
        ttnn.slice(
            local_scores,
            (0, 0, row, lane * cache_rows),
            (1, 1, row + 1, lane * cache_rows + blocks),
            memory_config=dram,
        )
        for row, lane in enumerate(lanes_of_rows)
    ]
    if len(windows) == 1:
        return windows[0]  # ttnn.concat of one tensor returns it: freeing the window would free the result
    stacked = ttnn.concat(windows, dim=2, memory_config=dram)
    _deallocate(*windows)
    return stacked


@dataclass(frozen=True)
class Qwen38TTNNQSALaneVerifyState:
    """Per-layer lane verify state beside the lane state: ``raw_history`` ``[1,B,32,128]`` BF16 TILE holds at rows
    0..2 of lane u the raw index keys of positions ``P_u - 3 .. P_u - 1`` (rows 3..31 exactly zero); ``raw_rows``
    ``[1,1,B*32,128]`` the last pass's raw keys per lane (the expand select's landing: lane u's row j at ``u*32 + j``),
    read as ``[1,B,32,128]`` by the commit's history select.  Fixed addresses."""

    layer_index: int
    epoch: int
    lanes: int
    raw_history: Any
    raw_rows: Any
    # True on an MTP lane width view (:meth:`Qwen38TTNNQSA.lane_verify_state_view`): both tensors are lane-prefix
    # aliases of the parent's buffers, which only the parent state releases.
    lane_alias: bool = False


class Qwen38TTNNQSA:
    """One exact global-B1 QSA decode layer on an admitted 1x4 mesh."""

    max_context = MAX_CONTEXT
    allocated_context = MAX_CONTEXT
    allocated_compressed_blocks = MAX_COMPRESSED_BLOCKS
    # The ttnn/fused/qsa_block programs (defaults; QWEN38_FUSED_OFF=<names> restores the chains), resolved at
    # construction and kept through trace capture (qsa_index_tail, qsa_main_tail (implies qsa_post_attention),
    # qsa_widen_partial, qsa_selection_row).
    _index_tail_fused = None
    _main_tail_fused = None
    _post_attention_fused = None
    _widen_partial_fused = None
    _trim_score_pages = None  # the decode's slice + reshape before the score gather as one program
    _trim_reduce = None  # widen + output reduce + typecast as one program
    _trim_post_attention = None  # the 48-core post-attention program on the one-row decode
    _tails_fused = None  # qsa_block.tails: the decode row's index and main tails as one program
    _row_gather = None
    _row_reduce_scatter = None
    _qsa_attend = None
    _qsa_attend_select = None
    _qsa_attend_handles = None  # the resolved pair, kept while use_qsa_attend(False) captures the chain's regime
    _wide_topk = False  # the decode top-k takes the K' 1024 fused body on rows past 32 chunks of 512 (use_wide_topk)
    _selection_row_fused = None
    _score_merge_fused = None
    _post_attention_rows = None  # qsa_rows program 5: the tile's post-attention glue as one 48-core program
    # its admission predicate, bound with the handle (the fused module is a local import of __init__)
    _post_attention_rows_admits = None
    _rows_fused = None  # ttnn/fused/qsa_rows: the verify-form glue on the 32-row tile (qsa_rows, a default)
    _rope64_inplace = None  # ttnn/fused/qsa_block.rope64_inplace, beside the qsa_rows family
    _compressed_rows_write = None  # ttnn/fused/qsa_block.compressed_rows_write, beside the qsa_rows family
    _index_verify = None  # ttnn/fused/qsa_block.index_verify, beside the qsa_rows family
    # the lanes' score-row windows: the chain here, ttnn/fused/qsa_block.lane_score_rows_of with qsa_score_merge
    _lane_score_rows_of = staticmethod(_lane_score_rows_of_composed)
    # The prefill slab's dense linears (ttnn/prefill_dense): the query-gate / K / V / output projections; the index
    # projections and every decode linear never read it.
    prefill_dense: Qwen38TTNNPrefillDense | None = None

    def __init__(
        self,
        mesh_device,
        mesh_contract: Qwen38MeshContract,
        weights: Qwen38TTNNQSAWeights,
        *,
        layer_index: int,
        rms_norm_eps: float = 1e-6,
        max_context: int = MAX_CONTEXT,
        allocated_context: int = MAX_CONTEXT,
        collective_topology=None,
        regime_split: bool | None = None,
        decode_dram_workers_per_bank: int = 1,
        prefill_dense: Qwen38TTNNPrefillDense | None = None,
    ) -> None:
        mesh_contract.validate_mesh(mesh_device)
        weights.validate(mesh_contract)
        self.prefill_dense = Qwen38TTNNPrefillDense.resolve(prefill_dense, mesh_device)
        if regime_split is not None and not isinstance(regime_split, bool):
            raise TypeError(f"regime_split must be a bool or None, got {regime_split!r}")
        self.regime_split = QSA_INDEXER_REGIME_SPLIT if regime_split is None else regime_split
        if max_context != MAX_CONTEXT:
            raise ValueError(f"exact checkpoint context is {MAX_CONTEXT}; refusing max_context={max_context}")
        allocated_context = validate_qsa_cache_capacity(allocated_context)
        if layer_index < 0:
            raise ValueError("QSA layer index must be nonnegative")
        if weights.layer_index != layer_index:
            raise ValueError(f"QSA weights belong to layer {weights.layer_index}, got module layer {layer_index}")
        if rms_norm_eps != 1e-6:
            raise ValueError(f"pinned QSA RMS epsilon is 1e-6, got {rms_norm_eps}")
        self.mesh_device = mesh_device
        self.mesh_contract = mesh_contract
        self.weights = weights
        self.layer_index = layer_index
        self.rms_norm_eps = rms_norm_eps
        self.max_context = MAX_CONTEXT
        self.allocated_context = allocated_context
        self._score_sum_compiled = False
        self.allocated_compressed_blocks = allocated_context // COMPRESS_RATIO
        self.collective_topology = collective_topology or ttnn.Topology.Linear
        self._next_epoch = 1
        self._live_epochs: set[int] = set()
        self._next_view_id = 1
        self._live_views: dict[int, int] = {}
        self._protected_views: set[int] = set()
        # A decode-trace chain captures one exact-position graph per token, each consuming the preceding QSA view, so
        # its staging, raw-tail and selection buffers must keep their capture-time addresses until the traces are
        # released. Eager decode leaves this off and reclaims immediately.
        self._trace_input_retention_active = False
        self._trace_retained_inputs: dict[tuple[str, int], Any] = {}
        self._trace_rollover_staging: list[Any] = []
        self._live_generic_epochs: set[int] = set()
        # Position-generic indexer window: the fixed 32-row query chunk is the
        # tile past the last resident block (the compressed cache of the generic
        # state carries that extra zero tile), so row 0 sees every resident column.
        self.indexer_chunk_start = self.allocated_compressed_blocks
        # paged_update_cache reads one height-sharded user per core.
        self.compressed_row_memory_config = ttnn.create_sharded_memory_config(
            (ttnn.TILE_SIZE, INDEX_HEAD_DIM),
            ttnn.CoreGrid(y=1, x=1),
            ttnn.ShardStrategy.HEIGHT,
            ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )

        self.compute_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        # The projection linears (qg, k, v, out, index_q, index_k) run the fidelity of their weight format
        # (decode_matmul: HiFi4 for bf16, HiFi2 for bf8, LoFi for bf4); every other program keeps compute_config.
        self.projection_compute_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=getattr(ttnn.MathFidelity, dense_math_fidelity_name(weights.weight_dtype)),
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        # The custom indexer LLK explicitly rejects FP32 DEST/full-sync.
        self.indexer_compute_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
            packer_l1_acc=False,
        )
        # DRAM-sharded decode matmul configs; every K=2560 projection shares
        # one eight-core activation shard of the gathered hidden state.
        workers = validate_decode_dram_workers(decode_dram_workers_per_bank)
        self.decode_dram_workers_per_bank = workers
        validate_dram_sharded_weight(
            weights.qg, mesh_device, HIDDEN_SIZE, 2 * LOCAL_QUERY_WIDTH, num_workers_per_dram_bank=workers
        )
        validate_dram_sharded_weight(
            weights.out, mesh_device, LOCAL_QUERY_WIDTH, HIDDEN_SIZE, num_workers_per_dram_bank=workers
        )
        self.hidden_act_memory_config, self.qg_program_config = dram_sharded_matmul_configs(
            mesh_device, HIDDEN_SIZE, 2 * LOCAL_QUERY_WIDTH, num_cores=8, num_workers_per_dram_bank=workers
        )
        _, self.kv_program_config = dram_sharded_matmul_configs(mesh_device, HIDDEN_SIZE, HEAD_DIM, num_cores=8)
        _, self.index_program_config = dram_sharded_matmul_configs(
            mesh_device, HIDDEN_SIZE, INDEX_HEAD_DIM, num_cores=8
        )
        # the served fused path's merged projection (_project_merged): qsa_proj_readers per bank whatever the
        # builder's count; two readers pad the bank shard to 16 tiles (15 with one)
        proj_readers = 1 if weights.projections is None else _merged_projection_readers(mesh_device)
        if weights.projections is not None:
            validate_dram_sharded_weight(
                weights.projections, mesh_device, HIDDEN_SIZE, PROJECTIONS_WIDTH, num_workers_per_dram_bank=proj_readers
            )
        # K blocks of 10 (merged projection, two readers) and 6 (output projection) tiles: fewer activation multicast
        # rounds than the default 5 and 3, the same K order per output tile (fp32 dest and partials)
        _, self.proj_program_config = dram_sharded_matmul_configs(
            mesh_device,
            HIDDEN_SIZE,
            PROJECTIONS_WIDTH,
            num_cores=8,
            num_workers_per_dram_bank=proj_readers,
            in0_block_w=QSA_PROJ_K_BLOCK if proj_readers == 2 else None,
        )
        out_pipeline = TP_SIZE == 4 and qsa_out_pipeline()
        self.out_act_memory_config, self.out_program_config = dram_sharded_matmul_configs(
            mesh_device,
            LOCAL_QUERY_WIDTH,
            HIDDEN_SIZE,
            num_cores=16 if TP_SIZE == 4 else 8,
            num_workers_per_dram_bank=workers,
            pipeline=out_pipeline,
            in0_block_w=QSA_OUT_K_BLOCK if TP_SIZE == 4 and not out_pipeline else None,
        )

        self.index_gate = ttnn.from_torch(
            torch.full((1, 1, ttnn.TILE_SIZE, 1), INDEX_HEAD_DIM**-0.5, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
        )
        mesh_contract.validate_tensor(self.index_gate, placement=TensorPlacement.REPLICATED)
        _require_shape(self.index_gate, (1, 1, ttnn.TILE_SIZE, 1), "QSA index score gate")
        if self.index_gate.dtype != ttnn.bfloat16 or self.index_gate.layout != ttnn.TILE_LAYOUT:
            raise RuntimeError("QSA index score gate must be BF16 TILE")
        # The zero V half of the sparse_sdpa query row, one per local head.
        self.zero_value_half = self._allocate_replicated_tile_zeros((1, QUERY_HEADS_PER_DEVICE, 1, HEAD_DIM))
        self.uint32_rows = {
            name: _upload_uint32(mesh_device, mesh_contract, values, layout=ttnn.ROW_MAJOR_LAYOUT)
            for name, values in qsa_row_constants().items()
        }
        for name, value in self.uint32_rows.items():
            _require_shape(value, (1, 1, 1, QSA_ROW_WIDTHS[name]), f"QSA {name} row")
            if value.dtype != ttnn.uint32 or value.layout != ttnn.ROW_MAJOR_LAYOUT:
                raise RuntimeError(f"QSA {name} row must be UINT32 ROW_MAJOR")
        self.block_offsets = self.uint32_rows["block_offsets"]
        self.rep_index_lo = self.uint32_rows["rep_index_lo"]
        self.rep_index_hi = self.uint32_rows["rep_index_hi"]
        self.sentinel_pad = self.uint32_rows["sentinel_pad"]
        self.arange_row = self.uint32_rows["arange_row"]
        self.keep_step = self.uint32_rows["keep_step"]
        self.sentinel_step = self.uint32_rows["sentinel_step"]
        self.slot_zero = self.uint32_rows["slot_zero"]
        # The fused index tail stands in for the chain after the two index linears in forward_decode_generic; the
        # chain methods below stay the composed reference it is gated against.
        from models.demos.blackhole.qwen38_flash_next.ttnn import fused as fused_kernels

        if fused_kernels.enabled("qsa_index_tail"):
            self._index_tail_fused = fused_kernels.kernel("qsa_index_tail").fused
        if fused_kernels.enabled("qsa_main_tail"):
            self._main_tail_fused = fused_kernels.kernel("qsa_main_tail").fused
            self._post_attention_fused = fused_kernels.kernel("qsa_post_attention").fused
        elif fused_kernels.enabled("qsa_post_attention"):
            raise ValueError(
                "qsa_post_attention reads the gates from the fused main tail's qg shard: enable qsa_main_tail too"
            )
        if fused_kernels.enabled("qsa_widen_partial"):
            self._widen_partial_fused = fused_kernels.kernel("qsa_widen_partial").fused
        if (
            TP_SIZE == 4
            and self._index_tail_fused is not None
            and self._main_tail_fused is not None
            and os.environ.get(TAILS_ONE_ENV, "1") != "0"
        ):
            self._tails_fused = fused_kernels.qsa_block.tails
        # the decode row's hidden gather and output reduce-scatter as one-core in-kernel fabric programs (row_ccl)
        self._row_gather = fused_kernels.row_ccl.resolve("row_gather", mesh_device)
        self._row_reduce_scatter = fused_kernels.row_ccl.resolve("row_reduce_scatter", mesh_device)
        # sparse attention + gated output as one flash-decode program over many cores (decode rows only)
        if (
            fused_kernels.enabled("qsa_attend")
            and isinstance(mesh_device, ttnn.MeshDevice)
            and fused_kernels.qsa_attend.fits(mesh_device)
        ):
            fused_kernels.qsa_attend.prepare(mesh_device)
            self._qsa_attend = fused_kernels.qsa_attend.qsa_attend
            self._qsa_attend_select = fused_kernels.qsa_attend.qsa_attend_select
            self._qsa_attend_handles = (self._qsa_attend, self._qsa_attend_select)
        if fused_kernels.enabled("qsa_selection_row"):
            self._selection_row_fused = fused_kernels.kernel("qsa_selection_row").fused
        if fused_kernels.enabled("qsa_score_merge"):
            self._score_merge_fused = fused_kernels.kernel("qsa_score_merge").fused
            self._lane_score_rows_of = fused_kernels.qsa_block.lane_score_rows_of
        if fused_kernels.enabled("qsa_rows"):
            # the verify-form rows family (forward_verify_generic's glue on the 32-row tile), program by program
            self._rows_fused = fused_kernels.qsa_rows
            if TP_SIZE == 4:
                self._rope64_inplace = fused_kernels.qsa_block.rope64_inplace
                self._compressed_rows_write = fused_kernels.qsa_block.compressed_rows_write
                self._index_verify = fused_kernels.qsa_block.index_verify
            self._post_attention_rows_admits = fused_kernels.qsa_rows.post_attention_rows_admits
            if fused_kernels.enabled(fused_kernels.qsa_rows.PA_NAME):
                # program 5: the post-attention glue of the tile as one 48-core program
                self._post_attention_rows = fused_kernels.kernel(fused_kernels.qsa_rows.PA_NAME).fused
        # The served path's one linear for the five projections (_project_merged): both fused tails read their column
        # windows of its shard, so it needs both on and the merged weight resident (a container built without it, the
        # dev microtests' random weights, runs the separate linears).  The lanes run the separate linears.
        self.merged_projections = (
            self._index_tail_fused is not None and self._main_tail_fused is not None and weights.projections is not None
        )
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_trim

        self._trim_score_pages = qsa_trim.score_pages_for(self)
        self._trim_post_attention = qsa_trim.post_attention_for(self)
        self._trim_reduce = qsa_trim.reduce_for(self)
        switches = (
            self._index_tail_fused,
            self._main_tail_fused,
            self._widen_partial_fused,
            self._selection_row_fused,
            self._score_merge_fused,
        )
        if any(switch is not None for switch in switches):
            self.forward_decode_generic = functools.partial(type(self)._forward_decode_generic_fused, self)
        # The lane body runs the six programs as one piece (B-row forms throughout); with any of them off it stays
        # the lane chain.
        if all(switch is not None for switch in switches):
            self.forward_decode_lanes = functools.partial(type(self)._forward_decode_lanes_fused, self)

    def deallocate(self) -> None:
        """Release module-owned constants after every state epoch is gone.

        Static checkpoint weights have independent ownership and are released
        with :meth:`Qwen38TTNNQSAWeights.deallocate`.
        """

        if (
            self._live_epochs
            or self._live_views
            or self._trace_retained_inputs
            or self._trace_rollover_staging
            or self._live_generic_epochs
        ):
            raise RuntimeError(
                "cannot deallocate QSA module constants while state is live: "
                f"epochs={sorted(self._live_epochs)} views={sorted(self._live_views)} "
                f"trace_inputs={len(self._trace_retained_inputs)} "
                f"trace_rollover_staging={len(self._trace_rollover_staging)} "
                f"generic_epochs={sorted(self._live_generic_epochs)}"
            )
        _deallocate(self.index_gate, self.zero_value_half, *self.uint32_rows.values())
        self._release_shared_rows(keep=0)

    # Per-token rows shared by every layer of one mesh: the natural-order
    # sparse row and the template masks depend only on host ints, so the first
    # layer at a position builds them and the other eleven reuse the tensor.
    _shared_rows: dict[tuple, _SharedRow] = {}

    def _shared_row(self, key: tuple, build):
        """Return the row for ``key`` (built once); a trace that reads it retains it with this module."""

        full_key = (id(self.mesh_device), *key)
        entry = self._shared_rows.get(full_key)
        if entry is None:
            entry = self._shared_rows[full_key] = _SharedRow(self.mesh_device, build(), retained=False)
        if self._trace_input_retention_active and not entry.retained:
            entry.retained = True
            self._trace_retained_inputs.setdefault(_tensor_key(entry.tensor), entry.tensor)
        if not entry.retained:
            self._release_shared_rows(keep=SHARED_ROW_CACHE)
        return entry.tensor

    def _release_shared_rows(self, *, keep: int) -> None:
        """Release this mesh's eager rows beyond the ``keep`` most recent; retained rows stay."""

        eager = [
            key for key, entry in self._shared_rows.items() if key[0] == id(self.mesh_device) and not entry.retained
        ]
        for key in eager[: max(0, len(eager) - keep)]:
            ttnn.deallocate(self._shared_rows.pop(key).tensor)

    def _step_window(self, step, count: int):
        # count leading entries of the step's first half, then its second half.
        # The window is half the row, so slice.cpp never hands back the module
        # row itself (its full-width no-op) and every window can be released.
        if not 0 <= count <= SPARSE_INDEX_CAPACITY:
            raise ValueError(f"step window count must be in [0, {SPARSE_INDEX_CAPACITY}], got {count}")
        return ttnn.slice(
            step,
            (0, 0, 0, SPARSE_INDEX_CAPACITY - count),
            (1, 1, 1, 2 * SPARSE_INDEX_CAPACITY - count),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def _natural_row(self, context_length: int):
        """``[0 .. P | sentinels]``: every causal token in natural order (two device ops per token)."""

        def build():
            sentinel_bits = self._step_window(self.sentinel_step, context_length)
            row = ttnn.bitwise_or(self.arange_row, sentinel_bits, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(sentinel_bits)
            return row

        return self._shared_row(("natural", context_length), build)

    def _template_masks(self, complete_token_count: int, tail_start: int, valid_count: int):
        """Keep window over the expanded slots and the tail-ids-then-sentinels row (five or six ops per token)."""

        keep = self._shared_row(
            ("keep", complete_token_count), lambda: self._step_window(self.keep_step, complete_token_count)
        )

        def build_tail():
            # Slots [lo, valid) hold tail_start + (slot - lo); slots >= valid hold the sentinel.
            past_complete = self._step_window(self.sentinel_step, complete_token_count)
            sentinel_bits = self._step_window(self.sentinel_step, valid_count)
            shift = tail_start - complete_token_count
            ids = (
                self.arange_row
                if shift == 0
                else ttnn.add(self.arange_row, shift, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            )
            tail = ttnn.bitwise_and(ids, past_complete, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            row = ttnn.bitwise_or(tail, sentinel_bits, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(past_complete, sentinel_bits, tail, None if ids is self.arange_row else ids)
            return row

        tail_sentinel = self._shared_row(("tail", complete_token_count, tail_start, valid_count), build_tail)
        return keep, tail_sentinel

    @property
    def trace_retained_input_count(self) -> int:
        return len(self._trace_retained_inputs)

    @property
    def trace_rollover_staging_count(self) -> int:
        return len(self._trace_rollover_staging)

    def begin_trace_input_retention(self) -> None:
        """Keep consumed view inputs alive while an exact-position trace chain is captured."""

        if self._trace_input_retention_active:
            raise RuntimeError("QSA trace-input retention is already active")
        if self._trace_retained_inputs:
            raise RuntimeError("QSA retained trace inputs were not released")
        if self._trace_rollover_staging:
            raise RuntimeError("QSA trace rollover staging was not released")
        self._trace_input_retention_active = True

    def preallocate_trace_rollover_staging(self, count: int) -> None:
        """Prepare exact-address QSA rollover buffers before trace capture starts."""

        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("QSA trace rollover staging count must be a positive integer")
        if not self._trace_input_retention_active:
            raise RuntimeError("QSA trace-input retention must be active before rollover staging is prepared")
        if self._trace_rollover_staging:
            raise RuntimeError("QSA trace rollover staging is already prepared")
        for _ in range(count):
            self._trace_rollover_staging.append(
                self._allocate_pair_grouped(
                    (1, 1, CACHE_WRITE_ROWS, 2 * HEAD_DIM),
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                )
            )

    def end_trace_input_retention(self) -> int:
        """Stop retaining new inputs and return the number owned by this module."""

        if not self._trace_input_retention_active:
            raise RuntimeError("QSA trace-input retention is not active")
        self._trace_input_retention_active = False
        return len(self._trace_retained_inputs)

    def release_trace_retained_inputs(self) -> None:
        """Release trace-chain inputs after every trace using them has been released."""

        if self._trace_input_retention_active:
            raise RuntimeError("cannot release QSA trace inputs while retention is active")
        released = set(self._trace_retained_inputs)
        for key, tensor in tuple(self._trace_retained_inputs.items()):
            ttnn.deallocate(tensor)
            del self._trace_retained_inputs[key]
        for key in [key for key, entry in self._shared_rows.items() if _tensor_key(entry.tensor) in released]:
            del self._shared_rows[key]
        while self._trace_rollover_staging:
            ttnn.deallocate(self._trace_rollover_staging.pop())

    def _allocate_pair_grouped(self, shape: tuple[int, ...], *, layout) -> Any:
        value = ttnn.zeros(
            shape,
            dtype=ttnn.bfloat16,
            layout=layout,
            device=self.mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _canonicalize_zero_allocation_topology(value, self.mesh_contract)
        _retag_tensor(value, reference=value, shard_dim=1)
        self.mesh_contract.validate_tensor(value, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=1)
        return value

    def _take_next_kv_staging(self) -> Any:
        if not self._trace_input_retention_active:
            return self._allocate_pair_grouped(
                (1, 1, CACHE_WRITE_ROWS, 2 * HEAD_DIM),
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
        if not self._trace_rollover_staging:
            raise RuntimeError("QSA trace capture reached an unprepared KV-staging rollover")
        return self._trace_rollover_staging.pop(0)

    def _allocate_replicated_tile_zeros(self, shape: tuple[int, ...]) -> Any:
        value = ttnn.zeros(
            shape,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _canonicalize_zero_allocation_topology(value, self.mesh_contract)
        return value

    def allocate_state(self) -> Qwen38TTNNQSAState:
        """Allocate this layer's persistent caches and empty decode staging."""

        packed_kv = self._allocate_pair_grouped(
            (1, 1, self.allocated_context, 2 * HEAD_DIM),
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        compressed = self._allocate_replicated_tile_zeros((1, 1, self.allocated_compressed_blocks, INDEX_HEAD_DIM))
        staging = self._allocate_pair_grouped((1, 1, CACHE_WRITE_ROWS, 2 * HEAD_DIM), layout=ttnn.ROW_MAJOR_LAYOUT)
        epoch = self._next_epoch
        self._next_epoch += 1
        self._live_epochs.add(epoch)
        view_id = self._allocate_view_id(epoch)
        return Qwen38TTNNQSAState(
            layer_index=self.layer_index,
            epoch=epoch,
            view_id=view_id,
            next_position=0,
            compressed_blocks=0,
            raw_tail_count=0,
            raw_index_tail=None,
            packed_kv_cache=packed_kv,
            compressed_index_cache=compressed,
            kv_staging=staging,
            kv_staging_owned=True,
        )

    def release_state(self, state: Qwen38TTNNQSAState) -> None:
        """Release one cache epoch after every snapshot/view is dead."""

        self._validate_state(state)
        sibling_views = {
            view_id for view_id, epoch in self._live_views.items() if epoch == state.epoch and view_id != state.view_id
        }
        if sibling_views:
            raise RuntimeError(
                f"cannot release QSA cache epoch {state.epoch}; live sibling views remain {sorted(sibling_views)}"
            )
        self._release_view_transients(state)
        _deallocate(state.packed_kv_cache, state.compressed_index_cache)
        self._live_views.pop(state.view_id)
        self._protected_views.discard(state.view_id)
        self._live_epochs.remove(state.epoch)

    def reset_state(self, state: Qwen38TTNNQSAState) -> Qwen38TTNNQSAState:
        """Release an unbranched epoch and allocate a fresh empty state."""

        self.release_state(state)
        return self.allocate_state()

    def allocate_paged_pools(self, paging: Qwen38LanePaging) -> Qwen38TTNNQSAPagedPools:
        """Allocate this layer's shared KV and index pools (zeros) for ``paging``."""

        validate_index_paging(paging, self.allocated_context)
        kv = self._allocate_pair_grouped((1, 1, paging.pool_rows, 2 * HEAD_DIM), layout=ttnn.ROW_MAJOR_LAYOUT)
        try:
            index = self._allocate_replicated_tile_zeros(
                (paging.num_pages, 1, paging.page_size // COMPRESS_RATIO, INDEX_HEAD_DIM)
            )
        except BaseException:
            _deallocate(kv)
            raise
        return Qwen38TTNNQSAPagedPools(kv=kv, index=index)

    def allocate_generic_state(
        self,
        paging: Qwen38LanePaging | None = None,
        pools: Qwen38TTNNQSAPagedPools | None = None,
        page_table: Any = None,
    ) -> Qwen38TTNNQSAGenericState:
        """Allocate the fixed-address caches, staging tile and raw-key ring of the generic body.

        With ``paging`` the caches are the shared ``pools`` (not owned) and ``page_table`` the chain's table."""

        if paging is None:
            if pools is not None or page_table is not None:
                raise ValueError("QSA generic pools and page table require paging")
            packed_kv = self._allocate_pair_grouped(
                (1, 1, self.allocated_context, 2 * HEAD_DIM),
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            compressed = self._allocate_replicated_tile_zeros(
                (1, 1, self.allocated_compressed_blocks + ttnn.TILE_SIZE, INDEX_HEAD_DIM)
            )
        else:
            if pools is None or page_table is None:
                raise ValueError("QSA paged generic state requires pools and page_table")
            validate_index_paging(paging, self.allocated_context)
            packed_kv = pools.kv
            compressed = pools.index
        epoch = self._next_epoch
        self._next_epoch += 1
        self._live_generic_epochs.add(epoch)
        return Qwen38TTNNQSAGenericState(
            layer_index=self.layer_index,
            epoch=epoch,
            packed_kv_cache=packed_kv,
            compressed_index_cache=compressed,
            kv_staging=self._allocate_pair_grouped((1, 1, CACHE_WRITE_ROWS, 2 * HEAD_DIM), layout=ttnn.TILE_LAYOUT),
            raw_key_ring=self._allocate_replicated_tile_zeros((1, 1, CACHE_WRITE_ROWS, INDEX_HEAD_DIM)),
            paging=paging,
            page_table=page_table,
        )

    def release_generic_state(self, state: Qwen38TTNNQSAGenericState) -> None:
        self._validate_generic_state(state)
        if state.paging is None:
            _deallocate(state.packed_kv_cache, state.compressed_index_cache, state.kv_staging, state.raw_key_ring)
        else:
            _deallocate(state.kv_staging, state.raw_key_ring)
        self._live_generic_epochs.remove(state.epoch)

    def reset_generic_state_inplace(self, state: Qwen38TTNNQSAGenericState) -> None:
        """Zero the staging tile and raw-key ring without changing any address (trace safe).

        The two caches need no reset: sparse_sdpa gathers only rows <= P and
        the indexer masks blocks >= complete_blocks, so stale finite values are
        never observable.
        """

        self._validate_generic_state(state)
        for label, tensor in (("QSA KV staging", state.kv_staging), ("QSA raw-key ring", state.raw_key_ring)):
            zeroed = ttnn.fill(tensor, 0.0, output_tensor=tensor)
            if _tensor_key(zeroed) != _tensor_key(tensor):
                raise RuntimeError(f"{label} reset was not in place")

    def _validate_generic_state(self, state: Qwen38TTNNQSAGenericState) -> None:
        if state.layer_index != self.layer_index:
            raise ValueError(f"QSA generic state belongs to layer {state.layer_index}, expected {self.layer_index}")
        if state.epoch not in self._live_generic_epochs:
            raise ValueError(f"QSA generic state epoch {state.epoch} was not allocated by this module")
        if state.paging is None:
            kv_shape = (1, 1, self.allocated_context, 2 * HEAD_DIM)
            index_shape = (1, 1, self.allocated_compressed_blocks + ttnn.TILE_SIZE, INDEX_HEAD_DIM)
        else:
            validate_index_paging(state.paging, self.allocated_context)
            kv_shape = (1, 1, state.paging.pool_rows, 2 * HEAD_DIM)
            index_shape = (
                state.paging.num_pages,
                1,
                state.paging.page_size // COMPRESS_RATIO,
                INDEX_HEAD_DIM,
            )
            _require_shape(state.page_table, (1, 1, MAX_LANES, state.paging.max_blocks), "QSA generic page table")
        expected = (
            ("packed QSA cache", state.packed_kv_cache, kv_shape),
            ("compressed index cache", state.compressed_index_cache, index_shape),
            ("QSA KV staging", state.kv_staging, (1, 1, CACHE_WRITE_ROWS, 2 * HEAD_DIM)),
            ("QSA raw-key ring", state.raw_key_ring, (1, 1, CACHE_WRITE_ROWS, INDEX_HEAD_DIM)),
        )
        for label, tensor, shape in expected:
            _require_shape(tensor, shape, label)
            if tensor.dtype != ttnn.bfloat16:
                raise RuntimeError(f"{label} must be BF16, got {tensor_metadata(tensor)}")
        if state.packed_kv_cache.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(f"packed QSA cache must be ROW_MAJOR, got {tensor_metadata(state.packed_kv_cache)}")
        for label, tensor, _ in expected[1:]:
            if tensor.layout != ttnn.TILE_LAYOUT:
                raise RuntimeError(f"{label} must be TILE, got {tensor_metadata(tensor)}")
        for tensor in (state.packed_kv_cache, state.kv_staging):
            self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=1)
        for tensor in (state.compressed_index_cache, state.raw_key_ring):
            self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)

    def _validate_position_inputs(self, position: Qwen38TTNNQSAPositionInputs) -> None:
        expected = (
            ("kv_block_start", position.kv_block_start, (1, 1, 1, 1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            ("kv_row_hit", position.kv_row_hit, (1, 1, CACHE_WRITE_ROWS, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT),
            ("kv_row_keep", position.kv_row_keep, (1, 1, CACHE_WRITE_ROWS, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT),
            ("ring_hit", position.ring_hit, (1, 1, CACHE_WRITE_ROWS, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT),
            ("ring_keep", position.ring_keep, (1, 1, CACHE_WRITE_ROWS, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT),
            ("block_index_i32", position.block_index_i32, (1,), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
            (
                "indexer_neg_mask",
                position.indexer_neg_mask,
                (1, 1, 1, self.allocated_compressed_blocks),
                ttnn.bfloat16,
                ttnn.ROW_MAJOR_LAYOUT,
            ),
            (
                "row_keep_bits",
                position.row_keep_bits,
                (1, 1, 1, SPARSE_INDEX_CAPACITY),
                ttnn.uint32,
                ttnn.ROW_MAJOR_LAYOUT,
            ),
            (
                "row_fill",
                position.row_fill,
                (1, 1, 1, SPARSE_INDEX_CAPACITY),
                ttnn.uint32,
                ttnn.ROW_MAJOR_LAYOUT,
            ),
        )
        for name, tensor, shape, dtype, layout in expected:
            _require_shape(tensor, shape, f"QSA position input {name}")
            if tensor.dtype != dtype or tensor.layout != layout:
                raise RuntimeError(
                    f"QSA position input {name} must be {dtype} {layout} {list(shape)}, got {tensor_metadata(tensor)}"
                )

    def _allocate_view_id(self, epoch: int) -> int:
        view_id = self._next_view_id
        self._next_view_id += 1
        self._live_views[view_id] = epoch
        return view_id

    def checkpoint_state(self, state: Qwen38TTNNQSAState) -> Qwen38TTNNQSAState:
        """Protect and return an immutable rollback view.

        The first branch step must pass ``retain_input_state=True``.  The guard
        in :meth:`forward_decode` rejects accidental consumption of this view.
        """

        self._validate_state(state)
        epoch_views = {view_id for view_id, epoch in self._live_views.items() if epoch == state.epoch}
        if epoch_views != {state.view_id}:
            raise RuntimeError(f"QSA checkpoint requires one unbranched live view, got {sorted(epoch_views)}")
        if self._protected_views:
            raise RuntimeError(f"another QSA checkpoint is already protected: {sorted(self._protected_views)}")
        self._protected_views.add(state.view_id)
        return state

    def _validate_transaction_pair(
        self,
        checkpoint: Qwen38TTNNQSAState,
        current: Qwen38TTNNQSAState,
    ) -> None:
        if checkpoint.view_id not in self._protected_views:
            raise RuntimeError(f"QSA checkpoint view {checkpoint.view_id} is not protected")
        expected = {checkpoint.view_id, current.view_id}
        actual = {view_id for view_id, epoch in self._live_views.items() if epoch == checkpoint.epoch}
        if actual != expected:
            raise RuntimeError(
                "QSA transaction must have exactly its checkpoint and current branch live; "
                f"expected {sorted(expected)}, got {sorted(actual)}"
            )

    @staticmethod
    def _same_tensor(left, right) -> bool:
        return left is not None and right is not None and _tensor_key(left) == _tensor_key(right)

    def _release_view_transients(self, state: Qwen38TTNNQSAState, *, preserve_complete=None) -> None:
        owned = [state.raw_index_tail, state.kv_staging if state.kv_staging_owned else None]
        selection = state.last_selection
        if selection is not None:
            if (
                selection.owns_complete_indices
                and selection.complete_indices is not None
                and not self._same_tensor(selection.complete_indices, preserve_complete)
            ):
                owned.append(selection.complete_indices)
            if selection.owns_sparse_indices:
                owned.append(selection.sparse_indices)
        if self._trace_input_retention_active:
            for tensor in owned:
                if tensor is None:
                    continue
                self._trace_retained_inputs.setdefault(_tensor_key(tensor), tensor)
        else:
            _deallocate(*owned)

    def _consume_view(self, state: Qwen38TTNNQSAState, *, preserve_complete=None) -> None:
        self._release_view_transients(state, preserve_complete=preserve_complete)
        self._live_views.pop(state.view_id)
        self._protected_views.discard(state.view_id)

    def _transfer_complete_selection(
        self,
        source: Qwen38TTNNQSAState,
        target: Qwen38TTNNQSAState,
    ) -> tuple[Qwen38TTNNQSAState, Any | None]:
        """Transfer ownership when ``target`` borrows ``source`` block IDs."""

        old = source.last_selection
        new = target.last_selection
        same_complete = (
            old is not None
            and new is not None
            and (
                (old.complete_indices is None and new.complete_indices is None)
                or self._same_tensor(old.complete_indices, new.complete_indices)
            )
        )
        if old is None or new is None or new.source_view_id != source.view_id or not same_complete:
            return target, None
        transferred = replace(
            new,
            source_view_id=target.view_id,
            owns_complete_indices=old.owns_complete_indices,
        )
        preserve = old.complete_indices if old.owns_complete_indices else None
        return replace(target, last_selection=transferred), preserve

    def restore_state(
        self,
        current: Qwen38TTNNQSAState,
        checkpoint: Qwen38TTNNQSAState,
    ) -> Qwen38TTNNQSAState:
        """Discard one speculative branch and return its live checkpoint."""

        self._validate_state(current)
        self._validate_state(checkpoint)
        if current.epoch != checkpoint.epoch:
            raise ValueError("cannot restore QSA state across cache epochs")
        self._validate_transaction_pair(checkpoint, current)
        if current.view_id == checkpoint.view_id:
            self._protected_views.discard(checkpoint.view_id)
            return checkpoint
        self._consume_view(current)
        self._protected_views.discard(checkpoint.view_id)
        return checkpoint

    def commit_state(
        self,
        checkpoint: Qwen38TTNNQSAState,
        current: Qwen38TTNNQSAState,
    ) -> Qwen38TTNNQSAState:
        """Commit a branch and release only superseded checkpoint transients."""

        self._validate_state(checkpoint)
        self._validate_state(current)
        if current.epoch != checkpoint.epoch:
            raise ValueError("cannot commit QSA state across cache epochs")
        self._validate_transaction_pair(checkpoint, current)
        if current.view_id == checkpoint.view_id:
            self._protected_views.discard(checkpoint.view_id)
            return current
        current, preserve_complete = self._transfer_complete_selection(checkpoint, current)
        self._consume_view(checkpoint, preserve_complete=preserve_complete)
        self._protected_views.discard(current.view_id)
        return current

    def _validate_state(self, state: Qwen38TTNNQSAState) -> None:
        if state.layer_index != self.layer_index:
            raise ValueError(f"QSA state belongs to layer {state.layer_index}, expected {self.layer_index}")
        if state.epoch not in self._live_epochs:
            raise ValueError(f"QSA state cache epoch {state.epoch} was not allocated by this module")
        if self._live_views.get(state.view_id) != state.epoch:
            raise ValueError(f"QSA state view {state.view_id} is no longer live in epoch {state.epoch}")
        if not 0 <= state.next_position <= self.allocated_context:
            raise ValueError(
                f"QSA next position is outside allocated cache [0, {self.allocated_context}]: "
                f"{state.next_position}; semantic model limit remains {MAX_CONTEXT}"
            )
        expected_blocks, expected_tail = divmod(state.next_position, COMPRESS_RATIO)
        if state.compressed_blocks != expected_blocks or state.raw_tail_count != expected_tail:
            raise RuntimeError(
                "QSA compression metadata is inconsistent with position: "
                f"position={state.next_position} blocks={state.compressed_blocks} tail={state.raw_tail_count}"
            )
        if (state.raw_index_tail is None) != (state.raw_tail_count == 0):
            raise RuntimeError("QSA raw-tail tensor/count disagree")
        if state.raw_index_tail is not None:
            _require_shape(state.raw_index_tail, (1, 1, state.raw_tail_count, INDEX_HEAD_DIM), "raw index tail")
            if state.raw_index_tail.dtype != ttnn.bfloat16 or state.raw_index_tail.layout != ttnn.TILE_LAYOUT:
                raise RuntimeError("raw QSA index tail must be BF16 TILE")
            self.mesh_contract.validate_tensor(state.raw_index_tail, placement=TensorPlacement.REPLICATED)
        _require_shape(
            state.packed_kv_cache,
            (1, 1, self.allocated_context, 2 * HEAD_DIM),
            "packed QSA cache",
        )
        _require_shape(
            state.compressed_index_cache,
            (1, 1, self.allocated_compressed_blocks, INDEX_HEAD_DIM),
            "compressed index cache",
        )
        _require_shape(state.kv_staging, (1, 1, CACHE_WRITE_ROWS, 2 * HEAD_DIM), "QSA KV staging")
        self.mesh_contract.validate_tensor(
            state.packed_kv_cache, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=1
        )
        self.mesh_contract.validate_tensor(state.compressed_index_cache, placement=TensorPlacement.REPLICATED)
        self.mesh_contract.validate_tensor(state.kv_staging, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=1)
        if state.packed_kv_cache.dtype != ttnn.bfloat16 or state.packed_kv_cache.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError("packed QSA cache must be BF16 ROW_MAJOR")
        if (
            state.compressed_index_cache.dtype != ttnn.bfloat16
            or state.compressed_index_cache.layout != ttnn.TILE_LAYOUT
        ):
            raise RuntimeError("compressed QSA index cache must be BF16 TILE")
        if state.kv_staging.dtype != ttnn.bfloat16 or state.kv_staging.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError("QSA KV staging must be BF16 ROW_MAJOR")
        if state.last_selection is not None:
            selection = state.last_selection
            if selection.layer_index != state.layer_index or selection.epoch != state.epoch:
                raise RuntimeError("QSA state selection belongs to another layer/cache epoch")
            if self._live_views.get(selection.source_view_id) != state.epoch:
                raise RuntimeError("QSA state selection source view is no longer live")

    def _validate_rope(self, cos, sin, label: str) -> None:
        for value in (cos, sin):
            _require_shape(value, (1, 1, 1, ROPE_DIM), label)
            if value.dtype != ttnn.bfloat16 or value.layout != ttnn.TILE_LAYOUT:
                raise RuntimeError(f"{label} must be BF16 TILE [1,1,1,{ROPE_DIM}], got {tensor_metadata(value)}")
            self.mesh_contract.validate_tensor(value, placement=TensorPlacement.REPLICATED)

    def _validate_reuse_selection(
        self,
        selection: Qwen38TTNNQSASelection,
        state: Qwen38TTNNQSAState,
    ) -> None:
        if selection.layer_index != self.layer_index or selection.epoch != state.epoch:
            raise ValueError("reused QSA selection belongs to another layer/cache epoch")
        if self._live_views.get(selection.source_view_id) != state.epoch:
            raise ValueError(f"reused QSA selection source view {selection.source_view_id} is no longer live")
        draft_distance = state.next_position - selection.source_position
        if not 0 <= draft_distance <= MAX_SPECULATIVE_STEPS:
            raise ValueError(
                f"QSA selection reuse distance must be in [0,{MAX_SPECULATIVE_STEPS}], got {draft_distance}"
            )
        if selection.complete_token_count % COMPRESS_RATIO or not (0 <= selection.complete_token_count <= TOKEN_BUDGET):
            raise ValueError("reused QSA selection has an invalid complete-token count")
        if (selection.complete_indices is None) != (selection.complete_token_count == 0):
            raise ValueError("reused QSA complete index tensor/count disagree")
        if selection.complete_indices is not None:
            _require_shape(
                selection.complete_indices,
                (1, 1, 1, TOKEN_BUDGET),
                "reused complete QSA indices",
            )
            if (
                selection.complete_indices.dtype != ttnn.uint32
                or selection.complete_indices.layout != ttnn.ROW_MAJOR_LAYOUT
            ):
                raise RuntimeError("reused complete QSA indices must be UINT32 ROW_MAJOR")
            self.mesh_contract.validate_tensor(
                selection.complete_indices,
                placement=TensorPlacement.REPLICATED,
            )
        elif selection.tail_start:
            raise ValueError("a reused QSA selection without scored blocks must start its tail at token 0")
        _require_shape(
            selection.sparse_indices,
            (1, 1, 1, SPARSE_INDEX_CAPACITY),
            "source sparse QSA indices",
        )
        if selection.sparse_indices.dtype != ttnn.uint32 or selection.sparse_indices.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError("source sparse QSA indices must be UINT32 ROW_MAJOR")
        self.mesh_contract.validate_tensor(selection.sparse_indices, placement=TensorPlacement.REPLICATED)

    def _all_gather_hidden(self, hidden_sharded):
        _require_shape(hidden_sharded, (1, 1, 1, HIDDEN_SIZE // TP_SIZE), "QSA hidden input")
        self.mesh_contract.validate_tensor(hidden_sharded, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        # The gather writes the eight-core activation shard the index and main
        # projections read; the tensor stays allocated through the layer (20 KB
        # per core), as the GDN and MoE gathers do.
        if self._row_gather is not None:
            full_hidden = self._row_gather(hidden_sharded, self.hidden_act_memory_config)
        else:
            from models.demos.blackhole.qwen38_flash_next.ttnn import fused as fused_kernels

            full_hidden = fused_kernels.resolve_admitted("row_gather")(
                hidden_sharded,
                cluster_axis=TP_AXIS,
                memory_config=self.hidden_act_memory_config,
            )
        _require_shape(full_hidden, (1, 1, 1, HIDDEN_SIZE), "QSA hidden all-gather")
        self.mesh_contract.validate_tensor(full_hidden, placement=TensorPlacement.REPLICATED)
        return full_hidden

    def _index_projection(self, full_hidden, cos, sin):
        index_q_ws = ttnn.linear(
            full_hidden,
            self.weights.index_q,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=self.index_program_config,
            compute_kernel_config=self.projection_compute_config,
        )
        raw_key_ws = ttnn.linear(
            full_hidden,
            self.weights.index_k,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=self.index_program_config,
            compute_kernel_config=self.projection_compute_config,
        )
        index_q = ttnn.to_memory_config(index_q_ws, ttnn.DRAM_MEMORY_CONFIG)
        raw_key = ttnn.to_memory_config(raw_key_ws, ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(index_q_ws, raw_key_ws)
        self.mesh_contract.validate_tensor(index_q, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
        self.mesh_contract.validate_tensor(raw_key, placement=TensorPlacement.REPLICATED)
        _require_shape(index_q, (1, 1, 1, INDEX_HEAD_DIM), "local index query")
        _require_shape(raw_key, (1, 1, 1, INDEX_HEAD_DIM), "raw index key")
        _retag_tensor(index_q, reference=full_hidden, shard_dim=1)

        normalized = ttnn.rms_norm(
            index_q,
            epsilon=self.rms_norm_eps,
            weight=self.weights.index_q_norm,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(index_q)
        rotated = apply_partial_rope_prefill(normalized, cos, sin, INDEX_QUERY_HEADS_PER_DEVICE, ROPE_DIM)
        _deallocate(normalized)
        _retag_tensor(rotated, reference=full_hidden, shard_dim=1)
        self.mesh_contract.validate_tensor(rotated, placement=TensorPlacement.HEAD_SHARDED, shard_dim=1)
        return rotated, raw_key

    def _append_raw_index_key(
        self,
        state: Qwen38TTNNQSAState,
        raw_key,
        *,
        block_start_cos,
        block_start_sin,
    ) -> tuple[Any | None, int, int]:
        count = state.raw_tail_count + 1
        if count == COMPRESS_RATIO:
            if block_start_cos is None or block_start_sin is None:
                raise ValueError("closing a four-token QSA index block requires RoPE cos/sin for its first token")
            self._validate_rope(block_start_cos, block_start_sin, "QSA block-start RoPE")
        if state.raw_index_tail is None:
            combined = raw_key
        else:
            combined = ttnn.concat([state.raw_index_tail, raw_key], dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(raw_key)
        _require_shape(combined, (1, 1, count, INDEX_HEAD_DIM), "appended raw index tail")
        self.mesh_contract.validate_tensor(combined, placement=TensorPlacement.REPLICATED)
        if count < COMPRESS_RATIO:
            return combined, count, state.compressed_blocks

        pooled = ttnn.mean(
            combined,
            dim=2,
            keepdim=True,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        normalized = ttnn.rms_norm(
            pooled,
            epsilon=self.rms_norm_eps,
            weight=self.weights.index_k_norm,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(pooled)
        rotated = apply_partial_rope_prefill(normalized, block_start_cos, block_start_sin, 1, ROPE_DIM)
        _deallocate(normalized)
        self.mesh_contract.validate_tensor(rotated, placement=TensorPlacement.REPLICATED)
        result = ttnn.update_cache(state.compressed_index_cache, rotated, state.compressed_blocks)
        if _tensor_key(result) != _tensor_key(state.compressed_index_cache):
            raise RuntimeError("compressed QSA index update was not in place")
        _deallocate(rotated, combined)
        return None, 0, state.compressed_blocks + 1

    def _main_projection(self, full_hidden, cos, sin):
        qg_ws = ttnn.linear(
            full_hidden,
            self.weights.qg,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=self.qg_program_config,
            compute_kernel_config=self.projection_compute_config,
        )
        k_ws = ttnn.linear(
            full_hidden,
            self.weights.k_pair_grouped,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=self.kv_program_config,
            compute_kernel_config=self.projection_compute_config,
        )
        v_ws = ttnn.linear(
            full_hidden,
            self.weights.v_pair_grouped,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=self.kv_program_config,
            compute_kernel_config=self.projection_compute_config,
        )
        qg = ttnn.to_memory_config(qg_ws, ttnn.DRAM_MEMORY_CONFIG)
        k = ttnn.to_memory_config(k_ws, ttnn.DRAM_MEMORY_CONFIG)
        v = ttnn.to_memory_config(v_ws, ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(qg_ws, k_ws, v_ws)
        self.mesh_contract.validate_tensor(qg, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
        self.mesh_contract.validate_tensor(k, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=3)
        self.mesh_contract.validate_tensor(v, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=3)
        _require_shape(qg, (1, 1, 1, 2 * LOCAL_QUERY_WIDTH), "local QSA query/gate")
        _require_shape(k, (1, 1, 1, HEAD_DIM), "local pair-grouped K")
        _require_shape(v, (1, 1, 1, HEAD_DIM), "local pair-grouped V")

        # One head per tile row: the [q_h | gate_h] pairs land as [1, heads, 1,
        # 512] (one tiled-reshape program) and the two tile-aligned last-dim
        # slices are q and gate in the [1, heads, 1, 256] shape the norm, RoPE
        # and gate multiply take; no transposes.
        qg_heads = ttnn.reshape(qg, (1, QUERY_HEADS_PER_DEVICE, 1, 2 * HEAD_DIM))
        _deallocate(qg)
        _retag_tensor(qg_heads, reference=full_hidden, shard_dim=1)
        q = ttnn.slice(
            qg_heads,
            (0, 0, 0, 0),
            (1, QUERY_HEADS_PER_DEVICE, 1, HEAD_DIM),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        gate = ttnn.slice(
            qg_heads,
            (0, 0, 0, HEAD_DIM),
            (1, QUERY_HEADS_PER_DEVICE, 1, 2 * HEAD_DIM),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        if _tensor_key(qg_heads) in (_tensor_key(q), _tensor_key(gate)):
            raise RuntimeError("QSA query/gate half slice returned its input; expected two copies")
        _deallocate(qg_heads)
        _retag_tensor(q, reference=full_hidden, shard_dim=1)
        _retag_tensor(gate, reference=full_hidden, shard_dim=1)

        _retag_tensor(k, reference=full_hidden, shard_dim=1)
        _retag_tensor(v, reference=full_hidden, shard_dim=1)

        q_norm = ttnn.rms_norm(
            q,
            epsilon=self.rms_norm_eps,
            weight=self.weights.q_norm,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        k_norm = ttnn.rms_norm(
            k,
            epsilon=self.rms_norm_eps,
            weight=self.weights.k_norm,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(q, k)
        q_rotated = apply_partial_rope_prefill(q_norm, cos, sin, QUERY_HEADS_PER_DEVICE, ROPE_DIM)
        k_rotated = apply_partial_rope_prefill(k_norm, cos, sin, 1, ROPE_DIM)
        _deallocate(q_norm, k_norm)
        _retag_tensor(q_rotated, reference=full_hidden, shard_dim=1)
        _retag_tensor(k_rotated, reference=full_hidden, shard_dim=1)
        for value in (k_rotated, v):
            self.mesh_contract.validate_tensor(value, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=1)
        return q_rotated, gate, k_rotated, v

    def _append_packed_kv(
        self,
        state: Qwen38TTNNQSAState,
        key,
        value,
    ) -> tuple[Any, bool]:
        packed_tiled = ttnn.concat([value, key], dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(value, key)
        _retag_tensor(packed_tiled, reference=state.packed_kv_cache, shard_dim=1)
        packed = ttnn.to_layout(packed_tiled, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(packed_tiled)
        _retag_tensor(packed, reference=state.packed_kv_cache, shard_dim=1)
        _require_shape(packed, (1, 1, 1, 2 * HEAD_DIM), "current packed QSA KV")

        row = state.next_position % CACHE_WRITE_ROWS
        pieces = []
        temporaries = []
        if row:
            prefix = ttnn.slice(
                state.kv_staging,
                (0, 0, 0, 0),
                (1, 1, row, 2 * HEAD_DIM),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            pieces.append(prefix)
            temporaries.append(prefix)
        pieces.append(packed)
        if row + 1 < CACHE_WRITE_ROWS:
            suffix = ttnn.slice(
                state.kv_staging,
                (0, 0, row + 1, 0),
                (1, 1, CACHE_WRITE_ROWS, 2 * HEAD_DIM),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            pieces.append(suffix)
            temporaries.append(suffix)
        stage = pieces[0] if len(pieces) == 1 else ttnn.concat(pieces, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(*temporaries)
        if _tensor_key(stage) != _tensor_key(packed):
            _deallocate(packed)
        _retag_tensor(stage, reference=state.packed_kv_cache, shard_dim=1)
        _require_shape(stage, (1, 1, CACHE_WRITE_ROWS, 2 * HEAD_DIM), "filled QSA KV staging")
        self.mesh_contract.validate_tensor(stage, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=1)

        block_start = state.next_position - row
        result = ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            state.packed_kv_cache,
            stage,
            0,  # slot_idx
            0,  # layer_idx inside this one-layer cache
            1,  # num_layers
            block_start,
            STAGING_AXIS,
        )
        if _tensor_key(result) != _tensor_key(state.packed_kv_cache):
            raise RuntimeError("row-major QSA KV update was not in place")

        if row + 1 == CACHE_WRITE_ROWS:
            _deallocate(stage)
            next_stage = self._take_next_kv_staging()
            return next_stage, True
        return stage, True

    def _front_padded_query(self, index_query, query_row: int):
        # Device TILE padding only permits trailing padding.  Stage through
        # ROW_MAJOR, whose device pad path supports the exact front placement,
        # then restore TILE for indexer_score_dsa.  One pad program per row.
        query_row_major = ttnn.to_layout(
            index_query,
            ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _retag_tensor(query_row_major, reference=index_query, shard_dim=1)
        query_padded_row_major = ttnn.pad(
            query_row_major,
            [(0, 0), (0, 0), (query_row, ttnn.TILE_SIZE - query_row - 1), (0, 0)],
            0.0,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _deallocate(query_row_major)
        query_padded = ttnn.to_layout(
            query_padded_row_major,
            ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _deallocate(query_padded_row_major)
        _retag_tensor(query_padded, reference=index_query, shard_dim=1)
        return query_padded

    def _score_complete_blocks(self, index_query, state: Qwen38TTNNQSAState, complete_blocks: int):
        if not 1 <= complete_blocks <= self.allocated_compressed_blocks:
            raise ValueError(f"complete QSA block count is invalid: {complete_blocks}")
        valid_padded = math.ceil(complete_blocks / ttnn.TILE_SIZE) * ttnn.TILE_SIZE
        query_view = valid_padded + ttnn.TILE_SIZE <= self.allocated_compressed_blocks
        if query_view:
            # The query's own tile as the 32-row logical shape the kernel validates (a buffer view). With the query in
            # row 0 its causal diagonal tile is the one past every complete block, so the window ends one tile later;
            # every kernel stage is per element or per row, so rows 1-31 do not affect row 0's scores.
            query_row = 0
            chunk_start = valid_padded
            kv_len = valid_padded + ttnn.TILE_SIZE
            tile_shape = ttnn.Shape((1, INDEX_QUERY_HEADS_PER_DEVICE, ttnn.TILE_SIZE, INDEX_HEAD_DIM))
            query_tile = ttnn.reshape(index_query, tile_shape, tile_shape)
            _retag_tensor(query_tile, reference=index_query, shard_dim=1)
        else:
            # No tile past the last cache row: front-pad the query into its
            # causal row of the final chunk instead.
            chunk_start = valid_padded - ttnn.TILE_SIZE
            kv_len = valid_padded
            query_row = complete_blocks - 1 - chunk_start
            query_tile = self._front_padded_query(index_query, query_row)
        _require_shape(
            query_tile,
            (1, INDEX_QUERY_HEADS_PER_DEVICE, ttnn.TILE_SIZE, INDEX_HEAD_DIM),
            "tile-padded index query",
        )
        local_scores = ttnn.experimental.indexer_score_dsa(
            query_tile,
            state.compressed_index_cache,
            self.index_gate,
            chunk_start_idx=chunk_start,
            compute_kernel_config=self.indexer_compute_config,
            kv_len=kv_len,
            # Q is sharded in heads, not sequence.  Naming the size-one mesh
            # axis gives every TP coordinate the same causal query position;
            # [] would incorrectly add the flat TP rank to that position.
            seq_shard_axes=[STAGING_AXIS],
            **_idx_kc_kwargs(),
        )
        if not query_view:
            _deallocate(query_tile)
        score_row = ttnn.slice(
            local_scores,
            (0, 0, query_row, 0),
            (1, 1, query_row + 1, self.allocated_compressed_blocks),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _deallocate(local_scores)
        self.mesh_contract.mark_local_partial(
            score_row,
            replicated_reference=state.compressed_index_cache,
            expected_shape=(1, 1, 1, self.allocated_compressed_blocks),
        )
        scores = ttnn.all_reduce(
            score_row,
            cluster_axis=TP_AXIS,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=self.collective_topology,
        )
        _deallocate(score_row)
        self.mesh_contract.validate_tensor(scores, placement=TensorPlacement.REPLICATED)
        # All BLOCK_TOPK slots are expanded at fixed width; slots past the
        # selected count (top-k sentinels below the valid length) are masked
        # out of every row built from the result, so no per-position slice.
        block_ids_rm = qsa_topk_block_ids(
            scores,
            k=BLOCK_TOPK,
            valid_length=complete_blocks,
        )
        _deallocate(scores)
        if block_ids_rm.dtype != ttnn.uint32:
            raise RuntimeError("topk_large_indices must return UINT32 block IDs")
        if block_ids_rm.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError("topk_large_indices must return ROW_MAJOR block IDs")
        _require_shape(block_ids_rm, (1, 1, 1, BLOCK_TOPK), "top-k QSA block IDs")

        starts = ttnn.bitwise_left_shift(block_ids_rm, 2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(block_ids_rm)
        # Four copies of every start: two half-budget ROW_MAJOR gathers (see
        # EXPANSION_GATHER_WIDTH) and one aligned concat; a UINT32 last-dim
        # repeat_interleave is not codegen-eligible and lowers to eight ops.
        halves = [
            ttnn.gather(starts, 3, rep_index, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            for rep_index in (self.rep_index_lo, self.rep_index_hi)
        ]
        _deallocate(starts)
        repeated = ttnn.concat(halves, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(*halves)
        expanded = ttnn.add(repeated, self.block_offsets, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(repeated)
        _require_shape(expanded, (1, 1, 1, TOKEN_BUDGET), "expanded QSA complete-block indices")
        if expanded.dtype != ttnn.uint32 or expanded.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError("expanded QSA indices must remain UINT32 ROW_MAJOR")
        self.mesh_contract.validate_tensor(expanded, placement=TensorPlacement.REPLICATED)
        return expanded, min(BLOCK_TOPK, complete_blocks) * COMPRESS_RATIO

    def _materialize_selection(
        self,
        *,
        state: Qwen38TTNNQSAState,
        source_view_id: int,
        source_position: int,
        tail_start: int,
        complete_indices,
        complete_token_count: int,
        owns_complete_indices: bool,
    ) -> Qwen38TTNNQSASelection:
        context_length = state.next_position + 1
        if not 0 <= tail_start <= context_length:
            raise ValueError(f"QSA tail start {tail_start} is outside context length {context_length}")
        if complete_token_count % COMPRESS_RATIO or not 0 <= complete_token_count <= TOKEN_BUDGET:
            raise ValueError(f"invalid complete-token selection count {complete_token_count}")
        if (complete_indices is None) != (complete_token_count == 0):
            raise ValueError("complete QSA index tensor/count disagree")
        if owns_complete_indices and complete_indices is None:
            raise ValueError("an empty QSA complete-block selection cannot own an index tensor")
        if complete_indices is None:
            if tail_start:
                raise ValueError("a QSA selection without scored blocks must start its tail at token 0")
            valid_count = context_length
        else:
            _require_shape(complete_indices, (1, 1, 1, TOKEN_BUDGET), "reused complete QSA indices")
            if complete_indices.dtype != ttnn.uint32 or complete_indices.layout != ttnn.ROW_MAJOR_LAYOUT:
                raise RuntimeError("reused complete QSA indices must be UINT32 ROW_MAJOR")
            self.mesh_contract.validate_tensor(complete_indices, placement=TensorPlacement.REPLICATED)
            tail_count = context_length - tail_start
            if tail_count > MAX_REUSE_TAIL:
                raise ValueError(f"reused QSA tail has {tail_count} tokens; at most {MAX_REUSE_TAIL} are admitted")
            valid_count = complete_token_count + tail_count
        if valid_count <= 0 or valid_count > MAX_SELECTED_TOKENS:
            raise RuntimeError(f"materialized QSA selection has invalid length {valid_count}")

        if complete_indices is None:
            # Every causal token, natural order: the per-token shared row.
            sparse_indices = self._natural_row(context_length)
        else:
            # [expanded | sentinel_pad] masked to the selected slots, then the tail ids and sentinels OR'd in: three ops
            # per layer, the two mask rows built once per token, with no unaligned concat pieces.
            keep, tail_sentinel = self._template_masks(complete_token_count, tail_start, valid_count)
            template = ttnn.concat([complete_indices, self.sentinel_pad], dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            kept = ttnn.bitwise_and(template, keep, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(template)
            sparse_indices = ttnn.bitwise_or(kept, tail_sentinel, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(kept)
        _require_shape(
            sparse_indices,
            (1, 1, 1, SPARSE_INDEX_CAPACITY),
            "padded QSA sparse indices",
        )
        if sparse_indices.dtype != ttnn.uint32 or sparse_indices.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError("sparse QSA indices must be UINT32 ROW_MAJOR")
        self.mesh_contract.validate_tensor(sparse_indices, placement=TensorPlacement.REPLICATED)
        return Qwen38TTNNQSASelection(
            layer_index=self.layer_index,
            epoch=state.epoch,
            source_view_id=source_view_id,
            source_position=source_position,
            tail_start=tail_start,
            complete_indices=complete_indices,
            complete_token_count=complete_token_count,
            owns_complete_indices=owns_complete_indices,
            sparse_indices=sparse_indices,
            valid_token_count=valid_count,
            owns_sparse_indices=complete_indices is not None,
        )

    def _select(
        self,
        index_query,
        state: Qwen38TTNNQSAState,
        complete_blocks: int,
        reuse_selection: Qwen38TTNNQSASelection | None,
    ) -> Qwen38TTNNQSASelection:
        if reuse_selection is not None:
            self._validate_reuse_selection(reuse_selection, state)
            return self._materialize_selection(
                state=state,
                source_view_id=reuse_selection.source_view_id,
                source_position=reuse_selection.source_position,
                tail_start=reuse_selection.tail_start,
                complete_indices=reuse_selection.complete_indices,
                complete_token_count=reuse_selection.complete_token_count,
                owns_complete_indices=False,
            )

        if qsa_natural_row_regime(complete_blocks, regime_split=self.regime_split):
            complete_indices, complete_token_count, tail_start = None, 0, 0
        else:
            complete_indices, complete_token_count = self._score_complete_blocks(index_query, state, complete_blocks)
            tail_start = complete_blocks * COMPRESS_RATIO
        return self._materialize_selection(
            state=state,
            source_view_id=state.view_id,
            source_position=state.next_position,
            tail_start=tail_start,
            complete_indices=complete_indices,
            complete_token_count=complete_token_count,
            owns_complete_indices=complete_indices is not None,
        )

    def _sparse_value_attention(self, query, gate, sparse_indices, state):
        # q = [zeros(256) | Q(256)] per local head (tile-aligned concat), untilized, then the 26 zero heads appended in
        # ROW_MAJOR, whose device pad is one program on any dim: +0.0 bf16 everywhere Q is not.
        sparse_query_tiled = ttnn.concat([self.zero_value_half, query], dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(query)
        _retag_tensor(sparse_query_tiled, reference=state.packed_kv_cache, shard_dim=1)
        _require_shape(sparse_query_tiled, (1, QUERY_HEADS_PER_DEVICE, 1, 2 * HEAD_DIM), "local sparse QSA query")
        sparse_query_row_major = ttnn.to_layout(
            sparse_query_tiled, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        _deallocate(sparse_query_tiled)
        sparse_query = ttnn.pad(
            sparse_query_row_major,
            [(0, 0), (0, 32 - QUERY_HEADS_PER_DEVICE), (0, 0), (0, 0)],
            0.0,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _deallocate(sparse_query_row_major)
        _retag_tensor(sparse_query, reference=state.packed_kv_cache, shard_dim=1)
        _require_shape(sparse_query, (1, 32, 1, 2 * HEAD_DIM), "padded sparse QSA query")
        if sparse_query.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(f"padded sparse QSA query must be ROW_MAJOR, got {tensor_metadata(sparse_query)}")

        sparse_output = ttnn.transformer.sparse_sdpa(
            sparse_query,
            state.packed_kv_cache,
            sparse_indices,
            HEAD_DIM,
            kv_format=ttnn.transformer.SparseKVFormat.BF16,
            scale=HEAD_DIM**-0.5,
            k_chunk_size=ttnn.TILE_SIZE,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(sparse_query)
        local = ttnn.slice(
            sparse_output,
            (0, 0, 0, 0),
            (1, QUERY_HEADS_PER_DEVICE, 1, HEAD_DIM),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _deallocate(sparse_output)
        local_tiled = ttnn.to_layout(local, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(local)
        _retag_tensor(local_tiled, reference=gate, shard_dim=1)
        activated_gate = ttnn.sigmoid(gate, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        gated = ttnn.mul(local_tiled, activated_gate, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(local_tiled, activated_gate, gate)
        # Head-major flatten: the [1, heads, 1, 256] row-major order is the [1, 1, 1, 1536] row, so one tiled-reshape
        # program does it.
        local_flat = ttnn.reshape(gated, (1, 1, 1, LOCAL_QUERY_WIDTH))
        if not same_buffer(local_flat, gated):  # never free a view's source
            _deallocate(gated)
        _retag_tensor(local_flat, reference=state.packed_kv_cache, shard_dim=3)
        self.mesh_contract.validate_tensor(local_flat, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
        return local_flat

    def forward_decode(
        self,
        hidden_sharded,
        state: Qwen38TTNNQSAState,
        *,
        cos,
        sin,
        block_start_cos=None,
        block_start_sin=None,
        position: int | None = None,
        reuse_selection: Qwen38TTNNQSASelection | None = None,
        retain_input_state: bool = False,
    ) -> Qwen38TTNNQSAResult:
        """Decode one global token and return a rollback-capable next state.

        ``reuse_selection`` freezes the selected complete blocks.  The module
        appends every causal token from that selection's ``tail_start`` through
        this call's position, which is the required four-step MTP reuse rule.
        """

        self._validate_state(state)
        if state.next_position == self.allocated_context:
            raise ValueError(
                f"QSA cache is full at allocated context {self.allocated_context}; "
                f"semantic model limit remains {MAX_CONTEXT}"
            )
        if state.view_id in self._protected_views and not retain_input_state:
            raise RuntimeError(
                "protected QSA checkpoint cannot be consumed; pass retain_input_state=True for the first branch step"
            )
        if retain_input_state:
            if state.view_id not in self._protected_views:
                raise RuntimeError("retaining QSA input state requires checkpoint_state(state) first")
            epoch_views = {view_id for view_id, epoch in self._live_views.items() if epoch == state.epoch}
            if epoch_views != {state.view_id}:
                raise RuntimeError(
                    "a QSA checkpoint can start only one live branch; "
                    f"epoch {state.epoch} already has views {sorted(epoch_views)}"
                )
        if reuse_selection is not None:
            # Validate provenance/topology before mutating either append-only
            # cache, so a malformed external selection fails without changing
            # the recoverable state.
            self._validate_reuse_selection(reuse_selection, state)
        actual_position = state.next_position if position is None else position
        if actual_position != state.next_position:
            raise ValueError(
                f"QSA decode position {actual_position} does not match state position {state.next_position}"
            )
        self._validate_rope(cos, sin, "QSA current RoPE")

        full_hidden = self._all_gather_hidden(hidden_sharded)
        index_query, raw_key = self._index_projection(full_hidden, cos, sin)
        next_raw_tail, next_raw_count, next_compressed_blocks = self._append_raw_index_key(
            state,
            raw_key,
            block_start_cos=block_start_cos,
            block_start_sin=block_start_sin,
        )

        # Selection observes the just-appended key.  A temporary metadata view
        # exposes that new logical length while retaining the same caches/stage.
        selection_state = Qwen38TTNNQSAState(
            layer_index=state.layer_index,
            epoch=state.epoch,
            view_id=state.view_id,
            next_position=state.next_position,
            compressed_blocks=next_compressed_blocks,
            raw_tail_count=next_raw_count,
            raw_index_tail=next_raw_tail,
            packed_kv_cache=state.packed_kv_cache,
            compressed_index_cache=state.compressed_index_cache,
            kv_staging=state.kv_staging,
            kv_staging_owned=state.kv_staging_owned,
        )
        selection = self._select(index_query, selection_state, next_compressed_blocks, reuse_selection)
        _deallocate(index_query)

        query, gate, key, value = self._main_projection(full_hidden, cos, sin)
        next_staging, next_staging_owned = self._append_packed_kv(state, key, value)
        local_attention = self._sparse_value_attention(query, gate, selection.sparse_indices, state)
        attention_ws = ttnn.to_memory_config(local_attention, self.out_act_memory_config)
        _deallocate(local_attention)
        local_partial_ws = ttnn.linear(
            attention_ws,
            self.weights.out,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=self.out_program_config,
            compute_kernel_config=self.projection_compute_config,
        )
        _deallocate(attention_ws)
        local_partial = ttnn.to_memory_config(local_partial_ws, ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(local_partial_ws)
        self.mesh_contract.mark_local_partial(
            local_partial,
            replicated_reference=full_hidden,
            expected_shape=(1, 1, 1, HIDDEN_SIZE),
        )
        # ttnn.reduce_scatter accumulates in its operand dtype at every hop of the line, so BF16 partials would round
        # three times. Widen the four BF16 partials to FP32 (exact), sum in FP32 and round the H/4 shard to BF16 once:
        # the result is an FP32 host sum of the same partials up to that one rounding.
        local_partial_fp32 = ttnn.typecast(local_partial, ttnn.float32, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(local_partial)
        self.mesh_contract.mark_local_partial(
            local_partial_fp32,
            replicated_reference=full_hidden,
            expected_shape=(1, 1, 1, HIDDEN_SIZE),
        )
        output_fp32 = _row_reduce_call(
            local_partial_fp32,
            cluster_axis=TP_AXIS,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _deallocate(local_partial_fp32)
        self.mesh_contract.mark_collective_shard(
            output_fp32,
            replicated_reference=full_hidden,
            shard_dim=3,
            expected_local_shape=(1, 1, 1, HIDDEN_SIZE // TP_SIZE),
        )
        if output_fp32.dtype != ttnn.float32:
            raise RuntimeError(f"QSA output reduce_scatter must sum FP32 partials, got {tensor_metadata(output_fp32)}")
        output = ttnn.typecast(output_fp32, ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _retag_tensor(output, reference=output_fp32, shard_dim=3)
        _deallocate(output_fp32)
        _require_shape(output, (1, 1, 1, HIDDEN_SIZE // TP_SIZE), "QSA output projection")
        if output.dtype != ttnn.bfloat16:
            raise RuntimeError(f"QSA output projection must return BF16, got {tensor_metadata(output)}")
        self.mesh_contract.validate_tensor(output, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        _deallocate(full_hidden)

        next_view_id = self._allocate_view_id(state.epoch)
        if reuse_selection is None:
            selection = replace(selection, source_view_id=next_view_id)
        next_state = Qwen38TTNNQSAState(
            layer_index=self.layer_index,
            epoch=state.epoch,
            view_id=next_view_id,
            next_position=state.next_position + 1,
            compressed_blocks=next_compressed_blocks,
            raw_tail_count=next_raw_count,
            raw_index_tail=next_raw_tail,
            packed_kv_cache=state.packed_kv_cache,
            compressed_index_cache=state.compressed_index_cache,
            kv_staging=next_staging,
            kv_staging_owned=next_staging_owned,
            last_selection=selection,
        )
        if not retain_input_state:
            next_state, preserve_complete = self._transfer_complete_selection(state, next_state)
            self._consume_view(state, preserve_complete=preserve_complete)
            selection = next_state.last_selection
        return Qwen38TTNNQSAResult(output, next_state, selection)

    @staticmethod
    def _generic_paged(state) -> bool:
        """True for a PAGED generic chain state (the one-row decode through the chain's page table); False for the
        flat generic state and for the lane states."""

        return isinstance(state, Qwen38TTNNQSAGenericState) and state.paging is not None

    def _flat_tp4(self, state) -> bool:
        """The flat one-user state on four devices: the form the one-program tails, qsa_attend and the real-rows verify
        programs serve. Paged states and other TP sizes keep the separate programs."""

        return TP_SIZE == 4 and not self._generic_paged(state)

    def _paged_kwargs(self, state) -> dict:
        """The ``page_table`` / ``page_size`` keywords of the paged one-row decode ops (empty when flat)."""

        if not self._generic_paged(state):
            return {}
        return {"page_table": state.page_table, "page_size": state.paging.page_size}

    def _paged_table_kwargs(self, state) -> dict:
        """The ``page_table`` keyword of ``paged_update_cache`` on the paged index pool (empty when flat): the chain
        table's row 0 is the user, as the op's batch-0 stick."""

        return {"page_table": state.page_table} if self._generic_paged(state) else {}

    def _paged_selection_ids(self, sparse_indices, state):
        """The paged one-row decode's selection row: logical token ids -> pool rows through the chain table
        (sentinels kept); the flat state's row is returned as is."""

        if not self._generic_paged(state):
            return sparse_indices
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_block

        physical = qsa_block.paged_rows_composed(sparse_indices, state.page_table, state.paging.page_size)
        _deallocate(sparse_indices)
        _require_shape(physical, (1, 1, 1, SPARSE_INDEX_CAPACITY), "paged generic QSA sparse indices")
        return physical

    def _kv_write_row_start(self, state, position):
        """``(row, owned)``: the ``update_padded_kv_cache`` start row of the one-row decode's 32-row block and the
        tensors to release after the write.  Flat: ``P & ~31`` itself.  Paged: the pool row of logical row ``P & ~31``
        (the chain table's row 0 page lookup, composed on device)."""

        if not self._generic_paged(state):
            return position.kv_block_start, ()
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_block

        owned = qsa_block.paged_lane_row_starts_composed(
            position.kv_block_start, state.page_table, state.paging.page_size, 1
        )
        return owned[0], owned

    def _physical_block_row_start(self, state, block_start):
        """``(row, owned)``: ``block_start`` (uint32 ROW_MAJOR ``[1,1,1,1]``, a logical 32-aligned row) as the pool row
        through the chain table's row 0, and the tensors to release.  Flat: ``block_start`` itself.  A 32-row block
        never crosses a page (page_size >= 128), so ``row + 0..31`` are its 32 pool rows."""

        if not self._generic_paged(state):
            return block_start, ()
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_block

        owned = qsa_block.paged_lane_row_starts_composed(block_start, state.page_table, state.paging.page_size, 1)
        return owned[0], owned

    def _paged_indexer_kwargs(self, state) -> dict:
        """The ``indexer_score_dsa`` keywords of the paged index pool: the logical k is the flat cache's
        ``blocks + 32`` rows of the user in row 0 of the chain table (empty when flat)."""

        if not self._generic_paged(state):
            return {}
        return {
            "page_table": state.page_table,
            "paged_block_rows": state.paging.page_size // COMPRESS_RATIO,
            "paged_user_rows": self.allocated_compressed_blocks + ttnn.TILE_SIZE,
            "paged_wide": False,
            "cache_batch_idx": 0,
        }

    def _paged_selection_rows(self, sparse_indices, state):
        """The paged prefill's selection rows [1, 1, rows, 2080]: logical token ids -> pool rows through the chain
        table, one 32-row slice at a time against the table's 32 rows (every row of the table is the user's row;
        sentinels kept); the flat state's rows are returned as is."""

        if not self._generic_paged(state):
            return sparse_indices
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_block

        rows = _shape(sparse_indices)[2]
        page_size = state.paging.page_size
        if rows == CHUNK_ROWS:
            physical = qsa_block.paged_rows_composed(sparse_indices, state.page_table, page_size)
        else:
            parts = []
            for start in range(0, rows, CHUNK_ROWS):
                piece = ttnn.slice(
                    sparse_indices,
                    (0, 0, start, 0),
                    (1, 1, start + CHUNK_ROWS, SPARSE_INDEX_CAPACITY),
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                parts.append(qsa_block.paged_rows_composed(piece, state.page_table, page_size))
                _deallocate(piece)
            physical = ttnn.concat(parts, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(*parts)
        _deallocate(sparse_indices)
        _require_shape(physical, (1, 1, rows, SPARSE_INDEX_CAPACITY), "paged QSA chunk sparse indices")
        return physical

    def _write_compressed_index_generic(
        self,
        state: Qwen38TTNNQSAGenericState,
        raw_key,
        position: Qwen38TTNNQSAPositionInputs,
        block_start_cos,
        block_start_sin,
    ) -> None:
        # Ring slot P % 4 <- raw key (exact one-hot select, in place).
        kept = ttnn.multiply(state.raw_key_ring, position.ring_keep, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        placed = ttnn.multiply(raw_key, position.ring_hit, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(raw_key)
        _require_shape(placed, (1, 1, CACHE_WRITE_ROWS, INDEX_HEAD_DIM), "placed raw index key")
        ring = ttnn.add(kept, placed, output_tensor=state.raw_key_ring, fast_and_approximate_mode=False)
        if _tensor_key(ring) != _tensor_key(state.raw_key_ring):
            raise RuntimeError("raw QSA index key ring update was not in place")
        _deallocate(kept, placed)

        # Rows 4-31 are exactly zero, so the 1/4-scaled sum over 32 rows is the four-row block mean. The entry is only
        # complete (and unmasked) at P % 4 == 3; earlier writes of the same block are finite garbage hidden by
        # indexer_neg_mask.
        pooled = ttnn.sum(
            state.raw_key_ring,
            dim=2,
            keepdim=True,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
            scalar=1.0 / COMPRESS_RATIO,
        )
        _require_shape(pooled, (1, 1, 1, INDEX_HEAD_DIM), "pooled raw index key")
        normalized = ttnn.rms_norm(
            pooled,
            epsilon=self.rms_norm_eps,
            weight=self.weights.index_k_norm,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(pooled)
        rotated = apply_partial_rope_prefill(normalized, block_start_cos, block_start_sin, 1, ROPE_DIM)
        _deallocate(normalized)
        self.mesh_contract.validate_tensor(rotated, placement=TensorPlacement.REPLICATED)
        rotated_sharded = ttnn.to_memory_config(rotated, self.compressed_row_memory_config)
        _deallocate(rotated)
        result = ttnn.experimental.paged_update_cache(
            state.compressed_index_cache,
            rotated_sharded,
            update_idxs_tensor=position.block_index_i32,
            **self._paged_table_kwargs(state),
        )
        if _tensor_key(result) != _tensor_key(state.compressed_index_cache):
            raise RuntimeError("compressed QSA index update was not in place")
        _deallocate(rotated_sharded)

    def _project_merged(self, full_hidden):
        """The served fused path's five K = 2560 projections of one token as one DRAM-sharded linear against
        ``weights.projections``: the [1, 1, 1, PROJECTIONS_WIDTH] L1 width shard whose column windows
        (PROJECTION_FIRST_TILE) the fused tails read by first tile; :meth:`_sparse_value_attention_fused` releases it.
        The separate linears' program (in0_block_w 5, the same K accumulation per column), one reader per bank."""

        return fused_mm_stream.linear(
            full_hidden,
            self.weights.projections,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=self.proj_program_config,
            compute_kernel_config=self.projection_compute_config,
        )

    def _index_tail_step(
        self,
        full_hidden,
        cos,
        sin,
        block_start_cos,
        block_start_sin,
        state,
        position,
        projections=None,
        *,
        rows: int = 1,
        paged_kwargs: dict | None = None,
    ):
        """The index linears, then the fused index tail (ttnn/fused/qsa_block.index_tail) in place of the chain after
        them in :meth:`_index_projection` and :meth:`_write_compressed_index_generic`.  With ``projections`` (the
        merged shard of :meth:`_project_merged`, the one-row served path) the linears do not run: the tail reads the
        index query and raw key windows of that shard, which its owner releases.  ``rows`` = the row tile's valid rows:
        1 for the decode step, B for the lanes (``state`` a lane state, ``position`` the lane inputs, the separate
        linears).  ``paged_kwargs`` replaces the generic chain's page keywords (the lanes' table and page size when
        the lane state holds the shared Index pool)."""

        if projections is None:
            index_q_ws = ttnn.linear(
                full_hidden,
                self.weights.index_q,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.index_program_config,
                compute_kernel_config=self.projection_compute_config,
            )
            raw_key_ws = ttnn.linear(
                full_hidden,
                self.weights.index_k,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.index_program_config,
                compute_kernel_config=self.projection_compute_config,
            )
            index_q_first = index_k_first = 0
        else:
            index_q_ws = raw_key_ws = projections
            index_q_first, index_k_first = PROJECTION_FIRST_TILE["index_q"], PROJECTION_FIRST_TILE["index_k"]
        rotated = self._index_tail_fused(
            index_q_ws,
            raw_key_ws,
            position,
            self.weights.index_q_norm,
            self.weights.index_k_norm,
            cos,
            sin,
            block_start_cos,
            block_start_sin,
            state.raw_key_ring,
            state.compressed_index_cache,
            index_q_first=index_q_first,
            index_k_first=index_k_first,
            **{**self._paged_kwargs(state), **(paged_kwargs or {})},
        )
        if projections is None:
            _deallocate(index_q_ws, raw_key_ws)
        _require_shape(rotated, (1, 1, rows, INDEX_HEAD_DIM), "fused local index query")
        _retag_tensor(rotated, reference=full_hidden, shard_dim=1)
        self.mesh_contract.validate_tensor(rotated, placement=TensorPlacement.HEAD_SHARDED, shard_dim=1)
        return rotated

    def _tails_step(self, full_hidden, cos, sin, block_start_cos, block_start_sin, state, position, projections):
        """:meth:`_index_tail_step` and :meth:`_main_tail_step` on the merged shard as one program (qsa_block.tails):
        the main tail does not depend on the index path, so it runs beside the index tail. Returns the rotated index
        query and the sparse query."""

        rotated, sparse_query = self._tails_fused(
            (
                projections,
                projections,
                position,
                self.weights.index_q_norm,
                self.weights.index_k_norm,
                cos,
                sin,
                block_start_cos,
                block_start_sin,
                state.raw_key_ring,
                state.compressed_index_cache,
            ),
            {"index_q_first": PROJECTION_FIRST_TILE["index_q"], "index_k_first": PROJECTION_FIRST_TILE["index_k"]},
            (
                projections,
                projections,
                projections,
                position,
                self.weights.q_norm,
                self.weights.k_norm,
                cos,
                sin,
                state.kv_staging,
                state.packed_kv_cache,
            ),
            {
                "lane_rows": 0,
                "qg_first": PROJECTION_FIRST_TILE["qg"],
                "k_first": PROJECTION_FIRST_TILE["k"],
                "v_first": PROJECTION_FIRST_TILE["v"],
            },
        )
        _require_shape(rotated, (1, 1, 1, INDEX_HEAD_DIM), "fused local index query")
        _retag_tensor(rotated, reference=full_hidden, shard_dim=1)
        self.mesh_contract.validate_tensor(rotated, placement=TensorPlacement.HEAD_SHARDED, shard_dim=1)
        _require_shape(sparse_query, (1, 32, 1, 2 * HEAD_DIM), "fused padded sparse QSA query")
        _retag_tensor(sparse_query, reference=state.packed_kv_cache, shard_dim=1)
        return rotated, sparse_query

    def _score_blocks_fused(
        self,
        index_query,
        state: Qwen38TTNNQSAGenericState,
        position: Qwen38TTNNQSAPositionInputs,
        *,
        bound=None,
        full_row: bool = False,
    ):
        """:meth:`_score_blocks_generic` with the all-reduce split into its all-gather (the collective stays) and the
        fused merge (ttnn/fused/qsa_block.score_merge: the composite's moreh_sum order, then the mask add)."""

        tile_shape = ttnn.Shape((1, INDEX_QUERY_HEADS_PER_DEVICE, ttnn.TILE_SIZE, INDEX_HEAD_DIM))
        query_tile = ttnn.reshape(index_query, tile_shape, tile_shape)
        _retag_tensor(query_tile, reference=index_query, shard_dim=1)
        # The score and the top-k that reads it stop at the same column. ``bound``: the first ceil32(bound) columns.
        # ``full_row``: every column (the top-k is unbounded). Else kv_block_start, the length the selection row's top-k
        # reads ((kv_block_start >> 5) + 1 tiles); the paged chain scores its row of the pool through cache_batch_idx,
        # which both length-aware forms reject.
        if bound is not None:
            score_kwargs = {"valid_end_tensor": bound}
        else:
            score_kwargs = {
                **self._paged_indexer_kwargs(state),
                **({} if full_row or self._generic_paged(state) else {"valid_length_tensor": position.kv_block_start}),
                **_idx_kc_kwargs(),
                **_idx_rowwrite_kwargs(1),  # the row-0 slice / trim below reads row 0 only
            }
        local_scores = ttnn.experimental.indexer_score_dsa(
            query_tile,
            state.compressed_index_cache,
            self.index_gate,
            chunk_start_idx=self.indexer_chunk_start,
            compute_kernel_config=self.indexer_compute_config,
            seq_shard_axes=[STAGING_AXIS],
            **score_kwargs,
        )
        blocks = self.allocated_compressed_blocks
        # ttnn.all_gather's kernels refuse a page of 65,536 bytes or more: a row under that is gathered as one page
        # (device d's row at gathered page d), a longer one (a 131072-token context) as 2 KB pages (device d's page c
        # at gathered page d * pages + c); the fused merge reads either
        one_page = (
            self._flat_tp4(state)
            and blocks * 2 < SCORE_ROW_PAGE_LIMIT
            and os.environ.get(SCORE_ROW_PAGES_ENV, "1") != "0"
        )
        pages, page_width = (1, blocks) if one_page else (blocks // SCORE_GATHER_PAGE, SCORE_GATHER_PAGE)
        if not one_page and self._trim_score_pages and self._trim_score_pages.admits(local_scores, blocks):
            # the slice and the reshape below as ONE data-movement program (qsa_rows program 4, pure
            # 2 KB copies: the same bytes)
            paged = self._trim_score_pages(local_scores, blocks)
            _deallocate(local_scores)
            self.mesh_contract.mark_local_partial(
                paged,
                replicated_reference=state.compressed_index_cache,
                expected_shape=(1, 1, pages, page_width),
            )
        else:
            score_row = ttnn.slice(
                local_scores,
                (0, 0, 0, 0),
                (1, 1, 1, blocks),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            _deallocate(local_scores)
            self.mesh_contract.mark_local_partial(
                score_row,
                replicated_reference=state.compressed_index_cache,
                expected_shape=(1, 1, 1, blocks),
            )
            paged = score_row
            if not one_page:
                paged = ttnn.reshape(score_row, (1, 1, pages, page_width))
                _deallocate(score_row)
        gathered = ttnn.all_gather(
            paged,
            dim=2,
            cluster_axis=TP_AXIS,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _deallocate(paged)
        _require_shape(gathered, (1, 1, TP_SIZE * pages, page_width), "gathered QSA block score pages")
        masked = self._score_merge_fused(gathered, position.indexer_neg_mask)
        _deallocate(gathered)
        # generic_op leaves the allocation's topology: stamp the placement the chain's add would have given it
        _retag_tensor(masked, reference=state.compressed_index_cache, shard_dim=None)
        self.mesh_contract.validate_tensor(masked, placement=TensorPlacement.REPLICATED)
        _require_shape(masked, (1, 1, 1, self.allocated_compressed_blocks), "masked QSA block scores")
        return masked

    def _top_blocks(self, masked_scores, bound):
        """The top-k block ids of one masked score row, searched only over its first ``bound`` blocks when given (the
        derive's max(complete blocks, 1)): every later block is masked, and the selection row keeps only the first
        min(complete blocks, BLOCK_TOPK) ids."""

        wide = {"wide_rows_k1024": True} if self._wide_topk else {}
        if bound is None:
            return ttnn.experimental.topk_large_indices(masked_scores, k=BLOCK_TOPK, **wide)
        return ttnn.experimental.topk_large_indices(masked_scores, k=BLOCK_TOPK, valid_length_tensor=bound, **wide)

    def _materialize_row_fused(
        self,
        masked_scores,
        position,
        *,
        rows: int = 1,
        block_offsets=None,
        page_table=None,
        page_size: int = 0,
        single_user: bool = False,
    ):
        """The top-k, then the fused selection row (ttnn/fused/qsa_block.selection_row) in place of the integer chain
        of :meth:`_materialize_row_generic`.  ``rows`` valid rows; ``block_offsets`` the offsets row(s) the expanded
        ids take (the module's one row by default; the lanes pass their per-lane rows, row u = offsets + u * C).
        ``page_table`` / ``page_size``: the PAGED selection row (the lanes' page pool, lane-local ids);
        ``single_user``: the paged one-row decode (row 0 of the chain table), whose search length is read as the flat
        one-row call's."""

        if rows == 1 and (page_table is None or single_user):
            # live length: search (P & ~31) + 32 columns, read on device from kv_block_start each replay; that is at
            # least the live block count (P + 1) >> 2, and the columns past it hold masked finite scores
            block_ids = qsa_topk_block_ids(
                masked_scores, k=BLOCK_TOPK, valid_length_tensor=position.kv_block_start, valid_length_offset=32
            )
        elif rows > 1 and page_table is not None:
            # The lanes' call: row u searches (P_u & ~31) + 32 columns, its length read from element u of the lanes'
            # kv_block_start [1,1,1,32] (one P_u & ~31 per lane), as the 1-row call above does for its one row
            lengths = position.kv_block_start
            if rows != CHUNK_ROWS:
                lengths = ttnn.slice(lengths, (0, 0, 0, 0), (1, 1, 1, rows), memory_config=ttnn.DRAM_MEMORY_CONFIG)
            block_ids = qsa_topk_block_ids(
                masked_scores, k=BLOCK_TOPK, valid_length_tensor=lengths, valid_length_offset=32
            )
            if rows != CHUNK_ROWS:
                _deallocate(lengths)
        else:
            block_ids = qsa_topk_block_ids(masked_scores, k=BLOCK_TOPK)
        _deallocate(masked_scores)
        _require_shape(block_ids, (1, 1, rows, BLOCK_TOPK), "top-k QSA block IDs")
        sparse_indices = self._selection_row_fused(
            block_ids,
            self.sentinel_pad,
            self.block_offsets if block_offsets is None else block_offsets,
            position.row_keep_bits,
            position.row_fill,
            **({} if page_table is None else {"page_table": page_table, "page_size": page_size}),
        )
        _deallocate(block_ids)
        _require_shape(sparse_indices, (1, 1, rows, SPARSE_INDEX_CAPACITY), "fused QSA sparse indices")
        _retag_tensor(sparse_indices, reference=self.sentinel_pad, shard_dim=None)
        self.mesh_contract.validate_tensor(sparse_indices, placement=TensorPlacement.REPLICATED)
        return sparse_indices

    def _main_tail_step(
        self,
        full_hidden,
        cos,
        sin,
        state,
        position,
        projections=None,
        *,
        rows: int = 1,
        lane_rows: int = 0,
        page_table=None,
        page_size: int = 0,
    ):
        """The three main linears, then the fused main tail (ttnn/fused/qsa_block.main_tail) in place of the chain after
        them in :meth:`_main_projection`, :meth:`_write_packed_kv_generic` and the query build of
        :meth:`_sparse_value_attention`.  Returns the sparse query and the qg shard (the gates for the post-attention
        program, released there).  With ``projections`` (the merged shard of :meth:`_project_merged`, the one-row
        served path) the linears do not run: the tail reads the qg, k and v windows of that shard, which is returned as
        the qg shard.  ``rows`` valid rows; ``lane_rows`` = the KV rows per lane of a lane state's flat cache (lane u's
        block lands at u * lane_rows + (P_u & ~31); 0 for the 1-row cache); ``page_table`` / ``page_size``: the PAGED
        main tail (the cache is the lanes' page pool)."""

        if projections is None:
            qg_ws = ttnn.linear(
                full_hidden,
                self.weights.qg,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.qg_program_config,
                compute_kernel_config=self.projection_compute_config,
            )
            k_ws = ttnn.linear(
                full_hidden,
                self.weights.k_pair_grouped,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.kv_program_config,
                compute_kernel_config=self.projection_compute_config,
            )
            v_ws = ttnn.linear(
                full_hidden,
                self.weights.v_pair_grouped,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.kv_program_config,
                compute_kernel_config=self.projection_compute_config,
            )
            qg_first = k_first = v_first = 0
        else:
            qg_ws = k_ws = v_ws = projections
            qg_first, k_first, v_first = (PROJECTION_FIRST_TILE[name] for name in ("qg", "k", "v"))
        sparse_query = self._main_tail_fused(
            qg_ws,
            k_ws,
            v_ws,
            position,
            self.weights.q_norm,
            self.weights.k_norm,
            cos,
            sin,
            state.kv_staging,
            state.packed_kv_cache,
            lane_rows=lane_rows,
            **({} if page_table is None else {"page_table": page_table, "page_size": page_size}),
            qg_first=qg_first,
            k_first=k_first,
            v_first=v_first,
        )
        if projections is None:
            _deallocate(k_ws, v_ws)
        _require_shape(sparse_query, (1, 32, rows, 2 * HEAD_DIM), "fused padded sparse QSA query")
        _retag_tensor(sparse_query, reference=state.packed_kv_cache, shard_dim=1)
        return sparse_query, qg_ws

    def use_qsa_attend(self, enabled: bool) -> bool:
        """Decode steps built after this call use qsa_attend (True) or the top-k row + sparse_sdpa chain (False).
        Returns whether this layer resolved qsa_attend at all."""

        if self._qsa_attend_handles is None:
            return False
        self._qsa_attend, self._qsa_attend_select = self._qsa_attend_handles if enabled else (None, None)
        return True

    def use_wide_topk(self, enabled: bool) -> bool:
        """Decode steps built after this call search a row of more than 32 chunks of 512 blocks with the K' 1024 fused
        top-k body (True) or the Classic body (False). Equal scores at the k boundary may select other blocks. Returns
        whether it changes this layer's decode step: qsa_attend's selection on a row past 32 chunks of 512."""

        applies = self._qsa_attend_handles is not None and self.allocated_compressed_blocks > TOPK_FUSED_MAX_BLOCKS
        self._wide_topk = enabled and applies
        return applies

    def _sparse_value_attention_fused(
        self, sparse_query, qg_ws, sparse_indices, state, *, qg_first: int = 0, rows: int = 1
    ):
        """sparse_sdpa on the fused query, then the fused post-attention (ttnn/fused/qsa_block.post_attention) straight
        into the out-projection's activation shard; the chain's tail of :meth:`_sparse_value_attention`.  ``qg_first``
        is the first tile of the qg projection in ``qg_ws`` (its window of the merged shard, which this releases as the
        last consumer)."""

        if isinstance(sparse_indices, tuple):
            # the decode step's selection rows (block ids, offsets, sentinel, keep, fill): qsa_attend builds the row
            attention_ws = self._qsa_attend_select(
                sparse_query,
                qg_ws,
                *sparse_indices,
                state.packed_kv_cache,
                memory_config=self.out_act_memory_config,
                qg_first=qg_first,
            )
            _deallocate(sparse_query, qg_ws)
            _retag_tensor(attention_ws, reference=state.packed_kv_cache, shard_dim=3)
            return attention_ws
        sparse_output = ttnn.transformer.sparse_sdpa(
            sparse_query,
            state.packed_kv_cache,
            sparse_indices,
            HEAD_DIM,
            kv_format=ttnn.transformer.SparseKVFormat.BF16,
            scale=HEAD_DIM**-0.5,
            k_chunk_size=ttnn.TILE_SIZE,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(sparse_query)
        if self._trim_post_attention and self._trim_post_attention.admits(sparse_output, qg_ws, qg_first):
            # one core per (head, tile column) of the output instead of one per head
            attention_ws = self._trim_post_attention(
                sparse_output, qg_ws, memory_config=self.out_act_memory_config, qg_first=qg_first
            )
        else:
            attention_ws = self._post_attention_fused(
                sparse_output, qg_ws, memory_config=self.out_act_memory_config, qg_first=qg_first
            )
        _deallocate(sparse_output, qg_ws)
        _require_shape(attention_ws, (1, 1, rows, LOCAL_QUERY_WIDTH), "fused gated QSA attention")
        _retag_tensor(attention_ws, reference=state.packed_kv_cache, shard_dim=3)
        return attention_ws

    def _project_output_fused(self, local_attention, full_hidden, *, rows: int = 1):
        """:meth:`_project_output` with the fused widen (ttnn/fused/qsa_block.widen_partial) for the reduce_scatter's
        fp32 input when it is on, and no activation move when the input already sits in the out-projection's shard.
        ``rows`` valid rows of the tile (1 for the decode step, B for the lanes)."""

        if local_attention.memory_config() == self.out_act_memory_config:
            attention_ws = local_attention
        else:
            attention_ws = ttnn.to_memory_config(local_attention, self.out_act_memory_config)
            _deallocate(local_attention)
        local_partial_ws = fused_mm_stream.linear(
            attention_ws,
            self.weights.out,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=self.out_program_config,
            compute_kernel_config=self.projection_compute_config,
        )
        _deallocate(attention_ws)
        if self._row_reduce_scatter is not None and rows == 1:
            # one program sums the bf16 partials in fp32 and rounds once, in place of widen, fp32 RS and typecast
            self.mesh_contract.mark_local_partial(
                local_partial_ws, replicated_reference=full_hidden, expected_shape=(1, 1, 1, HIDDEN_SIZE)
            )
            output = self._row_reduce_scatter(local_partial_ws)
            _deallocate(local_partial_ws)
            self.mesh_contract.mark_collective_shard(
                output,
                replicated_reference=full_hidden,
                shard_dim=3,
                expected_local_shape=(1, 1, 1, HIDDEN_SIZE // TP_SIZE),
            )
            self.mesh_contract.validate_tensor(output, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
            return output
        if self._trim_reduce is not None and rows == 1 and self._trim_reduce.admits(local_partial_ws):
            # the widen below, the fp32 reduce and the typecast to bf16 as ONE program (bitwise)
            output = self._trim_reduce(local_partial_ws, reference=full_hidden)
            _deallocate(local_partial_ws)
            self.mesh_contract.mark_collective_shard(
                output,
                replicated_reference=full_hidden,
                shard_dim=3,
                expected_local_shape=(1, 1, rows, HIDDEN_SIZE // TP_SIZE),
            )
            _require_shape(output, (1, 1, rows, HIDDEN_SIZE // TP_SIZE), "QSA output projection")
            self.mesh_contract.validate_tensor(output, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
            return output
        if self._widen_partial_fused is not None:
            local_partial_fp32 = self._widen_partial_fused(local_partial_ws)
            _deallocate(local_partial_ws)
        else:
            local_partial = ttnn.to_memory_config(local_partial_ws, ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(local_partial_ws)
            local_partial_fp32 = ttnn.typecast(local_partial, ttnn.float32, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(local_partial)
        self.mesh_contract.mark_local_partial(
            local_partial_fp32,
            replicated_reference=full_hidden,
            expected_shape=(1, 1, rows, HIDDEN_SIZE),
        )
        output_fp32 = _row_reduce_call(
            local_partial_fp32,
            cluster_axis=TP_AXIS,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _deallocate(local_partial_fp32)
        self.mesh_contract.mark_collective_shard(
            output_fp32,
            replicated_reference=full_hidden,
            shard_dim=3,
            expected_local_shape=(1, 1, rows, HIDDEN_SIZE // TP_SIZE),
        )
        output = ttnn.typecast(output_fp32, ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _retag_tensor(output, reference=output_fp32, shard_dim=3)
        _deallocate(output_fp32)
        _require_shape(output, (1, 1, rows, HIDDEN_SIZE // TP_SIZE), "QSA output projection")
        self.mesh_contract.validate_tensor(output, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        return output

    def _score_blocks_generic(
        self, index_query, state: Qwen38TTNNQSAGenericState, position: Qwen38TTNNQSAPositionInputs
    ):
        # The query's own tile as the 32-row shape the kernel validates (a buffer view, as in _score_complete_blocks):
        # row 0's causal diagonal is the fixed window past the last resident block, so every resident column is
        # visible; rows 1-31 are sliced away. The additive mask hides incomplete blocks.
        tile_shape = ttnn.Shape((1, INDEX_QUERY_HEADS_PER_DEVICE, ttnn.TILE_SIZE, INDEX_HEAD_DIM))
        query_tile = ttnn.reshape(index_query, tile_shape, tile_shape)
        _retag_tensor(query_tile, reference=index_query, shard_dim=1)
        _require_shape(
            query_tile,
            (1, INDEX_QUERY_HEADS_PER_DEVICE, ttnn.TILE_SIZE, INDEX_HEAD_DIM),
            "tile view of the index query",
        )
        # The window [chunk_start, chunk_start + 32) ends at the cache's last
        # row, so the kernel's deduced kv_len (T) is the window's end.
        local_scores = ttnn.experimental.indexer_score_dsa(
            query_tile,
            state.compressed_index_cache,
            self.index_gate,
            chunk_start_idx=self.indexer_chunk_start,
            compute_kernel_config=self.indexer_compute_config,
            seq_shard_axes=[STAGING_AXIS],
            **self._paged_indexer_kwargs(state),
            **_idx_kc_kwargs(),
            **_idx_rowwrite_kwargs(1),  # the row-0 slice below reads row 0 only
        )
        # query_tile shares index_query's buffer; the caller releases index_query.
        score_row = ttnn.slice(
            local_scores,
            (0, 0, 0, 0),
            (1, 1, 1, self.allocated_compressed_blocks),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _deallocate(local_scores)
        self.mesh_contract.mark_local_partial(
            score_row,
            replicated_reference=state.compressed_index_cache,
            expected_shape=(1, 1, 1, self.allocated_compressed_blocks),
        )
        scores = ttnn.all_reduce(
            score_row,
            cluster_axis=TP_AXIS,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=self.collective_topology,
        )
        _deallocate(score_row)
        self.mesh_contract.validate_tensor(scores, placement=TensorPlacement.REPLICATED)
        masked = ttnn.add(
            scores,
            position.indexer_neg_mask,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            fast_and_approximate_mode=False,
        )
        _deallocate(scores)
        _require_shape(masked, (1, 1, 1, self.allocated_compressed_blocks), "masked QSA block scores")
        if masked.dtype != ttnn.bfloat16 or masked.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(f"masked QSA block scores must be BF16 ROW_MAJOR, got {tensor_metadata(masked)}")
        return masked

    def _materialize_row_generic(self, masked_scores, position: Qwen38TTNNQSAPositionInputs, state=None):
        # Fixed k; the valid blocks form the sorted prefix because every masked
        # score is below any ReLU score.  Slots >= lo are then overwritten by
        # the position-derived row of tail ids and sentinels.
        block_ids = qsa_topk_block_ids(masked_scores, k=BLOCK_TOPK)
        _deallocate(masked_scores)
        _require_shape(block_ids, (1, 1, 1, BLOCK_TOPK), "top-k QSA block IDs")
        if block_ids.dtype != ttnn.uint32 or block_ids.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(
                f"topk_large_indices must return UINT32 ROW_MAJOR block IDs, got {tensor_metadata(block_ids)}"
            )
        starts = ttnn.bitwise_left_shift(block_ids, 2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(block_ids)
        repeated = ttnn.repeat_interleave(starts, repeats=COMPRESS_RATIO, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(starts)
        expanded = ttnn.add(repeated, self.block_offsets, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(repeated)
        _require_shape(expanded, (1, 1, 1, TOKEN_BUDGET), "expanded QSA block indices")
        template = ttnn.concat([expanded, self.sentinel_pad], dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(expanded)
        kept = ttnn.bitwise_and(template, position.row_keep_bits, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(template)
        sparse_indices = ttnn.bitwise_or(kept, position.row_fill, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(kept)
        _require_shape(sparse_indices, (1, 1, 1, SPARSE_INDEX_CAPACITY), "generic QSA sparse indices")
        if sparse_indices.dtype != ttnn.uint32 or sparse_indices.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(f"sparse QSA indices must be UINT32 ROW_MAJOR, got {tensor_metadata(sparse_indices)}")
        sparse_indices = self._paged_selection_ids(sparse_indices, state)
        self.mesh_contract.validate_tensor(sparse_indices, placement=TensorPlacement.REPLICATED)
        return sparse_indices

    def _write_packed_kv_generic(
        self,
        state: Qwen38TTNNQSAGenericState,
        key,
        value,
        position: Qwen38TTNNQSAPositionInputs,
    ) -> None:
        packed_tiled = ttnn.concat([value, key], dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(value, key)
        _require_shape(packed_tiled, (1, 1, 1, 2 * HEAD_DIM), "current packed QSA KV")
        # Staging row P % 32 <- packed row (exact one-hot select, in place on
        # the TILE staging), then one untilize feeds the ROW_MAJOR cache write
        # at row P & ~31, read on device from the metadata tensors.
        kept = ttnn.multiply(state.kv_staging, position.kv_row_keep, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        placed = ttnn.multiply(packed_tiled, position.kv_row_hit, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(packed_tiled)
        _require_shape(placed, (1, 1, CACHE_WRITE_ROWS, 2 * HEAD_DIM), "placed packed QSA KV")
        staged = ttnn.add(kept, placed, output_tensor=state.kv_staging, fast_and_approximate_mode=False)
        if _tensor_key(staged) != _tensor_key(state.kv_staging):
            raise RuntimeError("QSA KV staging update was not in place")
        _deallocate(kept, placed)
        stage_row_major = ttnn.to_layout(state.kv_staging, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _retag_tensor(stage_row_major, reference=state.packed_kv_cache, shard_dim=1)
        _require_shape(stage_row_major, (1, 1, CACHE_WRITE_ROWS, 2 * HEAD_DIM), "filled QSA KV staging")
        self.mesh_contract.validate_tensor(stage_row_major, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=1)
        row_start, owned_starts = self._kv_write_row_start(state, position)
        result = ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            state.packed_kv_cache,
            stage_row_major,
            self.slot_zero,
            row_start,
            0,  # layer_idx inside this one-layer cache
            1,  # num_layers
            STAGING_AXIS,
        )
        if _tensor_key(result) != _tensor_key(state.packed_kv_cache):
            raise RuntimeError("row-major QSA KV update was not in place")
        _deallocate(stage_row_major, *owned_starts)

    def _project_output(self, local_attention, full_hidden):
        # Same o_proj boundary as forward_decode (FP32 reduce_scatter, one BF16 rounding).
        attention_ws = ttnn.to_memory_config(local_attention, self.out_act_memory_config)
        _deallocate(local_attention)
        local_partial_ws = ttnn.linear(
            attention_ws,
            self.weights.out,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=self.out_program_config,
            compute_kernel_config=self.projection_compute_config,
        )
        _deallocate(attention_ws)
        local_partial = ttnn.to_memory_config(local_partial_ws, ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(local_partial_ws)
        self.mesh_contract.mark_local_partial(
            local_partial,
            replicated_reference=full_hidden,
            expected_shape=(1, 1, 1, HIDDEN_SIZE),
        )
        local_partial_fp32 = ttnn.typecast(local_partial, ttnn.float32, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(local_partial)
        self.mesh_contract.mark_local_partial(
            local_partial_fp32,
            replicated_reference=full_hidden,
            expected_shape=(1, 1, 1, HIDDEN_SIZE),
        )
        output_fp32 = _row_reduce_call(
            local_partial_fp32,
            cluster_axis=TP_AXIS,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _deallocate(local_partial_fp32)
        self.mesh_contract.mark_collective_shard(
            output_fp32,
            replicated_reference=full_hidden,
            shard_dim=3,
            expected_local_shape=(1, 1, 1, HIDDEN_SIZE // TP_SIZE),
        )
        if output_fp32.dtype != ttnn.float32:
            raise RuntimeError(f"QSA output reduce_scatter must sum FP32 partials, got {tensor_metadata(output_fp32)}")
        output = ttnn.typecast(output_fp32, ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _retag_tensor(output, reference=output_fp32, shard_dim=3)
        _deallocate(output_fp32)
        _require_shape(output, (1, 1, 1, HIDDEN_SIZE // TP_SIZE), "QSA output projection")
        if output.dtype != ttnn.bfloat16:
            raise RuntimeError(f"QSA output projection must return BF16, got {tensor_metadata(output)}")
        self.mesh_contract.validate_tensor(output, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        return output

    def forward_decode_generic(
        self,
        hidden_sharded,
        state: Qwen38TTNNQSAGenericState,
        *,
        cos,
        sin,
        block_start_cos,
        block_start_sin,
        position: Qwen38TTNNQSAPositionInputs,
    ):
        """Decode one token at the device-resident position; same op sequence for every position.

        ``state`` is mutated in place and keeps its addresses; ``position`` holds the per-token tensors of
        :func:`derive_qsa_position_inputs`. Returns the ``[1,1,1,640]`` BF16 TILE hidden-sharded output; the input is
        left for the caller to release.
        """

        self._validate_generic_state(state)
        self._validate_rope(cos, sin, "QSA current RoPE")
        self._validate_rope(block_start_cos, block_start_sin, "QSA block-start RoPE")
        self._validate_position_inputs(position)

        full_hidden = self._all_gather_hidden(hidden_sharded)
        index_query, raw_key = self._index_projection(full_hidden, cos, sin)
        self._write_compressed_index_generic(state, raw_key, position, block_start_cos, block_start_sin)
        masked_scores = self._score_blocks_generic(index_query, state, position)
        _deallocate(index_query)
        sparse_indices = self._materialize_row_generic(masked_scores, position, state)

        query, gate, key, value = self._main_projection(full_hidden, cos, sin)
        self._write_packed_kv_generic(state, key, value, position)
        local_attention = self._sparse_value_attention(query, gate, sparse_indices, state)
        _deallocate(sparse_indices)
        output = self._project_output(local_attention, full_hidden)
        _deallocate(full_hidden)
        return output

    def _forward_decode_generic_fused(
        self,
        hidden_sharded,
        state: Qwen38TTNNQSAGenericState,
        *,
        cos,
        sin,
        block_start_cos,
        block_start_sin,
        position: Qwen38TTNNQSAPositionInputs,
    ):
        """:meth:`forward_decode_generic` with the enabled ttnn/fused/qsa_block programs in place of their chains;
        bound to ``forward_decode_generic`` at construction when any of them is on (the class body stays the chain
        the programs are gated against).  Every switch is a construction-time constant."""

        self._validate_generic_state(state)
        self._validate_rope(cos, sin, "QSA current RoPE")
        self._validate_rope(block_start_cos, block_start_sin, "QSA block-start RoPE")
        self._validate_position_inputs(position)

        full_hidden = self._all_gather_hidden(hidden_sharded)
        merged = self._project_merged(full_hidden) if self.merged_projections else None
        early_query = None
        flat_tp4 = self._flat_tp4(state)
        if self._tails_fused is not None and merged is not None and flat_tp4:
            index_query, early_query = self._tails_step(
                full_hidden, cos, sin, block_start_cos, block_start_sin, state, position, merged
            )
        elif self._index_tail_fused is not None:
            index_query = self._index_tail_step(
                full_hidden, cos, sin, block_start_cos, block_start_sin, state, position, projections=merged
            )
        else:
            index_query, raw_key = self._index_projection(full_hidden, cos, sin)
            self._write_compressed_index_generic(state, raw_key, position, block_start_cos, block_start_sin)
        select_in_attend = self._qsa_attend is not None and self._main_tail_fused is not None and flat_tp4
        # the score and the top-k stop at the complete blocks together (the top-k reads no unscored column)
        bound = _selection_bound(position) if select_in_attend and self._score_merge_fused is not None else None
        if self._score_merge_fused is not None:
            masked_scores = self._score_blocks_fused(
                index_query, state, position, bound=bound, full_row=select_in_attend
            )
        else:
            masked_scores = self._score_blocks_generic(index_query, state, position)
        _deallocate(index_query)
        if select_in_attend:
            # the top-k block ids (top-512 selection); qsa_attend builds the selection row in its parts
            block_ids = self._top_blocks(masked_scores, bound)
            _deallocate(masked_scores)
            _require_shape(block_ids, (1, 1, 1, BLOCK_TOPK), "top-k QSA block IDs")
            sparse_indices = (
                block_ids,
                self.block_offsets,
                self.sentinel_pad,
                position.row_keep_bits,
                position.row_fill,
            )
        elif self._selection_row_fused is not None:
            sparse_indices = self._materialize_row_fused(
                masked_scores, position, **self._paged_kwargs(state), single_user=self._generic_paged(state)
            )
        else:
            sparse_indices = self._materialize_row_generic(masked_scores, position, state)

        if self._main_tail_fused is not None:
            if early_query is not None:
                sparse_query, qg_ws = early_query, merged
            else:
                sparse_query, qg_ws = self._main_tail_step(
                    full_hidden, cos, sin, state, position, projections=merged, **self._paged_kwargs(state)
                )
            local_attention = self._sparse_value_attention_fused(
                sparse_query,
                qg_ws,
                sparse_indices,
                state,
                qg_first=0 if merged is None else PROJECTION_FIRST_TILE["qg"],
            )
            if select_in_attend:
                _deallocate(sparse_indices[0])
            else:
                _deallocate(sparse_indices)
            output = self._project_output_fused(local_attention, full_hidden)
        else:
            query, gate, key, value = self._main_projection(full_hidden, cos, sin)
            self._write_packed_kv_generic(state, key, value, position)
            local_attention = self._sparse_value_attention(query, gate, sparse_indices, state)
            _deallocate(sparse_indices)
            if self._widen_partial_fused is not None:
                output = self._project_output_fused(local_attention, full_hidden)
            else:
                output = self._project_output(local_attention, full_hidden)
        _deallocate(full_hidden)
        return output

    # ------------------------------------------------------------------ prefill chunk (32 or 128 rows, or a slab)
    # forward_chunk_generic is forward_decode_generic over the rows P .. P + rows - 1 of one chunk or slab
    # (P % 32 == 0), with the per-token staging / ring one-hots replaced by whole-slab writes and the per-row selection
    # built from the chunk inputs.

    def allocate_chunk_state(self, rows: int = CHUNK_ROWS) -> Qwen38TTNNQSAChunkState:
        chunk_row_tiles(rows)
        epoch = self._next_epoch
        self._next_epoch += 1
        self._live_generic_epochs.add(epoch)
        return Qwen38TTNNQSAChunkState(
            layer_index=self.layer_index,
            epoch=epoch,
            rows=rows,
            kept_kv=self._allocate_pair_grouped((1, 1, rows, 2 * HEAD_DIM), layout=ttnn.TILE_LAYOUT),
            kept_raw=self._allocate_replicated_tile_zeros((1, 1, rows, INDEX_HEAD_DIM)),
        )

    def release_chunk_state(self, state: Qwen38TTNNQSAChunkState) -> None:
        self._validate_chunk_state(state)
        _deallocate(state.kept_kv, state.kept_raw)
        self._live_generic_epochs.remove(state.epoch)

    def _validate_chunk_state(self, state: Qwen38TTNNQSAChunkState) -> None:
        if state.layer_index != self.layer_index:
            raise ValueError(f"QSA chunk state belongs to layer {state.layer_index}, expected {self.layer_index}")
        if state.epoch not in self._live_generic_epochs:
            raise ValueError(f"QSA chunk state epoch {state.epoch} was not allocated by this module")
        _require_shape(state.kept_kv, (1, 1, state.rows, 2 * HEAD_DIM), "QSA chunk kept KV slab")
        _require_shape(state.kept_raw, (1, 1, state.rows, INDEX_HEAD_DIM), "QSA chunk kept raw keys")
        for label, tensor in (("QSA chunk kept KV slab", state.kept_kv), ("QSA chunk kept raw keys", state.kept_raw)):
            if tensor.dtype != ttnn.bfloat16 or tensor.layout != ttnn.TILE_LAYOUT:
                raise RuntimeError(f"{label} must be BF16 TILE, got {tensor_metadata(tensor)}")
        self.mesh_contract.validate_tensor(state.kept_kv, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=1)
        self.mesh_contract.validate_tensor(state.kept_raw, placement=TensorPlacement.REPLICATED)

    def _validate_chunk_inputs(self, chunk: Qwen38TTNNQSAChunkInputs, *, completed_blocks: int | None = None) -> None:
        blocks = self.allocated_compressed_blocks
        rows = chunk.rows
        if chunk.valid_blocks is not None:
            for name, tensor in (("kv_block_start", chunk.kv_block_start), ("valid_blocks", chunk.valid_blocks)):
                _require_shape(tensor, (1, 1, 1, 1), f"QSA slab input {name}")
            _require_shape(
                chunk.compressed_tile_i32, (1, chunk_blocks(rows) // CHUNK_ROWS), "QSA slab input compressed_tile_i32"
            )
            return
        # The 128-row chunk and the slab carry their page table (tile writes) instead of per-block indices.
        slab = is_slab_rows(rows)
        long = rows == LONG_CHUNK_ROWS or slab
        if completed_blocks is None:
            completed_blocks = 0 if long else (chunk_blocks(rows) if rows in CHUNK_ROW_COUNTS else CHUNK_BLOCKS)
        if long and chunk.compressed_tile_i32 is None:
            raise ValueError(f"the {rows}-row QSA chunk inputs carry no compressed tile index")
        if slab != (chunk.indexer_neg_mask is None) or slab != (chunk.complete_blocks_col is not None):
            raise ValueError("the slab's QSA chunk inputs carry the complete-block column, the chunks' the block mask")
        if chunk.block_masks and (not slab or len(chunk.block_masks) != rows // SLAB_SCORE_BLOCK_ROWS):
            raise ValueError(
                f"hoisted QSA block masks are a slab form, one per {SLAB_SCORE_BLOCK_ROWS}-row score block; "
                f"got {len(chunk.block_masks)} for {rows} rows"
            )
        expected = (
            ("kv_block_start", chunk.kv_block_start, (1, 1, 1, 1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            *(
                (f"block_masks[{i}]", mask, (1, 1, SLAB_SCORE_BLOCK_ROWS, blocks), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
                for i, mask in enumerate(chunk.block_masks)
            ),
            *(
                (
                    (
                        "compressed_tile_i32",
                        chunk.compressed_tile_i32,
                        (1, -(-chunk_blocks(rows) // CHUNK_ROWS) if slab else 1),
                        ttnn.int32,
                        ttnn.ROW_MAJOR_LAYOUT,
                    ),
                )
                if long
                else ()
            ),
            *(
                (("complete_blocks_col", chunk.complete_blocks_col, (1, 1, rows, 1), ttnn.uint32, ttnn.TILE_LAYOUT),)
                if slab
                else (
                    (
                        "indexer_neg_mask",
                        chunk.indexer_neg_mask,
                        (1, 1, rows, blocks),
                        ttnn.bfloat16,
                        ttnn.ROW_MAJOR_LAYOUT,
                    ),
                )
            ),
            (
                "row_keep_bits",
                chunk.row_keep_bits,
                (1, 1, rows, SPARSE_INDEX_CAPACITY),
                ttnn.uint32,
                ttnn.ROW_MAJOR_LAYOUT,
            ),
            ("row_fill", chunk.row_fill, (1, 1, rows, SPARSE_INDEX_CAPACITY), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            *(
                (f"block_index_i32[{i}]", tensor, (1,), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
                for i, tensor in enumerate(chunk.block_index_i32)
            ),
        )
        if len(chunk.block_index_i32) != completed_blocks:
            raise ValueError(
                f"QSA chunk inputs carry {len(chunk.block_index_i32)} block indices, expected {completed_blocks}"
            )
        for name, tensor, shape, dtype, layout in expected:
            _require_shape(tensor, shape, f"QSA chunk input {name}")
            if tensor.dtype != dtype or tensor.layout != layout:
                raise RuntimeError(
                    f"QSA chunk input {name} must be {dtype} {layout} {list(shape)}, got {tensor_metadata(tensor)}"
                )

    def _validate_rope_rows(self, cos, sin, rows, label: str) -> None:
        for name, tensor in (("cos", cos), ("sin", sin)):
            _require_shape(tensor, (1, 1, rows, ROPE_DIM), f"{label} {name}")
            if tensor.dtype != ttnn.bfloat16 or tensor.layout != ttnn.TILE_LAYOUT:
                raise RuntimeError(f"{label} {name} must be BF16 TILE, got {tensor_metadata(tensor)}")
            self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)

    def _all_gather_hidden_rows(
        self, hidden_rows, constants: Qwen38TTNNQSAChunkConstants, live_rows: int | None = None
    ):
        """``live_rows`` (the verify pass: R real rows on the 32-row tile whose other rows are zero): 3..8 rows go through the
        fused row gather, which moves only the live rows and zeroes the rest of every gathered page."""

        rows = constants.rows
        # One tile lands in the decode linears' activation shard; the long chunk's four tiles are gathered
        # interleaved and moved into that shard one tile at a time by every DRAM-sharded linear.
        _require_shape(hidden_rows, (1, 1, rows, HIDDEN_SIZE // TP_SIZE), "QSA hidden rows")
        self.mesh_contract.validate_tensor(hidden_rows, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        gather_memory = (
            self.hidden_act_memory_config
            if rows == CHUNK_ROWS
            else slab_l1_memory_config(rows)
            if constants.slab_blocks is not None
            else ttnn.DRAM_MEMORY_CONFIG
        )
        if live_rows is not None and rows == CHUNK_ROWS and 2 < live_rows < CHUNK_ROWS:
            from models.demos.blackhole.qwen38_flash_next.ttnn import fused as fused_kernels

            full_hidden = fused_kernels.resolve_admitted("row_gather")(
                hidden_rows, cluster_axis=TP_AXIS, memory_config=gather_memory, live_rows=live_rows
            )
        else:
            full_hidden = ttnn.all_gather(hidden_rows, dim=3, cluster_axis=TP_AXIS, memory_config=gather_memory)
        _require_shape(full_hidden, (1, 1, rows, HIDDEN_SIZE), "QSA hidden rows all-gather")
        self.mesh_contract.validate_tensor(full_hidden, placement=TensorPlacement.REPLICATED)
        return full_hidden

    def _hidden_row_tiles(self, full_hidden, constants: Qwen38TTNNQSAChunkConstants):
        """The long chunk's four hidden row tiles in the decode linears' activation shard, moved once per layer
        for its five DRAM-sharded linears (``None`` at 32 rows: the gathered shard is the input; ``None`` for a slab:
        its linears run 2D-multicast on the interleaved rows)."""

        if constants.rows == CHUNK_ROWS or is_slab_rows(constants.rows):
            return None
        return dram_sharded_row_tiles(full_hidden, self.hidden_act_memory_config)

    def _slab_program_config(self, rows: int, k: int, n: int, *, exact: bool = False):
        """The slab's 2D-multicast matmul config for one linear, built once per (rows, k, n): decode_matmul's config for
        the exact set (``exact=True``: the index projections), else the prefill dense wide grid."""

        configs = self.__dict__.setdefault("_slab_program_configs", {})
        key = (rows, k, n, exact)
        if key not in configs:
            if exact:
                configs[key] = prefill_matmul_program_config(self.mesh_device, rows, k, n)
            else:
                configs[key] = self.prefill_dense.program_config(rows, k, n)
        return configs[key]

    def _linear_rows(self, full_hidden, weight, program_config, hidden_tiles, *, exact: bool):
        """A DRAM-sharded decode linear over the chunk rows: one call on the gathered shard at 32 rows, one
        call per row tile (``hidden_tiles``, from :meth:`_hidden_row_tiles`) at 128 rows, the outputs
        concatenated interleaved.  On a slab ``exact`` runs the linear on decode_matmul's grid (the index
        projections), else on the prefill dense wide grid (the query-gate, K, V projections)."""

        rows = _shape(full_hidden)[2]
        if is_slab_rows(rows):
            # The slab: one 2D-multicast matmul over every row on an interleaved copy of the weight.
            return self.prefill_dense.linear(
                full_hidden,
                weight,
                self._slab_program_config(rows, _shape(weight)[2], _shape(weight)[3], exact=exact),
                compute_kernel_config=self.projection_compute_config,
            )
        if hidden_tiles is None:
            projected_ws = ttnn.linear(
                full_hidden,
                weight,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=program_config,
                compute_kernel_config=self.projection_compute_config,
            )
            projected = ttnn.to_memory_config(projected_ws, ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(projected_ws)
            return projected
        projected_tiles = []
        for tile in hidden_tiles:
            projected_ws = ttnn.linear(
                tile,
                weight,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=program_config,
                compute_kernel_config=self.projection_compute_config,
            )
            projected_tiles.append(ttnn.to_memory_config(projected_ws, ttnn.DRAM_MEMORY_CONFIG))
            _deallocate(projected_ws)
        projected = ttnn.concat(projected_tiles, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(*projected_tiles)
        return projected

    def _index_projection_rows(
        self,
        full_hidden,
        hidden_tiles,
        cos,
        sin,
        constants: Qwen38TTNNQSAChunkConstants,
        *,
        projections=None,
        rope_inplace: bool = False,
    ):
        """``projections``: the merged projection's L1 shard of the verify tile; its index windows replace the two
        index linears (the same K order per column). ``rope_inplace``: the partial RoPE as one in-place program."""

        rows = constants.rows
        if projections is None:
            index_q = self._linear_rows(
                full_hidden, self.weights.index_q, self.index_program_config, hidden_tiles, exact=True
            )
            raw_key = self._linear_rows(
                full_hidden, self.weights.index_k, self.index_program_config, hidden_tiles, exact=True
            )
        else:
            projected = ttnn.to_memory_config(projections, ttnn.DRAM_MEMORY_CONFIG)
            windows = []
            for name, width in PROJECTION_COLUMNS[:2]:
                first = PROJECTION_FIRST_TILE[name] * ttnn.TILE_SIZE
                windows.append(
                    ttnn.slice(
                        projected, (0, 0, 0, first), (1, 1, rows, first + width), memory_config=ttnn.DRAM_MEMORY_CONFIG
                    )
                )
            _deallocate(projected)
            index_q, raw_key = windows
            _retag_tensor(index_q, reference=full_hidden, shard_dim=3)
            _retag_tensor(raw_key, reference=full_hidden, shard_dim=None)
        self.mesh_contract.validate_tensor(index_q, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
        self.mesh_contract.validate_tensor(raw_key, placement=TensorPlacement.REPLICATED)
        _require_shape(index_q, (1, 1, rows, INDEX_HEAD_DIM), "local index query rows")
        _require_shape(raw_key, (1, 1, rows, INDEX_HEAD_DIM), "raw index key rows")
        _retag_tensor(index_q, reference=full_hidden, shard_dim=1)
        normalized = ttnn.rms_norm(
            index_q,
            epsilon=self.rms_norm_eps,
            weight=self.weights.index_q_norm,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(index_q)
        if rope_inplace:
            rotated = self._rope_inplace(normalized, cos, sin)
        else:
            rotated = apply_partial_rope_prefill(normalized, cos, sin, INDEX_QUERY_HEADS_PER_DEVICE, ROPE_DIM)
            _deallocate(normalized)
        _retag_tensor(rotated, reference=full_hidden, shard_dim=1)
        self.mesh_contract.validate_tensor(rotated, placement=TensorPlacement.HEAD_SHARDED, shard_dim=1)
        _require_shape(rotated, (1, 1, rows, INDEX_HEAD_DIM), "rotated index query rows")
        return rotated, raw_key

    def _write_compressed_index_chunk(
        self,
        state: Qwen38TTNNQSAGenericState,
        chunk_state: Qwen38TTNNQSAChunkState,
        raw_key,
        block_start_cos,
        block_start_sin,
        chunk: Qwen38TTNNQSAChunkInputs,
        constants: Qwen38TTNNQSAChunkConstants,
    ) -> None:
        kept = ttnn.copy(raw_key, chunk_state.kept_raw)
        if kept is not None and _tensor_key(kept) != _tensor_key(chunk_state.kept_raw):
            raise RuntimeError("QSA chunk raw keys were not kept in place")
        # Block means as one exact selection matmul (rows 0..blocks-1; the other rows exact zeros), then the
        # decode's norm and block-start RoPE on the whole tile; the block rows are written one per
        # paged_update_cache call, each picked into row 0 of its own tile by a 0/1 select and viewed as the
        # one-row input.
        pooled = ttnn.matmul(
            constants.pool_select,
            raw_key,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(raw_key)
        _retag_tensor(pooled, reference=state.compressed_index_cache, shard_dim=None)
        pooled_rows = constants.block_tiles * CHUNK_ROWS  # one tile for the chunk forms, the slab's block tiles
        _require_shape(pooled, (1, 1, pooled_rows, INDEX_HEAD_DIM), "pooled chunk index keys")
        normalized = ttnn.rms_norm(
            pooled,
            epsilon=self.rms_norm_eps,
            weight=self.weights.index_k_norm,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(pooled)
        rotated = apply_partial_rope_prefill(normalized, block_start_cos, block_start_sin, 1, ROPE_DIM)
        _deallocate(normalized)
        _retag_tensor(rotated, reference=state.compressed_index_cache, shard_dim=None)
        self.mesh_contract.validate_tensor(rotated, placement=TensorPlacement.REPLICATED)
        _require_shape(rotated, (1, 1, pooled_rows, INDEX_HEAD_DIM), "rotated chunk index keys")
        if constants.rows == LONG_CHUNK_ROWS or is_slab_rows(constants.rows):
            # All rows are compressed blocks and P % 128 == 0 makes them the cache's tiles from P / 128: one
            # paged_fill_cache of the tiles into the cache viewed as tile-sized blocks (a raw tile copy of the same
            # rows the per-block loop writes; the view shares the cache's buffer, so the op returns its own tensor id
            # over the same address).
            cache = state.compressed_index_cache
            if self._generic_paged(state):
                # the tiles land at the user's logical tile rows from P >> 7 through the chain table
                from models.demos.blackhole.qwen38_flash_next.ttnn.fused.index_page_fill import index_page_fill

                index_page_fill(
                    rotated,
                    cache,
                    state.page_table,
                    chunk.kv_block_start,
                    lane=0,
                    block_rows=state.paging.page_size // COMPRESS_RATIO,
                )
                _deallocate(rotated)
                return
            blocks_view = ttnn.experimental.view(
                cache, (_shape(cache)[2] // ttnn.TILE_SIZE, 1, ttnn.TILE_SIZE, INDEX_HEAD_DIM)
            )
            result = ttnn.experimental.paged_fill_cache(blocks_view, rotated, chunk.compressed_tile_i32, batch_idx=0)
            if result.buffer_address() != cache.buffer_address():
                raise RuntimeError(
                    f"compressed QSA chunk tile write landed at {result.buffer_address()}, "
                    f"the cache is at {cache.buffer_address()}"
                )
            _deallocate(rotated)
            return
        one_row = ttnn.Shape((1, 1, 1, INDEX_HEAD_DIM))
        tile = ttnn.Shape((1, 1, CHUNK_ROWS, INDEX_HEAD_DIM))
        for block in range(len(constants.row_selects)):
            picked = ttnn.matmul(
                constants.row_selects[block],
                rotated,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                compute_kernel_config=self.compute_config,
            )
            _retag_tensor(picked, reference=rotated, shard_dim=None)
            _require_shape(picked, (1, 1, CHUNK_ROWS, INDEX_HEAD_DIM), f"picked compressed row {block}")
            row = ttnn.reshape(picked, one_row, tile)  # a view of picked's tile: row 0 logical
            _retag_tensor(row, reference=rotated, shard_dim=None)
            row_sharded = ttnn.to_memory_config(row, self.compressed_row_memory_config)
            _deallocate(picked)
            result = ttnn.experimental.paged_update_cache(
                state.compressed_index_cache,
                row_sharded,
                update_idxs_tensor=chunk.block_index_i32[block],
                **self._paged_table_kwargs(state),
            )
            if _tensor_key(result) != _tensor_key(state.compressed_index_cache):
                raise RuntimeError("compressed QSA chunk index update was not in place")
            _deallocate(row_sharded)
        _deallocate(rotated)

    def _compile_score_sum(self, state: Qwen38TTNNQSAGenericState, rows: int) -> None:
        """Run :meth:`_score_blocks_chunk`'s all-reduce once on zeros, before the chunk's tensors are in L1.  Its program keeps
        semaphores in L1 for good: made below those tensors, they would stay under later programs' buffers."""

        if self._score_sum_compiled:
            return
        shape = (1, 1, rows, self.allocated_compressed_blocks)
        zeros = ttnn.zeros(
            shape, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        self.mesh_contract.mark_local_partial(
            zeros, replicated_reference=state.compressed_index_cache, expected_shape=shape
        )
        summed = ttnn.all_reduce(
            zeros, cluster_axis=TP_AXIS, memory_config=ttnn.DRAM_MEMORY_CONFIG, topology=self.collective_topology
        )
        _deallocate(zeros, summed)
        self._score_sum_compiled = True

    def _score_blocks_chunk(
        self,
        index_query,
        state: Qwen38TTNNQSAGenericState,
        chunk: Qwen38TTNNQSAChunkInputs,
        *,
        live_rows: int | None = None,
        real_rows=None,
        bound=None,
    ):
        """``live_rows`` (the verify tile's R real rows): the fused merge gathers only those score rows and still
        returns the whole tile. ``real_rows`` ``(R, mask [1, 1, R, blocks])`` (the verify tile): only the first R score
        rows are gathered, merged and returned ``[1, 1, R, blocks]``; every row's score is its own, so these rows keep
        their bits. ``bound`` (one tile of rows): only the first ceil32(bound) columns are scored; the rest of each row
        is left unwritten for a top-k that searches the first ``bound`` columns."""
        if bound is not None and chunk.rows != CHUNK_ROWS:
            raise ValueError(f"a QSA score bound applies to one {CHUNK_ROWS}-row tile, got {chunk.rows} rows")
        # The query rows are scored one 32-row tile at a time (the indexer's query window is the cache's one
        # extra tile); the window past the last resident block ends at the cache's last row, so every
        # resident column is visible to every row and the per-row additive mask hides the blocks at or past
        # that row's complete-block count.  The long chunk concatenates its four score tiles.
        rows = chunk.rows
        fused_rows = self._rows_fused is not None and rows == CHUNK_ROWS and chunk.indexer_neg_mask is not None
        direct = fused_rows and real_rows is not None and os.environ.get(VERIFY_SCORE_SLICE_ENV, "1") != "0"
        kept_rows = CHUNK_ROWS
        if direct:
            kept_rows = real_rows[0]
        elif fused_rows and live_rows is not None:
            kept_rows = min(live_rows, CHUNK_ROWS)
        score_tiles = []
        for start in range(0, rows, CHUNK_ROWS):
            query_tile = (
                index_query
                if rows == CHUNK_ROWS
                else ttnn.slice(
                    index_query,
                    (0, 0, start, 0),
                    (1, 1, start + CHUNK_ROWS, INDEX_HEAD_DIM),
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            )
            local_scores = ttnn.experimental.indexer_score_dsa(
                query_tile,
                state.compressed_index_cache,
                self.index_gate,
                chunk_start_idx=self.indexer_chunk_start,
                compute_kernel_config=self.indexer_compute_config,
                seq_shard_axes=[STAGING_AXIS],
                **self._paged_indexer_kwargs(state),
                valid_end_tensor=bound,
            )
            if rows != CHUNK_ROWS:
                _deallocate(query_tile)
            if (
                direct
                and bound is not None
                and os.environ.get(VERIFY_SCORE_GATHER_ENV, "1") != "0"
                and self._rows_fused.admits_bounded(local_scores, real_rows[1], bound, rows=kept_rows)
            ):
                # qsa_rows program 1 bounded: the R rows' pages under the bound gathered straight from the indexer's
                # output, merged and masked (the columns past the last gathered page are never ranked)
                masked = self._rows_fused.score_blocks_rows_bounded(local_scores, real_rows[1], bound, rows=kept_rows)
                _deallocate(local_scores)
                if not _SCORE_GATHER_LOGGED:
                    _log_score_gather()
                _retag_tensor(masked, reference=state.compressed_index_cache, shard_dim=None)
                self.mesh_contract.validate_tensor(masked, placement=TensorPlacement.REPLICATED)
                _require_shape(
                    masked, (1, 1, kept_rows, self.allocated_compressed_blocks), "masked QSA verify block scores"
                )
                return masked
            score_tiles.append(
                ttnn.slice(
                    local_scores,
                    (0, 0, 0, 0),
                    (1, 1, kept_rows, self.allocated_compressed_blocks),
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            )
            _deallocate(local_scores)
        if rows == CHUNK_ROWS:
            score_rows = score_tiles[0]
        else:
            score_rows = ttnn.concat(score_tiles, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(*score_tiles)
        self.mesh_contract.mark_local_partial(
            score_rows,
            replicated_reference=state.compressed_index_cache,
            expected_shape=(1, 1, _shape(score_rows)[2], self.allocated_compressed_blocks),
        )
        if fused_rows:
            # qsa_rows program 1: the all-reduce composite + mask add as one all-gather + the fused merge over the
            # tile's 32 rows at once (the rows past R take the chunk's mask as the chain gives it to them)
            mask = chunk.indexer_neg_mask
            if direct:
                rows, mask = real_rows
            elif real_rows is not None:
                rows, mask = real_rows
                kept = ttnn.slice(
                    score_rows,
                    (0, 0, 0, 0),
                    (1, 1, rows, self.allocated_compressed_blocks),
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                kept.update_tensor_topology(score_rows.tensor_topology())
                _deallocate(score_rows)
                score_rows = kept
            masked = self._rows_fused.score_blocks_rows(score_rows, mask, cluster_axis=TP_AXIS)
            _deallocate(score_rows)
            _retag_tensor(masked, reference=state.compressed_index_cache, shard_dim=None)
            self.mesh_contract.validate_tensor(masked, placement=TensorPlacement.REPLICATED)
            _require_shape(masked, (1, 1, rows, self.allocated_compressed_blocks), "masked QSA chunk block scores")
            return masked
        scores = ttnn.all_reduce(
            score_rows,
            cluster_axis=TP_AXIS,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=self.collective_topology,
        )
        _deallocate(score_rows)
        self.mesh_contract.validate_tensor(scores, placement=TensorPlacement.REPLICATED)
        masked = ttnn.add(
            scores,
            chunk.indexer_neg_mask,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            fast_and_approximate_mode=False,
        )
        _deallocate(scores)
        _require_shape(masked, (1, 1, rows, self.allocated_compressed_blocks), "masked QSA chunk block scores")
        if masked.dtype != ttnn.bfloat16 or masked.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(f"masked QSA chunk block scores must be BF16 ROW_MAJOR, got {tensor_metadata(masked)}")
        return masked

    def _sparse_indices_slab(
        self,
        index_query,
        state: Qwen38TTNNQSAGenericState,
        chunk: Qwen38TTNNQSAChunkInputs,
        constants: Qwen38TTNNQSAChunkConstants,
    ):
        """The slab's block selection in ``SLAB_SCORE_BLOCK_ROWS``-row blocks: per block the query tiles scored
        (Sq = 32 calls), the score all-reduce, the causal block mask from the complete-block column by a broadcast
        comparison, ``topk_large_indices``; then the sparse index rows over every row as the chunk forms build them.
        The masks are the ones ``chunk.block_masks`` carries (derived once per slab, bitwise these) or, when the hoist
        is not admitted, derived per layer below. At TP=8 (``SLAB_SCORES_RS_AG``) the scores are masked locally, summed
        by a reduce-scatter over the block's rows, ranked per device and the block ids all-gathered."""

        dram = ttnn.DRAM_MEMORY_CONFIG
        rows = constants.rows
        blocks = self.allocated_compressed_blocks
        block_ids_parts = []
        for start in range(0, rows, SLAB_SCORE_BLOCK_ROWS):
            score_tiles = []
            for tile_start in range(start, start + SLAB_SCORE_BLOCK_ROWS, CHUNK_ROWS):
                query_tile = ttnn.slice(
                    index_query,
                    (0, 0, tile_start, 0),
                    (1, 1, tile_start + CHUNK_ROWS, INDEX_HEAD_DIM),
                    memory_config=dram,
                )
                local_scores = ttnn.experimental.indexer_score_dsa(
                    query_tile,
                    state.compressed_index_cache,
                    self.index_gate,
                    chunk_start_idx=self.indexer_chunk_start,
                    compute_kernel_config=self.indexer_compute_config,
                    seq_shard_axes=[STAGING_AXIS],
                    **self._paged_indexer_kwargs(state),
                )
                _deallocate(query_tile)
                score_tiles.append(
                    ttnn.slice(local_scores, (0, 0, 0, 0), (1, 1, CHUNK_ROWS, blocks), memory_config=dram)
                )
                _deallocate(local_scores)
            score_rows = ttnn.concat(score_tiles, dim=2, memory_config=dram)
            _deallocate(*score_tiles)
            self.mesh_contract.mark_local_partial(
                score_rows,
                replicated_reference=state.compressed_index_cache,
                expected_shape=(1, 1, SLAB_SCORE_BLOCK_ROWS, blocks),
            )
            # The mask: block b of row j is hidden when b >= complete(j) (slab_block_mask), the layer's own (derived
            # after the all-reduce) or the hoisted one (bitwise: the same function on the same operands, once per slab).
            hoisted = bool(chunk.block_masks)
            if SLAB_SCORES_RS_AG:
                # The devices' scores summed in the reduce-scatter's hop order (BF16), not by the composite's fp32
                # device-order local sum. Masked before the sum on every device (a hidden block is exactly -2^100
                # per device, -2^102 after: SLAB_SCORES_RS_MASK_VALUE); visible blocks gain 0.0.
                mask = (
                    chunk.block_masks[start // SLAB_SCORE_BLOCK_ROWS]
                    if hoisted
                    else slab_block_mask(
                        chunk.complete_blocks_col, constants.arange_blocks_row, start, SLAB_SCORES_MASK_VALUE
                    )
                )
                masked_local = ttnn.add(score_rows, mask, memory_config=dram, fast_and_approximate_mode=False)
                _deallocate(score_rows, *(() if hoisted else (mask,)))
                masked_tiled = ttnn.to_layout(masked_local, ttnn.TILE_LAYOUT, memory_config=dram)
                _deallocate(masked_local)
                summed_rows = ttnn.reduce_scatter(
                    masked_tiled, dim=2, cluster_axis=TP_AXIS, memory_config=dram, topology=self.collective_topology
                )
                _deallocate(masked_tiled)
                masked = ttnn.to_layout(summed_rows, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
                _deallocate(summed_rows)
                _require_shape(masked, (1, 1, SLAB_SCORE_BLOCK_ROWS // TP_SIZE, blocks), "masked QSA slab score rows")
                local_ids = ttnn.experimental.topk_large_indices(masked, k=BLOCK_TOPK)
                _deallocate(masked)
                block_ids_parts.append(ttnn.all_gather(local_ids, dim=2, cluster_axis=TP_AXIS, memory_config=dram))
                _deallocate(local_ids)
                continue
            scores = ttnn.all_reduce(
                score_rows, cluster_axis=TP_AXIS, memory_config=dram, topology=self.collective_topology
            )
            _deallocate(score_rows)
            mask = (
                chunk.block_masks[start // SLAB_SCORE_BLOCK_ROWS]
                if hoisted
                else slab_block_mask(
                    chunk.complete_blocks_col, constants.arange_blocks_row, start, SLAB_SCORES_MASK_VALUE
                )
            )
            masked = ttnn.add(scores, mask, memory_config=dram, fast_and_approximate_mode=False)
            _deallocate(scores, *(() if hoisted else (mask,)))
            _require_shape(masked, (1, 1, SLAB_SCORE_BLOCK_ROWS, blocks), "masked QSA slab block scores")
            block_ids_parts.append(ttnn.experimental.topk_large_indices(masked, k=BLOCK_TOPK))
            _deallocate(masked)
        if len(block_ids_parts) == 1:
            block_ids = block_ids_parts[0]  # ttnn.concat of one tensor returns it (an alias): the part is the result
        else:
            block_ids = ttnn.concat(block_ids_parts, dim=2, memory_config=dram)
            _deallocate(*block_ids_parts)
        _require_shape(block_ids, (1, 1, rows, BLOCK_TOPK), "top-k QSA slab block IDs")
        if block_ids.dtype != ttnn.uint32 or block_ids.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(
                f"topk_large_indices must return UINT32 ROW_MAJOR block IDs, got {tensor_metadata(block_ids)}"
            )
        # The expansion to token indices: the chunk forms' ops on the slab's row templates.
        starts = ttnn.bitwise_left_shift(block_ids, 2, memory_config=dram)
        _deallocate(block_ids)
        repeated = ttnn.repeat_interleave(starts, repeats=COMPRESS_RATIO, dim=3, memory_config=dram)
        _deallocate(starts)
        expanded = ttnn.add(repeated, constants.block_offsets_rows, memory_config=dram)
        _deallocate(repeated)
        _require_shape(expanded, (1, 1, rows, TOKEN_BUDGET), "expanded QSA slab block indices")
        template = ttnn.concat([expanded, constants.sentinel_pad_rows], dim=3, memory_config=dram)
        _deallocate(expanded)
        kept = ttnn.bitwise_and(template, chunk.row_keep_bits, memory_config=dram)
        _deallocate(template)
        sparse_indices = ttnn.bitwise_or(kept, chunk.row_fill, memory_config=dram)
        _deallocate(kept)
        _require_shape(sparse_indices, (1, 1, rows, SPARSE_INDEX_CAPACITY), "QSA slab sparse indices")
        sparse_indices = self._paged_selection_rows(sparse_indices, state)
        if sparse_indices.dtype != ttnn.uint32 or sparse_indices.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(f"sparse QSA indices must be UINT32 ROW_MAJOR, got {tensor_metadata(sparse_indices)}")
        self.mesh_contract.validate_tensor(sparse_indices, placement=TensorPlacement.REPLICATED)
        return sparse_indices

    def _materialize_rows_chunk(
        self,
        masked_scores,
        chunk: Qwen38TTNNQSAChunkInputs,
        constants: Qwen38TTNNQSAChunkConstants,
        *,
        live_rows: int | None = None,
        state=None,
        attended_rows: int = 0,
        bound=None,
    ):
        """``attended_rows``: the rows sparse_sdpa reads (0: all of them); when they are the real rows of the block
        ids, the selection builds only those rows. ``bound``: the top-k searches only the first ``bound`` blocks of each
        row (:meth:`_score_blocks_chunk`'s)."""

        rows = chunk.rows
        block_ids = self._top_blocks(masked_scores, bound)
        _deallocate(masked_scores)
        real = _shape(block_ids)[2]
        if (
            self._rows_fused is not None
            and rows == CHUNK_ROWS
            and real < rows
            and real == attended_rows
            and os.environ.get(VERIFY_SELECTION_REAL_ROWS_ENV, "1") != "0"
        ):
            if block_ids.dtype != ttnn.uint32 or block_ids.layout != ttnn.ROW_MAJOR_LAYOUT:
                raise RuntimeError(
                    f"topk_large_indices must return UINT32 ROW_MAJOR block IDs, got {tensor_metadata(block_ids)}"
                )
            sparse_indices = self._rows_fused.selection_rows(
                block_ids,
                self.sentinel_pad,
                constants.block_offsets_rows,
                chunk.row_keep_bits,
                chunk.row_fill,
                real_rows=True,
            )
            _deallocate(block_ids)
            _require_shape(sparse_indices, (1, 1, rows, SPARSE_INDEX_CAPACITY), "fused QSA verify sparse indices")
            _retag_tensor(sparse_indices, reference=self.sentinel_pad, shard_dim=None)
            self.mesh_contract.validate_tensor(sparse_indices, placement=TensorPlacement.REPLICATED)
            return sparse_indices
        if real != rows and os.environ.get(VERIFY_PAD_IDS_ENV, "zero") != "last":
            # the real-rows score form: the padding rows select block 0 (finite, never committed)
            padding = [(0, 0), (0, 0), (0, rows - real), (0, 0)]
            full = ttnn.pad(block_ids, padding, 0, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(block_ids)
            block_ids = full
        elif real != rows:
            # the real-rows score form: the padding rows take row R - 1's ids (finite, never committed)
            dram = ttnn.DRAM_MEMORY_CONFIG
            last = ttnn.slice(block_ids, (0, 0, real - 1, 0), (1, 1, real, BLOCK_TOPK), memory_config=dram)
            padding = ttnn.repeat(last, (1, 1, rows - real, 1), memory_config=dram)
            full = ttnn.concat([block_ids, padding], dim=2, memory_config=dram)
            _deallocate(last, padding, block_ids)
            block_ids = full
        _require_shape(block_ids, (1, 1, rows, BLOCK_TOPK), "top-k QSA chunk block IDs")
        if block_ids.dtype != ttnn.uint32 or block_ids.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(
                f"topk_large_indices must return UINT32 ROW_MAJOR block IDs, got {tensor_metadata(block_ids)}"
            )
        if self._rows_fused is not None and rows == CHUNK_ROWS:
            # program 3 of the verify rows family: the integer chain below as the decode selection program on the tile
            sparse_indices = self._rows_fused.selection_rows(
                block_ids,
                self.sentinel_pad,
                constants.block_offsets_rows,
                chunk.row_keep_bits,
                chunk.row_fill,
                live_rows=live_rows,
                **self._paged_kwargs(state),
            )
            _deallocate(block_ids)
            _require_shape(sparse_indices, (1, 1, rows, SPARSE_INDEX_CAPACITY), "fused QSA verify sparse indices")
            _retag_tensor(sparse_indices, reference=self.sentinel_pad, shard_dim=None)
            self.mesh_contract.validate_tensor(sparse_indices, placement=TensorPlacement.REPLICATED)
            return sparse_indices
        starts = ttnn.bitwise_left_shift(block_ids, 2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(block_ids)
        repeated = ttnn.repeat_interleave(starts, repeats=COMPRESS_RATIO, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(starts)
        expanded = ttnn.add(repeated, constants.block_offsets_rows, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(repeated)
        _require_shape(expanded, (1, 1, rows, TOKEN_BUDGET), "expanded QSA chunk block indices")
        template = ttnn.concat([expanded, constants.sentinel_pad_rows], dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(expanded)
        kept = ttnn.bitwise_and(template, chunk.row_keep_bits, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(template)
        sparse_indices = ttnn.bitwise_or(kept, chunk.row_fill, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(kept)
        _require_shape(sparse_indices, (1, 1, rows, SPARSE_INDEX_CAPACITY), "QSA chunk sparse indices")
        sparse_indices = self._paged_selection_rows(sparse_indices, state)
        if sparse_indices.dtype != ttnn.uint32 or sparse_indices.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(f"sparse QSA indices must be UINT32 ROW_MAJOR, got {tensor_metadata(sparse_indices)}")
        self.mesh_contract.validate_tensor(sparse_indices, placement=TensorPlacement.REPLICATED)
        return sparse_indices

    def _fused_kv_rows(self, full_hidden, rows: int):
        """The slab's pair-grouped K and V as one [k | v] linear on the resident prefill weight, cut into two whole-tile
        column slices (literal bounds, as the projection's head slices)."""

        kv = self.prefill_dense.fused_linear(
            full_hidden, "kv", rows, compute_kernel_config=self.projection_compute_config
        )
        k = ttnn.slice(kv, (0, 0, 0, 0), (1, 1, rows, HEAD_DIM), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        v = ttnn.slice(kv, (0, 0, 0, HEAD_DIM), (1, 1, rows, 2 * HEAD_DIM), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(kv)
        self.prefill_dense.retag_sharded(k, v, reference=full_hidden, shard_dim=3)
        return k, v

    def _main_projection_rows(self, full_hidden, hidden_tiles, cos, sin, constants: Qwen38TTNNQSAChunkConstants):
        rows = constants.rows
        qg = self._linear_rows(full_hidden, self.weights.qg, self.qg_program_config, hidden_tiles, exact=False)
        if is_slab_rows(rows) and self.prefill_dense.resident("kv") is not None:
            k, v = self._fused_kv_rows(full_hidden, rows)
        else:
            k = self._linear_rows(
                full_hidden, self.weights.k_pair_grouped, self.kv_program_config, hidden_tiles, exact=False
            )
            v = self._linear_rows(
                full_hidden, self.weights.v_pair_grouped, self.kv_program_config, hidden_tiles, exact=False
            )
        self.mesh_contract.validate_tensor(qg, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
        self.mesh_contract.validate_tensor(k, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=3)
        self.mesh_contract.validate_tensor(v, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=3)
        _require_shape(qg, (1, 1, rows, 2 * LOCAL_QUERY_WIDTH), "local QSA query/gate rows")
        _require_shape(k, (1, 1, rows, HEAD_DIM), "local pair-grouped K rows")
        _require_shape(v, (1, 1, rows, HEAD_DIM), "local pair-grouped V rows")
        # Head h's [q_h | gate_h] columns are two tile-aligned slices of the row set; the heads stack on
        # dim 1 (whole 32-row tile blocks), so no padded intermediate reaches a reshape or permute.
        q_heads, gate_heads = [], []
        for head in range(QUERY_HEADS_PER_DEVICE):
            start = head * 2 * HEAD_DIM
            q_heads.append(
                ttnn.slice(qg, (0, 0, 0, start), (1, 1, rows, start + HEAD_DIM), memory_config=ttnn.DRAM_MEMORY_CONFIG)
            )
            gate_heads.append(
                ttnn.slice(
                    qg,
                    (0, 0, 0, start + HEAD_DIM),
                    (1, 1, rows, start + 2 * HEAD_DIM),
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            )
        _deallocate(qg)
        q = ttnn.concat(q_heads, dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        gate = ttnn.concat(gate_heads, dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(*q_heads, *gate_heads)
        _retag_tensor(q, reference=full_hidden, shard_dim=1)
        _retag_tensor(gate, reference=full_hidden, shard_dim=1)
        _require_shape(q, (1, QUERY_HEADS_PER_DEVICE, rows, HEAD_DIM), "local QSA query head rows")
        _require_shape(gate, (1, QUERY_HEADS_PER_DEVICE, rows, HEAD_DIM), "local QSA gate head rows")
        _retag_tensor(k, reference=full_hidden, shard_dim=1)
        _retag_tensor(v, reference=full_hidden, shard_dim=1)

        q_norm = ttnn.rms_norm(
            q,
            epsilon=self.rms_norm_eps,
            weight=self.weights.q_norm,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        k_norm = ttnn.rms_norm(
            k,
            epsilon=self.rms_norm_eps,
            weight=self.weights.k_norm,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(q, k)
        q_rotated = apply_partial_rope_prefill(q_norm, cos, sin, QUERY_HEADS_PER_DEVICE, ROPE_DIM)
        k_rotated = apply_partial_rope_prefill(k_norm, cos, sin, 1, ROPE_DIM)
        _deallocate(q_norm, k_norm)
        _retag_tensor(q_rotated, reference=full_hidden, shard_dim=1)
        _retag_tensor(k_rotated, reference=full_hidden, shard_dim=1)
        for value in (k_rotated, v):
            self.mesh_contract.validate_tensor(value, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=1)
        _require_shape(q_rotated, (1, QUERY_HEADS_PER_DEVICE, rows, HEAD_DIM), "rotated QSA query head rows")
        _require_shape(k_rotated, (1, 1, rows, HEAD_DIM), "rotated pair-grouped K rows")
        return q_rotated, gate, k_rotated, v

    def _write_packed_kv_chunk(
        self,
        state: Qwen38TTNNQSAGenericState,
        chunk_state: Qwen38TTNNQSAChunkState,
        key,
        value,
        chunk: Qwen38TTNNQSAChunkInputs,
    ) -> None:
        rows = chunk.rows
        packed_tiled = ttnn.concat([value, key], dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(value, key)
        _require_shape(packed_tiled, (1, 1, rows, 2 * HEAD_DIM), "packed QSA chunk KV slab")
        kept = ttnn.copy(packed_tiled, chunk_state.kept_kv)
        if kept is not None and _tensor_key(kept) != _tensor_key(chunk_state.kept_kv):
            raise RuntimeError("QSA chunk KV slab was not kept in place")
        # The whole slab, untilized once, lands at row P (the decode's staging write with every row real).
        slab_row_major = ttnn.to_layout(packed_tiled, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(packed_tiled)
        _retag_tensor(slab_row_major, reference=state.packed_kv_cache, shard_dim=1)
        _require_shape(slab_row_major, (1, 1, rows, 2 * HEAD_DIM), "row-major QSA chunk KV slab")
        self.mesh_contract.validate_tensor(slab_row_major, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=1)
        if self._generic_paged(state):
            # P (= kv_block_start: P % 32 == 0 in prefill) is read on device; the rows land in the user's pages
            from models.demos.blackhole.qwen38_flash_next.ttnn.fused.kv_page_scatter import kv_page_scatter

            kv_page_scatter(
                slab_row_major,
                state.packed_kv_cache,
                state.page_table,
                lane=0,
                rows=rows,
                page_size=state.paging.page_size,
                position=chunk.kv_block_start,
            )
            _deallocate(slab_row_major)
            return
        result = ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            state.packed_kv_cache,
            slab_row_major,
            self.slot_zero,
            chunk.kv_block_start,
            0,  # layer_idx inside this one-layer cache
            1,  # num_layers
            STAGING_AXIS,
        )
        if _tensor_key(result) != _tensor_key(state.packed_kv_cache):
            raise RuntimeError("row-major QSA chunk KV update was not in place")
        _deallocate(slab_row_major)

    def _sparse_value_attention_rows(
        self,
        query,
        gate,
        sparse_indices,
        state,
        constants: Qwen38TTNNQSAChunkConstants,
        *,
        sparse_query=None,
        qg_ws=None,
        qg_first: int = 0,
        skip_zero_query: bool = False,
        valid_rows: int = 0,
        k_helpers: int = 0,
    ):
        # q = [zeros(256) | Q(256)] per local head over the rows, untilized, 26 zero heads appended -- unless the fused
        # main tail of the verify rows built it (``sparse_query``; ``query`` is None then).
        rows = constants.rows
        if sparse_query is None:
            sparse_query_tiled = ttnn.concat(
                [constants.zero_value_half_rows, query], dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            _deallocate(query)
            _retag_tensor(sparse_query_tiled, reference=state.packed_kv_cache, shard_dim=1)
            _require_shape(
                sparse_query_tiled, (1, QUERY_HEADS_PER_DEVICE, rows, 2 * HEAD_DIM), "local sparse QSA query rows"
            )
            sparse_query_row_major = ttnn.to_layout(
                sparse_query_tiled, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            _deallocate(sparse_query_tiled)
            sparse_query = ttnn.pad(
                sparse_query_row_major,
                [(0, 0), (0, 32 - QUERY_HEADS_PER_DEVICE), (0, 0), (0, 0)],
                0.0,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            _deallocate(sparse_query_row_major)
            _retag_tensor(sparse_query, reference=state.packed_kv_cache, shard_dim=1)
        _require_shape(sparse_query, (1, 32, rows, 2 * HEAD_DIM), "padded sparse QSA query rows")
        if sparse_query.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(f"padded sparse QSA query rows must be ROW_MAJOR, got {tensor_metadata(sparse_query)}")
        # Every head's first HEAD_DIM query columns are zeros (the value half of the packed rows): with
        # ``skip_zero_query`` QK^T skips them.
        sparse_output = ttnn.transformer.sparse_sdpa(
            sparse_query,
            state.packed_kv_cache,
            sparse_indices,
            HEAD_DIM,
            kv_format=ttnn.transformer.SparseKVFormat.BF16,
            scale=HEAD_DIM**-0.5,
            k_chunk_size=ttnn.TILE_SIZE,
            compute_kernel_config=self.compute_config,
            **({"q_zero_prefix": HEAD_DIM} if skip_zero_query else {}),
            **({"valid_tokens": valid_rows} if valid_rows else {}),
            **({"k_tilize_helpers": k_helpers} if k_helpers else {}),
        )
        _deallocate(sparse_query)
        if qg_ws is not None:
            # the verify tile under program 5 (qsa_rows_post_attention): the qg shard came instead of the chain's
            # gate.  The program serves the row-tile form it admits; any other form takes the chain's gate from it.
            if self._post_attention_rows is not None and self._post_attention_rows_admits(
                sparse_output, qg_ws, qg_first
            ):
                local_flat = self._post_attention_rows(
                    sparse_output, qg_ws, memory_config=self.out_act_memory_config, qg_first=qg_first
                )
                _deallocate(sparse_output, qg_ws)
                _retag_tensor(local_flat, reference=state.packed_kv_cache, shard_dim=3)
                self.mesh_contract.validate_tensor(local_flat, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
                _require_shape(local_flat, (1, 1, rows, LOCAL_QUERY_WIDTH), "fused gated QSA attention rows")
                return local_flat
            gate = self._gate_from_qg(qg_ws, rows, state.packed_kv_cache, qg_first)
        local = ttnn.slice(
            sparse_output,
            (0, 0, 0, 0),
            (1, QUERY_HEADS_PER_DEVICE, rows, HEAD_DIM),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _deallocate(sparse_output)
        local_tiled = ttnn.to_layout(local, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(local)
        _retag_tensor(local_tiled, reference=gate, shard_dim=1)
        activated_gate = ttnn.sigmoid(gate, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        gated = ttnn.mul(local_tiled, activated_gate, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(local_tiled, activated_gate, gate)
        _require_shape(gated, (1, QUERY_HEADS_PER_DEVICE, rows, HEAD_DIM), "gated QSA attention head rows")
        # Head-major -> one [1,1,rows,1536] row set: six whole-tile head slices concatenated on the last dim
        # (the 1-row path's flatten is a view only at S = 1).
        heads = [
            ttnn.slice(gated, (0, head, 0, 0), (1, head + 1, rows, HEAD_DIM), memory_config=ttnn.DRAM_MEMORY_CONFIG)
            for head in range(QUERY_HEADS_PER_DEVICE)
        ]
        _deallocate(gated)
        local_flat = ttnn.concat(heads, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(*heads)
        _retag_tensor(local_flat, reference=state.packed_kv_cache, shard_dim=3)
        self.mesh_contract.validate_tensor(local_flat, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
        _require_shape(local_flat, (1, 1, rows, LOCAL_QUERY_WIDTH), "flat QSA attention rows")
        return local_flat

    def _project_output_rows(
        self,
        local_attention,
        full_hidden,
        constants: Qwen38TTNNQSAChunkConstants,
        *,
        live_rows: int | None = None,
        valid_rows: int = 0,
    ):
        """The out-projection and its fp32 reduce-scatter on the rows.  ``live_rows`` (the verify tile's R real rows):
        when the fused ``row_reduce`` admits the first R rows of the fp32 partial, they are the only rows that cross the
        fabric (the bf16 partial is sliced to R rows before the typecast) and the bf16 output is padded back to
        the ``[1,1,32,640]`` tile with rows R..31 zeroed in place; otherwise the whole-tile reduce-scatter.
        ``valid_rows`` (the same R): row_ccl reduce-scatters only those rows, summed in fp32 in rank order and rounded
        once; the output tile's other rows are not written."""

        rows = constants.rows
        slab = is_slab_rows(rows)
        # The out-proj is a DRAM-sharded decode linear: one row tile per call, the partials concatenated; the
        # slab runs one 2D-multicast matmul on an interleaved copy of the weight.
        # program 5 of the rows family lands the gated rows in the shard already: no move, one owner
        in_shard = rows == CHUNK_ROWS and local_attention.memory_config() == self.out_act_memory_config
        attention_tiles = (
            [local_attention if in_shard else ttnn.to_memory_config(local_attention, self.out_act_memory_config)]
            if rows == CHUNK_ROWS
            else []
            if slab
            else dram_sharded_row_tiles(local_attention, self.out_act_memory_config)
        )
        row_rs = (
            valid_rows > 0
            and rows == CHUNK_ROWS
            and self._row_reduce_scatter is not None
            and os.environ.get(VERIFY_ROW_RS_ENV, "0") == "1"
        )
        partial_tiles = []
        for attention_ws in attention_tiles:
            local_partial_ws = ttnn.linear(
                attention_ws,
                self.weights.out,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.out_program_config,
                compute_kernel_config=self.projection_compute_config,
            )
            _deallocate(attention_ws)
            if row_rs:
                self.mesh_contract.mark_local_partial(
                    local_partial_ws, replicated_reference=full_hidden, expected_shape=(1, 1, rows, HIDDEN_SIZE)
                )
                output = self._row_reduce_scatter(local_partial_ws, rows=valid_rows, out_rows=rows, fp32_sum=True)
                _deallocate(local_partial_ws)
                self.mesh_contract.mark_collective_shard(
                    output,
                    replicated_reference=full_hidden,
                    shard_dim=3,
                    expected_local_shape=(1, 1, rows, HIDDEN_SIZE // TP_SIZE),
                )
                self.mesh_contract.validate_tensor(output, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
                return output
            partial_tiles.append(ttnn.to_memory_config(local_partial_ws, ttnn.DRAM_MEMORY_CONFIG))
            _deallocate(local_partial_ws)
        if slab:
            local_partial = self.prefill_dense.linear(
                local_attention,
                self.weights.out,
                self._slab_program_config(rows, LOCAL_QUERY_WIDTH, HIDDEN_SIZE),
                compute_kernel_config=self.projection_compute_config,
            )
        if not in_shard:
            _deallocate(local_attention)  # in the shard it was the linear's input and is freed above
        if slab:
            pass
        elif rows == CHUNK_ROWS:
            local_partial = partial_tiles[0]
        else:
            local_partial = ttnn.concat(partial_tiles, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(*partial_tiles)
        self.mesh_contract.mark_local_partial(
            local_partial, replicated_reference=full_hidden, expected_shape=(1, 1, rows, HIDDEN_SIZE)
        )
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import row_reduce as row_reduce_module

        live = (
            live_rows
            if live_rows is not None
            and live_rows < rows
            and not slab
            and row_reduce_module.admits_rows(local_partial, live_rows, dtype=ttnn.float32)  # the fp32 copy's contract
            else None
        )
        reduce_rows = rows if live is None else live
        source = local_partial
        if live is not None:  # a metadata view cannot drop rows (reshape keeps the volume): the R rows are a slice
            source = ttnn.slice(
                local_partial, (0, 0, 0, 0), (1, 1, live, HIDDEN_SIZE), memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
        local_partial_fp32 = ttnn.typecast(source, ttnn.float32, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if source is not local_partial and not same_buffer(source, local_partial):  # a first-tile slice may alias
            _deallocate(source)
        _deallocate(local_partial)
        self.mesh_contract.mark_local_partial(
            local_partial_fp32, replicated_reference=full_hidden, expected_shape=(1, 1, reduce_rows, HIDDEN_SIZE)
        )
        output_fp32 = _row_reduce_call(
            local_partial_fp32,
            cluster_axis=TP_AXIS,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _deallocate(local_partial_fp32)
        self.mesh_contract.mark_collective_shard(
            output_fp32,
            replicated_reference=full_hidden,
            shard_dim=3,
            expected_local_shape=(1, 1, reduce_rows, HIDDEN_SIZE // TP_SIZE),
        )
        if output_fp32.dtype != ttnn.float32:
            raise RuntimeError(f"QSA output reduce_scatter must sum FP32 partials, got {tensor_metadata(output_fp32)}")
        output = ttnn.typecast(output_fp32, ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _retag_tensor(output, reference=output_fp32, shard_dim=3)
        _deallocate(output_fp32)
        if live is not None:
            reduced = output
            output = ttnn.pad(
                reduced,
                [(0, 0), (0, 0), (0, rows - live), (0, 0)],
                0.0,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )  # a view of ``reduced``: rows live..31 zeroed in place, never deallocate ``reduced``
            output.update_tensor_topology(reduced.tensor_topology())
        _require_shape(output, (1, 1, rows, HIDDEN_SIZE // TP_SIZE), "QSA output projection rows")
        if output.dtype != ttnn.bfloat16:
            raise RuntimeError(f"QSA output projection rows must be BF16, got {tensor_metadata(output)}")
        self.mesh_contract.validate_tensor(output, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        return output

    def forward_chunk_generic(
        self,
        hidden_rows,
        state: Qwen38TTNNQSAGenericState,
        chunk_state: Qwen38TTNNQSAChunkState,
        *,
        cos,
        sin,
        block_start_cos,
        block_start_sin,
        chunk: Qwen38TTNNQSAChunkInputs,
        constants: Qwen38TTNNQSAChunkConstants,
        partial_output: bool = False,
    ):
        """Prefill the positions P .. P + rows - 1 of one chunk (P % 32 == 0); same op sequence for every chunk
        of one row count.  ``partial_output`` (a slab) returns this device's part of the output's sum, ``[1, 1, rows, 2560]``,
        for ``GR.write_partial``.

        ``state`` is mutated in place (the KV slab at rows P .. P + rows - 1, the rows / 4 compressed blocks
        from P/4; the staging tile and the raw-key ring are left to the eager hand-off, which reads the
        32-row ``chunk_state``).  The RoPE rows are the table lookups at P + j and P + 4i.  Returns the
        ``[1,1,rows,640]`` BF16 TILE hidden-sharded output rows; the input is left for the caller to release.
        """

        self._validate_generic_state(state)
        self._validate_chunk_state(chunk_state)
        rows = constants.rows
        if chunk_state.rows != rows or chunk.rows != rows:
            raise ValueError(
                f"QSA chunk constants ({rows} rows), state ({chunk_state.rows}) and inputs ({chunk.rows}) disagree"
            )
        self._validate_rope_rows(cos, sin, rows, "QSA chunk RoPE")
        self._validate_rope_rows(
            block_start_cos, block_start_sin, constants.block_tiles * CHUNK_ROWS, "QSA chunk block-start RoPE"
        )
        self._validate_chunk_inputs(chunk)
        if constants.allocated_compressed_blocks != self.allocated_compressed_blocks:
            raise ValueError(
                f"QSA chunk constants were built for {constants.allocated_compressed_blocks} blocks, "
                f"the layer has {self.allocated_compressed_blocks}"
            )

        if chunk.valid_blocks is not None:
            return self._forward_slab(
                hidden_rows, state, chunk_state, cos, sin, block_start_cos, block_start_sin, chunk, constants,
                partial_output=partial_output,
            )  # fmt: skip
        if rows == LONG_CHUNK_ROWS:
            self._compile_score_sum(state, rows)
        full_hidden = self._all_gather_hidden_rows(hidden_rows, constants)
        hidden_tiles = self._hidden_row_tiles(full_hidden, constants)
        index_query, raw_key = self._index_projection_rows(full_hidden, hidden_tiles, cos, sin, constants)
        self._write_compressed_index_chunk(
            state, chunk_state, raw_key, block_start_cos, block_start_sin, chunk, constants
        )
        if is_slab_rows(rows):
            sparse_indices = self._sparse_indices_slab(index_query, state, chunk, constants)
            _deallocate(index_query)
        else:
            masked_scores = self._score_blocks_chunk(index_query, state, chunk)
            _deallocate(index_query)
            sparse_indices = self._materialize_rows_chunk(masked_scores, chunk, constants, state=state)

        query, gate, key, value = self._main_projection_rows(full_hidden, hidden_tiles, cos, sin, constants)
        if hidden_tiles is not None:
            _deallocate(*hidden_tiles)
        self._write_packed_kv_chunk(state, chunk_state, key, value, chunk)
        local_attention = self._sparse_value_attention_rows(query, gate, sparse_indices, state, constants)
        _deallocate(sparse_indices)
        output = self._project_output_rows(local_attention, full_hidden, constants)
        _deallocate(full_hidden)
        return output

    def _slab_block_bits(self, index_query, state: Qwen38TTNNQSAGenericState, chunk, constants):
        """The slab's selected compressed blocks as bits, ``[1,1,rows,blocks / 32]`` UINT32 ROW_MAJOR on every device.

        The four index heads' query rows are gathered, each device scores a quarter of the slab's rows with all of them
        (the head sum of the 1-row path in the scorer's DEST), cuts its scores causally, ranks them, and only the
        selections cross the fabric again."""

        dram, rows = ttnn.DRAM_MEMORY_CONFIG, constants.rows
        heads = ttnn.all_gather(index_query, dim=1, cluster_axis=TP_AXIS, memory_config=dram)
        _deallocate(index_query)
        queries = ttnn.mesh_partition(heads, dim=2, cluster_axis=TP_AXIS, memory_config=dram)
        _deallocate(heads)
        _require_shape(queries, (1, INDEX_QUERY_HEADS, rows // TP_SIZE, INDEX_HEAD_DIM), "QSA slab index queries")
        scores = ttnn.experimental.indexer_score_dsa(
            queries,
            state.compressed_index_cache,
            constants.index_gates,
            chunk_start_idx=self.indexer_chunk_start,  # every resident column visible: hide_future cuts them
            compute_kernel_config=self.indexer_compute_config,
            seq_shard_axes=[STAGING_AXIS],
        )
        _deallocate(queries)
        slab_qsa.hide_future(scores, chunk.kv_block_start, slab_rows=rows)
        ids = ttnn.experimental.topk_large_indices(scores, k=BLOCK_TOPK, valid_length_tensor=chunk.valid_blocks)
        _deallocate(scores)
        local_bits = slab_qsa.block_bits(ids, self.allocated_compressed_blocks)
        _deallocate(ids)
        bits = ttnn.all_gather(local_bits, dim=2, cluster_axis=TP_AXIS, memory_config=dram)
        _deallocate(local_bits)
        _require_shape(bits, (1, 1, rows, self.allocated_compressed_blocks // 32), "QSA slab block bits")
        return bits

    def write_slab_caches(
        self,
        hidden_rows,
        state: Qwen38TTNNQSAGenericState,
        chunk_state: Qwen38TTNNQSAChunkState,
        *,
        cos,
        sin,
        block_start_cos,
        block_start_sin,
        chunk: Qwen38TTNNQSAChunkInputs,
        constants: Qwen38TTNNQSAChunkConstants,
    ) -> None:
        """The state :meth:`forward_chunk_generic` leaves for a slab (KV rows, compressed blocks, kept rows; a paged cache too)
        without the attention, for a layer whose output rows nobody reads: the MTP layer's in a prefill."""

        self._validate_generic_state(state)
        self._validate_chunk_state(chunk_state)
        if not is_slab_rows(constants.rows) or not constants.rows == chunk_state.rows == chunk.rows:
            raise ValueError(
                f"QSA slab constants ({constants.rows} rows), state ({chunk_state.rows}) and inputs ({chunk.rows}) disagree"
            )
        self._forward_slab(
            hidden_rows, state, chunk_state, cos, sin, block_start_cos, block_start_sin, chunk, constants,
            caches_only=True,
        )  # fmt: skip

    def _forward_slab(
        self, hidden_rows, state, chunk_state, cos, sin, block_start_cos, block_start_sin, chunk, constants,
        *, caches_only: bool = False, partial_output: bool = False,
    ):  # fmt: skip
        """:meth:`forward_chunk_generic` for a slab over an unpaged cache: one fused projection whose columns every
        consumer reads, the block selection as bits and the shared-key attention (ttnn/fused/slab_qsa).
        ``caches_only`` stops after the cache writes and returns None."""

        dram, rows = ttnn.DRAM_MEMORY_CONFIG, constants.rows
        full_hidden = self._all_gather_hidden_rows(hidden_rows, constants)
        projection = self.prefill_dense.linear(
            full_hidden,
            self.weights.projections,
            self._slab_program_config(rows, HIDDEN_SIZE, PROJECTIONS_WIDTH),
            compute_kernel_config=self.projection_compute_config,
        )
        _deallocate(full_hidden)  # below only its topology is read

        def columns(name: str, width: int, shard_dim: int | None):
            first = PROJECTION_FIRST_TILE[name] * ttnn.TILE_SIZE
            part = ttnn.slice(projection, (0, 0, 0, first), (1, 1, rows, first + width), memory_config=dram)
            _retag_tensor(part, reference=full_hidden, shard_dim=shard_dim)
            return part

        def normalized_rotated(rows_in, weight, rope_cos, rope_sin, shard_dim: int):
            normalized = ttnn.rms_norm(
                rows_in,
                epsilon=self.rms_norm_eps,
                weight=weight,
                memory_config=dram,
                compute_kernel_config=self.compute_config,
            )
            _deallocate(rows_in)
            rotated = apply_partial_rope_prefill(normalized, rope_cos, rope_sin, 1, ROPE_DIM)
            _deallocate(normalized)
            _retag_tensor(rotated, reference=full_hidden, shard_dim=shard_dim)
            return rotated

        if not caches_only:
            index_query = normalized_rotated(
                columns("index_q", INDEX_HEAD_DIM, 3), self.weights.index_q_norm, cos, sin, shard_dim=1
            )
        self._write_compressed_index_chunk(
            state,
            chunk_state,
            columns("index_k", INDEX_HEAD_DIM, None),
            block_start_cos,
            block_start_sin,
            chunk,
            constants,
        )
        if not caches_only:
            bits = self._slab_block_bits(index_query, state, chunk, constants)
        key = normalized_rotated(columns("k", HEAD_DIM, 3), self.weights.k_norm, cos, sin, shard_dim=1)
        self._write_packed_kv_chunk(state, chunk_state, key, columns("v", HEAD_DIM, 1), chunk)
        if caches_only:
            _deallocate(projection)
            return None
        attention = slab_qsa.attend(
            projection,
            PROJECTION_FIRST_TILE["qg"],
            state.packed_kv_cache,
            bits,
            chunk.kv_block_start,
            cos,
            sin,
            self.weights.q_norm,
            epsilon=self.rms_norm_eps,
        )
        _deallocate(bits, projection)
        if partial_output:
            partial = self.prefill_dense.partial(
                attention, self.weights.out, compute_kernel_config=self.projection_compute_config
            )
            _deallocate(attention)
            return partial
        output = self.prefill_dense.linear_reduce_scatter(
            attention,
            self.weights.out,
            cluster_axis=TP_AXIS,
            topology=self.collective_topology,
            math_fidelity=self.projection_compute_config.math_fidelity,
        )
        _deallocate(attention)
        self.mesh_contract.mark_collective_shard(
            output,
            replicated_reference=cos,
            shard_dim=3,
            expected_local_shape=(1, 1, rows, HIDDEN_SIZE // TP_SIZE),
        )
        return output

    def copy_kept_tile(self, source: Qwen38TTNNQSAChunkState, destination: Qwen38TTNNQSAChunkState, *, select) -> None:
        """One 32-row tile of a longer form's kept ``[v|k]`` slab and raw keys becomes the 32-row state's kept rows, the ones
        :meth:`handoff_chunk_state` reads.  A prefill that ends inside a padded 128-row chunk or slab hands over from the
        tile that holds its last real row: ``select`` is that tile's :func:`kept_tile_select`.

        One exact 0/1 matmul per buffer (HiFi4, fp32 accumulation) written into the destination: a program whose shapes never
        change with the tile, so a closed program-cache guard sees no new program at the hand-off (a slice at a variable
        offset would be one)."""

        self._validate_chunk_state(source)
        self._validate_chunk_state(destination)
        if destination.rows != CHUNK_ROWS:
            raise ValueError(f"a kept tile goes to the {CHUNK_ROWS}-row state, got {destination.rows} rows")
        _require_shape(select, (1, 1, CHUNK_ROWS, source.rows), "QSA kept tile select")
        for label, kept, target in (
            ("kept KV slab", source.kept_kv, destination.kept_kv),
            ("kept raw keys", source.kept_raw, destination.kept_raw),
        ):
            landed = ttnn.matmul(
                select,
                kept,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                compute_kernel_config=self.compute_config,
                optional_output_tensor=target,
            )
            if landed is not None and _tensor_key(landed) != _tensor_key(target):
                raise RuntimeError(f"QSA {label} tile hand-over was not in place")

    def handoff_chunk_state(
        self,
        state: Qwen38TTNNQSAGenericState,
        chunk_state: Qwen38TTNNQSAChunkState,
        *,
        ring_select,
        open_block: bool,
    ) -> None:
        """Eager hand-off after the last chunk of a prefill: the generic body's per-token buffers from the kept rows.

        ``kv_staging`` takes the kept ``[v|k]`` slab when the prompt ends inside the last chunk's block (zero when the
        block is complete); ``raw_key_ring`` is ``ring_select @ kept_raw`` (:func:`chunk_handoff_ring_select_rows`). The
        caches need nothing: rows past the prompt are never gathered and the open block's compressed row is rewritten
        from the ring before it is scored.
        """

        self._validate_generic_state(state)
        self._validate_chunk_state(chunk_state)
        if chunk_state.rows != CHUNK_ROWS:
            raise ValueError(f"the QSA hand-off reads the {CHUNK_ROWS}-row chunk state, got {chunk_state.rows} rows")
        _require_shape(ring_select, (1, 1, CHUNK_ROWS, CHUNK_ROWS), "QSA hand-off ring select")
        if ring_select.dtype != ttnn.bfloat16 or ring_select.layout != ttnn.TILE_LAYOUT:
            raise RuntimeError(f"QSA hand-off ring select must be BF16 TILE, got {tensor_metadata(ring_select)}")
        if open_block:
            staged = ttnn.copy(chunk_state.kept_kv, state.kv_staging)
        else:
            staged = ttnn.fill(state.kv_staging, 0.0, output_tensor=state.kv_staging)
        if staged is not None and _tensor_key(staged) != _tensor_key(state.kv_staging):
            raise RuntimeError("QSA KV staging hand-off was not in place")
        # One exact 0/1 selection (HiFi4, fp32 accumulation: one bf16 term times 1.0 plus exact zeros per element)
        # written into the ring itself; the zero rows of the select are the ring's zero rows.
        ring = ttnn.matmul(
            ring_select,
            chunk_state.kept_raw,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
            optional_output_tensor=state.raw_key_ring,
        )
        if ring is not None and _tensor_key(ring) != _tensor_key(state.raw_key_ring):
            raise RuntimeError("QSA raw-key ring hand-off was not in place")

    # ------------------------------------------------------------------ MTP v2 verify (R rows at any P)
    # forward_verify_generic is forward_chunk_generic at an arbitrary P for the R = k + 1 rows of one verify pass, with
    # the cache writes replaced by two-block forms. Nothing is rolled back after a partial accept: KV rows and the
    # compressed blocks P // 4, P // 4 + 1 are written every pass, and rows or blocks past the accepted prefix are
    # finite garbage that the next pass rewrites before any sparse row or per-row mask can expose them. The raw history
    # is the only state with a commit (the GDN FIR history rule). The cache must also hold the next KV block
    # (P & ~31 + 64 <= allocated_context); the host stops verify passes before that.

    def allocate_verify_state(self) -> Qwen38TTNNQSAVerifyState:
        epoch = self._next_epoch
        self._next_epoch += 1
        self._live_generic_epochs.add(epoch)
        return Qwen38TTNNQSAVerifyState(
            layer_index=self.layer_index,
            epoch=epoch,
            raw_history=self._allocate_replicated_tile_zeros((1, 1, CACHE_WRITE_ROWS, INDEX_HEAD_DIM)),
            raw_rows=self._allocate_replicated_tile_zeros((1, 1, CACHE_WRITE_ROWS, INDEX_HEAD_DIM)),
        )

    def release_verify_state(self, state: Qwen38TTNNQSAVerifyState) -> None:
        self._validate_verify_state(state)
        _deallocate(state.raw_history, state.raw_rows)
        self._live_generic_epochs.remove(state.epoch)

    def _validate_verify_state(self, state: Qwen38TTNNQSAVerifyState) -> None:
        if state.layer_index != self.layer_index:
            raise ValueError(f"QSA verify state belongs to layer {state.layer_index}, expected {self.layer_index}")
        if state.epoch not in self._live_generic_epochs:
            raise ValueError(f"QSA verify state epoch {state.epoch} was not allocated by this module")
        for label, tensor in (("QSA raw history", state.raw_history), ("QSA raw rows", state.raw_rows)):
            _require_shape(tensor, (1, 1, CACHE_WRITE_ROWS, INDEX_HEAD_DIM), label)
            if tensor.dtype != ttnn.bfloat16 or tensor.layout != ttnn.TILE_LAYOUT:
                raise RuntimeError(f"{label} must be BF16 TILE, got {tensor_metadata(tensor)}")
            self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)
        if _tensor_key(state.raw_history) == _tensor_key(state.raw_rows):
            raise RuntimeError("QSA raw history and raw rows must be distinct buffers")

    def _validate_verify_inputs(self, verify: Qwen38TTNNQSAVerifyInputs) -> None:
        self._validate_chunk_inputs(verify.chunk, completed_blocks=1 if verify.single_row else VERIFY_COMPLETED_BLOCKS)
        if verify.lean:
            if any(getattr(verify, name) is not None for name in LEAN_DERIVE_OMITS):
                raise RuntimeError(f"lean QSA verify inputs must omit {LEAN_DERIVE_OMITS}")
        elif verify.single_row != (verify.kv_block_start_next is None) or verify.single_row != (
            verify.stage_b_select is None
        ):
            raise RuntimeError(
                f"QSA verify inputs single_row={verify.single_row} must omit exactly the next-block index and select, "
                f"got kv_block_start_next={verify.kv_block_start_next is not None} "
                f"stage_b_select={verify.stage_b_select is not None}"
            )
        for name, tensor, shape, dtype, layout in (
            ("kv_block_start_next", verify.kv_block_start_next, (1, 1, 1, 1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            ("position", verify.position, (1, 1, 1, 1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            ("rows_u32", verify.rows_u32, (1, 1, 1, 1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            ("kv_read_indices", verify.kv_read_indices, (1, 1, CACHE_WRITE_ROWS), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            ("stage_keep", verify.stage_keep, (1, 1, CACHE_WRITE_ROWS, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT),
            (
                "stage_a_select",
                verify.stage_a_select,
                (1, 1, CACHE_WRITE_ROWS, CHUNK_ROWS),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
            ),
            (
                "stage_b_select",
                verify.stage_b_select,
                (1, 1, CACHE_WRITE_ROWS, CHUNK_ROWS),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
            ),
            (
                "pool_select",
                verify.pool_select,
                (1, 1, CHUNK_ROWS, RAW_WINDOW_TILE_ROWS),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
            ),
        ):
            if tensor is None:
                continue  # the single-row form's next-block index and select (checked above); P / R before program 2
            _require_shape(tensor, shape, f"QSA verify input {name}")
            if tensor.dtype != dtype or tensor.layout != layout:
                raise RuntimeError(
                    f"QSA verify input {name} must be {dtype} {layout} {list(shape)}, got {tensor_metadata(tensor)}"
                )

    def sync_verify_raw_history_from_ring(
        self, state: Qwen38TTNNQSAGenericState, verify_state: Qwen38TTNNQSAVerifyState, *, position: int
    ) -> None:
        """Eager mode switch (1-row generic -> verify) at host-known ``P``: history row 2 - i <- ring slot
        ``(P - 1 - i) % 4`` (the raw key of position P - 1 - i; a slot from before the current block has a zero
        pool coefficient, so its stale contents are never pooled).  Rows 3..31 are zeroed."""

        self._validate_generic_state(state)
        self._validate_verify_state(verify_state)
        if isinstance(position, bool) or type(position) is not int or position < 0:
            raise ValueError(f"QSA verify raw-history sync needs a non-negative int position, got {position!r}")
        rows = []
        for back in range(RAW_HISTORY_ROWS, 0, -1):  # positions P - 3, P - 2, P - 1
            slot = (position - back) % COMPRESS_RATIO
            rows.append(
                ttnn.slice(
                    state.raw_key_ring,
                    (0, 0, slot, 0),
                    (1, 1, slot + 1, INDEX_HEAD_DIM),
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            )
        combined = ttnn.concat(rows, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(*rows)
        # ttnn.pad inside the input's own tile returns a view of ``combined``: only ``combined`` is released.
        padded = ttnn.pad(
            combined,
            [(0, 0), (0, 0), (0, CACHE_WRITE_ROWS - RAW_HISTORY_ROWS), (0, 0)],
            0.0,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _require_shape(padded, (1, 1, CACHE_WRITE_ROWS, INDEX_HEAD_DIM), "QSA verify raw history tile")
        landed = ttnn.copy(padded, verify_state.raw_history)
        if landed is not None and _tensor_key(landed) != _tensor_key(verify_state.raw_history):
            raise RuntimeError("QSA verify raw history load was not in place")
        _deallocate(combined)

    def handoff_verify_state(
        self, state: Qwen38TTNNQSAGenericState, verify_state: Qwen38TTNNQSAVerifyState, *, position: int
    ) -> None:
        """Eager mode switch (verify -> 1-row generic) at host-known ``P``, after the last pass's commit: the
        staging tile takes the cache block at ``P & ~31`` (rows below ``P % 32`` are the committed rows; the rest
        are rewritten or never gathered), the raw-key ring the open block's raw keys out of the raw history
        (:func:`verify_handoff_ring_select_rows`).  The caches need nothing: the verify path wrote them by position.
        The cache read is the verify body's embedding lookup; every op here is shape-fixed, so one warm covers
        every P.  On paged pools the block start goes through the chain table's row 0 on device (the table has no host
        copy), the same lookup the verify body's KV write uses."""

        self._validate_generic_state(state)
        self._validate_verify_state(verify_state)
        if isinstance(position, bool) or type(position) is not int or position < 0:
            raise ValueError(f"QSA verify hand-off needs a non-negative int position, got {position!r}")
        replicate = replicate_tensor_2d_mesh_mapper(self.mesh_device)
        block_start = position - position % CACHE_WRITE_ROWS
        if self._generic_paged(state):
            logical_start = ttnn.from_torch(
                torch.full((1, 1, 1, 1), block_start, dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=replicate,
            )
            physical_start, owned_start = self._physical_block_row_start(state, logical_start)
            lane_rows = ttnn.from_torch(
                torch.arange(CACHE_WRITE_ROWS, dtype=torch.int32).reshape(1, 1, 1, CACHE_WRITE_ROWS),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=replicate,
            )
            read_row = ttnn.add(lane_rows, physical_start, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            read_indices = ttnn.reshape(read_row, (1, 1, CACHE_WRITE_ROWS))
            _deallocate(logical_start, lane_rows, *owned_start)
        else:
            read_row = None
            read_indices = ttnn.from_torch(
                (torch.arange(CACHE_WRITE_ROWS, dtype=torch.int32) + block_start).reshape(1, 1, CACHE_WRITE_ROWS),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=replicate,
            )
        looked_up = ttnn.embedding(
            read_indices,
            state.packed_kv_cache,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        resident = ttnn.unsqueeze_to_4D(looked_up) if len(looked_up.shape) == 3 else looked_up
        _retag_tensor(resident, reference=state.packed_kv_cache, shard_dim=1)
        _require_shape(resident, (1, 1, CACHE_WRITE_ROWS, 2 * HEAD_DIM), "QSA hand-off resident KV block rows")
        if resident.dtype != ttnn.bfloat16 or resident.layout != ttnn.TILE_LAYOUT:
            raise RuntimeError(f"QSA hand-off KV block rows must be BF16 TILE, got {tensor_metadata(resident)}")
        staged = ttnn.copy(resident, state.kv_staging)
        if staged is not None and _tensor_key(staged) != _tensor_key(state.kv_staging):
            raise RuntimeError("QSA KV staging verify hand-off was not in place")
        _deallocate(resident, read_indices if read_row is None else read_row)
        ring_select = ttnn.from_torch(
            verify_handoff_ring_select_rows(position),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=replicate,
        )
        ring = ttnn.matmul(
            ring_select,
            verify_state.raw_history,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
            optional_output_tensor=state.raw_key_ring,
        )
        if ring is not None and _tensor_key(ring) != _tensor_key(state.raw_key_ring):
            raise RuntimeError("QSA raw-key ring verify hand-off was not in place")
        _deallocate(ring_select)

    def allocate_draft_generic_state(self, base: Qwen38TTNNQSAGenericState) -> Qwen38TTNNQSAGenericState:
        """The draft rows' 1-row state: ``base``'s caches (position-addressed, shared) with a staging tile and a raw-key
        ring of its own, so the 1-row draft body never touches the committed chain's ring and staging."""

        self._validate_generic_state(base)
        return replace(
            base,
            kv_staging=self._allocate_pair_grouped((1, 1, CACHE_WRITE_ROWS, 2 * HEAD_DIM), layout=ttnn.TILE_LAYOUT),
            raw_key_ring=self._allocate_replicated_tile_zeros((1, 1, CACHE_WRITE_ROWS, INDEX_HEAD_DIM)),
        )

    def release_draft_generic_state(self, state: Qwen38TTNNQSAGenericState) -> None:
        """Release only the two buffers :meth:`allocate_draft_generic_state` added (the caches belong to the base)."""

        _deallocate(state.kv_staging, state.raw_key_ring)

    def handoff_draft_state_device(
        self,
        state: Qwen38TTNNQSAGenericState,
        verify_state: Qwen38TTNNQSAVerifyState,
        position_scalar,
        kv_block_start,
        constants: Qwen38TTNNQSAVerifyConstants,
        ring_select_stack,
    ) -> None:
        """:meth:`handoff_verify_state` with ``P`` read from a device scalar (trace safe): the staging tile takes the cache
        block at ``P & ~31`` (``kv_block_start``, the position derive's), the raw-key ring the open block's raw keys out of
        ``verify_state.raw_history`` through the one-hot row of ``ring_select_stack`` picked by ``P % 4`` (each output
        element is one 0/1 term times 1.0, the host select's values)."""

        self._validate_generic_state(state)
        self._validate_verify_state(verify_state)
        dram = ttnn.DRAM_MEMORY_CONFIG
        physical_start, owned_start = self._physical_block_row_start(state, kv_block_start)
        read_row = ttnn.add(constants.chunk.arange32_lanes, physical_start, memory_config=dram)
        _deallocate(*owned_start)
        read_indices = ttnn.reshape(read_row, (1, 1, CACHE_WRITE_ROWS))
        looked_up = ttnn.embedding(
            read_indices, state.packed_kv_cache, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, memory_config=dram
        )
        resident = ttnn.unsqueeze_to_4D(looked_up) if len(looked_up.shape) == 3 else looked_up
        _retag_tensor(resident, reference=state.packed_kv_cache, shard_dim=1)
        _require_shape(resident, (1, 1, CACHE_WRITE_ROWS, 2 * HEAD_DIM), "QSA draft hand-off resident KV block rows")
        staged = ttnn.copy(resident, state.kv_staging)
        if staged is not None and _tensor_key(staged) != _tensor_key(state.kv_staging):
            raise RuntimeError("QSA draft KV staging hand-off was not in place")
        _deallocate(resident, read_row)
        position_tiled = ttnn.to_layout(position_scalar, ttnn.TILE_LAYOUT, memory_config=dram)
        remainder = ttnn.bitwise_and(position_tiled, COMPRESS_RATIO - 1, memory_config=dram)  # P % 4
        onehot_bits = ttnn.eq(constants.arange32_row, remainder, dtype=ttnn.uint32, memory_config=dram)
        onehot = ttnn.typecast(onehot_bits, ttnn.bfloat16, memory_config=dram)
        select_flat = ttnn.matmul(
            onehot, ring_select_stack, memory_config=dram, compute_kernel_config=constants.select_compute_config
        )
        _require_shape(select_flat, (1, 1, 1, CHUNK_ROWS * CHUNK_ROWS), "QSA draft ring select row")
        ring_select = ttnn.reshape(select_flat, (1, 1, CHUNK_ROWS, CHUNK_ROWS))  # a relayout into a new buffer
        ring = ttnn.matmul(
            ring_select,
            verify_state.raw_history,
            memory_config=dram,
            compute_kernel_config=self.compute_config,
            optional_output_tensor=state.raw_key_ring,
        )
        if ring is not None and _tensor_key(ring) != _tensor_key(state.raw_key_ring):
            raise RuntimeError("QSA draft raw-key ring hand-off was not in place")
        _deallocate(position_tiled, remainder, onehot_bits, onehot, select_flat, ring_select)

    def handoff_verify_state_device(
        self,
        state: Qwen38TTNNQSAGenericState,
        verify_state: Qwen38TTNNQSAVerifyState,
        *,
        position_scalar,
        constants: Qwen38TTNNQSAPositionConstants,
        arange32_lanes,
        ring_select_table,
    ) -> None:
        """:meth:`handoff_verify_state` at the device position ``P`` (trace safe): the staging tile takes the cache
        block at ``P & ~31`` through device-derived indices, the raw-key ring the open block's raw keys out of
        ``verify_state``'s raw history through the ``P % 4`` row of ``ring_select_table``
        (:func:`verify_handoff_ring_select_table`). The MTP draft rows run the 1-row decode body on this state."""

        self._validate_generic_state(state)
        self._validate_verify_state(verify_state)
        dram = ttnn.DRAM_MEMORY_CONFIG
        kv_block_start = ttnn.bitwise_and(position_scalar, constants.high27_mask, memory_config=dram)
        physical_start, owned_start = self._physical_block_row_start(state, kv_block_start)
        lanes = ttnn.add(physical_start, arange32_lanes, memory_config=dram)
        _deallocate(*owned_start)
        read_indices = ttnn.reshape(lanes, (1, 1, CACHE_WRITE_ROWS))
        looked_up = ttnn.embedding(
            read_indices,
            state.packed_kv_cache,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=dram,
        )
        resident = ttnn.unsqueeze_to_4D(looked_up) if len(looked_up.shape) == 3 else looked_up
        _retag_tensor(resident, reference=state.packed_kv_cache, shard_dim=1)
        _require_shape(resident, (1, 1, CACHE_WRITE_ROWS, 2 * HEAD_DIM), "QSA device hand-off resident KV block rows")
        staged = ttnn.copy(resident, state.kv_staging)
        if staged is not None and _tensor_key(staged) != _tensor_key(state.kv_staging):
            raise RuntimeError("QSA KV staging device hand-off was not in place")
        _deallocate(resident, lanes, kv_block_start)
        residue = ttnn.bitwise_and(position_scalar, COMPRESS_RATIO - 1, memory_config=dram)
        residue_index = ttnn.reshape(residue, (1, 1, 1))
        select_flat = ttnn.embedding(
            residue_index, ring_select_table, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, memory_config=dram
        )
        select_rows = ttnn.reshape(select_flat, (1, 1, CHUNK_ROWS, CHUNK_ROWS))
        ring_select = ttnn.to_layout(select_rows, ttnn.TILE_LAYOUT, memory_config=dram)
        _retag_tensor(ring_select, reference=verify_state.raw_history, shard_dim=None)
        ring = ttnn.matmul(
            ring_select,
            verify_state.raw_history,
            memory_config=dram,
            compute_kernel_config=self.compute_config,
            optional_output_tensor=state.raw_key_ring,
        )
        if ring is not None and _tensor_key(ring) != _tensor_key(state.raw_key_ring):
            raise RuntimeError("QSA raw-key ring device hand-off was not in place")
        _deallocate(residue, select_flat, ring_select)

    def _rope_inplace(self, normalized, cos, sin):
        """The partial RoPE of the normalized ``[1, 1, 32, 128]`` index tile, written into that tile."""

        rotated = self._rope64_inplace(normalized, cos, sin)
        if rotated.buffer_address() != normalized.buffer_address():
            raise RuntimeError("the in-place index RoPE did not return its input tile")
        return rotated

    def _raw_window_verify(self, verify_state: Qwen38TTNNQSAVerifyState, raw_rows):
        """``[raw history tile | raw rows tile]``: two whole tiles on dim 2 (the GDN FIR window layout)."""

        window = ttnn.concat([verify_state.raw_history, raw_rows], dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _retag_tensor(window, reference=verify_state.raw_history, shard_dim=None)
        _require_shape(window, (1, 1, RAW_WINDOW_TILE_ROWS, INDEX_HEAD_DIM), "QSA verify raw window")
        return window

    def commit_verify(
        self, verify_state: Qwen38TTNNQSAVerifyState, selectors, *, target: Qwen38TTNNQSAVerifyState | None = None
    ) -> None:
        """``raw_history <- window[a + 1 : a + 4]`` over ``[history | last raw rows]`` (one exact 0/1 selection
        matmul against the pass's ``selectors.history_select``, landing in the persistent history tile).

        With ``target`` the selected history lands in ``target.raw_history`` and ``verify_state`` is read only:
        the draft trace derives the MTP layer's committed history into its own state while the alignment state
        keeps its window for the pass's real commit.
        """

        self._validate_verify_state(verify_state)
        target = verify_state if target is None else target
        self._validate_verify_state(target)
        _require_shape(selectors.history_select, (1, 1, CHUNK_ROWS, RAW_WINDOW_TILE_ROWS), "QSA verify history select")
        if selectors.history_select.dtype != ttnn.bfloat16:
            raise RuntimeError(f"QSA verify history select must be BF16, got {selectors.history_select.dtype}")
        window = self._raw_window_verify(verify_state, verify_state.raw_rows)
        landed = ttnn.matmul(
            selectors.history_select,
            window,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
            optional_output_tensor=target.raw_history,
        )
        if landed is not None and _tensor_key(landed) != _tensor_key(target.raw_history):
            raise RuntimeError("QSA verify raw history select did not land in its persistent buffer")
        _deallocate(window)

    def _write_compressed_index_verify(
        self,
        state: Qwen38TTNNQSAGenericState,
        verify_state: Qwen38TTNNQSAVerifyState,
        raw_key,
        block_start_cos,
        block_start_sin,
        verify: Qwen38TTNNQSAVerifyInputs,
        constants: Qwen38TTNNQSAChunkConstants,
        *,
        rope_inplace: bool = False,
    ) -> None:
        kept = ttnn.copy(raw_key, verify_state.raw_rows)
        if kept is not None and _tensor_key(kept) != _tensor_key(verify_state.raw_rows):
            raise RuntimeError("QSA verify raw rows were not kept in place")
        # Block means of P // 4 (rows 0) and P // 4 + 1 (row 1) as one exact 0.25-select matmul over the raw
        # window (four exact power-of-two products summed in fp32, one bf16 rounding: the ring's quarter-scaled
        # sum), then the decode's norm and block-start RoPE on the whole tile and one paged write per block.
        window = self._raw_window_verify(verify_state, raw_key)
        _deallocate(raw_key)
        pooled = ttnn.matmul(
            verify.pool_select,
            window,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(window)
        _retag_tensor(pooled, reference=state.compressed_index_cache, shard_dim=None)
        _require_shape(pooled, (1, 1, CHUNK_ROWS, INDEX_HEAD_DIM), "pooled verify index keys")
        normalized = ttnn.rms_norm(
            pooled,
            epsilon=self.rms_norm_eps,
            weight=self.weights.index_k_norm,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(pooled)
        if rope_inplace:
            rotated = self._rope_inplace(normalized, block_start_cos, block_start_sin)
        else:
            rotated = apply_partial_rope_prefill(normalized, block_start_cos, block_start_sin, 1, ROPE_DIM)
            _deallocate(normalized)
        _retag_tensor(rotated, reference=state.compressed_index_cache, shard_dim=None)
        self.mesh_contract.validate_tensor(rotated, placement=TensorPlacement.REPLICATED)
        _require_shape(rotated, (1, 1, CHUNK_ROWS, INDEX_HEAD_DIM), "rotated verify index keys")
        # The blocks the pass can complete: P // 4 and P // 4 + 1, or P // 4 alone for a one-row pass.
        if (
            self._compressed_rows_write is not None
            and self._flat_tp4(state)
            and os.environ.get(VERIFY_COMPRESSED_WRITE_ENV, "1") != "0"
        ):
            result = self._compressed_rows_write(rotated, state.compressed_index_cache, verify.chunk.block_index_i32)
            if result.buffer_address() != state.compressed_index_cache.buffer_address():
                raise RuntimeError("compressed QSA verify index rows were not written in place")
            _deallocate(rotated)
            return
        one_row = ttnn.Shape((1, 1, 1, INDEX_HEAD_DIM))
        tile = ttnn.Shape((1, 1, CHUNK_ROWS, INDEX_HEAD_DIM))
        for block, block_index in enumerate(verify.chunk.block_index_i32):
            picked = ttnn.matmul(
                constants.row_selects[block],
                rotated,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                compute_kernel_config=self.compute_config,
            )
            _retag_tensor(picked, reference=rotated, shard_dim=None)
            _require_shape(picked, (1, 1, CHUNK_ROWS, INDEX_HEAD_DIM), f"picked verify compressed row {block}")
            row = ttnn.reshape(picked, one_row, tile)  # a view of picked's tile: row 0 logical
            _retag_tensor(row, reference=rotated, shard_dim=None)
            row_sharded = ttnn.to_memory_config(row, self.compressed_row_memory_config)
            _deallocate(picked)
            result = ttnn.experimental.paged_update_cache(
                state.compressed_index_cache,
                row_sharded,
                update_idxs_tensor=block_index,
                **self._paged_table_kwargs(state),
            )
            if _tensor_key(result) != _tensor_key(state.compressed_index_cache):
                raise RuntimeError("compressed QSA verify index update was not in place")
            _deallocate(row_sharded)
        _deallocate(rotated)

    def _project_merged_rows(self, full_hidden):
        """The verify rows' five K = 2560 projections as ONE stock DRAM-sharded linear at the 32-row tile on the merged
        weight: the L1 width shard whose windows (PROJECTION_FIRST_TILE) the index chain, the fused main tail and the
        gate / post-attention read."""

        return ttnn.linear(
            full_hidden,
            self.weights.projections,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=self.proj_program_config,
            compute_kernel_config=self.projection_compute_config,
        )

    def _index_verify_rows(
        self, merged, full_hidden, state, verify_state, cos, sin, verify, block_start_cos, block_start_sin
    ):
        """:meth:`_index_projection_rows` on the merged shard and :meth:`_write_compressed_index_verify` as one program
        (qsa_block.index_verify): returns the rotated index query rows."""

        rotated = self._index_verify(
            merged,
            verify_state.raw_history,
            verify_state.raw_rows,
            verify.pool_select,
            self.weights.index_q_norm,
            self.weights.index_k_norm,
            cos,
            sin,
            block_start_cos,
            block_start_sin,
            state.compressed_index_cache,
            verify.chunk.block_index_i32,
            index_q_first=PROJECTION_FIRST_TILE["index_q"],
            index_k_first=PROJECTION_FIRST_TILE["index_k"],
        )
        _retag_tensor(rotated, reference=full_hidden, shard_dim=1)
        self.mesh_contract.validate_tensor(rotated, placement=TensorPlacement.HEAD_SHARDED, shard_dim=1)
        _require_shape(rotated, (1, 1, CHUNK_ROWS, INDEX_HEAD_DIM), "rotated index query rows")
        return rotated

    def _main_tail_rows_step(
        self,
        full_hidden,
        cos,
        sin,
        state,
        verify: Qwen38TTNNQSAVerifyInputs,
        constants,
        *,
        projections=None,
        live_rows: int | None = None,
    ):
        """The three main linears on the gathered tile (or their windows of the merged shard ``projections``), then the
        fused main tail of the verify rows (ttnn/fused/qsa_rows main_tail_rows) in place of the chain: the decode
        program's norm / RoPE / head-split / query kernels on the tile's 32 rows and the KV write of rows P .. P + R - 1
        (P and R read on the core). The gate keeps the chain's head slices of qg, which are faster here than the decode
        post-attention program, unless program 5 (``qsa_rows_post_attention``) is on: then the qg shard itself is
        returned for it. Returns the sparse query ``[1,32,32,512]`` ROW_MAJOR, the gate ``[1,6,32,256]`` TILE or None,
        and the qg shard or None."""

        rows = constants.rows
        if projections is None:
            qg_ws = ttnn.linear(
                full_hidden,
                self.weights.qg,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.qg_program_config,
                compute_kernel_config=self.projection_compute_config,
            )
            k_ws = ttnn.linear(
                full_hidden,
                self.weights.k_pair_grouped,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.kv_program_config,
                compute_kernel_config=self.projection_compute_config,
            )
            v_ws = ttnn.linear(
                full_hidden,
                self.weights.v_pair_grouped,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.kv_program_config,
                compute_kernel_config=self.projection_compute_config,
            )
            firsts = {}
        else:
            qg_ws = k_ws = v_ws = projections
            firsts = {f"{name}_first": PROJECTION_FIRST_TILE[name] for name in ("qg", "k", "v")}
        sparse_query = self._main_tail_rows(
            full_hidden, cos, sin, state, verify, (qg_ws, k_ws, v_ws), live_rows=live_rows, **firsts
        )
        if projections is None:
            _deallocate(k_ws, v_ws)
        if self._post_attention_rows is not None:
            # program 5 (qsa_rows_post_attention) reads the gate straight from the qg shard after sparse_sdpa: the
            # shard travels as its own argument (never as the chain's gate), so only the verify tile can take it
            return sparse_query, None, qg_ws
        gate = self._gate_from_qg(qg_ws, rows, full_hidden, firsts.get("qg_first", 0))
        return sparse_query, gate, None

    def _main_tail_rows(self, full_hidden, cos, sin, state, verify, projections, *, live_rows=None, **firsts):
        """The main tail's program (:meth:`_main_tail_rows_step`): the KV rows written, the sparse query returned.
        ``projections``: the merged shard, or the qg, k and v shards."""

        if isinstance(projections, tuple):
            qg_ws, k_ws, v_ws = projections
        else:
            qg_ws = k_ws = v_ws = projections
            firsts = {f"{name}_first": PROJECTION_FIRST_TILE[name] for name in ("qg", "k", "v")}
        sparse_query = self._rows_fused.main_tail_rows(
            qg_ws,
            k_ws,
            v_ws,
            verify.position,
            self.weights.q_norm,
            self.weights.k_norm,
            cos,
            sin,
            state.packed_kv_cache,
            rows=verify.rows_u32,
            single_row=verify.single_row,
            eps=self.rms_norm_eps,
            **firsts,
            live_rows=live_rows,
            **self._paged_kwargs(state),
        )
        _require_shape(sparse_query, (1, 32, CHUNK_ROWS, 2 * HEAD_DIM), "fused padded sparse QSA query rows")
        _retag_tensor(sparse_query, reference=state.packed_kv_cache, shard_dim=1)
        return sparse_query

    def _gate_from_qg(self, qg_ws, rows: int, reference, qg_first: int = 0):
        """The chain's gate ``[1, 6, rows, 256]`` from the qg projection's L1 shard: head h's second 256 columns of its
        512, the interleaved copy first (as ``_linear_rows`` makes), the six slices concatenated on the head dim;
        ``reference`` carries the mesh placement the gate is retagged with (the gathered hidden or the KV cache)."""

        qg = ttnn.to_memory_config(qg_ws, ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(qg_ws)
        gate_heads = [
            ttnn.slice(
                qg,
                (0, 0, 0, qg_first * ttnn.TILE_SIZE + head * 2 * HEAD_DIM + HEAD_DIM),
                (1, 1, rows, qg_first * ttnn.TILE_SIZE + (head + 1) * 2 * HEAD_DIM),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for head in range(QUERY_HEADS_PER_DEVICE)
        ]
        _deallocate(qg)
        gate = ttnn.concat(gate_heads, dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(*gate_heads)
        _retag_tensor(gate, reference=reference, shard_dim=1)
        _require_shape(gate, (1, QUERY_HEADS_PER_DEVICE, rows, HEAD_DIM), "local QSA gate head rows")
        return gate

    def _write_packed_kv_verify(
        self,
        state: Qwen38TTNNQSAGenericState,
        key,
        value,
        verify: Qwen38TTNNQSAVerifyInputs,
    ) -> None:
        packed_tiled = ttnn.concat([value, key], dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(value, key)
        _require_shape(packed_tiled, (1, 1, CHUNK_ROWS, 2 * HEAD_DIM), "packed QSA verify KV rows")
        # The current block's resident rows, read out of the cache at P & ~31 .. + 31 (the embedding lookup of
        # the RoPE tables), keep rows below P % 32; new row j lands at row P % 32 + j (exact 0/1 select
        # matmul); the whole tile is untilized once and rewritten at P & ~31.
        read_indices = verify.kv_read_indices
        read_row = None
        if self._generic_paged(state):
            # the lookup rows are the pool rows of the logical block: arange32 + the block's physical start
            physical_start, owned_start = self._physical_block_row_start(state, verify.chunk.kv_block_start)
            read_row = ttnn.add(verify.chunk.arange32_lanes, physical_start, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            read_indices = ttnn.reshape(read_row, (1, 1, CACHE_WRITE_ROWS))
            _deallocate(*owned_start)
        looked_up = ttnn.embedding(
            read_indices,
            state.packed_kv_cache,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _deallocate(read_row)
        resident = ttnn.unsqueeze_to_4D(looked_up) if len(looked_up.shape) == 3 else looked_up
        _retag_tensor(resident, reference=state.packed_kv_cache, shard_dim=1)
        _require_shape(resident, (1, 1, CACHE_WRITE_ROWS, 2 * HEAD_DIM), "resident QSA KV block rows")
        if resident.dtype != ttnn.bfloat16 or resident.layout != ttnn.TILE_LAYOUT:
            raise RuntimeError(f"resident QSA KV block rows must be BF16 TILE, got {tensor_metadata(resident)}")
        kept = ttnn.multiply(resident, verify.stage_keep, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(resident)  # the 4D view owns the lookup's buffer (the device-token embedding's rule)
        placed = ttnn.matmul(
            verify.stage_a_select,
            packed_tiled,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _retag_tensor(placed, reference=state.packed_kv_cache, shard_dim=1)
        staged = ttnn.add(kept, placed, memory_config=ttnn.DRAM_MEMORY_CONFIG, fast_and_approximate_mode=False)
        _deallocate(kept, placed)
        _retag_tensor(staged, reference=state.packed_kv_cache, shard_dim=1)
        self._write_kv_block_verify(state, staged, verify.chunk.kv_block_start, label="current")
        # The next block: new row j lands at row P % 32 + j - 32 (an all-zero tile when the rows stay inside
        # the current block; those rows are past P + R - 1 and never named by a sparse row before they are
        # rewritten).  A one-row pass never reaches it: the write is skipped.
        if verify.single_row:
            _deallocate(packed_tiled)
            return
        placed_next = ttnn.matmul(
            verify.stage_b_select,
            packed_tiled,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(packed_tiled)
        _retag_tensor(placed_next, reference=state.packed_kv_cache, shard_dim=1)
        self._write_kv_block_verify(state, placed_next, verify.kv_block_start_next, label="next")

    def _write_kv_block_verify(
        self, state: Qwen38TTNNQSAGenericState, staging_tiled, kv_block_start, *, label: str
    ) -> None:
        _require_shape(staging_tiled, (1, 1, CACHE_WRITE_ROWS, 2 * HEAD_DIM), f"QSA verify {label} block staging")
        staging_row_major = ttnn.to_layout(staging_tiled, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(staging_tiled)
        _retag_tensor(staging_row_major, reference=state.packed_kv_cache, shard_dim=1)
        self.mesh_contract.validate_tensor(staging_row_major, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=1)
        row_start, owned_start = self._physical_block_row_start(state, kv_block_start)
        result = ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            state.packed_kv_cache,
            staging_row_major,
            self.slot_zero,
            row_start,
            0,  # layer_idx inside this one-layer cache
            1,  # num_layers
            STAGING_AXIS,
        )
        if _tensor_key(result) != _tensor_key(state.packed_kv_cache):
            raise RuntimeError(f"row-major QSA verify {label} block update was not in place")
        _deallocate(staging_row_major, *owned_start)

    def forward_verify_generic(
        self,
        hidden_rows,
        state: Qwen38TTNNQSAGenericState,
        verify_state: Qwen38TTNNQSAVerifyState,
        *,
        cos,
        sin,
        block_start_cos,
        block_start_sin,
        verify: Qwen38TTNNQSAVerifyInputs,
        constants: Qwen38TTNNQSAChunkConstants,
        live_rows: int | None = None,
        full_hidden=None,
        partial_only: bool = False,
    ):
        """The R rows P .. P + R - 1 of one verify pass on the 32-row tile at any P; same op sequence for every P.

        ``hidden_rows`` is the ``[1,1,32,640]`` tile whose rows past R are zero. ``state`` is mutated in place (KV rows
        across the current and next 32-row block, compressed blocks P // 4 and P // 4 + 1; only the current ones with
        ``verify.single_row``); ``verify_state.raw_rows`` takes this pass's raw keys and ``raw_history`` is read only
        (:meth:`commit_verify` commits it next pass). Returns the ``[1,1,32,640]`` BF16 TILE hidden-sharded rows.
        ``full_hidden`` (consumed): the gathered ``[1,1,32,2560]`` rows in the decode linears' activation shard, instead of
        ``hidden_rows``. ``partial_only``: returns the out-projection's local ``[1,1,32,2560]`` BF16 partial instead, or
        row_ccl's packed partial (not the caller's to release) when ``qsa_rows_attend`` serves.
        """

        self._validate_generic_state(state)
        self._validate_verify_state(verify_state)
        if constants.rows != CHUNK_ROWS:
            raise ValueError(
                f"QSA verify runs on the {CHUNK_ROWS}-row tile, the chunk constants have {constants.rows} rows"
            )
        self._validate_rope_rows(cos, sin, CHUNK_ROWS, "QSA verify RoPE")
        self._validate_rope_rows(block_start_cos, block_start_sin, CHUNK_ROWS, "QSA verify block-start RoPE")
        self._validate_verify_inputs(verify)
        if constants.allocated_compressed_blocks != self.allocated_compressed_blocks:
            raise ValueError(
                f"QSA chunk constants were built for {constants.allocated_compressed_blocks} blocks, "
                f"the layer has {self.allocated_compressed_blocks}"
            )

        flat_tp4 = self._flat_tp4(state)
        rows_form = self._rows_fused is not None and verify.position is not None
        # On the flat TP=4 state the pass runs on the R real rows under the selection bound (``real_rows``, ``bound``);
        # elsewhere on the first ``live_rows`` rows of the whole tile.
        real_rows = bound = None
        if flat_tp4:
            live_rows, bound = None, verify.selection_bound
            real_rows = None if verify.real_rows is None else (verify.real_rows, verify.real_rows_mask)

        if full_hidden is None:
            full_hidden = self._all_gather_hidden_rows(hidden_rows, constants, live_rows=live_rows)
        else:
            _require_shape(full_hidden, (1, 1, CHUNK_ROWS, HIDDEN_SIZE), "QSA verify gathered rows")
            self.mesh_contract.validate_tensor(full_hidden, placement=TensorPlacement.REPLICATED)
        # The verify rows are one 32-row tile: the gathered shard is every linear's input (no row tiles). The merged
        # projection serves the fused rows form (main tail and post-attention read its windows; released by the
        # post-attention program).
        merged = None
        if rows_form and self.weights.projections is not None and os.environ.get(VERIFY_MERGED_ENV, "1") != "0":
            merged = self._project_merged_rows(full_hidden)
        if (
            merged is not None
            and flat_tp4
            and self._index_verify is not None
            and os.environ.get(VERIFY_INDEX_PROGRAM_ENV, "1") != "0"
        ):
            index_query = self._index_verify_rows(
                merged, full_hidden, state, verify_state, cos, sin, verify, block_start_cos, block_start_sin
            )
        else:
            rope_inplace = (
                flat_tp4 and self._rope64_inplace is not None and os.environ.get(VERIFY_ROPE_INPLACE_ENV, "1") != "0"
            )
            index_query, raw_key = self._index_projection_rows(
                full_hidden, None, cos, sin, constants, projections=merged, rope_inplace=rope_inplace
            )
            self._write_compressed_index_verify(
                state,
                verify_state,
                raw_key,
                block_start_cos,
                block_start_sin,
                verify,
                constants,
                rope_inplace=rope_inplace,
            )
        masked_scores = self._score_blocks_chunk(
            index_query, state, verify.chunk, live_rows=live_rows, real_rows=real_rows, bound=bound
        )
        _deallocate(index_query)
        if partial_only and flat_tp4 and merged is not None and real_rows is not None:
            from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_rows_attend, row_ccl

            if qsa_rows_attend.serves(self.mesh_device, verify.rows):
                block_ids = self._top_blocks(masked_scores, bound)
                _deallocate(masked_scores)
                sparse_query = self._main_tail_rows(full_hidden, cos, sin, state, verify, merged, live_rows=live_rows)
                packed = row_ccl.packed_partial(self.mesh_device)
                qsa_rows_attend.run(
                    sparse_query,
                    block_ids,
                    verify.position,
                    state.packed_kv_cache,
                    merged,
                    PROJECTION_FIRST_TILE["qg"] + HEAD_DIM // ttnn.TILE_SIZE,
                    self.weights.out,
                    packed,
                    rows=verify.rows,
                )
                _deallocate(sparse_query, block_ids, merged, full_hidden)
                return packed
        attend_real = flat_tp4 and rows_form and os.environ.get(VERIFY_SDPA_REAL_ROWS_ENV, "1") != "0"
        attended_rows = verify.rows if attend_real else 0
        sparse_indices = self._materialize_rows_chunk(
            masked_scores,
            verify.chunk,
            constants,
            live_rows=live_rows,
            state=state,
            attended_rows=attended_rows,
            bound=bound,
        )

        if rows_form:
            sparse_query, gate, qg_ws = self._main_tail_rows_step(
                full_hidden, cos, sin, state, verify, constants, projections=merged, live_rows=live_rows
            )
            local_attention = self._sparse_value_attention_rows(
                None,
                gate,
                sparse_indices,
                state,
                constants,
                sparse_query=sparse_query,
                qg_ws=qg_ws,
                qg_first=0 if merged is None else PROJECTION_FIRST_TILE["qg"],
                skip_zero_query=flat_tp4 and os.environ.get(VERIFY_QSKIP_ENV, "1") != "0",
                valid_rows=attended_rows,
                k_helpers=int(os.environ.get(VERIFY_SDPA_HELPERS_ENV, "4")) if flat_tp4 else 0,
            )
        else:
            if verify.lean:
                raise RuntimeError("lean QSA verify inputs reached the chain KV write (derive them with lean=False)")
            query, gate, key, value = self._main_projection_rows(full_hidden, None, cos, sin, constants)
            self._write_packed_kv_verify(state, key, value, verify)
            local_attention = self._sparse_value_attention_rows(query, gate, sparse_indices, state, constants)
        _deallocate(sparse_indices)
        if partial_only:
            in_shard = local_attention.memory_config() == self.out_act_memory_config
            attention_ws = (
                local_attention if in_shard else ttnn.to_memory_config(local_attention, self.out_act_memory_config)
            )
            partial = ttnn.linear(
                attention_ws,
                self.weights.out,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.out_program_config,
                compute_kernel_config=self.projection_compute_config,
            )
            _deallocate(attention_ws, full_hidden)
            if not in_shard:
                _deallocate(local_attention)
            return partial
        row_rs_rows = verify.rows if flat_tp4 and rows_form and not verify.single_row else 0
        output = self._project_output_rows(
            local_attention, full_hidden, constants, live_rows=live_rows, valid_rows=row_rs_rows
        )
        _deallocate(full_hidden)
        return output

    # ------------------------------------------------------------------ batched lanes (B rows, one tile)
    # forward_decode_lanes is forward_decode_generic for B lanes at their own positions: the chunk path's row-batched
    # stages on the 32-row tile (row u = lane u) with the per-token one-hots replaced by the lane selection tiles.

    def allocate_lane_state(
        self, lanes: int, *, kv_scratch_rows: int = 0, pool_rows: int = 0, pools: Qwen38TTNNQSAPagedPools | None = None
    ) -> Qwen38TTNNQSALaneState:
        """Allocate the fixed-address caches, staging tiles and raw-key rings of ``lanes`` decode lanes.

        ``kv_scratch_rows`` (a multiple of 32) appends that many rows past the last lane's KV region: the MTP lanes
        verify's redirect target for an inactive lane's block writes (the plain lane body never addresses them).
        ``pool_rows`` (a multiple of 32, with no scratch rows): the PAGED plain body's page pool replaces the flat
        ``[1,1,B*C,512]`` cache.
        ``pools``: the EXTERNAL shared pools of the plain lane body (no scratch rows, no ``pool_rows``): the state's
        K/V and compressed index caches are ``pools.kv`` / ``pools.index`` (not owned, never released with the state,
        no flat index view); the staging tiles and the raw-key ring stay per lane."""

        lanes = require_lane_count(lanes, label="QSA lane count")
        if isinstance(kv_scratch_rows, bool) or type(kv_scratch_rows) is not int or kv_scratch_rows < 0:
            raise ValueError(f"QSA lane KV scratch rows must be a non-negative int, got {kv_scratch_rows!r}")
        if kv_scratch_rows % CACHE_WRITE_ROWS:
            raise ValueError(
                f"QSA lane KV scratch rows must be whole blocks of {CACHE_WRITE_ROWS}, got {kv_scratch_rows}"
            )
        if isinstance(pool_rows, bool) or type(pool_rows) is not int or pool_rows < 0 or pool_rows % CACHE_WRITE_ROWS:
            raise ValueError(f"QSA lane pool rows must be a non-negative multiple of {CACHE_WRITE_ROWS}: {pool_rows!r}")
        if pool_rows and kv_scratch_rows:
            raise ValueError("a paged QSA lane state has no KV scratch rows (page 0 is the scratch)")
        if pools is not None and (kv_scratch_rows or pool_rows):
            raise ValueError("QSA lane pools replace the state's caches: no KV scratch rows or pool rows with them")
        rows = self.allocated_compressed_blocks + ttnn.TILE_SIZE
        if pools is not None:
            self._require_pool_shapes(pools)
            kv_cache, compressed, flat = pools.kv, pools.index, None
            pool_rows = _shape(pools.kv)[2]
        else:
            kv_rows = pool_rows if pool_rows else lanes * self.allocated_context + kv_scratch_rows
            kv_cache = self._allocate_pair_grouped((1, 1, kv_rows, 2 * HEAD_DIM), layout=ttnn.ROW_MAJOR_LAYOUT)
            compressed = self._allocate_replicated_tile_zeros((lanes, 1, rows, INDEX_HEAD_DIM))
            flat = ttnn.experimental.view(compressed, (1, 1, lanes * rows, INDEX_HEAD_DIM))
            _retag_tensor(flat, reference=compressed, shard_dim=None)
        epoch = self._next_epoch
        self._next_epoch += 1
        self._live_generic_epochs.add(epoch)
        return Qwen38TTNNQSALaneState(
            layer_index=self.layer_index,
            epoch=epoch,
            lanes=lanes,
            packed_kv_cache=kv_cache,
            compressed_index_cache=compressed,
            compressed_index_cache_flat=flat,
            kv_staging=self._allocate_pair_grouped((1, lanes, CACHE_WRITE_ROWS, 2 * HEAD_DIM), layout=ttnn.TILE_LAYOUT),
            raw_key_ring=self._allocate_replicated_tile_zeros((1, lanes, CACHE_WRITE_ROWS, INDEX_HEAD_DIM)),
            kv_scratch_rows=kv_scratch_rows,
            pool_rows=pool_rows,
            pools_shared=pools is not None,
        )

    @staticmethod
    def _require_pool_shapes(pools: Qwen38TTNNQSAPagedPools) -> None:
        """The shared pools' shapes: index ``[NB, 1, page_size/4, 128]`` and K/V ``[1, 1, NB*page_size, 512]``."""

        index_shape = _shape(pools.index)
        if len(index_shape) != 4 or index_shape[1] != 1 or index_shape[3] != INDEX_HEAD_DIM:
            raise ValueError(f"QSA index pool must be [NB, 1, page_size/4, {INDEX_HEAD_DIM}], got {index_shape}")
        num_pages, page_size = index_shape[0], index_shape[2] * COMPRESS_RATIO
        if page_size % CACHE_WRITE_ROWS:
            raise ValueError(f"QSA index pool page size must be a multiple of {CACHE_WRITE_ROWS}, got {page_size}")
        if _shape(pools.kv) != (1, 1, num_pages * page_size, 2 * HEAD_DIM):
            raise ValueError(
                f"QSA K/V pool must be {(1, 1, num_pages * page_size, 2 * HEAD_DIM)} for the index pool "
                f"{index_shape}, got {_shape(pools.kv)}"
            )

    def lane_state_view(self, state: Qwen38TTNNQSALaneState, lanes: int, alias) -> Qwen38TTNNQSALaneState:
        """The first ``lanes`` lanes of a flat MTP lane state (KV scratch rows, not paged) as a width view:
        ``packed_kv_cache`` is the parent's tensor unchanged (the lane rows address it by absolute row ``u*C``; the
        scratch rows stay after the parent's last lane), the compressed cache (and its flat form), the staging tiles and
        the raw-key ring are lane-prefix aliases (``alias(tensor, *, lane_dim, per_lane=1)`` is
        ``mtp_lanes.lane_prefix_view`` with the widths bound).  The view refuses every lifecycle op."""

        self._validate_lane_state(state)
        if state.is_view or (not state.pools_shared and (state.pool_rows or state.kv_scratch_rows <= 0)):
            raise ValueError("an MTP lane width view takes the flat parent state with KV scratch rows")
        if isinstance(lanes, bool) or type(lanes) is not int or not 1 <= lanes < state.lanes:
            raise ValueError(f"an MTP lane width view takes 1 <= lanes < {state.lanes}, got {lanes!r}")
        if state.pools_shared:
            # the shared pools stay as they are (the page table addresses them); only the per-lane tensors are aliased
            view = replace(
                state,
                lanes=lanes,
                storage_lanes=state.lanes,
                compressed_index_cache_flat=None,
                kv_staging=alias(state.kv_staging, lane_dim=1),
                raw_key_ring=alias(state.raw_key_ring, lane_dim=1),
                lane_alias=True,
            )
            self._validate_lane_state(view)
            return view
        rows = self.allocated_compressed_blocks + ttnn.TILE_SIZE
        compressed = alias(state.compressed_index_cache, lane_dim=0)
        flat = ttnn.experimental.view(compressed, (1, 1, lanes * rows, INDEX_HEAD_DIM))
        _retag_tensor(flat, reference=compressed, shard_dim=None)
        view = replace(
            state,
            lanes=lanes,
            storage_lanes=state.lanes,
            compressed_index_cache=compressed,
            compressed_index_cache_flat=flat,
            kv_staging=alias(state.kv_staging, lane_dim=1),
            raw_key_ring=alias(state.raw_key_ring, lane_dim=1),
            lane_alias=True,
        )
        self._validate_lane_state(view)
        return view

    @staticmethod
    def _refuse_lane_view(state: Qwen38TTNNQSALaneState, what: str) -> None:
        if state.is_view:
            raise RuntimeError(
                f"QSA lane state {what} ({state.lanes} of {state.stored_lanes} lanes) "
                "is a bucket view; use the parent state"
            )

    @staticmethod
    def _require_lane_not_view(state: Qwen38TTNNQSALaneState, what: str) -> None:
        if state.is_view:
            raise ValueError(f"{what} does not take a bucket view")

    def release_lane_state(self, state: Qwen38TTNNQSALaneState) -> None:
        self._refuse_lane_view(state, "release_lane_state")
        self._validate_lane_state(state)
        if state.pools_shared:
            _deallocate(state.kv_staging, state.raw_key_ring)
        else:
            _deallocate(state.packed_kv_cache, state.compressed_index_cache, state.kv_staging, state.raw_key_ring)
        self._live_generic_epochs.remove(state.epoch)

    def reset_lane_state_inplace(self, state: Qwen38TTNNQSALaneState) -> None:
        """Zero every lane's staging tile and raw-key ring without changing any address (trace safe); the two
        caches need no reset (rows past P_u are never gathered, blocks at or past the complete count are masked)."""

        self._refuse_lane_view(state, "reset_lane_state_inplace")
        self._validate_lane_state(state)
        for label, tensor in (("QSA lane KV staging", state.kv_staging), ("QSA lane raw-key ring", state.raw_key_ring)):
            zeroed = ttnn.fill(tensor, 0.0, output_tensor=tensor)
            if _tensor_key(zeroed) != _tensor_key(tensor):
                raise RuntimeError(f"{label} reset was not in place")

    def reset_lane_inplace(self, state: Qwen38TTNNQSALaneState, lane: int) -> None:
        """Zero lane ``lane``'s staging tile and raw-key ring (a keep-mask multiply over the lane axis, the other
        lanes x 1.0), no address change; the caches need no reset.  Eager host upload, never traced."""

        self._refuse_lane_view(state, "reset_lane_inplace")
        self._validate_lane_state(state)
        if isinstance(lane, bool) or type(lane) is not int or not 0 <= lane < state.lanes:
            raise ValueError(f"QSA lane must be an int in [0,{state.lanes}), got {lane!r}")
        keep = torch.ones(1, state.lanes, 1, 1, dtype=torch.bfloat16)
        keep[0, lane] = 0.0
        keep_lanes = ttnn.from_torch(
            keep,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=replicate_tensor_2d_mesh_mapper(self.mesh_device),
        )
        try:
            for label, tensor in (
                ("QSA lane KV staging", state.kv_staging),
                ("QSA lane raw-key ring", state.raw_key_ring),
            ):
                # A select (not slot * keep) keeps NaN/Inf in the admitted lane's old rows out of its new state; bit-identical for finite values.
                kept = ttnn.where(keep_lanes, tensor, 0.0, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                key = _tensor_key(tensor)
                copied = ttnn.copy(kept, tensor)
                _deallocate(kept)
                if _tensor_key(tensor) != key or (copied is not None and _tensor_key(copied) != key):
                    raise RuntimeError(f"{label} lane {lane} reset was not in place")
        finally:
            _deallocate(keep_lanes)

    def _validate_lane_state(self, state: Qwen38TTNNQSALaneState) -> None:
        if state.layer_index != self.layer_index:
            raise ValueError(f"QSA lane state belongs to layer {state.layer_index}, expected {self.layer_index}")
        if state.epoch not in self._live_generic_epochs:
            raise ValueError(f"QSA lane state epoch {state.epoch} was not allocated by this module")
        require_lane_count(state.lanes, label="QSA lane state lanes", error_type=RuntimeError)
        lanes = require_lane_count(state.stored_lanes, label="QSA lane state stored lanes", error_type=RuntimeError)
        if lanes < state.lanes:
            raise RuntimeError(f"QSA lane state stores {lanes} lanes, fewer than its {state.lanes} lanes")
        if state.is_view and not state.pool_rows and state.kv_scratch_rows <= 0:
            raise ValueError("a QSA lane bucket view must be paged (pool_rows > 0)")
        # the caches' lane extent: a width view's aliases hold ``state.lanes`` lanes, a bucket view's the parent's
        cache_lanes = state.lanes if state.lane_prefix else lanes
        rows = self.allocated_compressed_blocks + ttnn.TILE_SIZE
        if state.kv_scratch_rows < 0 or state.kv_scratch_rows % CACHE_WRITE_ROWS:
            raise RuntimeError(f"QSA lane KV scratch rows must be whole blocks, got {state.kv_scratch_rows}")
        if state.pool_rows < 0 or state.pool_rows % CACHE_WRITE_ROWS or (state.pool_rows and state.kv_scratch_rows):
            raise RuntimeError(f"QSA lane pool rows must be whole blocks without scratch rows, got {state.pool_rows}")
        if state.pools_shared:
            if not state.pool_rows or state.compressed_index_cache_flat is not None:
                raise RuntimeError("a QSA lane state on shared pools is paged and has no flat index view")
            self._require_pool_shapes(Qwen38TTNNQSAPagedPools(state.packed_kv_cache, state.compressed_index_cache))
            if _shape(state.packed_kv_cache)[2] != state.pool_rows:
                raise RuntimeError(f"QSA lane pool rows {state.pool_rows} differ from the shared K/V pool")
            index_entries = (("shared index pool", state.compressed_index_cache, _shape(state.compressed_index_cache)),)
        else:
            index_entries = (
                ("compressed lane index cache", state.compressed_index_cache, (cache_lanes, 1, rows, INDEX_HEAD_DIM)),
                (
                    "flat compressed lane index cache",
                    state.compressed_index_cache_flat,
                    (1, 1, cache_lanes * rows, INDEX_HEAD_DIM),
                ),
            )
        expected = (
            (
                "packed QSA lane cache",
                state.packed_kv_cache,
                (
                    1,
                    1,
                    state.pool_rows if state.pool_rows else lanes * self.allocated_context + state.kv_scratch_rows,
                    2 * HEAD_DIM,
                ),
            ),
            *index_entries,
            ("QSA lane KV staging", state.kv_staging, (1, cache_lanes, CACHE_WRITE_ROWS, 2 * HEAD_DIM)),
            ("QSA lane raw-key ring", state.raw_key_ring, (1, cache_lanes, CACHE_WRITE_ROWS, INDEX_HEAD_DIM)),
        )
        for label, tensor, shape in expected:
            _require_shape(tensor, shape, label)
            if tensor.dtype != ttnn.bfloat16:
                raise RuntimeError(f"{label} must be BF16, got {tensor_metadata(tensor)}")
        if state.packed_kv_cache.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(f"packed QSA lane cache must be ROW_MAJOR, got {tensor_metadata(state.packed_kv_cache)}")
        for label, tensor, _ in expected[1:]:
            if tensor.layout != ttnn.TILE_LAYOUT:
                raise RuntimeError(f"{label} must be TILE, got {tensor_metadata(tensor)}")
        for tensor in (state.packed_kv_cache, state.kv_staging):
            self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=1)
        for tensor in (state.compressed_index_cache, state.compressed_index_cache_flat, state.raw_key_ring):
            if tensor is not None:
                self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)

    def _validate_fused_lane_inputs(self, inputs, lanes: int) -> None:
        """The five position inputs the fused lane body reads (a full :class:`Qwen38TTNNQSALaneInputs` carries them
        too; a :class:`Qwen38TTNNQSAFusedLaneInputs` carries them alone)."""

        blocks = self.allocated_compressed_blocks
        u32 = ttnn.uint32
        if isinstance(inputs, Qwen38TTNNQSALaneInputs):
            self._validate_lane_inputs(inputs, lanes)
            return
        if not isinstance(inputs, Qwen38TTNNQSAFusedLaneInputs):
            raise TypeError("the fused QSA lane body takes Qwen38TTNNQSALaneInputs or Qwen38TTNNQSAFusedLaneInputs")
        for name, tensor, shape, dtype, layout in (
            ("kv_block_start", inputs.kv_block_start, POSITION_INDEX_ROW_SHAPE, u32, ttnn.ROW_MAJOR_LAYOUT),
            ("kv_row_hit", inputs.kv_row_hit, (1, lanes, MAX_LANES, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT),
            (
                "indexer_neg_mask",
                inputs.indexer_neg_mask,
                (1, 1, MAX_LANES, blocks),
                ttnn.bfloat16,
                ttnn.ROW_MAJOR_LAYOUT,
            ),
            (
                "row_keep_bits",
                inputs.row_keep_bits,
                (1, 1, MAX_LANES, SPARSE_INDEX_CAPACITY),
                u32,
                ttnn.ROW_MAJOR_LAYOUT,
            ),
            ("row_fill", inputs.row_fill, (1, 1, MAX_LANES, SPARSE_INDEX_CAPACITY), u32, ttnn.ROW_MAJOR_LAYOUT),
        ):
            _require_shape(tensor, shape, f"QSA fused lane input {name}")
            if tensor.dtype != dtype or tensor.layout != layout:
                raise RuntimeError(
                    f"QSA fused lane input {name} must be {dtype} {layout} {list(shape)}, got {tensor_metadata(tensor)}"
                )

    def _validate_lane_inputs(self, inputs: Qwen38TTNNQSALaneInputs, lanes: int) -> None:
        if not isinstance(inputs, Qwen38TTNNQSALaneInputs):
            raise TypeError("the QSA lane chain takes Qwen38TTNNQSALaneInputs (the selection tiles and scalars)")
        blocks = self.allocated_compressed_blocks
        u32 = ttnn.uint32
        expected = (
            ("kv_row_start_row", inputs.kv_row_start_row, POSITION_INDEX_ROW_SHAPE, u32, ttnn.ROW_MAJOR_LAYOUT),
            *(
                (f"kv_row_start_lanes[{lane}]", scalar, (1, 1, 1, 1), u32, ttnn.ROW_MAJOR_LAYOUT)
                for lane, scalar in enumerate(inputs.kv_row_start_lanes)
            ),
            ("block_index_i32", inputs.block_index_i32, (lanes,), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
            ("kv_hit_tiles", inputs.kv_hit_tiles, (1, lanes, MAX_LANES, MAX_LANES), ttnn.bfloat16, ttnn.TILE_LAYOUT),
            ("kv_keep_col", inputs.kv_keep_col, (1, lanes, MAX_LANES, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT),
            (
                "ring_hit_tiles",
                inputs.ring_hit_tiles,
                (1, lanes, MAX_LANES, MAX_LANES),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
            ),
            ("ring_keep_col", inputs.ring_keep_col, (1, lanes, MAX_LANES, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT),
            (
                "indexer_neg_mask",
                inputs.indexer_neg_mask,
                (1, 1, MAX_LANES, blocks),
                ttnn.bfloat16,
                ttnn.ROW_MAJOR_LAYOUT,
            ),
            (
                "row_keep_bits",
                inputs.row_keep_bits,
                (1, 1, MAX_LANES, SPARSE_INDEX_CAPACITY),
                u32,
                ttnn.ROW_MAJOR_LAYOUT,
            ),
            ("row_fill", inputs.row_fill, (1, 1, MAX_LANES, SPARSE_INDEX_CAPACITY), u32, ttnn.ROW_MAJOR_LAYOUT),
            ("kv_block_start", inputs.kv_block_start, POSITION_INDEX_ROW_SHAPE, u32, ttnn.ROW_MAJOR_LAYOUT),
            ("kv_row_hit", inputs.kv_row_hit, (1, lanes, MAX_LANES, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT),
        )
        if len(inputs.kv_row_start_lanes) != lanes:
            raise ValueError(f"QSA lane inputs carry {len(inputs.kv_row_start_lanes)} slab rows, expected {lanes}")
        for name, tensor, shape, dtype, layout in expected:
            _require_shape(tensor, shape, f"QSA lane input {name}")
            if tensor.dtype != dtype or tensor.layout != layout:
                raise RuntimeError(
                    f"QSA lane input {name} must be {dtype} {layout} {list(shape)}, got {tensor_metadata(tensor)}"
                )

    @staticmethod
    def _lane_index_paged(state: Qwen38TTNNQSALaneState, lane_constants: Qwen38TTNNQSALaneConstants) -> bool:
        """True when the lane state holds the shared Index pool (the index ops then go through the lane page table)."""

        if not state.pools_shared:
            return False
        if lane_constants.paging is None or lane_constants.page_table is None:
            raise ValueError("a QSA lane state on shared pools needs paged lane constants")
        return True

    def _lane_update_page_table(self, state: Qwen38TTNNQSALaneState, lane_constants, count: int):
        """``(table, owned)`` for the lane index ``paged_update_cache``: ``None`` on the per-lane cache, else the
        ``[count, max_blocks]`` int32 ROW_MAJOR table whose row u is lane u's (the op wants one table row per user of
        its ``[1, count, rows, 128]`` input).  The reshape of the ``[1,1,32,max_blocks]`` lane table is a view, so only
        the slice below 32 rows is a new tensor (``owned``); the caller releases that one and never the view."""

        if not self._lane_index_paged(state, lane_constants):
            return None, None
        full = lane_constants.page_table
        width = int(full.shape[3])
        if count == MAX_LANES:
            sliced, owned = full, None
        else:
            sliced = owned = ttnn.slice(full, (0, 0, 0, 0), (1, 1, count, width), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return ttnn.reshape(sliced, ttnn.Shape((count, width))), owned

    def _lane_wide_page_table(self, lane_constants, count: int):
        """``(table, owned)`` for the wide ``indexer_score_dsa``: its logical k is ``users * paged_user_rows``, so the
        table holds only the first ``count`` lanes' rows.  At the full row count the lane table itself comes back
        (``owned`` is ``None``); below it the slice is a new tensor (``owned``) that the caller releases."""

        full = lane_constants.page_table
        if count == int(full.shape[2]):
            return full, None
        width = int(full.shape[3])
        owned = ttnn.slice(full, (0, 0, 0, 0), (1, 1, count, width), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return owned, owned

    def _lane_index_tail_kwargs(self, state: Qwen38TTNNQSALaneState, lane_constants) -> dict:
        """The ``index_tail`` page keywords of the lane decode (empty on the per-lane index cache): row u of the
        lane table is lane u's."""

        if not self._lane_index_paged(state, lane_constants):
            return {}
        return {"page_table": lane_constants.page_table, "page_size": lane_constants.paging.page_size}

    def _lane_indexer_kwargs(self, state: Qwen38TTNNQSALaneState, lane_constants, *, count: int, wide: bool) -> dict:
        """The ``indexer_score_dsa`` page keywords over the shared Index pool (empty on the per-lane cache).  The
        logical k of the wide form is the flat view's ``[1, 1, users * (blocks + 32), 128]`` (the table's rows are the
        users; the wide callers pass the first ``count`` rows through ``_lane_wide_page_table``) and ``kv_len``
        bounds it to the first ``count`` users; the per-lane form takes ``cache_batch_idx`` from its caller.  The blocks
        per user are the lane constants' context (a context-width set scores at most its own width)."""

        if not self._lane_index_paged(state, lane_constants):
            return {}
        rows = lane_constants.allocated_context // COMPRESS_RATIO + ttnn.TILE_SIZE
        kwargs = {
            "page_table": lane_constants.page_table,
            "paged_block_rows": lane_constants.paging.page_size // COMPRESS_RATIO,
            "paged_user_rows": rows,
            "paged_wide": wide,
        }
        if wide:
            kwargs["kv_len"] = count * rows
        return kwargs

    def _write_compressed_index_lanes(
        self,
        state: Qwen38TTNNQSALaneState,
        raw_key,
        block_start_cos,
        block_start_sin,
        lanes: Qwen38TTNNQSALaneInputs,
        lane_constants: Qwen38TTNNQSALaneConstants,
    ) -> None:
        self._require_lane_not_view(state, "the composed QSA lane index write")
        count = state.lanes
        # Ring slot P_u % 4 of lane u <- its raw key row: the selection matmul places row u of the raw-key tile at
        # row P_u % 4 of lane u's ring tile (one nonzero term per element, fp32 accumulation), the keep column
        # zeroes that slot first.
        placed = ttnn.matmul(
            lanes.ring_hit_tiles,
            raw_key,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(raw_key)
        _require_shape(placed, (1, count, CACHE_WRITE_ROWS, INDEX_HEAD_DIM), "placed lane raw index keys")
        kept = ttnn.multiply(state.raw_key_ring, lanes.ring_keep_col, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ring = ttnn.add(kept, placed, output_tensor=state.raw_key_ring, fast_and_approximate_mode=False)
        if _tensor_key(ring) != _tensor_key(state.raw_key_ring):
            raise RuntimeError("raw QSA lane index key ring update was not in place")
        _deallocate(kept, placed)

        # Each lane's tile reduces as the 1-row ring (rows 4-31 exactly zero, the 1/4-scaled sum over 32 rows), then
        # the B pooled rows become one 32-row tile (rows past B zero) for the row norm and block-start RoPE.
        pooled = ttnn.sum(
            state.raw_key_ring,
            dim=2,
            keepdim=True,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
            scalar=1.0 / COMPRESS_RATIO,
        )
        _require_shape(pooled, (1, count, 1, INDEX_HEAD_DIM), "pooled lane raw index keys")
        pooled_row_major = ttnn.to_layout(pooled, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(pooled)
        pooled_rows = ttnn.experimental.view(pooled_row_major, (1, 1, count, INDEX_HEAD_DIM))  # same pages
        padded_rows = (
            pooled_rows
            if count == MAX_LANES
            else ttnn.pad(
                pooled_rows,
                [(0, 0), (0, 0), (0, MAX_LANES - count), (0, 0)],
                0.0,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        )
        pooled_tile = ttnn.to_layout(padded_rows, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(pooled_row_major, None if padded_rows is pooled_rows else padded_rows)
        _retag_tensor(pooled_tile, reference=state.compressed_index_cache, shard_dim=None)
        _require_shape(pooled_tile, (1, 1, MAX_LANES, INDEX_HEAD_DIM), "pooled lane index key rows")
        normalized = ttnn.rms_norm(
            pooled_tile,
            epsilon=self.rms_norm_eps,
            weight=self.weights.index_k_norm,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(pooled_tile)
        rotated = apply_partial_rope_prefill(normalized, block_start_cos, block_start_sin, 1, ROPE_DIM)
        _deallocate(normalized)
        _retag_tensor(rotated, reference=state.compressed_index_cache, shard_dim=None)
        self.mesh_contract.validate_tensor(rotated, placement=TensorPlacement.REPLICATED)
        _require_shape(rotated, (1, 1, MAX_LANES, INDEX_HEAD_DIM), "rotated lane index key rows")

        # Rows to users: lane u's row is user u's one-head input, one user per core, all users in one write.
        rotated_row_major = ttnn.to_layout(rotated, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(rotated)
        lane_rows = (
            rotated_row_major
            if count == MAX_LANES
            else ttnn.slice(
                rotated_row_major, (0, 0, 0, 0), (1, 1, count, INDEX_HEAD_DIM), memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
        )
        users = ttnn.experimental.view(lane_rows, (1, count, 1, INDEX_HEAD_DIM))  # same pages
        users_tiled = ttnn.to_layout(users, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(rotated_row_major, None if lane_rows is rotated_row_major else lane_rows)
        _require_shape(users_tiled, (1, count, 1, INDEX_HEAD_DIM), "compressed lane rows as users")
        users_sharded = ttnn.to_memory_config(users_tiled, lane_constants.compressed_rows_memory_config)
        _deallocate(users_tiled)
        table, owned_table = self._lane_update_page_table(state, lane_constants, count)
        result = ttnn.experimental.paged_update_cache(
            state.compressed_index_cache,
            users_sharded,
            update_idxs_tensor=lanes.block_index_i32,
            **({} if table is None else {"page_table": table}),
        )
        if _tensor_key(result) != _tensor_key(state.compressed_index_cache):
            raise RuntimeError("compressed QSA lane index update was not in place")
        _deallocate(users_sharded, owned_table)

    def _score_blocks_lanes(
        self,
        index_query,
        state: Qwen38TTNNQSALaneState,
        lanes: Qwen38TTNNQSALaneInputs,
        lane_constants: Qwen38TTNNQSALaneConstants,
    ):
        self._require_lane_not_view(state, "the composed QSA lane block score")
        count, blocks = state.lanes, self.allocated_compressed_blocks
        rows = blocks + ttnn.TILE_SIZE
        # Row u of the 32-row query tile is scored against lane u's blocks only: the wide form scores the flat
        # view once (its window is the last user's never-written tile, so every column is visible) and slices
        # lane u's column range; the per-lane form scores user u's slots per call.  Lane u's row is then row u
        # of the lane-local [32, blocks] score rows the chunk stages take (rows past B zero).
        lane_rows = []
        if lane_constants.indexer_form == "wide":
            page_kwargs = self._lane_indexer_kwargs(state, lane_constants, count=count, wide=True)
            owned_wide_table = None
            if page_kwargs:
                page_kwargs["page_table"], owned_wide_table = self._lane_wide_page_table(lane_constants, count)
            local_scores = ttnn.experimental.indexer_score_dsa(
                index_query,
                state.compressed_index_cache if state.pools_shared else state.compressed_index_cache_flat,
                self.index_gate,
                chunk_start_idx=count * rows - ttnn.TILE_SIZE,
                compute_kernel_config=self.indexer_compute_config,
                seq_shard_axes=[STAGING_AXIS],
                **page_kwargs,
                **_idx_kc_kwargs(),
                **_idx_rowwrite_kwargs(1, rows),  # lane u reads row u of its own columns only
            )
            _deallocate(owned_wide_table)
            for lane in range(count):
                lane_rows.append(
                    ttnn.slice(
                        local_scores,
                        (0, 0, lane, lane * rows),
                        (1, 1, lane + 1, lane * rows + blocks),
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                )
            _deallocate(local_scores)
        else:
            for lane in range(count):
                local_scores = ttnn.experimental.indexer_score_dsa(
                    index_query,
                    state.compressed_index_cache,
                    self.index_gate,
                    chunk_start_idx=self.indexer_chunk_start,
                    cache_batch_idx=lane,
                    compute_kernel_config=self.indexer_compute_config,
                    seq_shard_axes=[STAGING_AXIS],
                    **self._lane_indexer_kwargs(state, lane_constants, count=count, wide=False),
                    **_idx_kc_kwargs(),
                )
                lane_rows.append(
                    ttnn.slice(
                        local_scores, (0, 0, lane, 0), (1, 1, lane + 1, blocks), memory_config=ttnn.DRAM_MEMORY_CONFIG
                    )
                )
                _deallocate(local_scores)
        stacked = lane_rows[0] if count == 1 else ttnn.concat(lane_rows, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if count > 1:
            _deallocate(*lane_rows)
        score_rows = (
            stacked
            if count == MAX_LANES
            else ttnn.pad(
                stacked, [(0, 0), (0, 0), (0, MAX_LANES - count), (0, 0)], 0.0, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
        )
        if score_rows is not stacked:
            _deallocate(stacked)
        self.mesh_contract.mark_local_partial(
            score_rows,
            replicated_reference=state.compressed_index_cache,
            expected_shape=(1, 1, MAX_LANES, blocks),
        )
        scores = ttnn.all_reduce(
            score_rows,
            cluster_axis=TP_AXIS,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=self.collective_topology,
        )
        _deallocate(score_rows)
        self.mesh_contract.validate_tensor(scores, placement=TensorPlacement.REPLICATED)
        masked = ttnn.add(
            scores,
            lanes.indexer_neg_mask,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            fast_and_approximate_mode=False,
        )
        _deallocate(scores)
        _require_shape(masked, (1, 1, MAX_LANES, blocks), "masked QSA lane block scores")
        if masked.dtype != ttnn.bfloat16 or masked.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(f"masked QSA lane block scores must be BF16 ROW_MAJOR, got {tensor_metadata(masked)}")
        return masked

    def _materialize_rows_lanes(
        self,
        masked_scores,
        lanes: Qwen38TTNNQSALaneInputs,
        constants: Qwen38TTNNQSAChunkConstants,
        lane_constants: Qwen38TTNNQSALaneConstants,
        *,
        block_ids=None,
    ):
        # The chunk's row materialization with lane u's KV offset folded into its block-offset row: the expanded
        # ids and the tail ids (lanes.row_fill) address lane u's region of the flat cache; the sentinels are
        # untouched (the offset rows are added before the keep mask and the OR).  ``block_ids`` (the distributed
        # verify top-k's result) replaces the top-k of ``masked_scores``.
        if block_ids is None:
            block_ids = qsa_topk_block_ids(masked_scores, k=BLOCK_TOPK)
            _deallocate(masked_scores)
        _require_shape(block_ids, (1, 1, MAX_LANES, BLOCK_TOPK), "top-k QSA lane block IDs")
        if block_ids.dtype != ttnn.uint32 or block_ids.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(
                f"topk_large_indices must return UINT32 ROW_MAJOR block IDs, got {tensor_metadata(block_ids)}"
            )
        starts = ttnn.bitwise_left_shift(block_ids, 2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(block_ids)
        repeated = ttnn.repeat_interleave(starts, repeats=COMPRESS_RATIO, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(starts)
        expanded = ttnn.add(repeated, lane_constants.block_offsets_lanes, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(repeated)
        _require_shape(expanded, (1, 1, MAX_LANES, TOKEN_BUDGET), "expanded QSA lane block indices")
        template = ttnn.concat([expanded, constants.sentinel_pad_rows], dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(expanded)
        kept = ttnn.bitwise_and(template, lanes.row_keep_bits, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(template)
        sparse_indices = ttnn.bitwise_or(kept, lanes.row_fill, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(kept)
        _require_shape(sparse_indices, (1, 1, MAX_LANES, SPARSE_INDEX_CAPACITY), "QSA lane sparse indices")
        if sparse_indices.dtype != ttnn.uint32 or sparse_indices.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(f"sparse QSA indices must be UINT32 ROW_MAJOR, got {tensor_metadata(sparse_indices)}")
        # PAGED: lane-local ids -> pool rows (sentinels kept).  The lane constants' table has lane u's ids in row u; the
        # lane verify constants carry the per-row table (row r = lane_of(r)'s), the draft (one row per lane) the lanes'.
        page_table = getattr(lane_constants, "row_page_table", None)
        if page_table is None:
            page_table = getattr(lane_constants, "page_table", None)
        page_size = getattr(lane_constants, "page_size", 0)
        if page_table is not None:
            from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_block

            local = sparse_indices
            sparse_indices = qsa_block.paged_rows_composed(local, page_table, page_size)
            _deallocate(local)
            _require_shape(sparse_indices, (1, 1, MAX_LANES, SPARSE_INDEX_CAPACITY), "paged QSA lane sparse indices")
        self.mesh_contract.validate_tensor(sparse_indices, placement=TensorPlacement.REPLICATED)
        return sparse_indices

    def _write_packed_kv_lanes(
        self,
        state: Qwen38TTNNQSALaneState,
        key,
        value,
        lanes: Qwen38TTNNQSALaneInputs,
        lane_constants: Qwen38TTNNQSALaneConstants | None = None,
    ) -> None:
        count = state.lanes
        packed_rows = ttnn.concat([value, key], dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(value, key)
        _require_shape(packed_rows, (1, 1, MAX_LANES, 2 * HEAD_DIM), "packed QSA lane KV rows")
        # Staging row P_u % 32 of lane u <- its packed row (the selection matmul and the keep column, in place on
        # the TILE staging), then one untilize of every lane's tile feeds the per-lane ROW_MAJOR slab writes at
        # row u*C + (P_u & ~31), read on device from the lane's metadata scalar.
        placed = ttnn.matmul(
            lanes.kv_hit_tiles,
            packed_rows,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(packed_rows)
        _require_shape(placed, (1, count, CACHE_WRITE_ROWS, 2 * HEAD_DIM), "placed packed QSA lane KV")
        kept = ttnn.multiply(state.kv_staging, lanes.kv_keep_col, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        staged = ttnn.add(kept, placed, output_tensor=state.kv_staging, fast_and_approximate_mode=False)
        if _tensor_key(staged) != _tensor_key(state.kv_staging):
            raise RuntimeError("QSA lane KV staging update was not in place")
        _deallocate(kept, placed)
        paged = lane_constants is not None and lane_constants.page_table is not None
        self._write_kv_slabs_lanes(
            state,
            state.kv_staging,
            lanes.kv_row_start_lanes,
            label="filled QSA lane KV staging",
            **(
                {
                    "page_table": lane_constants.page_table,
                    "page_size": lane_constants.page_size,
                    "block_start": lanes.kv_block_start,
                }
                if paged
                else {}
            ),
        )

    def _write_kv_slabs_lanes(
        self,
        state: Qwen38TTNNQSALaneState,
        staging_tiled,
        row_starts,
        *,
        label: str,
        page_table=None,
        page_size: int = 0,
        block_start=None,
    ) -> None:
        """One untilize of every lane's ``[1,B,32,512]`` staging tile, then lane u's slab written at its flat-cache
        row ``row_starts[u]`` (read on device from the lane's metadata scalar); the staging is left to the caller.
        PAGED (``page_table`` int32 ``[1,1,32,max_blocks]`` and ``page_size``): the cache is the page pool and the
        start rows are the page lookups of ``block_start`` (uint32 ``[1,1,1,>=B]``, lane u's ``P & ~31``), composed on
        device (``qsa_block.paged_lane_row_starts_composed``); ``row_starts`` is then unused."""

        count = state.lanes
        owned_starts = ()
        if page_table is not None:
            from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_block

            owned_starts = qsa_block.paged_lane_row_starts_composed(block_start, page_table, page_size, count)
            row_starts = owned_starts
        slabs = ttnn.to_layout(staging_tiled, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _retag_tensor(slabs, reference=state.packed_kv_cache, shard_dim=1)
        _require_shape(slabs, (1, count, CACHE_WRITE_ROWS, 2 * HEAD_DIM), label)
        for lane in range(count):
            slab = (
                slabs
                if count == 1
                else ttnn.slice(
                    slabs,
                    (0, lane, 0, 0),
                    (1, lane + 1, CACHE_WRITE_ROWS, 2 * HEAD_DIM),
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            )
            _retag_tensor(slab, reference=state.packed_kv_cache, shard_dim=1)
            self.mesh_contract.validate_tensor(slab, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=1)
            result = ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                state.packed_kv_cache,
                slab,
                self.slot_zero,
                row_starts[lane],
                0,  # layer_idx inside this one-layer cache
                1,  # num_layers
                STAGING_AXIS,
            )
            if _tensor_key(result) != _tensor_key(state.packed_kv_cache):
                raise RuntimeError("row-major QSA lane KV update was not in place")
            if slab is not slabs:
                _deallocate(slab)
        _deallocate(slabs)
        _deallocate(*owned_starts)

    def forward_decode_lanes(
        self,
        hidden_rows,
        state: Qwen38TTNNQSALaneState,
        *,
        cos,
        sin,
        block_start_cos,
        block_start_sin,
        lanes: Qwen38TTNNQSALaneInputs,
        constants: Qwen38TTNNQSAChunkConstants,
        lane_constants: Qwen38TTNNQSALaneConstants,
    ):
        """Decode one token per lane at the lanes' own positions; same op sequence for every position row.

        ``hidden_rows`` is the ``[1,1,32,640]`` hidden-sharded tile with row u = lane u; ``state`` is mutated in place
        and keeps its addresses; ``lanes`` holds the per-step tensors of :func:`derive_qsa_lane_inputs`. Returns the
        ``[1,1,32,640]`` BF16 TILE output rows; the input is left for the caller to release.
        """

        self._validate_lane_state(state)
        self._validate_rope_rows(cos, sin, CHUNK_ROWS, "QSA lane RoPE")
        self._validate_rope_rows(block_start_cos, block_start_sin, CHUNK_ROWS, "QSA lane block-start RoPE")
        self._validate_lane_inputs(lanes, state.lanes)
        if constants.rows != CHUNK_ROWS:
            raise ValueError(
                f"QSA lanes run on the {CHUNK_ROWS}-row tile, the chunk constants have {constants.rows} rows"
            )
        if constants.allocated_compressed_blocks != self.allocated_compressed_blocks:
            raise ValueError(
                f"QSA chunk constants were built for {constants.allocated_compressed_blocks} blocks, "
                f"the layer has {self.allocated_compressed_blocks}"
            )
        if lane_constants.lanes != state.lanes or lane_constants.allocated_context != self.allocated_context:
            raise ValueError(
                f"QSA lane constants were built for {lane_constants.lanes} lanes at {lane_constants.allocated_context} "
                f"tokens, the state has {state.lanes} lanes at {self.allocated_context}"
            )

        full_hidden = self._all_gather_hidden_rows(hidden_rows, constants)
        index_query, raw_key = self._index_projection_rows(full_hidden, None, cos, sin, constants)
        self._write_compressed_index_lanes(state, raw_key, block_start_cos, block_start_sin, lanes, lane_constants)
        masked_scores = self._score_blocks_lanes(index_query, state, lanes, lane_constants)
        _deallocate(index_query)
        sparse_indices = self._materialize_rows_lanes(masked_scores, lanes, constants, lane_constants)

        query, gate, key, value = self._main_projection_rows(full_hidden, None, cos, sin, constants)
        self._write_packed_kv_lanes(state, key, value, lanes, lane_constants)
        local_attention = self._sparse_value_attention_rows(query, gate, sparse_indices, state, constants)
        _deallocate(sparse_indices)
        output = self._project_output_rows(local_attention, full_hidden, constants)
        _deallocate(full_hidden)
        return output

    # ------------------------------------------------------------------ lane verify (B lanes x R rows, one tile)

    def allocate_lane_verify_state(self, lanes: int) -> Qwen38TTNNQSALaneVerifyState:
        lanes = require_lane_count(lanes, label="QSA lane verify lanes")
        epoch = self._next_epoch
        self._next_epoch += 1
        self._live_generic_epochs.add(epoch)
        return Qwen38TTNNQSALaneVerifyState(
            layer_index=self.layer_index,
            epoch=epoch,
            lanes=lanes,
            raw_history=self._allocate_replicated_tile_zeros((1, lanes, CACHE_WRITE_ROWS, INDEX_HEAD_DIM)),
            raw_rows=self._allocate_replicated_tile_zeros((1, 1, lanes * CACHE_WRITE_ROWS, INDEX_HEAD_DIM)),
        )

    def lane_verify_state_view(
        self, state: Qwen38TTNNQSALaneVerifyState, lanes: int, alias
    ) -> Qwen38TTNNQSALaneVerifyState:
        """The first ``lanes`` lanes of a lane verify state as lane-prefix aliases (``raw_history`` ``[1,W,32,128]``,
        ``raw_rows`` ``[1,1,W*32,128]``) of the same buffers; ``alias(tensor, *, lane_dim, per_lane=1)`` is
        ``mtp_lanes.lane_prefix_view`` with the widths bound.  The epoch is the parent's (live while the parent is)."""

        self._validate_lane_verify_state(state)
        if state.lane_alias:
            raise ValueError("a QSA lane verify width view cannot be viewed again")
        if isinstance(lanes, bool) or type(lanes) is not int or not 1 <= lanes < state.lanes:
            raise ValueError(f"a QSA lane verify width view takes 1 <= lanes < {state.lanes}, got {lanes!r}")
        view = replace(
            state,
            lanes=lanes,
            raw_history=alias(state.raw_history, lane_dim=1),
            raw_rows=alias(state.raw_rows, lane_dim=2, per_lane=CACHE_WRITE_ROWS),
            lane_alias=True,
        )
        self._validate_lane_verify_state(view)
        return view

    def release_lane_verify_state(self, state: Qwen38TTNNQSALaneVerifyState) -> None:
        self._validate_lane_verify_state(state)
        if state.lane_alias:
            raise RuntimeError(
                "a QSA lane verify state width view aliases the parent's buffers (a deallocate frees the parent); "
                "release the parent state"
            )
        _deallocate(state.raw_history, state.raw_rows)
        self._live_generic_epochs.remove(state.epoch)

    def _validate_lane_verify_state(self, state: Qwen38TTNNQSALaneVerifyState) -> int:
        if state.layer_index != self.layer_index:
            raise ValueError(f"QSA lane verify state belongs to layer {state.layer_index}, expected {self.layer_index}")
        if state.epoch not in self._live_generic_epochs:
            raise ValueError(f"QSA lane verify state epoch {state.epoch} was not allocated by this module")
        lanes = require_lane_count(state.lanes, label="QSA lane verify lanes", error_type=RuntimeError)
        for label, tensor, shape in (
            ("QSA lane raw history", state.raw_history, (1, lanes, CACHE_WRITE_ROWS, INDEX_HEAD_DIM)),
            ("QSA lane raw rows", state.raw_rows, (1, 1, lanes * CACHE_WRITE_ROWS, INDEX_HEAD_DIM)),
        ):
            _require_shape(tensor, shape, label)
            if tensor.dtype != ttnn.bfloat16 or tensor.layout != ttnn.TILE_LAYOUT:
                raise RuntimeError(f"{label} must be BF16 TILE, got {tensor_metadata(tensor)}")
            self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)
        if _tensor_key(state.raw_history) == _tensor_key(state.raw_rows):
            raise RuntimeError("QSA lane raw history and raw rows must be distinct buffers")
        return lanes

    def _raw_window_lanes(self, verify_state: Qwen38TTNNQSALaneVerifyState):
        """``[raw_history_u | raw_rows_u]`` per lane, ``[1,B,64,128]``: the raw rows viewed ``[1,B,32,128]`` (whole
        tiles, the same pages) beside the history tiles."""

        rows = ttnn.experimental.view(verify_state.raw_rows, (1, verify_state.lanes, CACHE_WRITE_ROWS, INDEX_HEAD_DIM))
        _retag_tensor(rows, reference=verify_state.raw_rows, shard_dim=None)
        window = ttnn.concat([verify_state.raw_history, rows], dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _retag_tensor(window, reference=verify_state.raw_rows, shard_dim=None)
        _require_shape(window, (1, verify_state.lanes, RAW_WINDOW_TILE_ROWS, INDEX_HEAD_DIM), "QSA lane raw window")
        return window

    def commit_verify_lanes(
        self,
        verify_state: Qwen38TTNNQSALaneVerifyState,
        selectors,
        *,
        target: Qwen38TTNNQSALaneVerifyState | None = None,
    ) -> None:
        """``raw_history_u <- window_u[c_u : c_u + 3]`` for every lane: one equal-batch exact 0/1 selection matmul
        against the pass's per-lane ``history_select`` (the KEEP row copies an inactive lane's history unchanged). With
        ``target`` the histories land in ``target.raw_history`` and ``verify_state`` is read only (as in
        :meth:`commit_verify`)."""

        lanes = self._validate_lane_verify_state(verify_state)
        target = verify_state if target is None else target
        if self._validate_lane_verify_state(target) != lanes:
            raise ValueError("QSA lane commit target must hold the same lane count")
        _require_shape(
            selectors.history_select, (1, lanes, CHUNK_ROWS, RAW_WINDOW_TILE_ROWS), "QSA lane history select"
        )
        if selectors.history_select.dtype != ttnn.bfloat16:
            raise RuntimeError(f"QSA lane history select must be BF16, got {selectors.history_select.dtype}")
        window = self._raw_window_lanes(verify_state)
        landed = ttnn.matmul(
            selectors.history_select,
            window,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
            optional_output_tensor=target.raw_history,
        )
        if landed is not None and _tensor_key(landed) != _tensor_key(target.raw_history):
            raise RuntimeError("QSA lane raw history select did not land in its persistent buffer")
        _deallocate(window)

    def _write_compressed_index_lanes_verify(
        self,
        state: Qwen38TTNNQSALaneState,
        verify_state: Qwen38TTNNQSALaneVerifyState,
        raw_key,
        block_start_cos,
        block_start_sin,
        inputs: Qwen38TTNNQSALaneVerifyInputs,
        lane_constants: Qwen38TTNNQSALaneConstants,
        lane_verify: Qwen38TTNNQSALaneVerifyConstants,
    ) -> None:
        """The lane-major raw keys into every lane's raw rows (the expand select: exact row copies), the two block
        means of every lane pooled over its raw window (one 0.25-select matmul per lane, equal batch) and gathered
        into ONE 32-row tile (row ``2u + i`` = lane u's block i) before the norm and the block-start RoPE whose cos /
        sin rows are lanes ``2u + i``; then, per block, every lane's row picked into user u's row 0 and written by one
        ``paged_update_cache`` at the lanes' block indices.  An inactive lane's pooled rows are junk landing in blocks
        at or past ``P_u // 4`` that its own indexer mask hides until its next real pass rewrites them."""

        count = state.lanes
        dram = ttnn.DRAM_MEMORY_CONFIG
        landed = ttnn.matmul(
            lane_verify.expand_select,
            raw_key,
            memory_config=dram,
            compute_kernel_config=self.compute_config,
            optional_output_tensor=verify_state.raw_rows,
        )
        if landed is not None and _tensor_key(landed) != _tensor_key(verify_state.raw_rows):
            raise RuntimeError("QSA lane verify raw rows were not landed in place")
        _deallocate(raw_key)
        window = self._raw_window_lanes(verify_state)
        pooled_lanes = ttnn.matmul(
            inputs.pool_select, window, memory_config=dram, compute_kernel_config=self.compute_config
        )
        _deallocate(window)
        _require_shape(pooled_lanes, (1, count, CHUNK_ROWS, INDEX_HEAD_DIM), "pooled QSA lane verify index keys")
        pooled_flat = ttnn.experimental.view(pooled_lanes, (1, 1, count * CHUNK_ROWS, INDEX_HEAD_DIM))
        _retag_tensor(pooled_flat, reference=pooled_lanes, shard_dim=None)
        pooled = ttnn.matmul(
            lane_verify.pick_pooled, pooled_flat, memory_config=dram, compute_kernel_config=self.compute_config
        )
        _deallocate(pooled_lanes)
        _retag_tensor(pooled, reference=state.compressed_index_cache, shard_dim=None)
        _require_shape(pooled, (1, 1, CHUNK_ROWS, INDEX_HEAD_DIM), "pooled QSA lane verify index tile")
        normalized = ttnn.rms_norm(
            pooled,
            epsilon=self.rms_norm_eps,
            weight=self.weights.index_k_norm,
            memory_config=dram,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(pooled)
        rotated = apply_partial_rope_prefill(normalized, block_start_cos, block_start_sin, 1, ROPE_DIM)
        _deallocate(normalized)
        _retag_tensor(rotated, reference=state.compressed_index_cache, shard_dim=None)
        self.mesh_contract.validate_tensor(rotated, placement=TensorPlacement.REPLICATED)
        _require_shape(rotated, (1, 1, CHUNK_ROWS, INDEX_HEAD_DIM), "rotated QSA lane verify index keys")
        table, owned_table = self._lane_update_page_table(state, lane_constants, count)
        table_kwargs = {} if table is None else {"page_table": table}
        for block, block_index in enumerate(inputs.block_index_i32):
            picked = ttnn.matmul(
                lane_verify.pick_users[block], rotated, memory_config=dram, compute_kernel_config=self.compute_config
            )
            _retag_tensor(picked, reference=rotated, shard_dim=None)
            _require_shape(picked, (1, count, CHUNK_ROWS, INDEX_HEAD_DIM), f"picked QSA lane verify users {block}")
            users = ttnn.reshape(
                picked, ttnn.Shape((1, count, 1, INDEX_HEAD_DIM)), ttnn.Shape(tuple(picked.padded_shape))
            )  # row 0 of every lane's tile: the same pages
            users.update_tensor_topology(picked.tensor_topology())
            users_sharded = ttnn.to_memory_config(users, lane_constants.compressed_rows_memory_config)
            _deallocate(picked)
            result = ttnn.experimental.paged_update_cache(
                state.compressed_index_cache, users_sharded, update_idxs_tensor=block_index, **table_kwargs
            )
            if _tensor_key(result) != _tensor_key(state.compressed_index_cache):
                raise RuntimeError("compressed QSA lane verify index update was not in place")
            _deallocate(users_sharded)
        _deallocate(rotated, owned_table)

    def _local_scores_lanes_verify(
        self,
        index_query,
        state: Qwen38TTNNQSALaneState,
        lane_verify: Qwen38TTNNQSALaneVerifyConstants,
        lane_constants: Qwen38TTNNQSALaneConstants | None = None,
    ):
        """The wide indexer once over the lane-major query tile and the flat compressed cache (on shared pools: the
        Index pool through the lane page table, the table's users bounded to the first ``count``), row r windowed to
        lane_of(r)'s columns (the fused row windows, or the chain's slices): the per-device partial scores.
        The width is the lane verify constants' context: a context-width set scores only the blocks below it.
        """

        count, blocks = state.lanes, lane_verify.allocated_context // COMPRESS_RATIO
        rows = blocks + ttnn.TILE_SIZE
        if state.pools_shared:
            page_kwargs = self._lane_indexer_kwargs(state, lane_constants, count=count, wide=True)
            page_kwargs["page_table"], owned_wide_table = self._lane_wide_page_table(lane_constants, count)
            cache = state.compressed_index_cache
        else:
            page_kwargs = {}
            owned_wide_table = None
            cache = state.compressed_index_cache_flat
        local_scores = ttnn.experimental.indexer_score_dsa(
            index_query,
            cache,
            self.index_gate,
            chunk_start_idx=count * rows - ttnn.TILE_SIZE,
            compute_kernel_config=self.indexer_compute_config,
            seq_shard_axes=[STAGING_AXIS],
            **page_kwargs,
            **_idx_kc_kwargs(),
            # lane u's R verify rows are rows u*R ... u*R+R-1 (lane_of_row r = r // R); the pad rows (>= count*R) are
            # never read
            **_idx_rowwrite_kwargs(lane_verify.rows, rows),
        )
        _deallocate(owned_wide_table)
        score_rows = self._lane_score_rows_of(local_scores, lane_verify.lanes_of_rows, count, rows, blocks)
        _deallocate(local_scores)
        _require_shape(score_rows, (1, 1, CHUNK_ROWS, blocks), "local QSA lane verify block scores")
        self.mesh_contract.mark_local_partial(
            score_rows, replicated_reference=state.compressed_index_cache, expected_shape=(1, 1, CHUNK_ROWS, blocks)
        )
        return score_rows

    def _score_blocks_lanes_verify(
        self,
        index_query,
        state: Qwen38TTNNQSALaneState,
        inputs: Qwen38TTNNQSALaneVerifyInputs,
        lane_verify: Qwen38TTNNQSALaneVerifyConstants,
        lane_constants: Qwen38TTNNQSALaneConstants | None = None,
    ):
        """The local scores, their all-reduce and the per-row mask."""

        blocks = lane_verify.allocated_context // COMPRESS_RATIO
        score_rows = self._local_scores_lanes_verify(index_query, state, lane_verify, lane_constants)
        scores = ttnn.all_reduce(
            score_rows,
            cluster_axis=TP_AXIS,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=self.collective_topology,
        )
        _deallocate(score_rows)
        self.mesh_contract.validate_tensor(scores, placement=TensorPlacement.REPLICATED)
        masked = ttnn.add(
            scores, inputs.indexer_neg_mask, memory_config=ttnn.DRAM_MEMORY_CONFIG, fast_and_approximate_mode=False
        )
        _deallocate(scores)
        _require_shape(masked, (1, 1, CHUNK_ROWS, blocks), "masked QSA lane verify block scores")
        if masked.dtype != ttnn.bfloat16 or masked.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(
                f"masked QSA lane verify block scores must be BF16 ROW_MAJOR, got {tensor_metadata(masked)}"
            )
        return masked

    def _block_ids_lanes_verify_distributed(self, score_rows, inputs: Qwen38TTNNQSALaneVerifyInputs, width: int):
        """Block ids [1,1,32,BLOCK_TOPK] of the lane verify from the per-device partial scores, without the full-row
        all-reduce: mask, reduce-scatter the columns, top-k each device's slice, all-gather the candidates and take a
        second top-k.  Tolerance: scores are summed in the reduce-scatter's hop order (BF16) instead of the
        composite's fp32 device-order sum, as qsa_scores_rs_ag; the candidate order is device-major, so ties may
        order differently from the segmented top-k."""

        dram = ttnn.DRAM_MEMORY_CONFIG
        # masked before the sum on every device: a hidden block is -2^100 per device, visible blocks gain exactly 0.0
        masked_local = ttnn.add(score_rows, inputs.indexer_rs_mask, memory_config=dram, fast_and_approximate_mode=False)
        _deallocate(score_rows)
        tiled = ttnn.to_layout(masked_local, ttnn.TILE_LAYOUT, memory_config=dram)
        _deallocate(masked_local)
        summed = ttnn.reduce_scatter(
            tiled, dim=3, cluster_axis=TP_AXIS, memory_config=dram, topology=self.collective_topology
        )
        _deallocate(tiled)
        local = ttnn.to_layout(summed, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
        _deallocate(summed)
        _require_shape(local, (1, 1, CHUNK_ROWS, width), "QSA lane verify score column slice")
        local_ids = ttnn.experimental.topk_large_indices(local, k=BLOCK_TOPK)  # slice-local ids
        local_values = ttnn.gather(local, 3, local_ids, memory_config=dram)
        _deallocate(local)
        cand_values = ttnn.all_gather(local_values, dim=3, cluster_axis=TP_AXIS, memory_config=dram)
        _deallocate(local_values)
        cand_ids = ttnn.all_gather(local_ids, dim=3, cluster_axis=TP_AXIS, memory_config=dram)
        _deallocate(local_ids)
        # stage 2 as in qsa_topk_block_ids: candidate position -> slice-local id -> global id (slice index * width)
        picked = ttnn.experimental.topk_large_indices(cand_values, k=BLOCK_TOPK)
        _deallocate(cand_values)
        local_of_picked = ttnn.gather(cand_ids, 3, picked, memory_config=dram)
        _deallocate(cand_ids)
        seg_base = ttnn.bitwise_left_shift(
            ttnn.bitwise_right_shift(picked, LOCAL_SEGMENT_LOG2, memory_config=dram),
            width.bit_length() - 1,
            memory_config=dram,
        )
        _deallocate(picked)
        ids = ttnn.bitwise_or(local_of_picked, seg_base, memory_config=dram)
        _deallocate(local_of_picked, seg_base)
        return ids

    def _write_packed_kv_lanes_verify(
        self, state: Qwen38TTNNQSALaneState, key, value, inputs: Qwen38TTNNQSALaneVerifyInputs
    ) -> None:
        """Every lane's current block: its resident rows read out of the flat cache at the lane's (redirected) rows,
        the rows below ``P_u % 32`` kept, the lane's new rows placed by the staging select (an A-batched matmul
        against the lane-major packed tile), untilized once and written per lane; then every lane's next block."""

        count = state.lanes
        dram = ttnn.DRAM_MEMORY_CONFIG
        packed_tiled = ttnn.concat([value, key], dim=3, memory_config=dram)
        _deallocate(value, key)
        _require_shape(packed_tiled, (1, 1, CHUNK_ROWS, 2 * HEAD_DIM), "packed QSA lane verify KV rows")
        looked_up = ttnn.embedding(
            inputs.kv_read_indices,
            state.packed_kv_cache,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=dram,
        )
        resident = ttnn.unsqueeze_to_4D(looked_up) if len(looked_up.shape) == 3 else looked_up
        _retag_tensor(resident, reference=state.packed_kv_cache, shard_dim=1)
        _require_shape(resident, (1, 1, count * CACHE_WRITE_ROWS, 2 * HEAD_DIM), "resident QSA lane KV block rows")
        blocks = ttnn.experimental.view(resident, (1, count, CACHE_WRITE_ROWS, 2 * HEAD_DIM))
        _retag_tensor(blocks, reference=state.packed_kv_cache, shard_dim=1)
        kept = ttnn.multiply(blocks, inputs.stage_keep, memory_config=dram)
        _deallocate(resident)  # the 4D owner of the lookup's buffer (the lane view shares it)
        placed = ttnn.matmul(
            inputs.stage_a_select, packed_tiled, memory_config=dram, compute_kernel_config=self.compute_config
        )
        _retag_tensor(placed, reference=state.packed_kv_cache, shard_dim=1)
        staged = ttnn.add(kept, placed, memory_config=dram, fast_and_approximate_mode=False)
        _deallocate(kept, placed)
        _retag_tensor(staged, reference=state.packed_kv_cache, shard_dim=1)
        self._write_kv_slabs_lanes(state, staged, inputs.kv_row_start_lanes, label="QSA lane verify current blocks")
        _deallocate(staged)
        if inputs.single_row:  # one row per lane: it never reaches the next block (the B=1 draft rows' rule)
            _deallocate(packed_tiled)
            return
        placed_next = ttnn.matmul(
            inputs.stage_b_select, packed_tiled, memory_config=dram, compute_kernel_config=self.compute_config
        )
        _deallocate(packed_tiled)
        _retag_tensor(placed_next, reference=state.packed_kv_cache, shard_dim=1)
        self._write_kv_slabs_lanes(
            state, placed_next, inputs.kv_row_start_next_lanes, label="QSA lane verify next blocks"
        )
        _deallocate(placed_next)

    def forward_verify_lanes(
        self,
        hidden_rows,
        state: Qwen38TTNNQSALaneState,
        verify_state: Qwen38TTNNQSALaneVerifyState,
        *,
        cos,
        sin,
        block_start_cos,
        block_start_sin,
        inputs: Qwen38TTNNQSALaneVerifyInputs,
        constants: Qwen38TTNNQSAChunkConstants,
        lane_constants: Qwen38TTNNQSALaneConstants,
        lane_verify: Qwen38TTNNQSALaneVerifyConstants,
        projected=None,
        project=None,
    ):
        """The R rows ``P_u .. P_u + R - 1`` of every lane in one lane-major 32-row tile; same op sequence for every
        position row.

        ``projected``: the rows' merged projection (consumed; ``hidden_rows`` is then not read), ``project`` =
        ``(gdn_rows_solve.LaneResources, packed, prediction or None)``: the out-projection's local partial goes to ``packed`` (``gr_span``'s
        pages), which is returned. Both only where :meth:`lane_rows_fused` serves.

        ``state`` is mutated in place (an inactive lane's KV writes land in the scratch rows);
        ``verify_state.raw_rows`` takes the pass's raw keys per lane and ``raw_history`` is read only
        (:meth:`commit_verify_lanes` commits it). Returns the ``[1,1,32,640]`` BF16 TILE hidden-sharded rows.
        """

        self._validate_lane_state(state)
        lanes = self._validate_lane_verify_state(verify_state)
        self._validate_rope_rows(cos, sin, CHUNK_ROWS, "QSA lane verify RoPE")
        self._validate_rope_rows(block_start_cos, block_start_sin, CHUNK_ROWS, "QSA lane verify block-start RoPE")
        if state.lanes != lanes or lane_constants.lanes != lanes or lane_verify.lanes != lanes:
            raise ValueError(
                f"QSA lane verify: state {state.lanes}, verify state {lanes}, lane constants {lane_constants.lanes} "
                f"and lane verify constants {lane_verify.lanes} lanes must agree"
            )
        if state.pools_shared:
            # the pools have no scratch rows: inactive lanes write block 0 through the zero rows of the tables
            if not lane_verify.paged or lane_verify.row_page_table is None:
                raise ValueError("a QSA lane state on shared pools needs paged lane verify constants")
            self._lane_index_paged(state, lane_constants)
            if inputs.lanes != lanes:
                raise ValueError(f"QSA lane verify inputs are for {inputs.lanes} lanes, the state has {lanes}")
        elif lane_verify.paged:
            raise ValueError("paged QSA lane verify constants need a lane state on shared pools")
        elif inputs.lanes != lanes or state.kv_scratch_rows < 2 * CACHE_WRITE_ROWS:
            raise ValueError(
                f"QSA lane verify inputs are for {inputs.lanes} lanes and the flat cache has {state.kv_scratch_rows} "
                f"scratch rows; the redirect needs {2 * CACHE_WRITE_ROWS}"
            )
        self._lane_verify_context(state, constants, lane_constants, lane_verify)
        if self._lanes_rows_admit(state, inputs, lane_verify):
            return self._forward_verify_lanes_rows(
                hidden_rows,
                state,
                verify_state,
                cos,
                sin,
                block_start_cos,
                block_start_sin,
                inputs,
                constants,
                lane_constants,
                lane_verify,
                projected=projected,
                project=project,
            )
        if projected is not None or project is not None:
            raise RuntimeError("the QSA lane verify's partial form needs the fused lane programs")

        full_hidden = self._all_gather_hidden_rows(hidden_rows, constants)
        index_query, raw_key = self._index_projection_rows(full_hidden, None, cos, sin, constants)
        self._write_compressed_index_lanes_verify(
            state, verify_state, raw_key, block_start_cos, block_start_sin, inputs, lane_constants, lane_verify
        )
        width = _verify_dtopk_width(lane_verify.allocated_context // COMPRESS_RATIO, TP_SIZE)
        if width and inputs.indexer_rs_mask is not None:
            score_rows = self._local_scores_lanes_verify(index_query, state, lane_verify, lane_constants)
            _deallocate(index_query)
            block_ids = self._block_ids_lanes_verify_distributed(score_rows, inputs, width)
            sparse_indices = self._materialize_rows_lanes(None, inputs, constants, lane_verify, block_ids=block_ids)
        else:
            masked_scores = self._score_blocks_lanes_verify(index_query, state, inputs, lane_verify, lane_constants)
            _deallocate(index_query)
            sparse_indices = self._materialize_rows_lanes(masked_scores, inputs, constants, lane_verify)

        query, gate, key, value = self._main_projection_rows(full_hidden, None, cos, sin, constants)
        self._write_packed_kv_lanes_verify(state, key, value, inputs)
        local_attention = self._sparse_value_attention_rows(query, gate, sparse_indices, state, constants)
        _deallocate(sparse_indices)
        output = self._project_output_rows(local_attention, full_hidden, constants)
        _deallocate(full_hidden)
        return output

    def _lanes_rows_admit(self, state, inputs, lane_verify) -> bool:
        return inputs.position_row is not None and self.lane_rows_fused(state, lane_verify)

    def lane_rows_fused(self, state, lane_verify) -> bool:
        """Whether the lane verify runs the fused lane programs (ttnn/fused/qsa_lanes): four devices, the flat caches,
        the merged projection and the verify form's fused rows."""

        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_lanes

        return (
            TP_SIZE == 4
            and not state.pools_shared
            and self._rows_fused is not None
            and self.weights.projections is not None
            and os.environ.get(LANES_ROWS_ENV, "1") != "0"
            and qsa_lanes.admits(
                lane_verify.lanes, lane_verify.rows, lane_verify.allocated_context // COMPRESS_RATIO, self.mesh_device
            )
        )

    def _forward_verify_lanes_rows(
        self,
        hidden_rows,
        state: Qwen38TTNNQSALaneState,
        verify_state: Qwen38TTNNQSALaneVerifyState,
        cos,
        sin,
        block_start_cos,
        block_start_sin,
        inputs: Qwen38TTNNQSALaneVerifyInputs,
        constants: Qwen38TTNNQSAChunkConstants,
        lane_constants: Qwen38TTNNQSALaneConstants,
        lane_verify: Qwen38TTNNQSALaneVerifyConstants,
        *,
        projected=None,
        project=None,
    ):
        """:meth:`forward_verify_lanes` on the merged projection and the fused lane programs."""

        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import lane_ccl, row_linear

        lanes, rows = lane_verify.lanes, lane_verify.rows
        live = lanes * rows if lane_ccl.serves(self.mesh_device, lanes * rows) else None
        if (projected is not None or project is not None) and live is None:
            raise RuntimeError("the QSA lane verify's partial form needs the lane collectives")
        full_hidden, merged = None, projected
        if merged is None and live is None:
            full_hidden = self._all_gather_hidden_rows(hidden_rows, constants)
            merged = self._project_merged_rows(full_hidden)
        elif merged is None:
            full_hidden = lane_ccl.gather(hidden_rows, live, ttnn.L1_MEMORY_CONFIG)
            self.mesh_contract.validate_tensor(full_hidden, placement=TensorPlacement.REPLICATED)
            fidelity = self.projection_compute_config.math_fidelity
            merged = row_linear.linear(full_hidden, self.weights.projections, live, fidelity=fidelity)
        local_attention = self._attend_lanes_rows(
            merged,
            state.packed_kv_cache,
            state.compressed_index_cache_flat,
            verify_state,
            (cos, sin, block_start_cos, block_start_sin),
            inputs.position_row,
            inputs.active_row,
            lanes=lanes,
            rows=rows,
            blocks=lane_verify.allocated_context // COMPRESS_RATIO,
            memory_config=self.out_act_memory_config if live is None else ttnn.L1_MEMORY_CONFIG,
            project=project,
        )
        if project is not None:
            _deallocate(full_hidden)
            return local_attention
        _retag_tensor(local_attention, reference=state.packed_kv_cache, shard_dim=3)
        if live is None:
            output = self._project_output_rows(local_attention, full_hidden, constants)
        else:
            output = self._project_lane_output(local_attention, full_hidden, live)
        _deallocate(full_hidden)
        return output

    def _attend_lanes_rows(
        self,
        merged,
        kv_cache,
        index_cache,
        verify_state,
        rope: tuple,
        position_row,
        active_row,
        *,
        lanes: int,
        rows: int,
        blocks: int,
        memory_config=None,
        project=None,
    ):
        """The fused lane programs from the rows' merged projection (consumed) to their gated attention, or with
        ``project`` to its out-projection's partial. ``rope``: the rows' cosines and sines, then the pooled blocks'."""

        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_lanes

        lane_blocks = blocks + ttnn.TILE_SIZE
        index_query, sparse_query = qsa_lanes.tails(
            (
                merged,
                verify_state.raw_history,
                verify_state.raw_rows,
                self.weights.index_q_norm,
                self.weights.index_k_norm,
                *rope,
                index_cache,
                position_row,
                active_row,
            ),
            dict(
                lanes=lanes,
                rows=rows,
                lane_blocks=lane_blocks,
                index_q_first=PROJECTION_FIRST_TILE["index_q"],
                index_k_first=PROJECTION_FIRST_TILE["index_k"],
            ),
            (
                merged,
                position_row,
                active_row,
                self.weights.q_norm,
                self.weights.k_norm,
                *rope[:2],
                kv_cache,
            ),
            dict(
                lanes=lanes,
                rows=rows,
                lane_rows=self.allocated_context,
                qg_first=PROJECTION_FIRST_TILE["qg"],
                k_first=PROJECTION_FIRST_TILE["k"],
                v_first=PROJECTION_FIRST_TILE["v"],
            ),
        )
        _retag_tensor(index_query, reference=kv_cache, shard_dim=1)
        _retag_tensor(sparse_query, reference=kv_cache, shard_dim=1)
        unions = qsa_lanes.select_blocks(
            index_query,
            index_cache,
            position_row,
            lanes=lanes,
            rows=rows,
            blocks=blocks,
            lane_blocks=lane_blocks,
            cluster_axis=TP_AXIS,
        )
        _deallocate(index_query)
        local_attention = qsa_lanes.attend(
            sparse_query,
            merged,
            unions,
            kv_cache,
            lanes=lanes,
            rows=rows,
            lane_rows=self.allocated_context,
            qg_first=PROJECTION_FIRST_TILE["qg"],
            memory_config=memory_config,
            project=None if project is None else (project[0], self.weights.out, *project[1:]),
        )
        _deallocate(sparse_query, merged, unions)
        return local_attention

    def rows_lanes_serve(self, state: Qwen38TTNNQSAGenericState, rows: int) -> bool:
        """Whether one user's ``rows`` rows run :meth:`forward_rows_partial`."""

        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_lanes

        return (
            self._flat_tp4(state)
            and self._rows_fused is not None
            and self.weights.projections is not None
            and qsa_lanes.admits(1, rows, self.allocated_compressed_blocks, self.mesh_device)
        )

    def forward_rows_partial(
        self,
        projected,
        state: Qwen38TTNNQSAGenericState,
        verify_state: Qwen38TTNNQSAVerifyState,
        rope,
        position_row,
        active_row,
        *,
        rows: int,
        project: tuple,
    ):
        """:meth:`forward_verify_generic`'s rows as one user of the fused lane programs: from their merged projection
        (consumed) to the out-projection's packed partial (``project``: :meth:`forward_verify_lanes`'). ``position_row`` /
        ``active_row``: uint32 rows whose first lane is P and 1."""

        self._validate_generic_state(state)
        self._validate_verify_state(verify_state)
        return self._attend_lanes_rows(
            projected,
            state.packed_kv_cache,
            state.compressed_index_cache,
            verify_state,
            (rope.cos, rope.sin, rope.block_start_cos, rope.block_start_sin),
            position_row,
            active_row,
            lanes=1,
            rows=rows,
            blocks=self.allocated_compressed_blocks,
            project=project,
        )

    def _project_lane_output(self, attention, full_hidden, rows: int):
        """:meth:`_project_output_rows` of the lanes' ``rows`` rows (L1 interleaved, consumed) on ``fused.row_linear``, then
        ``fused.lane_ccl``'s reduce-scatter: summed in fp32, rounded once; the tile's rows from 16 on are not written.
        """

        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import lane_ccl, row_linear

        fidelity = self.projection_compute_config.math_fidelity
        partial = row_linear.linear(attention, self.weights.out, rows, fidelity=fidelity)
        _deallocate(attention)
        self.mesh_contract.mark_local_partial(
            partial, replicated_reference=full_hidden, expected_shape=(1, 1, CHUNK_ROWS, HIDDEN_SIZE)
        )
        output = lane_ccl.reduce_scatter(partial, rows)
        _deallocate(partial)
        self.mesh_contract.mark_collective_shard(
            output,
            replicated_reference=full_hidden,
            shard_dim=3,
            expected_local_shape=(1, 1, CHUNK_ROWS, HIDDEN_SIZE // TP_SIZE),
        )
        self.mesh_contract.validate_tensor(output, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        return output

    def _lane_verify_context(self, state, constants, lane_constants, lane_verify) -> int:
        """The context a lane verify scores: the three constants' one context, the layer's own or, on shared pools, a
        narrower whole number of ``LANE_CONTEXT_STEP`` (a context-width set: the lane tables stay the full-width ones,
        so only the scored blocks shrink)."""

        if constants.rows != CHUNK_ROWS:
            raise ValueError("QSA lane verify runs on 32-row chunk constants")
        context = constants.allocated_compressed_blocks * COMPRESS_RATIO
        if lane_constants.allocated_context != context or lane_verify.allocated_context != context:
            raise ValueError(
                f"QSA lane verify constants disagree on the context: chunk {context}, lane "
                f"{lane_constants.allocated_context}, lane verify {lane_verify.allocated_context}"
            )
        if context == self.allocated_context:
            return context
        if not state.pools_shared or context > self.allocated_context or context % LANE_CONTEXT_STEP:
            raise ValueError(
                f"a QSA lane verify context of {context} needs shared pools and a multiple of {LANE_CONTEXT_STEP} "
                f"within the layer's {self.allocated_context}"
            )
        return context

    # ------------------------------------------------------------------ fused lane body (the six programs at B rows)
    # _forward_decode_lanes_fused is _forward_decode_generic_fused over B lanes: the same six ttnn/fused/qsa_block
    # programs with rows = lanes, on the lane tile viewed as its B valid rows (same pages), so every kept kernel runs
    # the 1-row body's configuration. Bound to forward_decode_lanes at construction when all six programs are on.

    def _validate_lane_call(
        self, state, cos, sin, block_start_cos, block_start_sin, lanes, constants, lane_constants
    ) -> int:
        """The lane body's argument checks (:meth:`forward_decode_lanes`'s, shared with the fused form)."""

        self._validate_lane_state(state)
        self._validate_rope_rows(cos, sin, CHUNK_ROWS, "QSA lane RoPE")
        self._validate_rope_rows(block_start_cos, block_start_sin, CHUNK_ROWS, "QSA lane block-start RoPE")
        self._validate_fused_lane_inputs(lanes, state.lanes)
        if constants.rows != CHUNK_ROWS:
            raise ValueError(
                f"QSA lanes run on the {CHUNK_ROWS}-row tile, the chunk constants have {constants.rows} rows"
            )
        if constants.allocated_compressed_blocks != self.allocated_compressed_blocks:
            raise ValueError(
                f"QSA chunk constants were built for {constants.allocated_compressed_blocks} blocks, "
                f"the layer has {self.allocated_compressed_blocks}"
            )
        if lane_constants.lanes != state.lanes or lane_constants.allocated_context != self.allocated_context:
            raise ValueError(
                f"QSA lane constants were built for {lane_constants.lanes} lanes at {lane_constants.allocated_context} "
                f"tokens, the state has {state.lanes} lanes at {self.allocated_context}"
            )
        return state.lanes

    @staticmethod
    def _lane_rows_view(tensor, rows: int):
        """``tensor`` [1, n, 32, W] (one padded row tile per dim-1 index) as the logical rows ``[1, n, rows, W]`` of
        the same tile: a metadata view (same buffer, same pages; never released on its own -- the buffer's owner
        releases it), the distributed topology copied over.  ``rows == 32`` returns the tensor itself."""

        shape = _shape(tensor)
        if shape[2] == rows:
            return tensor
        view = ttnn.reshape(
            tensor, ttnn.Shape((shape[0], shape[1], rows, shape[3])), ttnn.Shape(tuple(tensor.padded_shape))
        )
        view.update_tensor_topology(tensor.tensor_topology())
        return view

    def _all_gather_hidden_lanes_fused(self, hidden_lanes, rows: int):
        """:meth:`_all_gather_hidden` on the B-row view of the lane tile: the gathered rows land in the eight-core
        activation shard the index and main linears read (one tile, the 1-row body's own gather)."""

        _require_shape(hidden_lanes, (1, 1, rows, HIDDEN_SIZE // TP_SIZE), "QSA lane hidden rows")
        self.mesh_contract.validate_tensor(hidden_lanes, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        full_hidden = ttnn.all_gather(
            hidden_lanes,
            dim=3,
            cluster_axis=TP_AXIS,
            memory_config=self.hidden_act_memory_config,
        )
        _require_shape(full_hidden, (1, 1, rows, HIDDEN_SIZE), "QSA lane hidden all-gather")
        self.mesh_contract.validate_tensor(full_hidden, placement=TensorPlacement.REPLICATED)
        return full_hidden

    def _score_blocks_lanes_fused(
        self,
        index_query,
        state: Qwen38TTNNQSALaneState,
        lanes: Qwen38TTNNQSALaneInputs,
        lane_constants: Qwen38TTNNQSALaneConstants,
    ):
        """:meth:`_score_blocks_lanes` up to the lane rows (the wide indexer on the flat cache with the lane windows
        taken by ``_lane_score_rows_of``, qsa_block's program here, in place of the chain's B slices and concat; or one
        indexer call per lane), then the 1-row fused form's collective split: the all-gather of the B local rows
        (device d's rows at d * B) and the fused merge (ttnn/fused/qsa_block.score_merge: moreh_sum's device order,
        then the lane inputs' mask rows, read per lane)."""

        count, blocks = state.lanes, self.allocated_compressed_blocks
        rows = blocks + ttnn.TILE_SIZE
        tile_shape = ttnn.Shape((1, INDEX_QUERY_HEADS_PER_DEVICE, ttnn.TILE_SIZE, INDEX_HEAD_DIM))
        query_tile = ttnn.reshape(index_query, tile_shape, tile_shape)
        _retag_tensor(query_tile, reference=index_query, shard_dim=1)
        lane_rows = []
        if lane_constants.indexer_form == "wide":
            # A bucket view scores the first ``count`` users of the parent's flat cache: kv_len bounds the keys.
            if state.pools_shared:
                # The pool's logical k is the table's users (the first ``count`` rows); kv_len bounds it as well.
                view_kwargs = self._lane_indexer_kwargs(state, lane_constants, count=count, wide=True)
                view_kwargs["page_table"], owned_wide_table = self._lane_wide_page_table(lane_constants, count)
                cache = state.compressed_index_cache
            else:
                owned_wide_table = None
                view_kwargs = {"kv_len": count * rows} if state.is_view and not state.lane_prefix else {}
                cache = state.compressed_index_cache_flat
            # the per-lane lengths the lanes' top-k reads (lane u: kv_block_start[u]); lane u's keys start at row
            # u * rows, so the op skips key work units past each lane's (kv_block_start >> 5) + 1 tiles
            view_kwargs["valid_length_tensor"] = lanes.kv_block_start
            view_kwargs["valid_length_lane_rows"] = rows
            # lane u reads row u of its own columns only (lane_score_rows); the lane stride is the same ``rows`` the
            # length bound uses
            view_kwargs.update(_idx_rowwrite_kwargs(1, rows))
            local_scores = ttnn.experimental.indexer_score_dsa(
                query_tile,
                cache,
                self.index_gate,
                chunk_start_idx=count * rows - ttnn.TILE_SIZE,
                compute_kernel_config=self.indexer_compute_config,
                seq_shard_axes=[STAGING_AXIS],
                **view_kwargs,
                **_idx_kc_kwargs(),
            )
            _deallocate(owned_wide_table)
            lane_rows.append(self._lane_score_rows_of(local_scores, tuple(range(count)), count, rows, blocks))
            _deallocate(local_scores)
        else:
            self._require_lane_not_view(state, "the per-lane QSA indexer")
            for lane in range(count):
                local_scores = ttnn.experimental.indexer_score_dsa(
                    query_tile,
                    state.compressed_index_cache,
                    self.index_gate,
                    chunk_start_idx=self.indexer_chunk_start,
                    cache_batch_idx=lane,
                    compute_kernel_config=self.indexer_compute_config,
                    seq_shard_axes=[STAGING_AXIS],
                    **self._lane_indexer_kwargs(state, lane_constants, count=count, wide=False),
                    **_idx_kc_kwargs(),
                )
                lane_rows.append(
                    ttnn.slice(
                        local_scores, (0, 0, lane, 0), (1, 1, lane + 1, blocks), memory_config=ttnn.DRAM_MEMORY_CONFIG
                    )
                )
                _deallocate(local_scores)
        score_rows = (
            lane_rows[0]
            if len(lane_rows) == 1
            else ttnn.concat(lane_rows, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        )
        if len(lane_rows) > 1:
            _deallocate(*lane_rows)
        _require_shape(score_rows, (1, 1, count, blocks), "local QSA lane block scores")
        self.mesh_contract.mark_local_partial(
            score_rows,
            replicated_reference=state.compressed_index_cache,
            expected_shape=(1, 1, count, blocks),
        )
        # the rows as 2 KB pages, as the one-row path gathers them (ttnn.all_gather refuses a 65,536-byte page);
        # device d's row r page c lands at gathered page (d * count + r) * pages + c
        pages = blocks // SCORE_GATHER_PAGE
        paged = ttnn.reshape(score_rows, (1, 1, count * pages, SCORE_GATHER_PAGE))
        _deallocate(score_rows)
        gathered = ttnn.all_gather(
            paged,
            dim=2,
            cluster_axis=TP_AXIS,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _deallocate(paged)
        _require_shape(
            gathered, (1, 1, TP_SIZE * count * pages, SCORE_GATHER_PAGE), "gathered QSA lane block score pages"
        )
        masked = self._score_merge_fused(gathered, lanes.indexer_neg_mask)
        _deallocate(gathered)
        _retag_tensor(masked, reference=state.compressed_index_cache, shard_dim=None)
        self.mesh_contract.validate_tensor(masked, placement=TensorPlacement.REPLICATED)
        _require_shape(masked, (1, 1, count, blocks), "masked QSA lane block scores")
        return masked

    def _forward_decode_lanes_fused(
        self,
        hidden_rows,
        state: Qwen38TTNNQSALaneState,
        *,
        cos,
        sin,
        block_start_cos,
        block_start_sin,
        lanes,
        constants: Qwen38TTNNQSAChunkConstants,
        lane_constants: Qwen38TTNNQSALaneConstants,
    ):
        """:meth:`forward_decode_lanes` with the six ttnn/fused/qsa_block programs at B rows in place of the lane
        chain's 32-row glue; bound at construction when all six are on. Same contract; rows past the lane count are
        exact zeros. ``lanes`` is a full :class:`Qwen38TTNNQSALaneInputs` or a :class:`Qwen38TTNNQSAFusedLaneInputs`."""

        count = self._validate_lane_call(
            state, cos, sin, block_start_cos, block_start_sin, lanes, constants, lane_constants
        )
        hidden_lanes = self._lane_rows_view(hidden_rows, count)
        cos_lanes, sin_lanes, block_cos_lanes, block_sin_lanes = (
            self._lane_rows_view(table, count) for table in (cos, sin, block_start_cos, block_start_sin)
        )
        full_hidden = self._all_gather_hidden_lanes_fused(hidden_lanes, count)
        index_query = self._index_tail_step(
            full_hidden,
            cos_lanes,
            sin_lanes,
            block_cos_lanes,
            block_sin_lanes,
            state,
            lanes,
            rows=count,
            paged_kwargs=self._lane_index_tail_kwargs(state, lane_constants),
        )
        masked_scores = self._score_blocks_lanes_fused(index_query, state, lanes, lane_constants)
        _deallocate(index_query)
        sparse_indices = self._materialize_row_fused(
            masked_scores,
            lanes,
            rows=count,
            block_offsets=lane_constants.block_offsets_lanes,
            page_table=lane_constants.page_table,
            page_size=lane_constants.page_size,
        )
        sparse_query, qg_ws = self._main_tail_step(
            full_hidden,
            cos_lanes,
            sin_lanes,
            state,
            lanes,
            rows=count,
            lane_rows=self.allocated_context,
            page_table=lane_constants.page_table,
            page_size=lane_constants.page_size,
        )
        local_attention = self._sparse_value_attention_fused(sparse_query, qg_ws, sparse_indices, state, rows=count)
        _deallocate(sparse_indices)
        output = self._project_output_fused(local_attention, full_hidden, rows=count)
        _deallocate(full_hidden)
        return self._lane_rows_view(output, CHUNK_ROWS)

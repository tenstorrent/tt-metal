# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""MLA-family (DeepSeek-V3 / Kimi) prefill input prep.

The model-agnostic engine helpers (mesh open, H2D service, trace loading) live in
the common package at ``models.demos.common.prefill.runners.runner_utils``. What
remains here is the one piece of model-specific glue the runtime needs:
``prepare_prefill_input_tensor`` (the SP-sharded chunk input), which backs
``TtPrefillRuntime.make_chunk_input``, plus the MTP lookahead upload built on top of it.

KV-cache PCC validation + golden loaders live in
``models.demos.deepseek_v3_d_p.tt.runners.prefill_kv_validation``; the host-pull KV
diagnostics used only by tests live in ``tests/test_runner_utils.py``.
"""

from typing import Optional

import torch

import ttnn
from models.demos.common.prefill.runners.runner_utils import MTP_PAD_TOKEN_ID
from models.demos.deepseek_v3_d_p.tt.mla.utils import (
    create_balanced_chunk_order,
    mtp_lookahead_positions,
    reorder_tensor_chunks,
    rotated_chip_positions,
)
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import mesh_shard_dims


def prepare_prefill_input_tensor(
    token_ids: list[int],
    mesh_device: ttnn.MeshDevice,
    sp_factor: int,
    is_balanced: bool,
    mesh_shape: tuple,
    sp_axis: int,
    *,
    chunk_start: int = 0,
) -> ttnn.Tensor:
    """Shard and upload one chunk's token IDs as a prefill input tensor.

    An SP-sharded uint32 ROW_MAJOR DRAM tensor, ``[sp_factor, 1, len(token_ids) // sp_factor]``, from
    the chunk in natural position order at ``chunk_start``. Chip ``c``'s row carries the positions
    chip ``c`` OWNS: a chunk resuming off a chunk boundary is rotated across the chips, and the device derives
    each row's rope angle and KV-cache slot the same way (``rotated_chip_positions``). A chunk-aligned
    ``chunk_start`` -- every caller but an MTP mid-chunk resume -- takes the plain reshape the rotation
    degenerates to.
    """
    isl_per_chip = len(token_ids) // sp_factor
    assert (
        len(token_ids) == sp_factor * isl_per_chip
    ), f"got {len(token_ids)} ids, not divisible by sp_factor={sp_factor}"
    flat = torch.tensor(token_ids, dtype=torch.int64)
    if is_balanced:
        assert chunk_start % len(token_ids) == 0, (
            f"is_balanced cannot express a rotated chunk; chunk_start={chunk_start} must be a multiple "
            f"of the chunk size {len(token_ids)}"
        )
        t = reorder_tensor_chunks(
            flat.unsqueeze(0).unsqueeze(0).unsqueeze(-1), create_balanced_chunk_order(sp_factor), seq_dim=2
        )
        token_ids_sharded = t.squeeze(0).squeeze(-1).reshape(sp_factor, 1, isl_per_chip)
    elif chunk_start % len(token_ids) == 0:
        token_ids_sharded = flat.reshape(sp_factor, 1, isl_per_chip)
    else:
        token_ids_sharded = flat[_rotation_index(chunk_start, sp_factor, isl_per_chip)].reshape(
            sp_factor, 1, isl_per_chip
        )
    return _upload_ids(token_ids_sharded, mesh_device, mesh_shape, sp_axis)


def _rotation_index(chunk_start: int, sp_factor: int, isl_per_chip: int) -> torch.Tensor:
    """Chip-major device row -> offset into the chunk's id list; ``arange`` when chunk-aligned."""
    return torch.tensor(
        [p - chunk_start for row in rotated_chip_positions(chunk_start, sp_factor, isl_per_chip) for p in row],
        dtype=torch.long,
    )


def prepare_prefill_mtp_tokens(
    token_ids: list[int],
    mesh_device: ttnn.MeshDevice,
    sp_factor: int,
    mesh_shape: tuple,
    sp_axis: int,
    *,
    num_mtp_tokens: int,
    num_levels: int,
    chunk_start: int = 0,
    chunk_end: Optional[int] = None,
) -> ttnn.Tensor:
    """Upload the MTP lookahead ids: the ``num_mtp_tokens`` ids that follow each chip's trunk shard
    (``mtp_lookahead_positions``). ``token_ids`` is the chunk, then the ids after it, real up to ``chunk_end``
    (default: the whole chunk). Every other slot is ``MTP_PAD_TOKEN_ID``. Block-cyclic only."""
    assert num_mtp_tokens > 0, f"num_mtp_tokens must be positive, got {num_mtp_tokens}"
    isl_per_chip = (len(token_ids) - num_mtp_tokens) // sp_factor
    assert len(token_ids) == sp_factor * isl_per_chip + num_mtp_tokens, (
        f"got {len(token_ids)} ids, expected sp_factor*L + num_mtp_tokens = "
        f"{sp_factor}*{isl_per_chip} + {num_mtp_tokens}"
    )
    chunk_end = chunk_start + sp_factor * isl_per_chip if chunk_end is None else chunk_end
    ids = torch.tensor(token_ids, dtype=torch.int64)
    rows = torch.full((sp_factor, 1, num_mtp_tokens), MTP_PAD_TOKEN_ID, dtype=torch.int64)
    for c, slots in enumerate(mtp_lookahead_positions(chunk_start, sp_factor, isl_per_chip, chunk_end, num_levels)):
        assert len(slots) <= num_mtp_tokens, f"{len(slots)} lookahead slots do not fit in {num_mtp_tokens}"
        rows[c, 0, : len(slots)] = ids[torch.tensor(slots) - chunk_start]
    return _upload_ids(rows, mesh_device, mesh_shape, sp_axis)


def embedded_rows_host(rows: torch.Tensor, sp_factor: int, *, chunk_start: int = 0) -> torch.Tensor:
    """One chunk's layer-0 input rows ``[chunk, hidden]`` (natural position order at ``chunk_start``) -> the
    ``[sp_factor, 1, chunk / sp_factor, hidden]`` block whose row ``c`` is what chip ``c`` of the SP axis holds:
    the rows of the positions it owns, as :func:`prepare_prefill_input_tensor` places their ids (block-cyclic,
    rotated for a chunk that resumes off a chunk boundary)."""
    n, hidden = rows.shape
    isl_per_chip = n // sp_factor
    assert n == sp_factor * isl_per_chip, f"got {n} rows, not divisible by sp_factor={sp_factor}"
    if chunk_start % n != 0:
        rows = rows[_rotation_index(chunk_start, sp_factor, isl_per_chip)]
    return rows.reshape(sp_factor, 1, isl_per_chip, hidden)


def prepare_prefill_embedded_input(
    rows: torch.Tensor,
    mesh_device: ttnn.MeshDevice,
    sp_factor: int,
    mesh_shape: tuple,
    sp_axis: int,
    *,
    chunk_start: int = 0,
    dtype=ttnn.bfloat16,
) -> ttnn.Tensor:
    """Upload one chunk's layer-0 input rows ``[chunk, hidden]`` in the layout of the first rank's embedding output
    (``TtParallelEmbedding.forward``: ``[1, 1, chunk / sp, hidden / tp]`` per chip, the sequence over ``sp_axis``
    block-cyclic, the hidden over the other axis, TILE, DRAM): the input of ``prefill_chunk(input_is_embedded=True)``
    for a chunk whose rows are not all token embeddings (Hy4 image rows, #68940). The rows are rounded to ``dtype``
    (the embedding table's, BF16) on the host."""
    block = embedded_rows_host(rows, sp_factor, chunk_start=chunk_start).to(torch.bfloat16)
    dims = [None, None]
    dims[sp_axis] = 0
    dims[1 - sp_axis] = 3
    return ttnn.from_torch(
        block.contiguous(),
        device=mesh_device,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=mesh_shape, dims=tuple(dims)),
    )


def _upload_ids(rows: torch.Tensor, mesh_device: ttnn.MeshDevice, mesh_shape: tuple, sp_axis: int) -> ttnn.Tensor:
    """Upload a host ``[sp_factor, 1, row_len]`` id block, one row per SP chip."""
    return ttnn.from_torch(
        rows.contiguous(),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=mesh_shape, dims=mesh_shard_dims(0, sp_axis)),
    )


def mtp_generation_union_rows(
    sp_factor: int,
    chunk_size: int,
    *,
    num_mtp_tokens: int,
    num_levels: int,
    chunk_start: int,
    actual_end: int,
    level: int,
) -> list:
    """Where global position ``actual_end + level`` sits in each chip's union, or None.

    The geometry of last-chunk generation, stated once for both mask builders below. Adjacent chips'
    unions overlap, so a position can land on two chips and both get patched. Block-cyclic only, and
    keyed off ``rotated_chip_positions``: a chunk resuming off a chunk boundary is rotated, so chip
    c's rows are NOT ``[chunk_start + c*isl_per_chip, ...)``.
    """
    assert num_mtp_tokens > 0, f"num_mtp_tokens must be positive, got {num_mtp_tokens}"
    assert chunk_size % sp_factor == 0, f"chunk {chunk_size} not divisible by sp_factor {sp_factor}"
    isl_per_chip = chunk_size // sp_factor
    global_pos = actual_end + level
    lookahead = mtp_lookahead_positions(chunk_start, sp_factor, isl_per_chip, actual_end, num_levels)
    rows = []
    for trunk, slots in zip(rotated_chip_positions(chunk_start, sp_factor, isl_per_chip), lookahead):
        assert len(slots) <= num_mtp_tokens, f"{len(slots)} lookahead slots do not fit in {num_mtp_tokens}"
        if global_pos in trunk:
            rows.append(trunk.index(global_pos))
        elif global_pos in slots:
            rows.append(isl_per_chip + slots.index(global_pos))
        else:
            rows.append(None)
    assert any(r is not None for r in rows), (
        f"no chip holds global position {global_pos}: chunk_start={chunk_start} chunk_size={chunk_size} "
        f"level={level} num_levels={num_levels}. The level must be < num_levels."
    )
    return rows


def mtp_generation_keep_rows(
    sp_factor: int,
    chunk_size: int,
    *,
    num_mtp_tokens: int,
    num_levels: int,
    chunk_start: int,
    actual_end: int,
    levels,
) -> torch.Tensor:
    """Host ``[sp, 1, U, 1]`` of ones, zero on every row generation will write for ``levels``."""
    isl_per_chip = chunk_size // sp_factor
    union_len = isl_per_chip + num_mtp_tokens
    keep = torch.ones(sp_factor, 1, union_len, 1, dtype=torch.float32)
    for level in levels:
        for c, u in enumerate(
            mtp_generation_union_rows(
                sp_factor,
                chunk_size,
                num_mtp_tokens=num_mtp_tokens,
                num_levels=num_levels,
                chunk_start=chunk_start,
                actual_end=actual_end,
                level=level,
            )
        ):
            if u is not None:
                keep[c, 0, u, 0] = 0.0
    return keep


def mtp_generation_select_rows(
    sp_factor: int,
    chunk_size: int,
    *,
    num_mtp_tokens: int,
    num_levels: int,
    chunk_start: int,
    actual_end: int,
    level: int,
    source_row: int,
) -> torch.Tensor:
    """Host ``[sp, 1, U, 32*sp]`` one-hot selector of level ``level``; see :func:`build_mtp_generation_select`."""
    isl_per_chip = chunk_size // sp_factor
    union_len = isl_per_chip + num_mtp_tokens
    width = ttnn.TILE_SIZE * sp_factor
    assert 0 <= source_row < width, f"source_row {source_row} out of range [0, {width})"
    select = torch.zeros(sp_factor, 1, union_len, width, dtype=torch.float32)
    for c, u in enumerate(
        mtp_generation_union_rows(
            sp_factor,
            chunk_size,
            num_mtp_tokens=num_mtp_tokens,
            num_levels=num_levels,
            chunk_start=chunk_start,
            actual_end=actual_end,
            level=level,
        )
    ):
        if u is not None:
            select[c, 0, u, source_row] = 1.0
    return select


def build_mtp_generation_keep_mask(
    mesh_device: ttnn.MeshDevice,
    sp_factor: int,
    chunk_size: int,
    mesh_shape: tuple,
    sp_axis: int,
    *,
    emb_dim_per_chip: int,
    num_mtp_tokens: int,
    num_levels: int,
    chunk_start: int,
    actual_end: int,
    levels,
    dtype: ttnn.DataType = ttnn.bfloat16,
) -> ttnn.Tensor:
    """``[sp, 1, U, H/tp]`` of ones, zero on every row generation will write.

    Applied once before the first generated level, so each level's patch is an add onto a cleared row.
    ``levels`` is the GENERATED range: clearing a provided level's row would lose a real embedding.
    """
    levels = list(levels)
    assert levels, "keep mask asked for an empty generated range; build no generation at all instead"
    keep = mtp_generation_keep_rows(
        sp_factor,
        chunk_size,
        num_mtp_tokens=num_mtp_tokens,
        num_levels=num_levels,
        chunk_start=chunk_start,
        actual_end=actual_end,
        levels=levels,
    )
    mask = keep.expand(-1, -1, -1, int(emb_dim_per_chip)).contiguous()
    return _upload_sp_sharded(mask, mesh_device, mesh_shape, sp_axis, dtype)


def build_mtp_generation_select(
    mesh_device: ttnn.MeshDevice,
    sp_factor: int,
    chunk_size: int,
    mesh_shape: tuple,
    sp_axis: int,
    *,
    num_mtp_tokens: int,
    num_levels: int,
    chunk_start: int,
    actual_end: int,
    level: int,
    source_row: int,
    dtype: ttnn.DataType = ttnn.bfloat16,
) -> ttnn.Tensor:
    """``[sp, 1, U, 32*sp]`` one-hot selector: ``select @ gathered`` broadcasts the generated embedding
    onto exactly the union rows holding global position ``actual_end + level``.
    """
    select = mtp_generation_select_rows(
        sp_factor,
        chunk_size,
        num_mtp_tokens=num_mtp_tokens,
        num_levels=num_levels,
        chunk_start=chunk_start,
        actual_end=actual_end,
        level=level,
        source_row=source_row,
    )
    return _upload_sp_sharded(select, mesh_device, mesh_shape, sp_axis, dtype)


def build_sp_rank_tensor(mesh_device: ttnn.MeshDevice, sp_factor: int, mesh_shape: tuple, sp_axis: int) -> ttnn.Tensor:
    """``[1, 1, 1, 1]`` bf16 per chip holding its SP rank. Built once; ``MTPSplitChipLookahead`` compares against it."""
    ranks = torch.arange(sp_factor, dtype=torch.float32).view(sp_factor, 1, 1, 1)
    return _upload_sp_sharded(ranks, mesh_device, mesh_shape, sp_axis, ttnn.bfloat16)


def _upload_sp_sharded(
    t: torch.Tensor, mesh_device: ttnn.MeshDevice, mesh_shape: tuple, sp_axis: int, dtype: ttnn.DataType
) -> ttnn.Tensor:
    """Upload a host ``[sp_factor, 1, rows, cols]`` block as TILE DRAM, one row block per SP chip."""
    return ttnn.from_torch(
        t.contiguous(),
        device=mesh_device,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=mesh_shape, dims=mesh_shard_dims(0, sp_axis)),
    )

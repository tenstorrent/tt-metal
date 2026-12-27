# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""MTP v2: the traced (k + 1)-row verify pass of the speculative decode.

One pass at device position ``P`` runs the R = k + 1 rows ``[t_P, d_1 .. d_k]`` through all 48 layers on 32-row tiles
(rows R .. 31 are zero embedding rows), resolves the R greedy ids on device, accepts the longest matching draft prefix
``a``, runs the MTP alignment layer on the target roots and predictions, and ends with ``P <- P + a + 1``. No
snapshots: GDN, PLE and QSA raw histories commit at the start of the next pass from the device accept count
(``catch_up=True``); QSA KV rows and compressed blocks past the accepted prefix are finite garbage that the next pass
rewrites before any sparse row or indexer mask can expose them.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from loguru import logger
from ttnn.tools.trace_allocation_tracker import corruptible_allocation_scope

import ttnn
from models.demos.blackhole.qwen38_flash_next import vision_splice
from models.demos.blackhole.qwen38_flash_next.ttnn import fused as fused_kernels
from models.demos.blackhole.qwen38_flash_next.ttnn import gdn as gdn_module
from models.demos.blackhole.qwen38_flash_next.ttnn import ple as ple_module
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import (
    CHUNK_ROW_COUNTS,
    CHUNK_ROWS,
    LONG_CHUNK_ROWS,
    MESH_SHAPE,
    TP_SIZE,
    Qwen38MeshContract,
    TensorPlacement,
    is_slab_rows,
    replicate_tensor_2d_mesh_mapper,
    same_buffer,
    tensor_metadata,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import (
    SAMPLING_CANDIDATE_ROW_SHAPE,
    TOKEN_ROW_SHAPE,
    ZERO_EMBEDDING_TOKEN,
    Qwen38TTNNSamplingCandidateConstants,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.final_mixer import Qwen38TTNNFinalMixer
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import mtp_accept as mtp_accept_module
from models.demos.blackhole.qwen38_flash_next.ttnn.gdn import Qwen38TTNNGDN, Qwen38TTNNGDNRowsState
from models.demos.blackhole.qwen38_flash_next.ttnn.gr import Qwen38TTNNGatedResidualState
from models.demos.blackhole.qwen38_flash_next.ttnn.layer import (
    BACKBONE_LAYERS,
    LOCAL_HIDDEN_SIZE,
    PLE_CHECKPOINT_LAYER,
    RESIDUAL_BRANCHES,
    Qwen38TTNNDecoderLayer,
    Qwen38TTNNDecoderLayerGenericState,
    Qwen38TTNNLayerNamespace,
    Qwen38TTNNLayerType,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.model import (
    Qwen38TTNNRoPEInputs,
    Qwen38TTNNTextModel,
    Qwen38TTNNTextModelGenericState,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.moe import (
    SUPPORTED_ROWS,
    TARGET_VERIFIER_ROWS,
    Qwen38TTNNMoE,
    verify_row_ccl,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.mtp import Qwen38TTNNMTPInput
from models.demos.blackhole.qwen38_flash_next.ttnn.ple import (
    Qwen38TTNNPLE,
    Qwen38TTNNPLERowsPreparedInput,
    Qwen38TTNNPLERowsState,
)

# The verify MoE runs the k + 1 real rows (``moe_rows_for``). The QSA verify path admits
# k + 1 <= qsa.VERIFY_MAX_ROWS = 6 rows per pass (two compressed blocks completed, two KV blocks spanned, so the op
# sequence never depends on P), which caps k at 5.
SUPPORTED_DRAFTS = (3, 4, 5)
# The draft rows' MTP layer form: "rows" runs each draft row on the verify path's 32-row operands; "decode" runs it
# through the layer's 1-row decode body on the alignment's generic state (handed off on device at the pass start);
# "private" is "decode" on a staging tile and a raw-key ring of the draft's own.
DRAFT_FORMS = ("rows", "decode", "private")
DRAFT_FORM = os.environ.get("QWEN38_MTP_DRAFT_FORM", "rows" if TP_SIZE == 4 else "private")
DEFAULT_DRAFTS = 4
# blocks of the LM head (35 KB) that every head core keeps in L1 from the alignment's head to the last draft's
DRAFT_HELD_BLOCKS = int(os.environ.get("QWEN38_DRAFT_HELD_BLOCKS", "21"))
# and of those, from the verify's head on: the alignment layer needs more L1 than a draft
ALIGNMENT_HELD_BLOCKS = int(os.environ.get("QWEN38_ALIGNMENT_HELD_BLOCKS", "10"))
# tiles of a draft's attention projection that a core has room for, which makes room for the blocks above
DRAFT_WEIGHT_TILES = int(os.environ.get("QWEN38_DRAFT_WEIGHT_TILES", "224"))
HELD_HEAD_DEPTH = 3  # blocks of the stream buffer beside them
ROWS_LANES_ENV = "QWEN38_ROWS_LANES"  # 0: one user's QSA layers keep their own row programs
RESIDUAL_ROWS_SHAPE = (1, RESIDUAL_BRANCHES, CHUNK_ROWS, LOCAL_HIDDEN_SIZE)
BLOCK_ROWS_SHAPE = (1, 1, CHUNK_ROWS, LOCAL_HIDDEN_SIZE)
MTP_RESIDUAL_SHAPE = (1, RESIDUAL_BRANCHES, 1, LOCAL_HIDDEN_SIZE)
# The verify readback row: accept count, next token, first draft of the next pass, then the 32 verify argmaxes.
READBACK_FIXED_LANES = ("accepted", "next_token", "first_draft")
READBACK_WIDTH = len(READBACK_FIXED_LANES) + CHUNK_ROWS
# The pass row (the one host readback per pass, landed by the draft body): the verify readback row, then the next
# pass's verify tokens ``[t', d_1 .. d_k, ZERO_EMBEDDING_TOKEN ...]`` on CHUNK_ROWS lanes.
PASS_ROW_WIDTH = READBACK_WIDTH + CHUNK_ROWS
# The split verify's head readback: the device accept count and next token, the 32 verify argmaxes, then the
# candidates rows (per verify row the 1-row candidate row: ``[values(32) ids(32)]`` per shard, 256 lanes).
HEAD_READBACK_FIXED_LANES = ("accepted", "next_token")
CANDIDATE_LANES_PER_ROW = SAMPLING_CANDIDATE_ROW_SHAPE[3]


def head_readback_width(rows: int) -> int:
    return len(HEAD_READBACK_FIXED_LANES) + CHUNK_ROWS + rows * CANDIDATE_LANES_PER_ROW


def _shape(tensor) -> tuple[int, ...]:
    return tuple(int(item) for item in tensor.shape)


def _tensor_key(tensor) -> tuple[str, int]:
    return (str(tensor.device()), int(tensor.tensor_id))


def _deallocate(*tensors) -> None:
    seen: set[tuple[str, int]] = set()
    for tensor in tensors:
        if tensor is None:
            continue
        key = _tensor_key(tensor)
        if key not in seen:
            seen.add(key)
            ttnn.deallocate(tensor)


def _run_cleanup(label: str, actions: list[tuple[str, Callable[[], Any]]], *, primary: BaseException | None = None):
    errors: list[BaseException] = []
    for name, action in actions:
        try:
            action()
        except BaseException as error:  # noqa: BLE001 - every cleanup step must run
            errors.append(RuntimeError(f"{label}: {name} cleanup failed: {error}"))
    if errors:
        raise RuntimeError(f"{label}: {len(errors)} cleanup step(s) failed: {errors}") from (primary or errors[0])


def _upload_replicated(
    mesh_device, mesh_contract: Qwen38MeshContract, host: torch.Tensor, dtype, layout, *, label: str
):
    tensor = ttnn.from_torch(
        host,
        dtype=dtype,
        layout=layout,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
    )
    if _shape(tensor) != tuple(host.shape) or tensor.dtype != dtype or tensor.layout != layout:
        raise RuntimeError(f"{label} must be {dtype} {layout} {list(host.shape)}, got {tensor_metadata(tensor)}")
    mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)
    return tensor


def _allocate_hidden_sharded_zeros(
    mesh_device, mesh_contract: Qwen38MeshContract, local_shape: tuple[int, ...], *, label: str
):
    """A zero BF16 TILE buffer hidden-sharded on dim 3 (global width TP x local)."""

    global_shape = (*local_shape[:-1], local_shape[-1] * MESH_SHAPE[1])
    tensor = ttnn.from_torch(
        torch.zeros(global_shape, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 3)),
    )
    if _shape(tensor) != tuple(local_shape):
        raise RuntimeError(f"{label} must have local shape {list(local_shape)}, got {tensor_metadata(tensor)}")
    mesh_contract.validate_tensor(tensor, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
    return tensor


def verify_gr_rows() -> bool:
    """At TP=4 the verify's GR reads and writes take its valid rows (the GR row forms; ``QWEN38_MTP_GR_ROWS=0``: every
    row of the tile)."""
    return TP_SIZE == 4 and os.environ.get("QWEN38_MTP_GR_ROWS", "1") != "0"


def _pad_rows(tensor, rows: int, *, label: str):
    """Rows ``rows .. 31`` of the tile zeroed in place; the result is a view of ``tensor`` (never deallocate it)."""

    shape = _shape(tensor)
    if shape[2] != rows:
        raise RuntimeError(f"{label} has {shape[2]} rows, expected {rows} before the pad")
    padded = ttnn.pad(
        tensor, [(0, 0), (0, 0), (0, CHUNK_ROWS - rows), (0, 0)], 0.0, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    padded.update_tensor_topology(tensor.tensor_topology())
    if _shape(padded) != (*shape[:2], CHUNK_ROWS, shape[3]):
        raise RuntimeError(f"{label} pad produced {_shape(padded)}, expected {(*shape[:2], CHUNK_ROWS, shape[3])}")
    return padded


# --------------------------------------------------------------------------- device accept


@dataclass(frozen=True)
class Qwen38TTNNAcceptConstants:
    """Replicated constants of the accept logic for one draft count ``k``.

    ``prefix_upper`` FP32 TILE ``[1,1,32,32]`` (``U[i, j] = 1`` for ``i <= j``) turns the match flags into
    running counts with one matmul (0/1 terms, sums <= 32: exact through the FPU); ``arange_plus_one`` FP32
    TILE ``[1,1,1,32]`` (lane j = j + 1) marks the lanes whose every earlier flag was 1; ``arange_col`` FP32
    TILE ``[1,1,32,1]`` builds the one-hot row select of the alignment residual; ``sentinel_tail`` FP32
    ROW_MAJOR ``[1,1,1,31-k]`` and ``sentinel_lane`` ``[1,1,1,1]`` hold ``ZERO_EMBEDDING_TOKEN``.
    """

    drafts: int
    prefix_upper: Any
    arange_plus_one: Any
    arange_col: Any
    sentinel_tail: Any
    sentinel_lane: Any
    compute_config: Any
    # FP32 TILE [1,1,1,32]: 0.0 in lanes 0..k, ZERO_EMBEDDING_TOKEN past them (the lanes greedy resolve's token row plus
    # this row is the verify lane row)
    sentinel_row: Any = None

    @classmethod
    def build(cls, mesh_device, mesh_contract: Qwen38MeshContract, *, drafts: int) -> "Qwen38TTNNAcceptConstants":
        if drafts not in SUPPORTED_DRAFTS:
            raise ValueError(f"MTP v2 verify admits k in {SUPPORTED_DRAFTS}, got {drafts!r}")
        mesh_contract.validate_mesh(mesh_device)
        lane = torch.arange(CHUNK_ROWS, dtype=torch.float32)
        uploaded: list[Any] = []

        def upload(host: torch.Tensor, layout, label: str):
            tensor = _upload_replicated(mesh_device, mesh_contract, host, ttnn.float32, layout, label=label)
            uploaded.append(tensor)
            return tensor

        try:
            return cls(
                drafts=drafts,
                prefix_upper=upload(
                    (lane.reshape(CHUNK_ROWS, 1) <= lane.reshape(1, CHUNK_ROWS))
                    .float()
                    .reshape(1, 1, CHUNK_ROWS, CHUNK_ROWS),
                    ttnn.TILE_LAYOUT,
                    "accept prefix matrix",
                ),
                arange_plus_one=upload(
                    (lane + 1.0).reshape(1, 1, 1, CHUNK_ROWS), ttnn.TILE_LAYOUT, "accept lane counts"
                ),
                arange_col=upload(lane.reshape(1, 1, CHUNK_ROWS, 1), ttnn.TILE_LAYOUT, "accept row index column"),
                sentinel_tail=upload(
                    torch.full((1, 1, 1, CHUNK_ROWS - 1 - drafts), float(ZERO_EMBEDDING_TOKEN)),
                    ttnn.ROW_MAJOR_LAYOUT,
                    "alignment sentinel tail",
                ),
                sentinel_lane=upload(
                    torch.full((1, 1, 1, 1), float(ZERO_EMBEDDING_TOKEN)), ttnn.ROW_MAJOR_LAYOUT, "sentinel lane"
                ),
                compute_config=ttnn.WormholeComputeKernelConfig(
                    math_fidelity=ttnn.MathFidelity.HiFi4,
                    math_approx_mode=False,
                    fp32_dest_acc_en=True,
                    packer_l1_acc=False,
                ),
                sentinel_row=upload(
                    torch.where(
                        lane < drafts + 1,
                        torch.zeros(CHUNK_ROWS),
                        torch.full((CHUNK_ROWS,), float(ZERO_EMBEDDING_TOKEN)),
                    ).reshape(1, 1, 1, CHUNK_ROWS),
                    ttnn.TILE_LAYOUT,
                    "verify lane sentinel row",
                ),
            )
        except BaseException:
            _deallocate(*uploaded)
            raise

    def deallocate(self) -> None:
        _deallocate(
            self.prefix_upper,
            self.arange_plus_one,
            self.arange_col,
            self.sentinel_tail,
            self.sentinel_lane,
            *([self.sentinel_row] if self.sentinel_row is not None else []),
        )


@dataclass(frozen=True)
class Qwen38TTNNAcceptResult:
    """``accepted_tile`` FP32 TILE ``[1,1,1,1]`` (the GDN/PLE selectors' input), ``accepted_lane`` the same value
    ROW_MAJOR, ``accepted_index`` UINT32 ROW_MAJOR (the gather index and the position increment), ``next_token``
    FP32 ROW_MAJOR ``[1,1,1,1]`` = verify argmax ``a``."""

    accepted_tile: Any
    accepted_lane: Any
    accepted_index: Any
    next_token: Any

    def deallocate(self) -> None:
        _deallocate(self.accepted_tile, self.accepted_lane, self.accepted_index, self.next_token)


def accept_rows(argmax_lanes, draft_lanes, constants: Qwen38TTNNAcceptConstants) -> Qwen38TTNNAcceptResult:
    """The accept count and the next token from the verify argmaxes and the uploaded drafts, exact integers.

    ``argmax_lanes`` and ``draft_lanes`` are FP32 ROW_MAJOR ``[1,1,1,32]``; ``a`` is the sum of the lanes whose match
    prefix is all ones. The next token is a 32-bit ``ttnn.gather`` copy of lane ``a``: no id enters an FPU or reduce
    stage (TF32 would round ids >= 2048).
    """

    for name, lanes in (("verify argmax lanes", argmax_lanes), ("draft lanes", draft_lanes)):
        if _shape(lanes) != TOKEN_ROW_SHAPE or lanes.dtype != ttnn.float32 or lanes.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(f"{name} must be FP32 ROW_MAJOR {TOKEN_ROW_SHAPE}, got {tensor_metadata(lanes)}")
    dram = ttnn.DRAM_MEMORY_CONFIG
    flags = ttnn.eq(argmax_lanes, draft_lanes, dtype=ttnn.float32, memory_config=dram)
    flags_tile = ttnn.to_layout(flags, ttnn.TILE_LAYOUT, memory_config=dram)
    _deallocate(flags)
    running = ttnn.matmul(
        flags_tile, constants.prefix_upper, memory_config=dram, compute_kernel_config=constants.compute_config
    )
    _deallocate(flags_tile)
    prefix = ttnn.eq(running, constants.arange_plus_one, dtype=ttnn.float32, memory_config=dram)
    _deallocate(running)
    accepted_tile = ttnn.sum(prefix, dim=3, keepdim=True, memory_config=dram)
    _deallocate(prefix)
    if _shape(accepted_tile) != (1, 1, 1, 1) or accepted_tile.dtype != ttnn.float32:
        raise RuntimeError(f"accept count must be FP32 [1,1,1,1], got {tensor_metadata(accepted_tile)}")
    accepted_lane = ttnn.to_layout(accepted_tile, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
    accepted_index = ttnn.typecast(accepted_lane, ttnn.uint32, memory_config=dram)
    next_token = ttnn.gather(argmax_lanes, 3, accepted_index, memory_config=dram)
    if (
        _shape(next_token) != (1, 1, 1, 1)
        or next_token.dtype != ttnn.float32
        or next_token.layout != ttnn.ROW_MAJOR_LAYOUT
    ):
        raise RuntimeError(f"next-token select must be FP32 ROW_MAJOR [1,1,1,1], got {tensor_metadata(next_token)}")
    return Qwen38TTNNAcceptResult(accepted_tile, accepted_lane, accepted_index, next_token)


def select_residual_row(residual_rows, accepted_tile, constants: Qwen38TTNNAcceptConstants, *, output) -> None:
    """``output <- residual_rows[:, :, a]`` for the branch-major ``[1,4,32,640]`` BF16 rows: a one-hot row multiply
    and a sum over the rows.  Exact: every output element is one bf16 value plus exact zeros, whatever the
    reduce reads its sources as (the integer-id rule does not apply to bf16 activations)."""

    if _shape(residual_rows) != RESIDUAL_ROWS_SHAPE or residual_rows.dtype != ttnn.bfloat16:
        raise RuntimeError(f"residual rows must be BF16 {RESIDUAL_ROWS_SHAPE}, got {tensor_metadata(residual_rows)}")
    dram = ttnn.DRAM_MEMORY_CONFIG
    onehot = ttnn.eq(constants.arange_col, accepted_tile, dtype=ttnn.bfloat16, memory_config=dram)
    picked = ttnn.multiply(residual_rows, onehot, memory_config=dram)
    _deallocate(onehot)
    row = ttnn.sum(picked, dim=2, keepdim=True, memory_config=dram)
    _deallocate(picked)
    if _shape(row) != MTP_RESIDUAL_SHAPE:
        raise RuntimeError(f"selected residual row has shape {_shape(row)}, expected {MTP_RESIDUAL_SHAPE}")
    landed = ttnn.copy(row, output)
    if landed is not None and _tensor_key(landed) != _tensor_key(output):
        raise RuntimeError("selected residual row did not land in its persistent buffer")
    _deallocate(row)


# --------------------------------------------------------------------------- verify state


@dataclass(frozen=True)
class Qwen38TTNNVerifyLayerState:
    """One layer's verify buffers: the GDN rows state or the QSA verify state, the PLE rows state (layer 1), and
    the MoE instance at the verify state's MoE row count (``moe_input`` is its persistent input slice; None when
    the instance takes the whole 32-row tile).  ``gdn_step_anchor`` (GDN layers only): the layer's commits run
    the committed rows through the 1-row FP32 step recurrence instead of the chunk kernel (the state re-anchor,
    ``Qwen38TTNNGDN.commit_rows(step_committed_rows=True)``)."""

    namespace: Qwen38TTNNLayerNamespace
    layer_index: int
    rows: int
    attention: Any
    ple: Qwen38TTNNPLERowsState | None
    moe: Qwen38TTNNMoE
    moe_input: Any | None
    gdn_step_anchor: bool = False


@dataclass(frozen=True)
class Qwen38TTNNVerifyAlignment:
    """The MTP alignment rows' components and state: the MTP decoder layer with its own generic and verify
    state, the input and final mixers, and ``residual`` ``[1,4,1,640]`` = row ``a`` of the alignment residuals
    (the next draft trace's start); ``first_embedding`` ``[1,1,1,640]``, with ``greedy_rows``: the embedding of ``d_1'``,
    which that trace starts with."""

    layer: Qwen38TTNNDecoderLayer
    input_mixer: Qwen38TTNNMTPInput
    final_mixer: Qwen38TTNNFinalMixer
    generic_state: Qwen38TTNNDecoderLayerGenericState
    verify_state: Qwen38TTNNVerifyLayerState
    residual: Any
    first_embedding: Any = None


@dataclass(frozen=True)
class Qwen38TTNNVerifySplit:
    """The split verify's buffers beside the verify state.

    Host-written between the head and the tail (:func:`write_verify_decision`): ``accept_tile`` / ``accept_index``
    (``a*``), ``next_token`` (``x*``) and ``alignment_tokens`` (``[d_1 .. d_a*, x*, ZERO_EMBEDDING_TOKEN ...]``).
    Device-written: ``candidates_readback`` ``[1,1,rows,256]`` by the head, and ``statistics`` ``[1,1,1,16]`` by the
    accept program of :func:`forward_verify_sampled` (read once per pass for the ledger).
    """

    candidates_constants: Qwen38TTNNSamplingCandidateConstants
    candidates_readback: Any
    accept_tile: Any
    accept_index: Any
    next_token: Any
    alignment_tokens: Any
    statistics: Any

    @classmethod
    def allocate(
        cls,
        mesh_device,
        mesh_contract: Qwen38MeshContract,
        candidates_constants: Qwen38TTNNSamplingCandidateConstants,
        *,
        rows: int,
    ) -> "Qwen38TTNNVerifySplit":
        candidates_constants.validate(mesh_contract)
        uploaded: list[Any] = []

        def upload(host: torch.Tensor, dtype, layout, label: str):
            tensor = _upload_replicated(mesh_device, mesh_contract, host, dtype, layout, label=label)
            uploaded.append(tensor)
            return tensor

        try:
            return cls(
                candidates_constants=candidates_constants,
                candidates_readback=upload(
                    torch.zeros((1, 1, rows, CANDIDATE_LANES_PER_ROW)),
                    ttnn.float32,
                    ttnn.ROW_MAJOR_LAYOUT,
                    "verify candidates readback",
                ),
                accept_tile=upload(torch.zeros((1, 1, 1, 1)), ttnn.float32, ttnn.TILE_LAYOUT, "host accept tile"),
                accept_index=upload(
                    torch.zeros((1, 1, 1, 1), dtype=torch.int32),
                    ttnn.uint32,
                    ttnn.ROW_MAJOR_LAYOUT,
                    "host accept index",
                ),
                next_token=upload(torch.zeros((1, 1, 1, 1)), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, "host next token"),
                alignment_tokens=upload(
                    torch.full(TOKEN_ROW_SHAPE, float(ZERO_EMBEDDING_TOKEN)),
                    ttnn.float32,
                    ttnn.ROW_MAJOR_LAYOUT,
                    "host alignment tokens",
                ),
                statistics=upload(
                    torch.zeros(mtp_accept_module.STATS_SHAPE), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, "accept statistics"
                ),
            )
        except BaseException:
            _deallocate(*uploaded)
            raise

    def host_written(self) -> tuple[Any, ...]:
        return (self.accept_tile, self.accept_index, self.next_token, self.alignment_tokens)

    def device_written(self) -> tuple[Any, ...]:
        return (self.candidates_readback, self.statistics)

    def deallocate(self) -> None:
        _deallocate(*self.device_written(), *self.host_written())


@dataclass(frozen=True)
class Qwen38TTNNVerifyState:
    """Fixed-address buffers of the verify body, allocated beside the generic state before any capture.

    Host-written per pass: ``token_row`` (``[t_P, d_1 .. d_k]``, then ``ZERO_EMBEDDING_TOKEN``), ``draft_lanes``
    (``d_{j+1}`` for j < k) and ``ple_rows``. Device-written: ``accepted``, read by the next pass's commits. ``split``
    holds the split verify's buffers when the chain decides its passes on the host, else None.
    """

    drafts: int
    rows: int
    rows_constants: gdn_module.Qwen38TTNNGDNRowsConstants
    qsa_chunk_constants: qsa_module.Qwen38TTNNQSAChunkConstants
    qsa_verify_constants: qsa_module.Qwen38TTNNQSAVerifyConstants
    accept_constants: Qwen38TTNNAcceptConstants
    layers: tuple[Qwen38TTNNVerifyLayerState, ...]
    token_row: Any
    draft_lanes: Any
    ple_rows: Qwen38TTNNPLERowsPreparedInput
    accepted: Any
    alignment: Qwen38TTNNVerifyAlignment | None
    moe_rows: int
    gdn_step_anchor_layers: frozenset[int]
    split: Qwen38TTNNVerifySplit | None
    _owner: object = field(repr=False, compare=False)
    # ``fused.gdn_rows_solve.LaneResources`` of one user when the QSA layers run the lane programs (:class:`_LaneRows`)
    solve: Any = None


@dataclass
class Qwen38TTNNVerifyOutput:
    """The one readback row of a pass: FP32 ROW_MAJOR ``[1,1,1,READBACK_WIDTH]`` at a trace-stable address."""

    readback: Any
    active: bool = True
    held: Any = None  # ``fused.lanes_head.Held``: filled by the alignment's head, the draft body's to release

    def release_held(self) -> None:
        if self.held is not None:
            self.held.release()
            self.held = None

    def release_tensors(self) -> None:
        if not self.active:
            raise RuntimeError("verify output tensors were already released")
        self.release_held()
        _deallocate(self.readback)
        self.active = False


@dataclass(frozen=True)
class Qwen38TTNNVerifyReadback:
    accepted: int
    next_token: int
    first_draft: int | None
    argmaxes: tuple[int, ...]


# The 6-row verify MoE form (k = 5) was checked bitwise against six 1-row steps on device.
ROWS6_HARDWARE_PROVEN = True
VERIFY_MOE_PAD = os.environ.get("QWEN38_MTP_VERIFY_MOE_PAD", "0") == "1"
# Host sub-segments of the pass (ns) for the pass meter (tools/qwen38_mtp_meter.py), when QWEN38_MEAS_MTP_PASS is set.
MEAS_SUBSEGMENTS_ON = os.environ.get("QWEN38_MEAS_MTP_PASS", "").strip() not in ("", "0")
MEAS_SUBSEGMENTS: dict[str, int] = {}
# The split verify's tail derives a*'s index and x* on device from the two host writes (QWEN38_MTP_DERIVED_DECISION=0:
# the host writes all four scalars).
DERIVED_DECISION = os.environ.get("QWEN38_MTP_DERIVED_DECISION", "1") != "0"
# The device-decided pass reads its accept statistics on the early reader's queue while the draft runs
# (QWEN38_MTP_EARLY_STATISTICS=0: on the main queue after the pass row).
EARLY_STATISTICS_ENV = "QWEN38_MTP_EARLY_STATISTICS"
# The split verify's tail reads the head's derived prologue (selectors, RoPE rows, QSA verify inputs) instead of
# deriving it again (QWEN38_MTP_SHARED_PROLOGUE=0: the tail derives its own).
SHARED_PROLOGUE = os.environ.get("QWEN38_MTP_SHARED_PROLOGUE", "1") != "0"
# 0: each draft row's RoPE tiles by their own index rows and table lookups (else the lane derive's, which its QSA
# inputs already run: row 0 is the row's position, the rest pad)
DRAFT_LANE_ROPE = os.environ.get("QWEN38_MTP_DRAFT_LANE_ROPE", "1") != "0"
# The verify rows' RoPE rows from the lane derive as well ("0": the chunk form's table lookups)
LAUNCH_AHEAD = os.environ.get("QWEN38_MTP_LAUNCH_AHEAD", "1") != "0"  # see Qwen38TTNNMTPChain
VERIFY_LANE_ROPE = os.environ.get("QWEN38_MTP_VERIFY_LANE_ROPE", "1") != "0"


def moe_rows_for(rows: int) -> int:
    """The verify MoE row count for ``rows`` real verify rows: the rows themselves for 2..6, so the tile's padding rows
    (routed like any row) never widen the expert union; 32 for 7..32. ``QWEN38_MTP_VERIFY_MOE_PAD=1``, and off TP=4:
    the smallest proven form that holds them (5, 6 or 32).

    A verify pass is one 32-row tile, so the 128-row prefill form is not a candidate."""

    if isinstance(rows, bool) or type(rows) is not int or not 1 <= rows <= CHUNK_ROWS:
        raise ValueError(f"verify rows must be an int in [1, {CHUNK_ROWS}], got {rows!r}")
    if TP_SIZE == 4 and not VERIFY_MOE_PAD:
        exact = rows if 2 <= rows <= TARGET_VERIFIER_ROWS + 1 else CHUNK_ROWS
        if exact not in SUPPORTED_ROWS:
            raise ValueError(f"no admitted MoE row count holds {rows} rows")
        return exact
    # The padded forms proven on silicon: 5, 6 (behind ROWS6_HARDWARE_PROVEN) and 32 rows.
    proven = (TARGET_VERIFIER_ROWS, *((TARGET_VERIFIER_ROWS + 1,) if ROWS6_HARDWARE_PROVEN else ()), CHUNK_ROWS)
    candidates = tuple(count for count in proven if count in SUPPORTED_ROWS)
    admitted = [count for count in candidates if rows <= count <= CHUNK_ROWS]
    if not admitted:
        raise ValueError(f"no admitted MoE row count holds {rows} rows (candidates {candidates})")
    return min(admitted)


def resolve_moe_rows(rows: int, moe_rows: int | None) -> int:
    """The verify MoE row count: ``moe_rows_for(rows)``, or an explicit override in ``rows .. 32`` (a runner-level
    argument, e.g. 32 rows for k = 5 instead of the admitted 6; ``SUPPORTED_ROWS`` and the proof flags are not
    consulted for an override, so its instance is constructed with its own admitted set)."""

    if moe_rows is None:
        return moe_rows_for(rows)
    if isinstance(moe_rows, bool) or type(moe_rows) is not int or not rows <= moe_rows <= CHUNK_ROWS:
        raise ValueError(f"MoE rows override must be an int in [{rows}, {CHUNK_ROWS}], got {moe_rows!r}")
    return moe_rows


def _allocate_layer_verify_state(
    layer: Qwen38TTNNDecoderLayer,
    rows: int,
    rows_constants: gdn_module.Qwen38TTNNGDNRowsConstants,
    *,
    moe_rows: int,
    gdn_step_anchor: bool = False,
) -> Qwen38TTNNVerifyLayerState:
    if gdn_step_anchor and not isinstance(layer.attention, Qwen38TTNNGDN):
        raise ValueError(f"layer {layer.layer_index} is not a GDN layer; the state re-anchor has no commit there")
    attention = (
        layer.attention.allocate_rows_state(rows_constants)
        if isinstance(layer.attention, Qwen38TTNNGDN)
        else layer.attention.allocate_verify_state()
    )
    if isinstance(layer.attention, Qwen38TTNNGDN):
        # the GR write reads the valid rows only: the GDN output's reduce-scatter moves just those (row_ccl)
        attention.output_rows_only = (
            verify_gr_rows()
            and verify_row_ccl()
            and rows <= fused_kernels.row_ccl.ROWS_MAX
            and fused_kernels.row_ccl.resolve("row_reduce_scatter", layer.mlp.mesh_device) is not None
        )
    ple = None
    moe = None
    moe_input = None
    try:
        ple = None if layer.ple is None else layer.ple.allocate_rows_state(rows)
        moe = Qwen38TTNNMoE(
            layer.mlp.mesh_device,
            layer.mlp.mesh_contract,
            layer.mlp.weights,
            tt_ccl=layer.mlp.tt_ccl,
            collective_topology=layer.mlp.collective_topology,
            rows=moe_rows,
            synchronization_policy=layer.mlp.synchronization_policy,
            admitted_rows=SUPPORTED_ROWS if moe_rows in SUPPORTED_ROWS else (moe_rows,),
        )
        if moe_rows != CHUNK_ROWS:
            moe_input = _allocate_hidden_sharded_zeros(
                layer.mlp.mesh_device,
                layer.mlp.mesh_contract,
                (1, 1, moe_rows, LOCAL_HIDDEN_SIZE),
                label=f"layer {layer.layer_index} verify MoE input",
            )
        return Qwen38TTNNVerifyLayerState(
            layer.namespace, layer.layer_index, rows, attention, ple, moe, moe_input, gdn_step_anchor
        )
    except BaseException as error:
        actions: list[tuple[str, Callable[[], Any]]] = []
        if moe_input is not None:
            actions.append(("verify MoE input", lambda: _deallocate(moe_input)))
        if moe is not None:
            actions.append(("verify MoE buffers", moe.release_owned_buffers))
        if ple is not None:
            actions.append(("PLE rows state", ple.deallocate))
        actions.append(("verify attention state", lambda: _release_layer_attention(layer, attention)))
        _run_cleanup("decoder-layer verify state allocation", actions, primary=error)
        raise


def _release_layer_attention(layer: Qwen38TTNNDecoderLayer, attention) -> None:
    if isinstance(layer.attention, Qwen38TTNNGDN):
        attention.deallocate()
    else:
        layer.attention.release_verify_state(attention)


def _release_layer_verify_state(layer: Qwen38TTNNDecoderLayer, state: Qwen38TTNNVerifyLayerState) -> None:
    actions: list[tuple[str, Callable[[], Any]]] = [("verify MoE buffers", state.moe.release_owned_buffers)]
    if state.moe_input is not None:
        actions.append(("verify MoE input", lambda: _deallocate(state.moe_input)))
    if state.ple is not None:
        actions.append(("PLE rows state", state.ple.deallocate))
    actions.append(("verify attention state", lambda: _release_layer_attention(layer, state.attention)))
    _run_cleanup("decoder-layer verify state", actions)


def _validate_layer_verify_state(
    layer: Qwen38TTNNDecoderLayer,
    state: Qwen38TTNNVerifyLayerState,
    rows: int,
    moe_rows: int,
    *,
    gdn_step_anchor: bool = False,
) -> None:
    if state.namespace is not layer.namespace or state.layer_index != layer.layer_index or state.rows != rows:
        raise ValueError(
            f"verify layer state identity {(state.namespace, state.layer_index, state.rows)} does not match "
            f"{(layer.namespace, layer.layer_index, rows)}"
        )
    if isinstance(layer.attention, Qwen38TTNNGDN) != isinstance(state.attention, Qwen38TTNNGDNRowsState):
        raise TypeError(f"layer {layer.layer_index} verify attention state is {type(state.attention).__name__}")
    if (layer.ple is None) != (state.ple is None):
        raise ValueError("PLE rows state must be present exactly on the PLE layer")
    if state.moe.weights is not layer.mlp.weights or state.moe.rows != moe_rows:
        raise ValueError(
            f"verify MoE must be a rows-{moe_rows} instance over this layer's weights, got rows-{state.moe.rows}"
        )
    if (state.moe_input is None) != (state.moe.rows == CHUNK_ROWS):
        raise ValueError("verify MoE input slice must be present exactly when the MoE takes fewer than 32 rows")
    if state.gdn_step_anchor is not gdn_step_anchor:
        raise ValueError(
            f"layer {layer.layer_index} verify state gdn_step_anchor is {state.gdn_step_anchor}, expected {gdn_step_anchor}"
        )


def _validate_verify_state(model: Qwen38TTNNTextModel, verify: Qwen38TTNNVerifyState) -> None:
    if not isinstance(verify, Qwen38TTNNVerifyState) or verify._owner is not model._state_owner:
        raise ValueError("verify state was not allocated by this model owner")
    if verify.drafts not in SUPPORTED_DRAFTS or verify.rows != verify.drafts + 1:
        raise ValueError(f"verify state has k={verify.drafts} rows={verify.rows}")
    if len(verify.layers) != BACKBONE_LAYERS or verify.rows_constants.rows != verify.rows:
        raise ValueError(f"verify state must hold {BACKBONE_LAYERS} layer states over the {verify.rows}-row constants")
    if verify.qsa_verify_constants.rows != verify.rows or verify.accept_constants.drafts != verify.drafts:
        raise ValueError("verify constants were built for another row count")
    if verify.moe_rows != resolve_moe_rows(verify.rows, verify.moe_rows):
        raise ValueError(f"verify MoE row count {verify.moe_rows} is not admitted for {verify.rows} rows")
    gdn_layers = {layer.layer_index for layer in model.layers if isinstance(layer.attention, Qwen38TTNNGDN)}
    if not verify.gdn_step_anchor_layers <= gdn_layers:
        raise ValueError(
            f"GDN step anchor layers {sorted(verify.gdn_step_anchor_layers - gdn_layers)} are not GDN layers"
        )
    for layer, layer_state in zip(model.layers, verify.layers):
        _validate_layer_verify_state(
            layer,
            layer_state,
            verify.rows,
            verify.moe_rows,
            gdn_step_anchor=layer.layer_index in verify.gdn_step_anchor_layers,
        )
    model.model_io.embedding.validate_token_row(verify.token_row, label="verify token row")
    if _shape(verify.draft_lanes) != TOKEN_ROW_SHAPE or verify.draft_lanes.dtype != ttnn.float32:
        raise RuntimeError(
            f"verify draft lanes must be FP32 {TOKEN_ROW_SHAPE}, got {tensor_metadata(verify.draft_lanes)}"
        )
    if _shape(verify.accepted) != (1, 1, 1, 1) or verify.accepted.dtype != ttnn.float32:
        raise RuntimeError(f"verify accept scalar must be FP32 [1,1,1,1], got {tensor_metadata(verify.accepted)}")
    if not verify.ple_rows.active:
        raise RuntimeError("verify PLE rows were released")
    if verify.alignment is not None:
        _validate_layer_verify_state(
            verify.alignment.layer, verify.alignment.verify_state, verify.rows, verify.moe_rows
        )
        if _shape(verify.alignment.residual) != MTP_RESIDUAL_SHAPE:
            raise RuntimeError(
                f"alignment residual must be {MTP_RESIDUAL_SHAPE}, got {tensor_metadata(verify.alignment.residual)}"
            )
    if verify.split is not None:
        split = verify.split
        if not isinstance(split, Qwen38TTNNVerifySplit):
            raise TypeError("verify split must be a Qwen38TTNNVerifySplit")
        for name, tensor, shape, dtype, layout in (
            (
                "candidates readback",
                split.candidates_readback,
                (1, 1, verify.rows, CANDIDATE_LANES_PER_ROW),
                ttnn.float32,
                ttnn.ROW_MAJOR_LAYOUT,
            ),
            ("host accept tile", split.accept_tile, (1, 1, 1, 1), ttnn.float32, ttnn.TILE_LAYOUT),
            ("host accept index", split.accept_index, (1, 1, 1, 1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            ("host next token", split.next_token, (1, 1, 1, 1), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT),
            ("host alignment tokens", split.alignment_tokens, TOKEN_ROW_SHAPE, ttnn.float32, ttnn.ROW_MAJOR_LAYOUT),
            ("accept statistics", split.statistics, mtp_accept_module.STATS_SHAPE, ttnn.float32, ttnn.ROW_MAJOR_LAYOUT),
        ):
            if _shape(tensor) != shape or tensor.dtype != dtype or tensor.layout != layout:
                raise RuntimeError(
                    f"verify split {name} must be {dtype} {layout} {shape}, got {tensor_metadata(tensor)}"
                )


def _validate_mtp_components(model: Qwen38TTNNTextModel, mtp_components) -> tuple[Any, Any, Any]:
    layer, input_mixer, final_mixer = (
        mtp_components.decoder_layer,
        mtp_components.input_mixer,
        mtp_components.final_mixer,
    )
    if not isinstance(layer, Qwen38TTNNDecoderLayer) or layer.namespace is not Qwen38TTNNLayerNamespace.MTP:
        raise TypeError("MTP components must carry the MTP-namespace decoder layer")
    if layer.layer_type is not Qwen38TTNNLayerType.QSA:
        raise TypeError("the MTP decoder layer must be the QSA layer")
    if not isinstance(input_mixer, Qwen38TTNNMTPInput) or not isinstance(final_mixer, Qwen38TTNNFinalMixer):
        raise TypeError("MTP components must carry the exact input and final mixers")
    if final_mixer.weights.namespace != Qwen38TTNNLayerNamespace.MTP.value:
        raise ValueError("the MTP alignment needs the MTP-namespace final mixer")
    for name, component in (("MTP layer", layer), ("MTP input mixer", input_mixer), ("MTP final mixer", final_mixer)):
        if component.mesh_contract != model.mesh_contract:
            raise ValueError(f"{name} belongs to a different physical mesh contract")
    if layer.attention.allocated_context != model.allocated_context:
        raise ValueError("the MTP QSA layer must share the target's cache capacity")
    return layer, input_mixer, final_mixer


def _allocate_alignment_generic_state(
    mtp_layer: Qwen38TTNNDecoderLayer, state: Qwen38TTNNTextModelGenericState, mtp_pools: Any
) -> Qwen38TTNNDecoderLayerGenericState:
    """The MTP layer's generic state: flat, or on ``mtp_pools`` with ``state``'s paging and its page table object."""

    if state.paging is None:
        return mtp_layer.allocate_generic_state()
    return mtp_layer.allocate_generic_state(state.paging, mtp_pools, state.page_table)


def _one_user_solve(model, state, layers, alignment, rows: int) -> Any:
    """``fused.gdn_rows_solve.LaneResources`` of one user when the pass's QSA layers run the lane programs (``fused.qsa_lanes``):
    every boundary is a ``fused.gr_span`` program and the caches are the flat ones. Their landing buffers are the
    transient L1 group's: the owner of the chain allocates it around the passes (``fused.transient_l1``)."""

    mesh = model.mesh_device
    if (
        alignment is None
        or not fused_kernels.gr_span.serves(mesh, rows)
        or getattr(model, "_position_derive", None) is None
    ):
        return None
    if (
        not all(moe.tile_io for moe in (layers[0].moe, alignment.verify_state.moe))
        or alignment.final_mixer.span_read is None
    ):
        return None
    qsa = [(layer.attention, own.attention) for layer, own in zip(model.layers, state.layers)]
    qsa.append((alignment.layer.attention, alignment.generic_state.attention))
    qsa = [pair for pair in qsa if isinstance(pair[0], qsa_module.Qwen38TTNNQSA)]
    solves = [
        fused_kernels.gdn_rows_scan.solves(fused_kernels.gdn_rows_scan.buffers_of(own.attention))
        for layer, own in zip(model.layers, layers)
        if isinstance(layer.attention, Qwen38TTNNGDN)
    ]
    if (
        os.environ.get(ROWS_LANES_ENV, "1") == "0"
        or not all(solves)
        or not all(a.rows_lanes_serve(own, rows) for a, own in qsa)
    ):
        return None
    if not fused_kernels.lane_ccl.prepare(mesh, fused_kernels.transient_l1.group(mesh), rows=rows):
        return None
    solve = fused_kernels.gdn_rows_solve.lane_resources(mesh, 1)
    fused_kernels.expert_rows.Prediction.prepare(mesh, solve.idle)
    fused_kernels.gr_span.resources(mesh).pack_in_l1()
    return solve


def allocate_verify_state(
    model: Qwen38TTNNTextModel,
    state: Qwen38TTNNTextModelGenericState,
    *,
    drafts: int = DEFAULT_DRAFTS,
    mtp_components=None,
    gdn_step_anchor_layers: Sequence[int] = (),
    candidates_constants: Qwen38TTNNSamplingCandidateConstants | None = None,
    mtp_pools: Any = None,
    alignment_generic_state: Qwen38TTNNDecoderLayerGenericState | None = None,
) -> Qwen38TTNNVerifyState:
    """Allocate the verify constants and every layer's verify buffers beside ``state`` (before any capture).

    ``alignment_generic_state``: another verify state's MTP layer generic state to SHARE instead of allocating one
    (a second drafting chain over the same model state, e.g. k = 5 beside k = 4): the committed history is one; the
    window is the chain's.  The sharing state does not release it (``owns_generic_state`` False); the active chain's
    commit writes it and the other chain's verify window is stale until its next pass starts from it.

    ``mtp_pools`` (the MTP QSA layer's :meth:`Qwen38TTNNQSA.allocate_paged_pools`): required when ``state`` is paged,
    and only then; the MTP layer's generic state runs on them with ``state``'s paging and its one page table object
    (a table write reaches the MTP layer too).  Unused with ``alignment_generic_state``, which is already built.

    ``mtp_components`` (the builder's ``decoder_layer`` / ``input_mixer`` / ``final_mixer``) enables the alignment
    rows; without it the pass reports ``first_draft = None`` and skips the MTP layer. ``gdn_step_anchor_layers`` names
    the GDN layers whose commits use the 1-row FP32 step recurrence; ``candidates_constants`` adds the split verify's
    buffers (:class:`Qwen38TTNNVerifySplit`).
    """

    if drafts not in SUPPORTED_DRAFTS:
        raise ValueError(f"MTP v2 verify admits k in {SUPPORTED_DRAFTS}, got {drafts!r}")
    if not isinstance(state, Qwen38TTNNTextModelGenericState) or state._owner is not model._state_owner:
        raise ValueError("generic text-model state was not allocated by this model owner")
    if model.rope_table is None or model.qsa_position_constants is None:
        raise RuntimeError("generic constants are missing; allocate the generic state through this owner")
    rows = drafts + 1
    moe_rows = moe_rows_for(rows)
    anchor_layers = frozenset(int(index) for index in gdn_step_anchor_layers)
    gdn_layers = {layer.layer_index for layer in model.layers if isinstance(layer.attention, Qwen38TTNNGDN)}
    if any(isinstance(index, bool) or type(index) is not int for index in gdn_step_anchor_layers) or not (
        anchor_layers <= gdn_layers
    ):
        raise ValueError(f"GDN step anchor layers must be GDN layer indices, got {list(gdn_step_anchor_layers)!r}")
    mtp = None if mtp_components is None else _validate_mtp_components(model, mtp_components)
    if mtp_pools is not None and (mtp is None or state.paging is None):
        raise ValueError("mtp_pools need the MTP alignment components and a paged generic state")
    if mtp is not None and state.paging is not None and mtp_pools is None and alignment_generic_state is None:
        raise ValueError("a paged generic state needs the MTP layer's pools (mtp_pools)")
    gdn = next(layer.attention for layer in model.layers if layer.layer_type is Qwen38TTNNLayerType.GDN)
    qsa = next(layer.attention for layer in model.layers if layer.layer_type is Qwen38TTNNLayerType.QSA)
    mesh_device, mesh_contract = model.mesh_device, model.mesh_contract
    actions: list[tuple[str, Callable[[], Any]]] = []
    try:
        rows_constants = gdn.allocate_rows_constants(rows)
        actions.append(("GDN rows constants", rows_constants.deallocate))
        chunk_constants = qsa_module.Qwen38TTNNQSAChunkConstants.build(
            mesh_device, mesh_contract, qsa.allocated_compressed_blocks
        )
        actions.append(("QSA chunk constants", chunk_constants.deallocate))
        verify_constants = qsa_module.Qwen38TTNNQSAVerifyConstants.build(
            mesh_device, mesh_contract, chunk_constants, rows=rows
        )
        actions.append(("QSA verify constants", verify_constants.deallocate))
        accept_constants = Qwen38TTNNAcceptConstants.build(mesh_device, mesh_contract, drafts=drafts)
        actions.append(("accept constants", accept_constants.deallocate))
        layers: list[Qwen38TTNNVerifyLayerState] = []
        for layer in model.layers:
            layer_state = _allocate_layer_verify_state(
                layer,
                rows,
                rows_constants,
                moe_rows=moe_rows,
                gdn_step_anchor=layer.layer_index in anchor_layers,
            )
            layers.append(layer_state)
            actions.append(
                (
                    f"layer {layer.layer_index} verify state",
                    lambda layer=layer, layer_state=layer_state: _release_layer_verify_state(layer, layer_state),
                )
            )
        token_row = model.model_io.embedding.upload_token_row(0)
        actions.append(("verify token row", lambda: _deallocate(token_row)))
        draft_lanes = _upload_replicated(
            mesh_device,
            mesh_contract,
            torch.full(TOKEN_ROW_SHAPE, float(ZERO_EMBEDDING_TOKEN)),
            ttnn.float32,
            ttnn.ROW_MAJOR_LAYOUT,
            label="verify draft lanes",
        )
        actions.append(("verify draft lanes", lambda: _deallocate(draft_lanes)))
        accepted = _upload_replicated(
            mesh_device,
            mesh_contract,
            torch.full((1, 1, 1, 1), float(rows - 1)),
            ttnn.float32,
            ttnn.TILE_LAYOUT,
            label="verify accept scalar",
        )
        actions.append(("verify accept scalar", lambda: _deallocate(accepted)))
        for layer, layer_state in zip(model.layers, layers):
            if isinstance(layer.attention, Qwen38TTNNGDN):
                layer.attention.bind_rows_accept(layer_state.attention, accepted)
        ple_layer, ple_state = model.layers[PLE_CHECKPOINT_LAYER], layers[PLE_CHECKPOINT_LAYER].ple
        if ple_layer.ple is None or ple_state is None:
            raise RuntimeError("checkpoint layer 1 PLE owner/rows state is unavailable")
        ple_rows = ple_layer.ple.prepare_rows_input([0] * rows, ple_state)
        actions.append(("verify PLE rows", ple_rows.release))
        alignment = None
        if mtp is not None:
            mtp_layer, input_mixer, final_mixer = mtp
            if alignment_generic_state is not None:
                generic_state = alignment_generic_state  # shared with the owning chain's verify state
            else:
                generic_state = _allocate_alignment_generic_state(mtp_layer, state, mtp_pools)
                actions.append(("MTP layer generic state", lambda: mtp_layer.release_generic_state(generic_state)))
            mtp_verify = _allocate_layer_verify_state(mtp_layer, rows, rows_constants, moe_rows=moe_rows)
            actions.append(("MTP layer verify state", lambda: _release_layer_verify_state(mtp_layer, mtp_verify)))
            residual = _allocate_hidden_sharded_zeros(
                mesh_device, mesh_contract, MTP_RESIDUAL_SHAPE, label="MTP alignment residual"
            )
            actions.append(("MTP alignment residual", lambda: _deallocate(residual)))
            first_embedding = None
            if fused_kernels.greedy_rows.serves(mesh_device, rows) and _decode_table(model) is not None:
                fused_kernels.greedy_rows.resources(mesh_device)  # before any capture
                first_embedding = _allocate_hidden_sharded_zeros(
                    mesh_device, mesh_contract, (1, 1, 1, LOCAL_HIDDEN_SIZE), label="first draft embedding"
                )
                actions.append(("first draft embedding", lambda: _deallocate(first_embedding)))
            alignment = Qwen38TTNNVerifyAlignment(
                mtp_layer,
                input_mixer,
                final_mixer,
                generic_state,
                mtp_verify,
                residual,
                first_embedding,
            )
        solve = _one_user_solve(model, state, tuple(layers), alignment, rows)
        if solve is not None and fused_kernels.ple_rows.serves(mesh_device, rows):
            ple_layer.ple.prepare_rows_program()
        if fused_kernels.gr_span.serves(mesh_device, rows):
            # constants and counters precede any capture
            fused_kernels.gr_span.resources(mesh_device).reserve_preload(
                fused_kernels.split_routed.ROUTER_RUN_BYTES, transient=solve is not None
            )
            if fused_kernels.qsa_rows_attend.serves(mesh_device, rows):
                fused_kernels.qsa_rows_attend.resources(mesh_device)
        split = None
        if candidates_constants is not None:
            split = Qwen38TTNNVerifySplit.allocate(mesh_device, mesh_contract, candidates_constants, rows=rows)
            actions.append(("verify split buffers", split.deallocate))
        verify = Qwen38TTNNVerifyState(
            drafts=drafts,
            rows=rows,
            rows_constants=rows_constants,
            qsa_chunk_constants=chunk_constants,
            qsa_verify_constants=verify_constants,
            accept_constants=accept_constants,
            layers=tuple(layers),
            token_row=token_row,
            draft_lanes=draft_lanes,
            ple_rows=ple_rows,
            accepted=accepted,
            alignment=alignment,
            moe_rows=moe_rows,
            gdn_step_anchor_layers=anchor_layers,
            split=split,
            _owner=model._state_owner,
            solve=solve,
        )
        _validate_verify_state(model, verify)
        return verify
    except BaseException as error:
        _run_cleanup("verify state allocation", list(reversed(actions)), primary=error)
        raise


def release_verify_state(model: Qwen38TTNNTextModel, verify: Qwen38TTNNVerifyState) -> None:
    _validate_verify_state(model, verify)
    actions: list[tuple[str, Callable[[], Any]]] = []
    if verify.split is not None:
        actions.append(("verify split buffers", verify.split.deallocate))
    if verify.alignment is not None:
        alignment = verify.alignment
        actions.append(("MTP alignment residual", lambda: _deallocate(alignment.residual)))
        actions.append(("first draft embedding", lambda: _deallocate(alignment.first_embedding)))
        actions.append(
            ("MTP layer verify state", lambda: _release_layer_verify_state(alignment.layer, alignment.verify_state))
        )
        actions.append(
            ("MTP layer generic state", lambda: alignment.layer.release_generic_state(alignment.generic_state))
        )
    actions.append(("verify PLE rows", verify.ple_rows.release))
    actions.append(("verify accept scalar", lambda: _deallocate(verify.accepted)))
    actions.append(("verify draft lanes", lambda: _deallocate(verify.draft_lanes)))
    actions.append(("verify token row", lambda: _deallocate(verify.token_row)))
    for layer, layer_state in reversed(tuple(zip(model.layers, verify.layers))):
        actions.append(
            (
                f"layer {layer.layer_index} verify state",
                lambda layer=layer, layer_state=layer_state: _release_layer_verify_state(layer, layer_state),
            )
        )
    actions.append(("accept constants", verify.accept_constants.deallocate))
    actions.append(("QSA verify constants", verify.qsa_verify_constants.deallocate))
    actions.append(("QSA chunk constants", verify.qsa_chunk_constants.deallocate))
    actions.append(("GDN rows constants", verify.rows_constants.deallocate))
    _run_cleanup("verify state", actions)


def seed_verify_state_inplace(
    model: Qwen38TTNNTextModel, state: Qwen38TTNNTextModelGenericState, verify: Qwen38TTNNVerifyState, *, position: int
) -> None:
    """Eager mode switch (1-row generic decode at host-known ``P`` -> verify): the GDN FIR histories from the
    rings, the PLE history and n-gram context from the nine slots, the QSA raw histories from the raw-key rings
    (the alignment layer's from its own generic state, which the caller advanced to ``P`` as well).  The first
    pass afterwards runs with ``catch_up=False``; ``accepted`` is set to ``rows - 1`` for the record."""

    _validate_verify_state(model, verify)
    if isinstance(position, bool) or type(position) is not int or position < 0:
        raise ValueError(f"verify seed needs a non-negative int position, got {position!r}")
    if state.position.read() != position:
        raise RuntimeError(f"device position is {state.position.read()}, the caller says {position}")
    clock = time.perf_counter_ns if MEAS_SUBSEGMENTS_ON else None
    kinds = {"seed_gdn": 0, "seed_qsa": 0}
    for layer, layer_state, layer_verify in zip(model.layers, state.layers, verify.layers):
        started = clock() if clock else 0
        _seed_layer(layer, layer_state, layer_verify, position=position)
        if clock:
            kinds["seed_gdn" if isinstance(layer.attention, Qwen38TTNNGDN) else "seed_qsa"] += clock() - started
    started = clock() if clock else 0
    if verify.alignment is not None:
        _seed_layer(
            verify.alignment.layer, verify.alignment.generic_state, verify.alignment.verify_state, position=position
        )
    write_verify_accepted(model, verify, verify.rows - 1)
    accepted_ns = clock() if clock else 0
    # the commit-free GDN form reads slot `accepted`: the committed state and history go there (after the write above)
    for layer, layer_state, layer_verify in zip(model.layers, state.layers, verify.layers):
        if isinstance(layer.attention, Qwen38TTNNGDN):
            layer.attention.seed_rows_commit_free(layer_state.attention, layer_verify.attention, verify.accepted)
    _forget_guesses(verify)
    if clock:
        MEAS_SUBSEGMENTS.update(kinds, seed_alignment=accepted_ns - started, seed_commit_free=clock() - accepted_ns)


def _forget_guesses(verify) -> None:
    """The layers' guesses of experts as before any request (``fused.expert_rows.forget``)."""

    states = [*verify.layers, *([] if verify.alignment is None else [verify.alignment.verify_state])]
    guesses = [state.moe.expert_guess for state in states if getattr(state.moe, "expert_guess", None) is not None]
    if guesses:
        fused_kernels.expert_rows.forget(guesses)


def _seed_layer(layer, generic_state, layer_verify: Qwen38TTNNVerifyLayerState, *, position: int) -> None:
    if isinstance(layer.attention, Qwen38TTNNGDN):
        layer.attention.sync_rows_history_from_state(generic_state.attention, layer_verify.attention)
    else:
        layer.attention.sync_verify_raw_history_from_ring(
            generic_state.attention, layer_verify.attention, position=position
        )
    if layer_verify.ple is not None:
        layer_verify.ple.load_from_state(generic_state.ple)


SEED_TRACE = os.environ.get("QWEN38_MTP_SEED_TRACE", "1").strip() != "0"
SEED_RESIDUES = gdn_module.CONV_KERNEL_SIZE  # P mod 4 picks the GDN ring window and the QSA raw-key slots


@dataclass
class Qwen38TTNNSeedTraces:
    """The seed's programs captured once per position residue. ``slice_order`` is the GDN states' recurrent order
    every capture started from (a replay needs the same order); the host bookkeeping the eager seed sets is applied
    after each replay."""

    trace_ids: dict[int, int]
    slice_order: tuple[bool, ...]

    def ids(self) -> list[int]:
        return [self.trace_ids[residue] for residue in sorted(self.trace_ids)]


def _seed_triples(model, state, verify) -> list[tuple[Any, Any, Qwen38TTNNVerifyLayerState]]:
    triples = list(zip(model.layers, state.layers, verify.layers))
    if verify.alignment is not None:
        alignment = verify.alignment
        triples.append((alignment.layer, alignment.generic_state, alignment.verify_state))
    return triples


def _seed_gdn_states(model, state, verify) -> list[Any]:
    return [
        generic_state.attention
        for layer, generic_state, _ in _seed_triples(model, state, verify)
        if isinstance(layer.attention, Qwen38TTNNGDN)
    ]


def _commit_free_pairs(model, state, verify) -> list[tuple[Any, Any]]:
    """(GDN state, fold buffers) of the layers whose seed takes the commit-free form (it switches them to the tile
    order)."""

    pairs = []
    for layer, layer_state, layer_verify in zip(model.layers, state.layers, verify.layers):
        if isinstance(layer.attention, Qwen38TTNNGDN):
            scan = fused_kernels.gdn_rows_scan.buffers_of(layer_verify.attention)
            if scan is not None and getattr(scan, "cand", None) is not None:
                pairs.append((layer_state.attention, scan))
    return pairs


def _slice_order(pairs) -> tuple[bool, ...]:
    return tuple(
        gdn_state.recurrent_slice is not None and gdn_state.recurrent is gdn_state.recurrent_slice
        for gdn_state, _ in pairs
    )


def _seed_programs(model, state, verify, *, residue: int) -> None:
    """The device programs of :func:`seed_verify_state_inplace` at a position of residue ``residue``, the accept
    scalar already written (no layer seed reads it)."""

    for layer, generic_state, layer_verify in _seed_triples(model, state, verify):
        _seed_layer(layer, generic_state, layer_verify, position=residue)
    for layer, layer_state, layer_verify in zip(model.layers, state.layers, verify.layers):
        if isinstance(layer.attention, Qwen38TTNNGDN):
            layer.attention.seed_rows_commit_free(layer_state.attention, layer_verify.attention, verify.accepted)
    _forget_guesses(verify)


def _seed_host_bookkeeping(model, state, verify) -> None:
    """What the eager seed leaves on the host: the tile order live, the fold's accept scalar, the PLE contexts."""

    for gdn_state, scan in _commit_free_pairs(model, state, verify):
        if gdn_state.recurrent_slice is not None:
            gdn_state.recurrent = gdn_state.recurrent_tile
        scan.accepted = verify.accepted
    for _, generic_state, layer_verify in _seed_triples(model, state, verify):
        if layer_verify.ple is not None:
            context = generic_state.ple.token_context
            layer_verify.ple.token_context = None if context is None else tuple(int(v) for v in context[0])


def capture_seed(
    model: Qwen38TTNNTextModel,
    state: Qwen38TTNNTextModelGenericState,
    verify: Qwen38TTNNVerifyState,
    *,
    guard: Callable[[str], AbstractContextManager[Any]],
    cq_id: int = 0,
) -> Qwen38TTNNSeedTraces:
    """Capture the seed's programs at every position residue from the slice order (the 1-row decode's); the GDN ring
    phases, recurrent orders and the seed's host bookkeeping are restored afterwards. Capture records without
    executing."""

    _validate_verify_state(model, verify)
    gdn_states = _seed_gdn_states(model, state, verify)
    pairs = _commit_free_pairs(model, state, verify)
    ples = [entry[2].ple for entry in _seed_triples(model, state, verify) if entry[2].ple is not None]
    saved_states = [(gdn_state.recurrent, gdn_state.conv_phase) for gdn_state in gdn_states]
    saved_scans = [scan.accepted for _, scan in pairs]
    saved_ples = [ple.token_context for ple in ples]
    trace_ids: dict[int, int] = {}
    try:
        for residue in range(SEED_RESIDUES):
            for gdn_state in gdn_states:
                gdn_state.conv_phase = residue
            for gdn_state, _ in pairs:
                if gdn_state.recurrent_slice is not None:
                    gdn_state.recurrent = gdn_state.recurrent_slice
            slice_order = _slice_order(pairs)
            with corruptible_allocation_scope(model.mesh_device):

                def _body(residue=residue):
                    with guard(f"seed capture residue={residue}"):
                        _seed_programs(model, state, verify, residue=residue)

                trace_ids[residue], _ = _capture_trace(model.mesh_device, cq_id, _body)
    except BaseException:
        for trace_id in trace_ids.values():
            ttnn.release_trace(model.mesh_device, trace_id)
        raise
    finally:
        for gdn_state, (recurrent, conv_phase) in zip(gdn_states, saved_states):
            gdn_state.recurrent, gdn_state.conv_phase = recurrent, conv_phase
        for (_, scan), accepted in zip(pairs, saved_scans):
            scan.accepted = accepted
        for ple, context in zip(ples, saved_ples):
            ple.token_context = context
    return Qwen38TTNNSeedTraces(trace_ids=trace_ids, slice_order=slice_order)


def seed_verify_state_traced(
    model: Qwen38TTNNTextModel,
    state: Qwen38TTNNTextModelGenericState,
    verify: Qwen38TTNNVerifyState,
    traces: Qwen38TTNNSeedTraces,
    *,
    position: int,
    enqueue: Callable[[int], Any],
) -> str | None:
    """:func:`seed_verify_state_inplace` as one replay when the host state matches the capture's (every GDN ring at
    phase ``P mod 4``, the recurrent orders the captures started from); returns None, or why the eager seed runs."""

    _validate_verify_state(model, verify)
    residue = position % SEED_RESIDUES
    gdn_states = _seed_gdn_states(model, state, verify)
    if any(gdn_state.conv_phase != residue for gdn_state in gdn_states):
        return f"ring phases {sorted({g.conv_phase for g in gdn_states})} at residue {residue}"
    if _slice_order(_commit_free_pairs(model, state, verify)) != traces.slice_order:
        return "recurrent order differs from the capture's"
    write_verify_accepted(model, verify, verify.rows - 1)
    enqueue(traces.trace_ids[residue])
    _seed_host_bookkeeping(model, state, verify)
    return None


def write_verify_accepted(model: Qwen38TTNNTextModel, verify: Qwen38TTNNVerifyState, accepted: int) -> None:
    """Host write of the accept scalar (outside any trace)."""

    if isinstance(accepted, bool) or type(accepted) is not int or not 0 <= accepted < verify.rows:
        raise ValueError(f"accept count must be an int in [0,{verify.rows}), got {accepted!r}")
    host = ttnn.from_torch(
        torch.full((1, 1, 1, 1), float(accepted)),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=replicate_tensor_2d_mesh_mapper(model.mesh_device),
    )
    ttnn.copy_host_to_device_tensor(host, verify.accepted)


def write_verify_inputs(
    model: Qwen38TTNNTextModel, verify: Qwen38TTNNVerifyState, tokens: Sequence[int], *, pulled: bool = False
) -> tuple[tuple[int, int] | None, ...]:
    """Host writes of one pass's inputs (outside any trace): the R tokens ``[t_P, d_1 .. d_k]`` into the token row,
    the k drafts into the draft lanes, and their n-gram rows (looked up from the PLE rows state's committed
    context) into the persistent PLE rows.  Returns the R + 1 contexts (``contexts[c]`` after committing c rows).
    ``pulled``: as :func:`write_verify_ple_rows`'s."""

    _validate_verify_state(model, verify)
    tokens = [int(token) for token in tokens]
    if len(tokens) != verify.rows:
        raise ValueError(f"a k={verify.drafts} verify pass takes {verify.rows} tokens, got {len(tokens)}")
    ple = model.layers[PLE_CHECKPOINT_LAYER].ple
    ple_state = verify.layers[PLE_CHECKPOINT_LAYER].ple
    if ple is None or ple_state is None:
        raise RuntimeError("checkpoint layer 1 PLE owner/rows state is unavailable")
    replicate = replicate_tensor_2d_mesh_mapper(model.mesh_device)
    ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(
            model.model_io.embedding.host_verify_token_rows(tokens),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=replicate,
        ),
        verify.token_row,
    )
    drafts = torch.full(TOKEN_ROW_SHAPE, float(ZERO_EMBEDDING_TOKEN))
    drafts[..., : verify.drafts] = torch.tensor(tokens[1:], dtype=torch.float32)
    ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(drafts, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=replicate),
        verify.draft_lanes,
    )
    return write_verify_ple_rows(model, verify, tokens, pulled=pulled)


@dataclass(frozen=True)
class Qwen38TTNNPLEEarlyRows:
    """The NEXT pass's first two PLE rows, looked up under the draft: ``tokens`` = ``(t', d_1)`` from the verify
    readback row's fixed lanes (:class:`Qwen38TTNNEarlyRowsReader`), whose rows are in the upload's host tensor, ``contexts`` the
    three n-gram contexts (``contexts[0]`` = the context the pass commits to, ``contexts[2]`` = the one rows 2..k
    continue from).  :func:`write_verify_ple_rows` takes them beside the pass's tokens."""

    tokens: tuple[int, int]
    contexts: tuple[tuple[int, int] | None, ...]


def lookup_verify_ple_rows_early(
    model: Qwen38TTNNTextModel, verify: Qwen38TTNNVerifyState, *, accepted: int, next_token: int, first_draft: int
) -> Qwen38TTNNPLEEarlyRows | None:
    """Rows 0-1 of the next pass from this pass's verify lanes ``(a, t', d_1)``, before its pass row: the context
    they chain from is ``verify.ple_rows.contexts[a + 1]`` (what :func:`commit_verify_host` sets after the row).
    None when the lanes carry no first draft (the chain refuses such a pass at the row)."""

    if first_draft == ZERO_EMBEDDING_TOKEN or next_token == ZERO_EMBEDDING_TOKEN:
        return None
    contexts = verify.ple_rows.contexts
    if isinstance(accepted, bool) or type(accepted) is not int or not 0 <= accepted < verify.rows:
        raise RuntimeError(f"early rows need 0 <= accepted < {verify.rows}, got {accepted!r}")
    if len(contexts) != verify.rows + 1:
        raise RuntimeError(f"early rows need this pass's {verify.rows + 1} PLE contexts, got {len(contexts)}")
    ple = model.layers[PLE_CHECKPOINT_LAYER].ple
    if ple is None:
        raise RuntimeError("checkpoint layer 1 PLE owner is unavailable")
    tokens = (int(next_token), int(first_draft))
    words, early_contexts = ple.host_words(tokens, contexts[accepted + 1])
    _ple_stage(model, verify).write(0, words)  # the previous upload left it when it was enqueued
    return Qwen38TTNNPLEEarlyRows(tokens, early_contexts)


class _PLEHostStage:
    """The persistent host tensor of one verify's PLE rows upload.  Built once with the same
    ``ttnn.from_torch(ShardTensor2dMesh dims=(None,3))`` the per-pass path used; each pass then rewrites the bytes of its
    per-device host shards in place (``host_buffer().get_shard`` views, ``[rows, 320]`` bf16 = ``[rows, 640]`` bytes per
    device) and ``ttnn.copy_host_to_device_tensor`` writes the same tensor.  The per-device bytes are the ones
    ``ShardTensor2dMesh`` would cut from the same rows; :meth:`__init__` proves that on a random tensor and refuses
    otherwise."""

    def __init__(self, model: Qwen38TTNNTextModel, rows: int) -> None:
        self.rows = rows
        width = ple_module.EMBEDDING_WIDTH
        mapper = ttnn.ShardTensor2dMesh(model.mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 3))

        def build(source: torch.Tensor):
            return ttnn.from_torch(source, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mapper)

        self.host = build(torch.zeros(1, 1, rows, width, dtype=torch.bfloat16))
        buffer = self.host.host_buffer()
        self._shards = []  # keep the HostBuffer objects alive beside the views
        self.views: list[np.ndarray] = []
        self.shards: list[torch.Tensor] = []  # the same memory
        columns = MESH_SHAPE[1]
        self.per_device = width // columns
        for coord_row in range(MESH_SHAPE[0]):
            for coord_col in range(columns):
                shard = buffer.get_shard(ttnn.MeshCoordinate(coord_row, coord_col))
                if shard is None:
                    raise RuntimeError("PLE host stage: a mesh coordinate has no host shard")
                seen = np.from_dlpack(shard)
                address = seen.__array_interface__["data"][0]
                view = np.frombuffer((ctypes.c_uint8 * seen.size).from_address(address), dtype=np.uint8)
                if view.size != rows * self.per_device * 2:
                    raise RuntimeError(
                        f"PLE host stage: shard holds {view.size} bytes, expected {rows * self.per_device * 2}"
                    )
                self._shards.append(shard)
                self.views.append(view.view(np.int64).reshape(rows, self.per_device // 4))
                self.shards.append(torch.from_numpy(self.views[-1]))
        probe = torch.randn(1, 1, rows, width).to(torch.bfloat16)
        self.write(0, probe.view(torch.int16).numpy().view(np.int64).reshape(rows, width // 4))
        reference = ttnn.get_device_tensors(build(probe))
        staged = ttnn.get_device_tensors(self.host)
        if len(staged) != len(reference) or not all(
            torch.equal(ttnn.to_torch(a), ttnn.to_torch(b)) for a, b in zip(staged, reference)
        ):
            raise RuntimeError("PLE host stage: in-place shard bytes differ from ShardTensor2dMesh")

    def write(self, first_row: int, words: np.ndarray) -> None:
        """Rewrite stage rows ``first_row ..`` from the bf16 rows' int64 words ``[n, 640]``."""

        end, width = first_row + len(words), self.per_device // 4
        for index, view in enumerate(self.views):
            view[first_row:end] = words[:, index * width : (index + 1) * width]


_PLE_STAGES: dict[int, tuple[Any, _PLEHostStage]] = {}
_VALIDATED_VERIFY: dict[int, Any] = {}


def _ple_stage(model: Qwen38TTNNTextModel, verify: Qwen38TTNNVerifyState) -> _PLEHostStage:
    tensor = verify.ple_rows.embedding_rows
    entry = _PLE_STAGES.get(id(tensor))
    if entry is None or entry[0] is not tensor:
        entry = _PLE_STAGES[id(tensor)] = (tensor, _PLEHostStage(model, verify.rows))
    return entry[1]


def ple_request_proof(model: Qwen38TTNNTextModel, when: str, *, defer_after: bool = False) -> None:
    """Re-prove the identity of every PLE table file the reads touched (a request's start and end), discharging the
    proofs the deferred reads left.  ``defer_after``: the reads that follow defer their proofs to the next call of this
    (the request start sets it, the request end leaves it off, so reads outside a request prove inline)."""

    ple = model.layers[PLE_CHECKPOINT_LAYER].ple
    lookup = ple.resident_lookup if defer_after else getattr(ple, "_resident_lookup", None)
    if lookup is not None:
        lookup.prove_touched(when)
        lookup.defer_proofs = defer_after


_REPLICATE_MAPPERS: dict[int, tuple[Any, Any]] = {}


def _replicate_mapper(mesh_device):
    """The replicated mesh mapper, built once per mesh."""

    cached = _REPLICATE_MAPPERS.get(id(mesh_device))
    if cached is None or cached[0] is not mesh_device:
        cached = (mesh_device, replicate_tensor_2d_mesh_mapper(mesh_device))
        _REPLICATE_MAPPERS[id(mesh_device)] = cached
    return cached[1]


def write_verify_ple_rows(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNVerifyState,
    tokens: Sequence[int],
    *,
    early: Qwen38TTNNPLEEarlyRows | None = None,
    validate: bool = True,
    upload: Callable[[Any, Any], Any] | None = None,
    pulled: bool = False,
) -> tuple[tuple[int, int] | None, ...]:
    """The per-pass host segment of a traced chain: only the PLE n-gram rows of the R tokens (the token row and
    the draft lanes were assembled on device by the draft body).  Looked up sequentially from the PLE rows state's
    committed context; returns the R + 1 contexts.  With ``early`` (rows 0-1 looked up under the previous draft,
    :func:`lookup_verify_ple_rows_early`) only rows 2..k are looked up, from ``early.contexts[2]``: the same rows,
    the same contexts, row for row, as the whole lookup. ``validate=False`` is the pass loop's form: the chain's
    traces were captured on the validated state. ``pulled``: for a run of the fused body, which takes the rows itself
    where the state has ``host_rows``."""

    if validate and _VALIDATED_VERIFY.get(id(verify)) is not verify:
        _validate_verify_state(model, verify)
        _VALIDATED_VERIFY[id(verify)] = verify
    tokens = [int(token) for token in tokens]
    if len(tokens) != verify.rows:
        raise ValueError(f"a k={verify.drafts} verify pass takes {verify.rows} tokens, got {len(tokens)}")
    ple = model.layers[PLE_CHECKPOINT_LAYER].ple
    ple_state = verify.layers[PLE_CHECKPOINT_LAYER].ple
    if ple is None or ple_state is None:
        raise RuntimeError("checkpoint layer 1 PLE owner/rows state is unavailable")
    started = time.perf_counter_ns() if MEAS_SUBSEGMENTS_ON else 0
    first = 0  # of the rows looked up here: the early ones are in the stage
    if early is None:
        words, contexts = ple.host_words(tokens, ple_state.token_context)
    else:
        if early.tokens != tuple(tokens[:2]) or early.contexts[0] != ple_state.token_context:
            raise RuntimeError(
                f"early PLE rows were looked up for {early.tokens} from {early.contexts[0]}, the pass takes "
                f"{tuple(tokens[:2])} from {ple_state.token_context}"
            )
        first = len(early.tokens)
        words, contexts = ple.host_words(tokens[first:], early.contexts[first])
        contexts = early.contexts + contexts[1:]
    if MEAS_SUBSEGMENTS_ON:
        MEAS_SUBSEGMENTS["ple_rows_lookup"] = time.perf_counter_ns() - started
    stage = _ple_stage(model, verify)
    stage.write(first, words)
    if pulled and verify.ple_rows.host_rows is not None:
        verify.ple_rows.host_rows.send(stage.shards)
    else:
        (upload or ttnn.copy_host_to_device_tensor)(stage.host, verify.ple_rows.embedding_rows)
    verify.ple_rows.tokens = tuple(tokens)
    verify.ple_rows.contexts = contexts
    return contexts


def commit_verify_host(verify: Qwen38TTNNVerifyState, accepted: int, *, validate: bool = True) -> None:
    """Host bookkeeping after the readback: the PLE rows state's n-gram context moves to ``contexts[a + 1]``.
    ``validate=False`` is the pass loop's form, as :func:`write_verify_ple_rows`'s."""

    ple_state = verify.layers[PLE_CHECKPOINT_LAYER].ple
    if ple_state is None:
        raise RuntimeError("checkpoint layer 1 PLE rows state is unavailable")
    Qwen38TTNNPLE.commit_rows_host(ple_state, verify.ple_rows, accepted, validate=validate)


def _verify_readback(values, *, rows: int) -> Qwen38TTNNVerifyReadback:
    if values.numel() != READBACK_WIDTH:
        raise RuntimeError(f"verify readback has {values.numel()} lanes, expected {READBACK_WIDTH}")
    accepted, next_token, first_draft, *argmaxes = map(int, values.tolist())
    return Qwen38TTNNVerifyReadback(
        accepted=accepted,
        next_token=next_token,
        first_draft=None if first_draft == ZERO_EMBEDDING_TOKEN else first_draft,
        argmaxes=tuple(argmaxes[:rows]),
    )


def read_verify_output(output: Qwen38TTNNVerifyOutput, *, rows: int) -> Qwen38TTNNVerifyReadback:
    """Host readback (outside any trace) of the verify row from coordinate 0 (the eager warm; a traced pass reads
    :func:`read_pass_row`)."""

    if not output.active:
        raise RuntimeError("verify output tensors were released")
    return _verify_readback(ttnn.to_torch(ttnn.get_device_tensors(output.readback)[0]).reshape(-1), rows=rows)


# --------------------------------------------------------------------------- the body


@dataclass
class _VerifySpanCarry:
    """The next layer's attention input as the boundary program of the MoE half before it left it."""

    residual: Any  # the residual rows, updated in place from here on
    residual_owner: Any  # the tensor that owns their buffer
    injection: Any  # that attention half's coefficient rows
    full_hidden: Any = None  # a QSA layer of the generic form: its gathered input rows
    projected: Any = None  # a GDN layer, or a QSA layer on the lane programs: its landed input projection
    ahead: Any = None  # ``fused.lanes_ahead.Ahead``: more of its inputs (:func:`_rows_span_into`)


@dataclass(frozen=True)
class _LaneRows:
    """The QSA inputs of a pass whose QSA layers run ``fused.qsa_lanes`` as one user: a uint32 row whose first lane is the
    pass's position and the row of ones that marks the user active (borrowed); the programs derive the rest."""

    solve: Any  # ``fused.gdn_rows_solve.LaneResources`` of one user
    position_row: Any
    active_row: Any

    @staticmethod
    def derive(model, solve, position, state_position, *, rows: int, step: int = 0) -> tuple[Any, "_LaneRows"]:
        """``(RoPE inputs, rows)`` at the device scalar ``position`` + ``step``: the rotary rows of ``rows`` tokens and of their pooled
        blocks, looked up by one program."""

        tables = model.rope_table.cos_table, model.rope_table.sin_table
        moved, *looked_up = fused_kernels.lane_ids.rope(
            position, state_position.shift, *tables, lanes=1, rows=rows, step=step
        )
        return Qwen38TTNNRoPEInputs(None, *looked_up), _LaneRows(solve, moved, state_position.ones_row)

    def deallocate(self) -> None:
        _deallocate(self.position_row)


@dataclass
class _VerifySpanEnd:
    """The rows after a last layer whose MoE half ended in the final mixer's read."""

    residual: Any  # the residual rows
    residual_owner: Any  # the tensor that owns their buffer
    hidden_rows: Any  # the final mixer's output [1, 1, rows, 640], or None with
    maxima: Any = None  # every row's largest logit on each device (``fused.lanes_head``)


def _verify_span(layer: Qwen38TTNNDecoderLayer, partial, gr_state, gr, **output) -> tuple[Any, Any]:
    """The boundary program (ttnn/fused/gr_span) from a finished half's local partial to the next read ``gr``; the
    residual of ``gr_state`` is updated in place, its injection consumed. ``partial`` None: the residual rows are whole.
    Returns ``(hidden, injection)``."""

    gr_span = fused_kernels.gr_span
    resources = gr_span.resources(layer.attention_gr.mesh_device)
    partial, injection = resources.nothing if partial is None else (partial, gr_state.injection)
    result = gr_span.gr_span(
        resources,
        partial,
        gr_state.residual,
        injection,
        gr.weights.span,
        gr.weights.norm_scale_rows,
        epsilon=gr.weights.epsilon,
        **output,
    )
    _deallocate(gr_state.injection)
    return result


def _commit_before_span(layer, layer_verify, generic_state, selectors) -> None:
    """A GDN layer's commit of the last pass's rows: the projection of the boundary into it replaces the rows it reads."""

    if selectors is not None and isinstance(layer.attention, Qwen38TTNNGDN):
        layer.attention.commit_rows(
            generic_state.attention,
            layer_verify.attention,
            selectors,
            step_committed_rows=layer_verify.gdn_step_anchor,
        )


def _attention_projection(layer):
    """The weight of ``layer``'s attention input projection."""

    weights = layer.attention.weights
    return weights.qkvzab if isinstance(layer.attention, Qwen38TTNNGDN) else weights.projections


def _rows_span_into(solve, layer, layer_verify, partial, gr_state, residual_owner, held=None) -> _VerifySpanCarry:
    """The boundary program into ``layer``'s attention half with its input projection and reads ahead (one user's
    ``mtp_lanes._lane_span_into``). ``partial`` None: the residual rows are whole. ``solve``: :class:`_LaneRows`'.
    ``held``: the boundary's ``fused.gdn_in.WeightAhead`` (consumed)."""

    span = fused_kernels.gr_span.resources(layer.mlp.mesh_device)
    carry = _VerifySpanCarry(gr_state.residual, residual_owner, None)
    with contextlib.nullcontext() if held is None else held.above():
        most = DRAFT_WEIGHT_TILES if layer_verify.rows == 1 else None  # beside the LM head's blocks
        weight = _attention_projection(layer)
        consumer, carry.projected = fused_kernels.gdn_in.lanes_consumer(weight, span.rows, held, most)
        items = None
        if isinstance(layer.attention, Qwen38TTNNGDN):
            buffers = fused_kernels.gdn_rows_scan.buffers_of(layer_verify.attention)
            items = buffers, buffers.base, buffers.cand
        prediction = layer_verify.moe.lanes_prediction(span)
        if prediction is not None or items is not None:
            busy = set(consumer.cores)
            free = [core for core in span.beside if core not in busy]
            carry.ahead = fused_kernels.lanes_ahead.Ahead(free, solve, prediction, items)
            consumer = carry.ahead.extend(consumer)
    _, carry.injection = _verify_span(layer, partial, gr_state, layer.attention_gr, consumer=consumer, held=held)
    if held is not None:
        ttnn.deallocate(held.region)
    return carry


def _span_to_attention(layer, partial, gr_state, residual_owner, next_layer, next_verify, *, next_generic, selectors):
    """The boundary into ``next_layer``'s attention half."""

    gr = next_layer.attention_gr
    carry = _VerifySpanCarry(gr_state.residual, residual_owner, None)
    if isinstance(next_layer.attention, Qwen38TTNNGDN):
        _commit_before_span(next_layer, next_verify, next_generic, selectors)
        consumer, carry.projected = fused_kernels.gdn_in.verify_consumer(next_layer.attention, next_verify.attention)
        _, carry.injection = _verify_span(layer, partial, gr_state, gr, consumer=consumer)
    else:
        carry.full_hidden, carry.injection = _verify_span(
            layer,
            partial,
            gr_state,
            gr,
            out_memory_config=next_layer.attention.hidden_act_memory_config,
            out_rows=CHUNK_ROWS,
        )
    return carry


def _span_to_end(layer, partial, gr_state, residual_owner, final_mixer, rows: int, head=None) -> _VerifySpanEnd:
    """The boundary into the final mixer: its read of the residual rows, with ``head`` (:func:`_span_head`) beside it."""

    if head is not None:
        consumer, maxima = head(fused_kernels.gr_span.resources(layer.mlp.mesh_device))
        _, injection = _verify_span(layer, partial, gr_state, final_mixer.span_read, consumer=consumer)
        _deallocate(injection)
        return _VerifySpanEnd(gr_state.residual, residual_owner, None, maxima)

    hidden_rows, injection = _verify_span(
        layer,
        partial,
        gr_state,
        final_mixer.span_read,
        out_memory_config=ttnn.L1_MEMORY_CONFIG,
        out_rows=rows,
        gathered=False,
    )
    _deallocate(injection)  # the final mixer writes nothing back
    return _VerifySpanEnd(gr_state.residual, residual_owner, hidden_rows)


def _forward_layer_verify_spanned(
    layer: Qwen38TTNNDecoderLayer,
    residual,
    generic_state: Qwen38TTNNDecoderLayerGenericState,
    layer_verify: Qwen38TTNNVerifyLayerState,
    *,
    prepared_ple_rows,
    rope_rows,
    qsa_verify,
    qsa_chunk_constants,
    selectors,
    following=None,
    final_mixer=None,
    head=None,
):
    """:func:`_forward_layer_verify` with each half's reduce-scatter, GR write, next GR read and gather as one program.

    ``residual``: the residual rows (consumed) or the previous layer's :class:`_VerifySpanCarry`. ``following``: the next
    layer, its verify and its generic state, when this layer's MoE half ends in the boundary into that layer's
    attention half (then a carry is returned). ``final_mixer``: the MoE half ends in that mixer's read (then a
    :class:`_VerifySpanEnd` is returned), with ``head`` that head beside it. Neither: the residual rows are returned. The draft's one row runs as the first
    of four (the programs' rows); the others hold no valid values. With :class:`_LaneRows` as ``qsa_verify`` every
    boundary into an attention half is :func:`_rows_span_into`."""

    rows = layer_verify.rows
    carry = residual if isinstance(residual, _VerifySpanCarry) else None
    attention, mesh = layer.attention, layer.mlp.mesh_device
    gdn, lanes = isinstance(attention, Qwen38TTNNGDN), isinstance(qsa_verify, _LaneRows)
    span = fused_kernels.gr_span.resources(mesh)
    packed = span.packed if lanes else fused_kernels.row_ccl.packed_partial(mesh)
    if carry is None:
        residual, residual_owner = _verify_ple(
            layer, residual, generic_state, layer_verify, prepared_ple_rows, selectors
        )
        if gdn or lanes:
            _commit_before_span(layer, layer_verify, generic_state, selectors)
        if lanes:
            whole = Qwen38TTNNGatedResidualState(residual=residual, injection=None)
            carry = _rows_span_into(qsa_verify.solve, layer, layer_verify, None, whole, residual_owner)
    elif layer.ple is not None or prepared_ple_rows is not None:
        raise RuntimeError("the PLE injection reads the residual rows in front of the attention half")
    if carry is None:
        carry = _VerifySpanCarry(residual, residual_owner, None)
        attention_input, gr_state = layer.attention_gr.read_rows(residual, flat_views=True, valid_rows=rows)
    else:
        residual_owner = carry.residual_owner
        attention_input = None
        gr_state = Qwen38TTNNGatedResidualState(residual=carry.residual, injection=carry.injection)
    prediction = None if carry.ahead is None else carry.ahead.prediction
    partial, partial_owner = packed, None
    if not gdn and selectors is not None:
        attention.commit_verify(layer_verify.attention, selectors)
    if gdn:
        attention.forward_rows_partial(
            generic_state.attention,
            layer_verify.attention,
            hidden_rows=attention_input,
            projected=carry.projected,
            prediction=prediction,
            held=None if carry.ahead is None else carry.ahead.items,
            packed=packed,
        )
    elif lanes:
        attention.forward_rows_partial(
            carry.projected,
            generic_state.attention,
            layer_verify.attention,
            rope_rows,
            qsa_verify.position_row,
            qsa_verify.active_row,
            rows=rows,
            project=(qsa_verify.solve, packed, prediction),
        )
    else:
        partial = attention.forward_verify_generic(
            attention_input,
            generic_state.attention,
            layer_verify.attention,
            cos=rope_rows.cos,
            sin=rope_rows.sin,
            block_start_cos=rope_rows.block_start_cos,
            block_start_sin=rope_rows.block_start_sin,
            verify=qsa_verify,
            constants=qsa_chunk_constants,
            live_rows=rows,
            full_hidden=carry.full_hidden,
            partial_only=True,
        )
        partial_owner = None if partial is packed else partial  # the packed pages are persistent
    _deallocate(attention_input)
    if carry.ahead is not None:
        carry.ahead.deallocate()

    # the MoE half that ends in a boundary program leaves packed rows only: it can take its input from L1 as well
    moe, ends = layer_verify.moe, following is not None or final_mixer is not None
    held = None
    with layer.expert_streamer.layer(layer.layer_index, namespace=layer.namespace.value) as packed_experts:
        preload = moe.lanes_preload(span, *packed_experts) if ends and lanes else None
        staged = preload is not None
        if ends and not staged:
            preload = moe.staged_preload()
        if preload is None:
            output = dict(out_memory_config=ttnn.L1_MEMORY_CONFIG, out_rows=rows)
        else:
            output = dict(preload=preload)
        full_hidden, injection = _verify_span(layer, partial, gr_state, layer.mlp_gr, **output)
        _deallocate(partial_owner)
        gr_state = Qwen38TTNNGatedResidualState(residual=gr_state.residual, injection=injection)
        moe_partial, moe_owner = packed, None
        if preload is None:
            moe_partial = moe_owner = moe.forward_rows_partial(full_hidden, *packed_experts)
        elif staged:
            if following is not None:
                held = fused_kernels.gdn_in.WeightAhead.allocate(
                    _attention_projection(following[0]), span, following[0].attention_gr.weights.span
                )
            moe.forward_lanes_staged(span, *packed_experts, preload.loading, held)
        else:
            moe.forward_rows_staged(span, *packed_experts)

    if following is not None:
        next_layer, next_verify, next_generic = following
        _deallocate(moe_owner)  # its rows are in the packed pages
        if lanes:
            _commit_before_span(next_layer, next_verify, next_generic, selectors)
            return _rows_span_into(qsa_verify.solve, next_layer, next_verify, packed, gr_state, residual_owner, held)
        return _span_to_attention(
            layer,
            packed,
            gr_state,
            residual_owner,
            next_layer,
            next_verify,
            next_generic=next_generic,
            selectors=selectors,
        )
    if final_mixer is not None:
        end = _span_to_end(layer, moe_partial, gr_state, residual_owner, final_mixer, rows, head)
        _deallocate(moe_owner)
        return end
    moe_hidden = moe.reduce_rows_partial(moe_partial)
    residual = layer.mlp_gr.write_rows(moe_hidden, gr_state, valid_rows=rows)
    _deallocate(moe_hidden, residual_owner, gr_state.injection)
    return residual


def _verify_spans(model: Qwen38TTNNTextModel, layer: Qwen38TTNNDecoderLayer, verify) -> bool:
    """Whether ``layer``'s verify runs :func:`_forward_layer_verify_spanned`."""

    return (
        verify_gr_rows()
        and verify_row_ccl()
        and fused_kernels.gr_span.serves(model.mesh_device, verify.rows)
        and verify.layers[0].moe.tile_io
        and layer.mlp_gr.weights.span is not None
    )


def _draft_spans(model: Qwen38TTNNTextModel, alignment, draft) -> bool:
    """Whether the draft's rows form runs :func:`_forward_layer_verify_spanned` (one row in the verify's programs)."""

    return (
        verify_gr_rows()
        and verify_row_ccl()
        and alignment.final_mixer.span_read is not None
        and alignment.layer.mlp_gr.weights.span is not None
        and fused_kernels.gr_span.serves(model.mesh_device, fused_kernels.gr_span.ROWS)
        and fused_kernels.qsa_rows_attend.serves(model.mesh_device, 1)
        and draft.layer_state.moe.tile_io
    )


def _forward_backbone_verify(
    model,
    residual,
    state,
    verify,
    *,
    rope_rows,
    qsa_verify,
    selectors,
    layer_done,
    final_mixer=None,
    head=None,
    layers=None,
):
    """The backbone layers of a verify pass; ``layer_done(index)`` after each layer's ops. ``final_mixer``: returns
    ``(residual rows, their owner, that mixer's output rows)``, read in the last layer's program where the boundaries run as programs.
    ``head``: the head to run beside that read (:func:`_span_head`); the rows are then a :class:`_VerifySpanEnd`.
    ``layers``: a part of the layers that ends or starts at the PLE layer (its rows are read in front of it)."""

    spanned = _verify_spans(model, model.layers[0], verify)
    for index in range(BACKBONE_LAYERS) if layers is None else layers:
        layer, layer_verify = model.layers[index], verify.layers[index]
        inputs = dict(
            prepared_ple_rows=verify.ple_rows if index == PLE_CHECKPOINT_LAYER else None,
            rope_rows=rope_rows,
            qsa_verify=qsa_verify,
            qsa_chunk_constants=verify.qsa_chunk_constants,
            selectors=selectors,
        )
        if not spanned:
            residual = _forward_layer_verify(layer, residual, state.layers[index], layer_verify, **inputs)
        else:
            following = index + 1
            if following < BACKBONE_LAYERS and model.layers[following].ple is None:
                inputs["following"] = (model.layers[following], verify.layers[following], state.layers[following])
            elif following == BACKBONE_LAYERS and final_mixer is not None:
                inputs["final_mixer"] = final_mixer if final_mixer.span_read is not None else None
                inputs["head"] = head
            residual = _forward_layer_verify_spanned(layer, residual, state.layers[index], layer_verify, **inputs)
        layer_done(index)
    return residual if final_mixer is None else _final_rows(residual, final_mixer)


def _final_rows(output, final_mixer) -> tuple[Any, Any, Any]:
    """``(residual rows, the tensor that owns their buffer, final mixer output rows)`` of a last layer's output."""

    if isinstance(output, _VerifySpanEnd):
        return output.residual, output.residual_owner, output if output.maxima is not None else output.hidden_rows
    return output, output, final_mixer.rows(output, flat_views=True)


def _release_rows(hidden) -> None:
    """The final mixer's rows of :func:`_final_rows`, once their head has run (its maxima are released there)."""

    if not isinstance(hidden, _VerifySpanEnd):
        _deallocate(hidden)


def _span_head(
    model, verify: Qwen38TTNNVerifyState, final_mixer, rows: int, held=None, holding=None, blocks: int = 0, top=None
) -> Any:
    """The LM head on ``rows`` rows beside ``final_mixer``'s read (``fused.lanes_head``), whose maxima ``greedy_rows`` takes:
    ``span -> (consumer, maxima)``, or None where it runs by itself. ``held``: the ``lanes_head.Held`` it finds in L1;
    ``holding``: the list that takes the one it leaves there, ``blocks`` in all, allocated when the program is built; what
    is in the list it finds and extends. ``top``: every row's ``top`` largest logits in place of its maximum."""

    if verify.solve is None or verify.alignment.first_embedding is None or final_mixer.span_read is None:
        return None
    lanes_head = fused_kernels.lanes_head
    weight = getattr(model.model_io.lm_head.weights, "lm_head_blocked", None)
    if not lanes_head.serves(fused_kernels.gr_span.resources(model.mesh_device), weight, rows):
        return None

    def head(span):
        fill = holding is not None and blocks > 0
        if fill:
            holding[:] = [lanes_head.Held.allocate(span, blocks, *holding)]
        found = holding[-1] if fill else held
        depth = lanes_head.DEPTH if found is None else HELD_HEAD_DEPTH
        return lanes_head.consumer(span, weight, rows, found, fill=fill, depth=depth, top=top)

    return head


def _verify_ple(layer, residual, generic_state, layer_verify, prepared_ple_rows, selectors) -> tuple[Any, Any]:
    """The PLE layer's injection into the residual rows (any other layer: the rows as they are); returns the rows and
    the tensor that owns their buffer."""

    if layer.ple is None:
        if prepared_ple_rows is not None:
            raise ValueError("prepared PLE rows were supplied outside checkpoint layer 1")
        return residual, residual
    if prepared_ple_rows is None:
        raise ValueError("the PLE layer's verify pass needs its prepared persistent PLE rows")
    if selectors is not None:
        layer.ple.commit_rows(layer_verify.ple, selectors)
    generic_state.ple.token_context = None
    rows = layer_verify.rows
    if layer.ple.rows_program is not None and rows == fused_kernels.ple_rows.ROWS:  # in place
        state = layer_verify.ple
        layer.ple.rows_program(residual, prepared_ple_rows.embedding_rows, state.history, state.normalized)
        return residual, residual
    head = ttnn.slice(
        residual,
        (0, 0, 0, 0),
        (1, RESIDUAL_BRANCHES, rows, LOCAL_HIDDEN_SIZE),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    head.update_tensor_topology(residual.tensor_topology())
    injected = layer.ple.inject_rows(head, prepared_ple_rows, layer_verify.ple)  # consumes head
    _deallocate(residual)
    # the pad's result is a view of the injected rows
    return _pad_rows(injected, rows, label="PLE-injected verify rows"), injected


def _forward_layer_verify(
    layer: Qwen38TTNNDecoderLayer,
    residual,
    generic_state: Qwen38TTNNDecoderLayerGenericState,
    layer_verify: Qwen38TTNNVerifyLayerState,
    *,
    prepared_ple_rows: Qwen38TTNNPLERowsPreparedInput | None,
    rope_rows,
    qsa_verify: qsa_module.Qwen38TTNNQSAVerifyInputs,
    qsa_chunk_constants: qsa_module.Qwen38TTNNQSAChunkConstants,
    selectors: gdn_module.Qwen38TTNNRowsSelectors | None,
):
    """One layer of the verify pass on the 32-row tile; the input rows are consumed.

    With ``selectors`` (``catch_up=True``) the PLE, GDN and QSA raw history first commit the previous pass's accepted
    prefix out of their persistent buffers, then the new rows run. PLE and the MoE run on sliced real rows and come
    back to the tile through an in-place pad whose result is a view (never deallocated; the owner is).
    """

    rows = layer_verify.rows
    # off TP=4 both GR reads run their programs on the k + 1 live rows; at TP=4 the valid-row forms (gr_rows) do
    gr_live_rows = rows if TP_SIZE != 4 and 2 <= rows < CHUNK_ROWS else None
    if _shape(residual) != RESIDUAL_ROWS_SHAPE or residual.dtype != ttnn.bfloat16:
        raise RuntimeError(f"verify residual rows must be BF16 {RESIDUAL_ROWS_SHAPE}, got {tensor_metadata(residual)}")
    residual, residual_owner = _verify_ple(layer, residual, generic_state, layer_verify, prepared_ple_rows, selectors)

    gr_rows = rows if verify_gr_rows() else None
    # the GDN half's GR read may carry gdn_in_rows' in-proj prefetch (none when the commit runs in between)
    prefetch = (
        layer.attention.verify_prefetch(layer_verify.attention)
        if isinstance(layer.attention, Qwen38TTNNGDN) and selectors is None and gr_rows is not None
        else None
    )
    attention_input, attention_gr_state = layer.attention_gr.read_rows(
        residual, flat_views=True, live_rows=gr_live_rows, valid_rows=gr_rows, prefetch=prefetch
    )
    if isinstance(layer.attention, Qwen38TTNNGDN):
        if selectors is not None:
            layer.attention.commit_rows(
                generic_state.attention,
                layer_verify.attention,
                selectors,
                step_committed_rows=layer_verify.gdn_step_anchor,
            )
        result = layer.attention.forward_rows(
            attention_input, generic_state.attention, layer_verify.attention, full_tile=True
        )
        _deallocate(result.final_state)
        attention_hidden = result.hidden_rows  # the 32-row output tile, rows past R exact zeros
        attention_owner = attention_hidden
    else:
        if selectors is not None:
            layer.attention.commit_verify(layer_verify.attention, selectors)
        attention_hidden = layer.attention.forward_verify_generic(
            attention_input,
            generic_state.attention,
            layer_verify.attention,
            cos=rope_rows.cos,
            sin=rope_rows.sin,
            block_start_cos=rope_rows.block_start_cos,
            block_start_sin=rope_rows.block_start_sin,
            verify=qsa_verify,
            constants=qsa_chunk_constants,
            live_rows=rows,
        )
        attention_owner = attention_hidden
    _deallocate(attention_input)
    if _shape(attention_hidden) != BLOCK_ROWS_SHAPE:
        raise RuntimeError(f"verify attention output has shape {_shape(attention_hidden)}, expected {BLOCK_ROWS_SHAPE}")

    residual = layer.attention_gr.write_rows(attention_hidden, attention_gr_state, valid_rows=gr_rows)
    # residual_owner owns the buffer the GR state's residual reads (the PLE layer's pad result is a view of it).
    _deallocate(attention_owner, residual_owner, attention_gr_state.injection)

    mlp_input, mlp_gr_state = layer.mlp_gr.read_rows(
        residual, flat_views=True, live_rows=gr_live_rows, valid_rows=gr_rows
    )
    # the row collectives read the MoE rows from the tile and write them back into one, which the GR write's valid
    # rows form reads: no slice and no pad
    tile_io = gr_rows is not None and layer_verify.moe_input is not None and layer_verify.moe.tile_io
    if layer_verify.moe_input is None or tile_io:
        moe_input = mlp_input
    else:
        moe_rows = layer_verify.moe.rows
        landed = ttnn.slice(
            mlp_input, (0, 0, 0, 0), (1, 1, moe_rows, LOCAL_HIDDEN_SIZE), output_tensor=layer_verify.moe_input
        )
        if landed is not None and _tensor_key(landed) != _tensor_key(layer_verify.moe_input):
            raise RuntimeError("verify MoE input slice did not land in its persistent buffer")
        moe_input = layer_verify.moe_input
        moe_input.update_tensor_topology(mlp_input.tensor_topology())
    with layer.expert_streamer.layer(layer.layer_index, namespace=layer.namespace.value) as packed_experts:
        if not isinstance(packed_experts, tuple) or len(packed_experts) != 2:
            raise RuntimeError("BF4 streamer must yield exactly (packed_w0_w1, packed_w2)")
        mlp_result = layer_verify.moe.forward(moe_input, packed_experts[0], packed_experts[1], tile_io=tile_io)
    _deallocate(mlp_input)
    moe_hidden = mlp_result.hidden_sharded
    if layer_verify.moe_input is not None and not tile_io:
        moe_hidden = _pad_rows(moe_hidden, layer_verify.moe.rows, label="verify MoE output rows")
    if _shape(moe_hidden) != BLOCK_ROWS_SHAPE:
        raise RuntimeError(f"verify MoE output has shape {_shape(moe_hidden)}, expected {BLOCK_ROWS_SHAPE}")
    residual = layer.mlp_gr.write_rows(moe_hidden, mlp_gr_state, valid_rows=gr_rows)
    _deallocate(mlp_result.hidden_sharded, mlp_gr_state.residual, mlp_gr_state.injection)
    if _shape(residual) != RESIDUAL_ROWS_SHAPE:
        raise RuntimeError(f"verify layer output has shape {_shape(residual)}, expected {RESIDUAL_ROWS_SHAPE}")
    return residual


def _embed_rows(model: Qwen38TTNNTextModel, token_row, verify=None):
    table = _decode_table(model)
    if getattr(verify, "solve", None) is not None and table is not None:
        return fused_kernels.lane_ids.embed(token_row, table, rows=verify.rows, copies=RESIDUAL_BRANCHES)
    hidden = model.model_io.embedding.embed_device_token_rows(token_row)
    if _shape(hidden) != BLOCK_ROWS_SHAPE:
        raise RuntimeError(f"verify embedding rows have shape {_shape(hidden)}, expected {BLOCK_ROWS_SHAPE}")
    residual = ttnn.repeat_interleave(hidden, repeats=RESIDUAL_BRANCHES, dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    _deallocate(hidden)
    if _shape(residual) != RESIDUAL_ROWS_SHAPE:
        raise RuntimeError(f"verify residual rows have shape {_shape(residual)}, expected {RESIDUAL_ROWS_SHAPE}")
    model.mesh_contract.validate_tensor(residual, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
    return residual


def _resolve_rows_with_candidates(
    model: Qwen38TTNNTextModel, hidden_rows, *, rows: int, sentinel_tail, constants, into
) -> tuple[Any, Any, Any]:
    """:func:`_resolve_rows` (retaining the logits) and the sampling candidate rows of the same logits from the one
    candidate scan of ``lm_head.greedy_rows_with_candidates``; returns ``(argmax lanes, sharded logits, gathered
    candidate rows)``, the candidate rows also copied into ``into``."""

    lm_head = model.model_io.lm_head
    dram = ttnn.DRAM_MEMORY_CONFIG
    if rows == CHUNK_ROWS:
        head_rows = hidden_rows
    else:
        head_rows = ttnn.slice(hidden_rows, (0, 0, 0, 0), (1, 1, rows, LOCAL_HIDDEN_SIZE), memory_config=dram)
        head_rows.update_tensor_topology(hidden_rows.tensor_topology())
    logits = lm_head(head_rows)
    if rows != CHUNK_ROWS:
        _deallocate(head_rows)
    token_row, candidates = lm_head.greedy_rows_with_candidates(logits, constants, into=into)
    lanes = ttnn.to_layout(token_row, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
    _deallocate(token_row)
    if rows != CHUNK_ROWS:
        real = ttnn.slice(lanes, (0, 0, 0, 0), (1, 1, 1, rows), memory_config=dram)
        _deallocate(lanes)
        lanes = ttnn.concat([real, sentinel_tail], dim=3, memory_config=dram)
        _deallocate(real)
    if _shape(lanes) != TOKEN_ROW_SHAPE or lanes.dtype != ttnn.float32 or lanes.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise RuntimeError(
            f"resolved verify lanes must be FP32 ROW_MAJOR {TOKEN_ROW_SHAPE}, got {tensor_metadata(lanes)}"
        )
    return lanes, logits, candidates


def _lane_sentinel_row(constants, rows: int):
    """The constants' sentinel row when it serves ``rows`` (= k + 1) live rows, else None (the chain's lane row, as at
    TP=4)."""

    if TP_SIZE == 4:
        return None
    row = getattr(constants, "sentinel_row", None)
    return row if row is not None and rows == constants.drafts + 1 else None


def _verify_greedy_lanes_enabled() -> bool:
    """The verify heads' greedy tail on ttnn/fused/greedy_tail's rows form (else the chain's candidates and resolve).  It
    takes effect only while the fused greedy_tail kernel is served."""

    return fused_kernels.enabled("greedy_tail")


def _resolve_rows(
    model: Qwen38TTNNTextModel,
    hidden_rows,
    *,
    rows: int,
    sentinel_tail,
    retain: list | None = None,
    sentinel_row=None,
):
    """Final-mixer output rows (the 32-row tile or the real rows alone) -> the ``rows`` real rows -> LM head -> the FP32 ROW_MAJOR ``[1,1,1,32]`` row of
    per-row global greedy ids (lanes past ``rows`` hold ``ZERO_EMBEDDING_TOKEN``).

    The head runs on the real rows alone, bitwise the 32-row forms' first rows. ``retain`` (a list) receives the
    sharded logits instead of their release (the split verify's head keeps them).
    """

    lm_head = model.model_io.lm_head
    dram = ttnn.DRAM_MEMORY_CONFIG
    greedy_rows = getattr(lm_head, "greedy_rows", None)
    if retain is None and rows != CHUNK_ROWS and greedy_rows is not None:
        lanes = greedy_rows(hidden_rows, rows)  # the lanes' collectives and the fused argmax, where they are served
        if lanes is not None:
            return lanes
    whole = _shape(hidden_rows)[2] == rows
    if whole:
        head_rows = hidden_rows
    else:
        head_rows = ttnn.slice(hidden_rows, (0, 0, 0, 0), (1, 1, rows, LOCAL_HIDDEN_SIZE), memory_config=dram)
        head_rows.update_tensor_topology(hidden_rows.tensor_topology())
    logits = lm_head(head_rows)
    if sentinel_row is not None and rows != CHUNK_ROWS and _verify_greedy_lanes_enabled():
        # the fused greedy tail's rows form (scan, merge, one gather, resolve) in place of
        # the chain's 60 programs; its token row (lane j = row j's id, 0.0 past the rows) + the sentinel row is the chain's
        # lane row (ids and zeros add exactly in fp32), laid out ROW_MAJOR
        candidates = lm_head.greedy_candidates_lanes(logits)
        if getattr(candidates, "packed", None) is not None:
            if retain is None:
                _deallocate(logits.tensor)
            else:
                retain.append(logits)
            logger.info("verify head: greedy tail on the fused rows form for {} rows", rows)
            token_row = lm_head.resolve_greedy_lanes_on_device(candidates)
            _deallocate(candidates.local_indices, candidates.local_values, candidates.packed)
            if not whole:
                _deallocate(head_rows)
            summed = ttnn.add(token_row, sentinel_row, memory_config=dram)
            _deallocate(token_row)
            lanes = ttnn.to_layout(summed, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
            _deallocate(summed)
            if _shape(lanes) != TOKEN_ROW_SHAPE or lanes.dtype != ttnn.float32 or lanes.layout != ttnn.ROW_MAJOR_LAYOUT:
                raise RuntimeError(
                    f"resolved verify lanes must be FP32 ROW_MAJOR {TOKEN_ROW_SHAPE}, got {tensor_metadata(lanes)}"
                )
            return lanes
        _deallocate(candidates.local_indices, candidates.local_values)  # the chain's candidates: not the fused form
        # fall through to the chain below (its own candidates; the logits stay alive)
    candidates = lm_head.greedy_candidates(logits, values_by_gather=True)
    if retain is None:
        _deallocate(logits.tensor)
    else:
        retain.append(logits)
    lanes = lm_head.resolve_greedy_rows_on_device(candidates)
    _deallocate(candidates.local_indices, candidates.local_values)
    if rows != CHUNK_ROWS:
        if not whole:
            _deallocate(head_rows)
        padded = ttnn.concat([lanes, sentinel_tail], dim=3, memory_config=dram)
        _deallocate(lanes)
        lanes = padded
    if _shape(lanes) != TOKEN_ROW_SHAPE or lanes.dtype != ttnn.float32 or lanes.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise RuntimeError(
            f"resolved verify lanes must be FP32 ROW_MAJOR {TOKEN_ROW_SHAPE}, got {tensor_metadata(lanes)}"
        )
    return lanes


def _decode_table(model: Qwen38TTNNTextModel):
    """The column-sharded decode embedding table (every device its own 640 columns), or None."""

    return getattr(model.model_io.embedding, "decode_columns", None)


def _greedy_head(model: Qwen38TTNNTextModel, verify: Qwen38TTNNVerifyState, hidden_rows, *, rows: int, **wanted):
    """The LM head on the real rows and ``fused/greedy_rows`` on its logits (``wanted``: its requests, with the ids'
    embedding rows), or None where the op chain serves."""

    program = fused_kernels.greedy_rows
    if isinstance(hidden_rows, _VerifySpanEnd):  # the head ran beside the mixer (:func:`_span_head`)
        maxima = hidden_rows.maxima
        result = program.greedy_rows(
            program.resources(model.mesh_device), None, rows=rows, table=_decode_table(model), maxima=maxima, **wanted
        )
        _deallocate(maxima)
        return result
    if verify.alignment is None or verify.alignment.first_embedding is None or _shape(hidden_rows)[2] != rows:
        return None
    logits = model.model_io.lm_head(hidden_rows)
    result = program.greedy_rows(
        program.resources(model.mesh_device), logits.tensor, rows=rows, table=_decode_table(model), **wanted
    )
    _deallocate(logits.tensor)
    return result


def _forward_alignment(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNVerifyState,
    roots,
    accept: Qwen38TTNNAcceptResult,
    argmax_lanes,
    *,
    rope_rows,
    qsa_verify,
    selectors,
    embedding_rows=None,
    holding: list | None = None,
):
    """The R alignment rows at P .. P + k: row j takes the target root at P + j and the target's prediction there,
    ``argmax_j``; returns ``d_1'`` (lane ``a`` of its argmaxes) and lands row ``a`` of its residuals in
    ``alignment.residual``.

    The tokens must be the argmaxes, not the shifted verify tokens ``[d_1 .. d_k, t']``: that form gives row a the
    rejected draft ``d_{a+1}`` whenever a < k. Rows past a are speculative and rewritten by the next pass.
    ``embedding_rows``: the argmaxes' embedding rows, when the head already read them. ``holding`` takes the head groups
    that this pass's draft heads find in L1 (:class:`Qwen38TTNNVerifyOutput`'s ``held``).
    """

    alignment = verify.alignment
    constants = verify.accept_constants
    dram = ttnn.DRAM_MEMORY_CONFIG
    if embedding_rows is None:
        predicted = ttnn.slice(argmax_lanes, (0, 0, 0, 0), (1, 1, 1, verify.rows), memory_config=dram)
        shifted = ttnn.concat([predicted, constants.sentinel_tail], dim=3, memory_config=dram)
        _deallocate(predicted)
        if _shape(shifted) != TOKEN_ROW_SHAPE:
            raise RuntimeError(f"shifted alignment tokens have shape {_shape(shifted)}, expected {TOKEN_ROW_SHAPE}")
        shifted_tile = ttnn.to_layout(shifted, ttnn.TILE_LAYOUT, memory_config=dram)
        _deallocate(shifted)
        embedding_rows = model.model_io.embedding.embed_device_token_rows(shifted_tile)
        _deallocate(shifted_tile)
    mixed = alignment.input_mixer.rows(embedding_rows, roots, valid_rows=verify.rows)
    _deallocate(embedding_rows)
    forward_layer, last = _forward_layer_verify, {}
    if _verify_spans(model, alignment.layer, verify):
        forward_layer = _forward_layer_verify_spanned
        if alignment.final_mixer.span_read is not None:
            last = {"final_mixer": alignment.final_mixer}
            last["head"] = _span_head(
                model, verify, alignment.final_mixer, verify.rows, holding=holding, blocks=DRAFT_HELD_BLOCKS
            )
    residual = forward_layer(
        alignment.layer,
        mixed,
        alignment.generic_state,
        alignment.verify_state,
        prepared_ple_rows=None,
        rope_rows=rope_rows,
        qsa_verify=qsa_verify,
        qsa_chunk_constants=verify.qsa_chunk_constants,
        selectors=selectors,
        **last,
    )
    residual, residual_owner, hidden = _final_rows(residual, alignment.final_mixer)
    head = _greedy_head(
        model, verify, hidden, rows=verify.rows, pick=accept.accepted_index, embedding=alignment.first_embedding
    )
    if head is not None:
        _release_rows(hidden)
        fused_kernels.greedy_rows.pick_row(residual, accept.accepted_index, alignment.residual)
        _deallocate(residual_owner)
        return head.lanes
    lanes = _resolve_rows(
        model,
        hidden,
        rows=verify.rows,
        sentinel_tail=constants.sentinel_tail,
        sentinel_row=_lane_sentinel_row(constants, verify.rows),
    )
    _deallocate(hidden)
    first_draft = ttnn.gather(lanes, 3, accept.accepted_index, memory_config=dram)
    _deallocate(lanes)
    if alignment.first_embedding is not None:
        rest = [constants.sentinel_tail] + [constants.sentinel_lane] * constants.drafts
        token_lanes = ttnn.concat([first_draft, *rest], dim=3, memory_config=dram)
        token_row = ttnn.to_layout(token_lanes, ttnn.TILE_LAYOUT, memory_config=dram)
        embedding = model.model_io.embedding.embed_device_token(token_row)
        _land(embedding, alignment.first_embedding, label="first draft embedding")
        _deallocate(token_lanes, token_row, embedding)
    select_residual_row(residual, accept.accepted_tile, constants, output=alignment.residual)
    _deallocate(residual_owner)
    return first_draft


@dataclass(frozen=True)
class Qwen38TTNNVerifyOpening:
    """What :func:`forward_verify_opening` leaves for the rest of its pass (which releases it): the committed rows'
    selectors, the pass's RoPE and QSA inputs and the residual rows in front of the PLE layer."""

    catch_up: bool
    selectors: Any
    rope: Any
    qsa_verify: Any
    residual: Any


def forward_verify_opening(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNVerifyState,
    state: Qwen38TTNNTextModelGenericState,
    *,
    catch_up: bool,
    stage: Callable[[str], None] = lambda name: None,
    layer_done: Callable[[int], None] = lambda index: None,
) -> Qwen38TTNNVerifyOpening:
    """A verify pass up to its PLE layer.  It reads only what the previous pass and its draft left on the device, so it
    can run before the host has the drafts' n-gram rows."""

    try:
        selectors = gdn_module.build_rows_selectors(verify.accepted, verify.rows_constants) if catch_up else None
        rope, qsa_verify = _verify_position_inputs(model, verify, state)
        residual = _embed_rows(model, verify.token_row, verify)
        stage("prologue")
        residual = _forward_backbone_verify(
            model,
            residual,
            state,
            verify,
            rope_rows=rope,
            qsa_verify=qsa_verify,
            selectors=selectors,
            layer_done=layer_done,
            layers=range(PLE_CHECKPOINT_LAYER),
        )
        return Qwen38TTNNVerifyOpening(catch_up, selectors, rope, qsa_verify, residual)
    except BaseException as error:
        model._mark_poisoned("forward_verify_opening", 0, error)


def forward_verify(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNVerifyState,
    state: Qwen38TTNNTextModelGenericState,
    *,
    catch_up: bool,
    observer: Callable[[str], Any] | None = None,
    hidden_observer: Callable[[Any], Any] | None = None,
    opening: Qwen38TTNNVerifyOpening | None = None,
    sampler: Any = None,
    candidates_observer: Callable[[Any], Any] | None = None,
) -> Qwen38TTNNVerifyOutput:
    """One verify pass at the device position: fixed op sequence, fixed shapes, no host ints, no host I/O.

    ``catch_up=True`` commits the previous pass's accepted prefix first; the first pass after
    :func:`seed_verify_state_inplace` uses ``catch_up=False``. ``P <- P + a + 1`` is the last op. Any failure poisons
    the model owner (the in-place state cannot be rolled back). ``observer`` / ``hidden_observer`` are eager only.
    ``opening``: this pass's :func:`forward_verify_opening`, already run; the body continues at the PLE layer.
    ``sampler`` (``fused.sampled_rows.Constants``): a sampled request's pass; the rows' ids are the accepted drafts and the
    token drawn behind them, and ``verify.split.statistics`` takes the decision's numbers. ``candidates_observer`` sees the
    rows' largest logits it decides on (eager only).
    """

    _validate_verify_state(model, verify)
    if not isinstance(catch_up, bool):
        raise TypeError(f"catch_up must be a bool, got {catch_up!r}")
    if opening is not None and opening.catch_up != catch_up:
        raise ValueError("the pass's opening ran the other catch_up form")
    if model.poisoned:
        raise RuntimeError("the text model is poisoned")
    dram = ttnn.DRAM_MEMORY_CONFIG
    processed_layers = 0

    def stage(name: str) -> None:
        if observer is not None:
            observer(f"verify:{name}")

    def layer_done(layer_index: int) -> None:
        nonlocal processed_layers
        processed_layers += 1
        stage(f"layer-{layer_index}")

    if opening is None:
        opening = forward_verify_opening(model, verify, state, catch_up=catch_up, stage=stage, layer_done=layer_done)
    try:
        if verify.ple_rows.host_rows is not None:
            verify.ple_rows.host_rows.pull()
        holding: list[Any] = []  # the LM head's blocks in L1, from this body's first head to the draft's last
        head = None
        if hidden_observer is None:
            again = dict(holding=holding, blocks=ALIGNMENT_HELD_BLOCKS) if verify.alignment is not None else {}
            top = None if sampler is None else fused_kernels.sampled_rows.TOP
            head = _span_head(model, verify, model.final_mixer, verify.rows, top=top, **again)
        if sampler is not None and head is None:
            raise RuntimeError(
                "a sampled pass takes its candidates from the head beside the final mixer (sampled_pass_serves)"
            )
        selectors, rope, qsa_verify = opening.selectors, opening.rope, opening.qsa_verify
        residual, residual_owner, hidden = _forward_backbone_verify(
            model,
            opening.residual,
            state,
            verify,
            rope_rows=rope,
            qsa_verify=qsa_verify,
            selectors=selectors,
            layer_done=layer_done,
            final_mixer=model.final_mixer,
            head=head,
            layers=range(PLE_CHECKPOINT_LAYER, BACKBONE_LAYERS),
        )
        if hidden_observer is not None:
            hidden_observer(hidden)
        if sampler is None:
            head = _greedy_head(model, verify, hidden, rows=verify.rows, drafts=verify.draft_lanes)
        else:
            if candidates_observer is not None:
                candidates_observer(hidden.maxima)
            head = fused_kernels.sampled_rows.sampled_rows(
                model.mesh_device,
                hidden.maxima,
                sampler,
                drafts=verify.draft_lanes,
                table=_decode_table(model),
                statistics=verify.split.statistics,
            )
            _deallocate(hidden.maxima)
        predicted_rows = None
        if head is not None:
            argmax_lanes, predicted_rows = head.lanes, head.embedding
            accept = Qwen38TTNNAcceptResult(*head.accept)
        else:
            argmax_lanes = _resolve_rows(
                model,
                hidden,
                rows=verify.rows,
                sentinel_tail=verify.accept_constants.sentinel_tail,
                sentinel_row=_lane_sentinel_row(verify.accept_constants, verify.rows),
            )
        _release_rows(hidden)
        stage("head")
        if head is None:
            accept = accept_rows(argmax_lanes, verify.draft_lanes, verify.accept_constants)
        stage("accept")
        if verify.alignment is None:
            first_draft = verify.accept_constants.sentinel_lane
        else:
            first_draft = _forward_alignment(
                model,
                verify,
                residual,
                accept,
                argmax_lanes,
                rope_rows=rope,
                qsa_verify=qsa_verify,
                selectors=selectors,
                embedding_rows=predicted_rows,
                holding=holding,
            )
        stage("alignment")
        _deallocate(residual_owner)
        if verify.solve is not None and fused_kernels.draft_glue.serves():
            readback = fused_kernels.draft_glue.finish(
                accept.accepted_lane,
                accept.next_token,
                first_draft,
                argmax_lanes,
                verify.accepted,
                state.position.scalar,
            )
            _deallocate(first_draft, argmax_lanes)
            accept.deallocate()
            _release_pass_inputs(qsa_verify, rope, selectors)
            stage("epilogue")
            return Qwen38TTNNVerifyOutput(readback, held=holding[0] if holding else None)
        readback = ttnn.concat(
            [accept.accepted_lane, accept.next_token, first_draft, argmax_lanes], dim=3, memory_config=dram
        )
        if _shape(readback) != (1, 1, 1, READBACK_WIDTH) or readback.dtype != ttnn.float32:
            raise RuntimeError(
                f"verify readback must be FP32 [1,1,1,{READBACK_WIDTH}], got {tensor_metadata(readback)}"
            )
        if verify.alignment is not None:
            _deallocate(first_draft)
        _deallocate(argmax_lanes)
        landed = ttnn.copy(accept.accepted_tile, verify.accepted)
        if landed is not None and _tensor_key(landed) != _tensor_key(verify.accepted):
            raise RuntimeError("verify accept count did not land in its persistent buffer")
        # P <- P + a + 1: exact UINT32 adds into the resident scalar, the body's last op.
        key = _tensor_key(state.position.scalar)
        advanced = ttnn.add(state.position.scalar, accept.accepted_index, memory_config=dram)
        advanced_next = ttnn.add(advanced, 1, memory_config=dram)
        copied = ttnn.copy(advanced_next, state.position.scalar)
        if _tensor_key(state.position.scalar) != key or (copied is not None and _tensor_key(copied) != key):
            raise RuntimeError("verify position advance did not write the resident scalar in place")
        _deallocate(advanced, advanced_next)
        accept.deallocate()
        _release_pass_inputs(qsa_verify, rope, selectors)
        stage("epilogue")
        return Qwen38TTNNVerifyOutput(readback, held=holding[0] if holding else None)
    except BaseException as error:
        model._mark_poisoned("forward_verify", processed_layers, error)


def sampled_pass_serves(model: Qwen38TTNNTextModel, verify: Qwen38TTNNVerifyState) -> bool:
    """Whether :func:`forward_verify` runs a sampled request's pass (``sampler``): its head runs beside the final mixer and
    the program that decides serves these rows."""

    return (
        verify.split is not None
        and verify.alignment is not None
        and _decode_table(model) is not None
        and _verify_spans(model, model.layers[0], verify)
        and _span_head(model, verify, model.final_mixer, verify.rows) is not None
        and fused_kernels.sampled_rows.serves(model.mesh_device, verify.rows)
        and fused_kernels.draft_glue.serves()
    )


def _release_pass_inputs(*inputs) -> None:
    for value in inputs:
        if value is not None:
            value.deallocate()


def _capture_trace(mesh_device, cq_id: int, body: Callable[[], Any]) -> tuple[int, Any]:
    """One trace capture around ``body`` on ``cq_id``; returns the trace id and the body's result.

    When the body raises, the capture is ended and the trace released before the error propagates: a mesh closed with
    a capture still open never returns."""

    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=cq_id)
    try:
        result = body()
    except BaseException:
        try:
            ttnn.end_trace_capture(mesh_device, trace_id, cq_id=cq_id)
        finally:
            try:
                ttnn.release_trace(mesh_device, trace_id)
            except Exception:  # the trace is the lesser loss: the primary error is the one to raise
                pass
        raise
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=cq_id)
    return trace_id, result


def capture_verify(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNVerifyState,
    state: Qwen38TTNNTextModelGenericState,
    *,
    catch_up: bool,
    guard: Callable[[str], AbstractContextManager[Any]],
    cq_id: int = 0,
) -> tuple[int, Qwen38TTNNVerifyOutput]:
    """Capture one verify body (``catch_up`` False for the first pass after a seed, True after); returns the trace id
    and the output whose readback address every replay rewrites. Capture records without executing."""

    with corruptible_allocation_scope(model.mesh_device):

        def _body():
            with guard(f"verify capture catch_up={catch_up}"):
                return forward_verify(model, verify, state, catch_up=catch_up)

        trace_id, output = _capture_trace(model.mesh_device, cq_id, _body)
    return trace_id, output


def capture_verify_opened(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNVerifyState,
    state: Qwen38TTNNTextModelGenericState,
    *,
    guard: Callable[[str], AbstractContextManager[Any]],
    cq_id: int = 0,
    sampler: Any = None,
) -> tuple[int, int, Qwen38TTNNVerifyOutput]:
    """:func:`capture_verify` (``catch_up`` False) as two traces, the pass's opening and its rest; returns both ids and the
    output. ``sampler``: a sampled request's pass (:func:`forward_verify`).  No other trace's body may run between the two: the opening's tensors live in transient buffers.
    """

    with corruptible_allocation_scope(model.mesh_device):

        def _opening():
            with guard("verify opening capture"):
                return forward_verify_opening(model, verify, state, catch_up=False)

        opening_id, opening = _capture_trace(model.mesh_device, cq_id, _opening)

        def _body():
            with guard("verify capture after its opening"):
                return forward_verify(model, verify, state, catch_up=False, opening=opening, sampler=sampler)

        trace_id, output = _capture_trace(model.mesh_device, cq_id, _body)
    return opening_id, trace_id, output


# --------------------------------------------------------------------------- the split verify (the host decides)


@dataclass
class Qwen38TTNNVerifyHeadOutput:
    """The head's retained tensors, at trace-stable addresses: ``readback`` FP32 ROW_MAJOR
    ``[1,1,1,head_readback_width(rows)]`` (the host's one read between the head and the tail), ``roots`` the
    layer-47 residual rows ``[1,4,32,640]`` BF16 (the tail's alignment input), ``logits`` the verify rows' sharded
    logits (the host's full-row fallback reads them eagerly)."""

    readback: Any
    roots: Any
    logits: Any
    # The head's (catch_up, selectors, RoPE rows, QSA verify inputs): the tail runs at the same P and accept count
    # and reads them instead of deriving them again (None: the tail derives its own).
    prologue: tuple[bool, Any, Any, Any] | None = None
    active: bool = True

    def release_tensors(self) -> None:
        if not self.active:
            raise RuntimeError("verify head tensors were already released")
        _deallocate(self.readback, self.roots, self.logits.tensor)
        if self.prologue is not None:
            _, selectors, rope, qsa_verify = self.prologue
            qsa_verify.deallocate()
            rope.deallocate()
            if selectors is not None:
                selectors.deallocate()
        self.active = False


@dataclass(frozen=True)
class Qwen38TTNNVerifyHeadReadback:
    """The parsed head readback: the device's accept count and next token (its greedy verdict), the ``rows``
    verify argmaxes, and ``candidate_rows`` fp32 ``[rows, 256]`` (row j: the 1-row candidate row of verify row j,
    ``Qwen38CandidateRow.from_host_row`` parses one)."""

    accepted: int
    next_token: int
    argmaxes: tuple[int, ...]
    candidate_rows: torch.Tensor


@dataclass(frozen=True)
class Qwen38TTNNVerifyDecision:
    """The host's verdict on one split pass: ``accepted`` drafts ``a*``, the token ``x*`` emitted after them, the
    alignment rows' tokens (``rows`` lanes: ``[d_1 .. d_a*, x*, ZERO_EMBEDDING_TOKEN ...]``; the argmax lanes on
    the greedy path), and the statistics the pass record carries."""

    accepted: int
    next_token: int
    alignment_tokens: tuple[int, ...]
    statistics: Mapping[str, Any] = field(default_factory=dict)


def _verify_qsa_modules(model: Qwen38TTNNTextModel, verify: Qwen38TTNNVerifyState) -> list[Any]:
    """The QSA modules that read a pass's verify inputs: the backbone's QSA layers and the alignment layer's."""

    layers = [layer.attention for layer in model.layers]
    if verify.alignment is not None:
        layers.append(verify.alignment.layer.attention)
    return [attention for attention in layers if isinstance(attention, qsa_module.Qwen38TTNNQSA)]


def _lane_derive_tables(model):
    """The RoPE tables the fused lane derive reads when the model runs the fused position derive, else None."""

    if getattr(model, "_position_derive", None) is None:
        return None
    return model.rope_table.cos_table, model.rope_table.sin_table


def _verify_position_inputs(model: Qwen38TTNNTextModel, verify: Qwen38TTNNVerifyState, state) -> tuple[Any, Any]:
    """The verify rows' RoPE rows and QSA inputs at the device position P: everything from the fused lane derive, or the
    RoPE rows from the table lookups of the chunk form."""

    if verify.solve is not None:
        return _LaneRows.derive(model, verify.solve, state.position.scalar, state.position, rows=verify.rows)
    dram = ttnn.DRAM_MEMORY_CONFIG
    chunk_constants = verify.qsa_chunk_constants
    tables = _lane_derive_tables(model)
    shift_row = None
    if VERIFY_LANE_ROPE and tables is not None:
        shift_row = ttnn.multiply(state.position.ones_row, state.position.shift, memory_config=dram)
    qsa_verify = qsa_module.derive_qsa_verify_inputs(
        state.position.scalar,
        model.qsa_position_constants,
        verify.qsa_verify_constants,
        rope_tables=tables,
        rope_shift_row=shift_row,
        lean=qsa_module.verify_derive_lean(_verify_qsa_modules(model, verify)),
    )
    _deallocate(shift_row)
    if qsa_verify.lane_rope is not None:
        rope = Qwen38TTNNRoPEInputs(None, *qsa_verify.lane_rope)
        return rope, replace(qsa_verify, lane_rope=None)
    index_row = state.position.index_row()
    # The RoPE rows read the table at the rows' positions less the sequence's rotary shift (0 for text).
    rope_index_row = state.position.rope_index_row(index_row)
    index_rows = ttnn.add(rope_index_row, chunk_constants.arange32_lanes, memory_config=dram)
    block_start_row = state.position.rope_block_start_index_row(index_row)
    block_start_rows = ttnn.add(block_start_row, chunk_constants.block_start_lanes, memory_config=dram)
    rope = model.rope_table.rows_chunk(index_rows, block_start_rows)
    _deallocate(index_row, rope_index_row, index_rows, block_start_row, block_start_rows)
    return rope, qsa_verify


def _split_prologue(model: Qwen38TTNNTextModel, verify: Qwen38TTNNVerifyState, state, *, catch_up: bool):
    """The verify body's position inputs (RoPE rows, QSA verify inputs) and, with ``catch_up``, the selectors of the
    previous pass's accept; the head and the tail each derive them from the position scalar, which the head leaves
    where it found it."""

    selectors = gdn_module.build_rows_selectors(verify.accepted, verify.rows_constants) if catch_up else None
    rope, qsa_verify = _verify_position_inputs(model, verify, state)
    return selectors, rope, qsa_verify


def forward_verify_head(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNVerifyState,
    state: Qwen38TTNNTextModelGenericState,
    *,
    catch_up: bool,
    observer: Callable[[str], Any] | None = None,
) -> Qwen38TTNNVerifyHeadOutput:
    """The verify body up to and including the device accept, for a pass the host decides.

    Runs the 48 layers, the final mixer, the per-row argmaxes, ``accept_rows`` and the candidates epilogue, and lands
    the readback row ``[a, t', argmax_0 .. argmax_31 | candidates rows]``. No alignment, no position update: the
    layer-47 residual rows and the sharded logits stay allocated for the tail. Same contract as :func:`forward_verify`.
    """

    _validate_verify_state(model, verify)
    if verify.split is None:
        raise ValueError("the split verify needs the verify state's split buffers (candidates_constants)")
    if not isinstance(catch_up, bool):
        raise TypeError(f"catch_up must be a bool, got {catch_up!r}")
    if model.poisoned:
        raise RuntimeError("the text model is poisoned")
    split = verify.split
    dram = ttnn.DRAM_MEMORY_CONFIG
    processed_layers = 0

    def stage(name: str) -> None:
        if observer is not None:
            observer(f"verify_head:{name}")

    try:
        selectors, rope, qsa_verify = _split_prologue(model, verify, state, catch_up=catch_up)
        residual = _embed_rows(model, verify.token_row, verify)
        stage("prologue")

        def layer_done(layer_index: int) -> None:
            nonlocal processed_layers
            processed_layers += 1
            stage(f"layer-{layer_index}")

        residual = _forward_backbone_verify(
            model,
            residual,
            state,
            verify,
            rope_rows=rope,
            qsa_verify=qsa_verify,
            selectors=selectors,
            layer_done=layer_done,
        )
        hidden = model.final_mixer.rows(residual, flat_views=True)
        candidates = None
        if getattr(model.model_io.lm_head, "greedy_rows_with_candidates", None) is not None and verify.rows > 1:
            argmax_lanes, logits, candidates = _resolve_rows_with_candidates(
                model,
                hidden,
                rows=verify.rows,
                sentinel_tail=verify.accept_constants.sentinel_tail,
                constants=split.candidates_constants,
                into=split.candidates_readback,
            )
        else:
            retained: list[Any] = []
            argmax_lanes = _resolve_rows(
                model, hidden, rows=verify.rows, sentinel_tail=verify.accept_constants.sentinel_tail, retain=retained
            )
            (logits,) = retained
        _deallocate(hidden)
        stage("head")
        accept = accept_rows(argmax_lanes, verify.draft_lanes, verify.accept_constants)
        stage("accept")
        if candidates is None:
            candidates = model.model_io.lm_head.sampling_candidates(
                logits, split.candidates_constants, into=split.candidates_readback
            )
        flat = ttnn.reshape(candidates, (1, 1, 1, verify.rows * CANDIDATE_LANES_PER_ROW))
        if not same_buffer(flat, candidates):  # never free a view's source
            _deallocate(candidates)
        readback = ttnn.concat([accept.accepted_lane, accept.next_token, argmax_lanes, flat], dim=3, memory_config=dram)
        width = head_readback_width(verify.rows)
        if _shape(readback) != (1, 1, 1, width) or readback.dtype != ttnn.float32:
            raise RuntimeError(f"verify head readback must be FP32 [1,1,1,{width}], got {tensor_metadata(readback)}")
        _deallocate(flat, argmax_lanes)
        accept.deallocate()
        prologue = (catch_up, selectors, rope, qsa_verify)
        if not SHARED_PROLOGUE:
            qsa_verify.deallocate()
            rope.deallocate()
            if selectors is not None:
                selectors.deallocate()
            prologue = None
        stage("epilogue")
        return Qwen38TTNNVerifyHeadOutput(readback, residual, logits, prologue=prologue)
    except BaseException as error:
        model._mark_poisoned("forward_verify_head", processed_layers, error)


def forward_verify_tail(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNVerifyState,
    state: Qwen38TTNNTextModelGenericState,
    head: Qwen38TTNNVerifyHeadOutput,
    *,
    catch_up: bool,
    observer: Callable[[str], Any] | None = None,
) -> Qwen38TTNNVerifyOutput:
    """The rest of a split pass once the host wrote its decision (:func:`write_verify_decision`): the alignment rows on
    the head's roots with the host's tokens, the readback row ``[a*, x*, d_1', alignment tokens]``, the accept scalar
    for the next commit, then ``P <- P + a* + 1`` as the last op."""

    _validate_verify_state(model, verify)
    if verify.split is None:
        raise ValueError("the split verify needs the verify state's split buffers (candidates_constants)")
    if not isinstance(head, Qwen38TTNNVerifyHeadOutput) or not head.active:
        raise ValueError("the verify tail needs the live head output whose roots it reads")
    if _shape(head.roots) != RESIDUAL_ROWS_SHAPE or head.roots.dtype != ttnn.bfloat16:
        raise RuntimeError(f"verify head roots must be BF16 {RESIDUAL_ROWS_SHAPE}, got {tensor_metadata(head.roots)}")
    if not isinstance(catch_up, bool):
        raise TypeError(f"catch_up must be a bool, got {catch_up!r}")
    if model.poisoned:
        raise RuntimeError("the text model is poisoned")
    split = verify.split
    dram = ttnn.DRAM_MEMORY_CONFIG

    def stage(name: str) -> None:
        if observer is not None:
            observer(f"verify_tail:{name}")

    try:
        shared = head.prologue is not None and head.prologue[0] == catch_up
        if shared:
            _, selectors, rope, qsa_verify = head.prologue
        else:
            selectors, rope, qsa_verify = _split_prologue(model, verify, state, catch_up=catch_up)
        accepted_lane = ttnn.to_layout(split.accept_tile, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
        derived: tuple[Any, ...] = ()
        if DERIVED_DECISION:
            # a* and x* from the written tile and alignment row (x* is lane a*), as accept_rows derives them
            accept_index = ttnn.typecast(accepted_lane, ttnn.uint32, memory_config=dram)
            next_token = ttnn.gather(split.alignment_tokens, 3, accept_index, memory_config=dram)
            derived = (accept_index, next_token)
            accept = Qwen38TTNNAcceptResult(split.accept_tile, accepted_lane, accept_index, next_token)
        else:
            accept = Qwen38TTNNAcceptResult(split.accept_tile, accepted_lane, split.accept_index, split.next_token)
        stage("prologue")
        holding: list[Any] = []
        if verify.alignment is None:
            first_draft = verify.accept_constants.sentinel_lane
        else:
            first_draft = _forward_alignment(
                model,
                verify,
                head.roots,
                accept,
                split.alignment_tokens,
                rope_rows=rope,
                qsa_verify=qsa_verify,
                selectors=selectors,
                holding=holding,
            )
        stage("alignment")
        readback = ttnn.concat(
            [accept.accepted_lane, accept.next_token, first_draft, split.alignment_tokens], dim=3, memory_config=dram
        )
        if _shape(readback) != (1, 1, 1, READBACK_WIDTH) or readback.dtype != ttnn.float32:
            raise RuntimeError(
                f"verify readback must be FP32 [1,1,1,{READBACK_WIDTH}], got {tensor_metadata(readback)}"
            )
        if verify.alignment is not None:
            _deallocate(first_draft)
        landed = ttnn.copy(accept.accepted_tile, verify.accepted)
        if landed is not None and _tensor_key(landed) != _tensor_key(verify.accepted):
            raise RuntimeError("verify accept count did not land in its persistent buffer")
        # P <- P + a* + 1: exact UINT32 adds into the resident scalar, the body's last op.
        key = _tensor_key(state.position.scalar)
        advanced = ttnn.add(state.position.scalar, accept.accepted_index, memory_config=dram)
        advanced_next = ttnn.add(advanced, 1, memory_config=dram)
        copied = ttnn.copy(advanced_next, state.position.scalar)
        if _tensor_key(state.position.scalar) != key or (copied is not None and _tensor_key(copied) != key):
            raise RuntimeError("verify position advance did not write the resident scalar in place")
        _deallocate(advanced, advanced_next, accepted_lane, *derived)  # the host-written scalars stay
        if not shared:
            qsa_verify.deallocate()
            rope.deallocate()
            if selectors is not None:
                selectors.deallocate()
        stage("epilogue")
        return Qwen38TTNNVerifyOutput(readback, held=holding[0] if holding else None)
    except BaseException as error:
        model._mark_poisoned("forward_verify_tail", 0, error)


def capture_verify_head(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNVerifyState,
    state: Qwen38TTNNTextModelGenericState,
    *,
    catch_up: bool,
    guard: Callable[[str], AbstractContextManager[Any]],
    cq_id: int = 0,
    push: Qwen38TTNNRowPush | None = None,
) -> tuple[int, Qwen38TTNNVerifyHeadOutput]:
    with corruptible_allocation_scope(model.mesh_device):

        def _body():
            with guard(f"verify head capture catch_up={catch_up}"):
                output = forward_verify_head(model, verify, state, catch_up=catch_up)
                if push is not None:
                    push.push(output.readback)
                return output

        trace_id, output = _capture_trace(model.mesh_device, cq_id, _body)
    return trace_id, output


def capture_verify_tail(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNVerifyState,
    state: Qwen38TTNNTextModelGenericState,
    head: Qwen38TTNNVerifyHeadOutput,
    *,
    catch_up: bool,
    guard: Callable[[str], AbstractContextManager[Any]],
    cq_id: int = 0,
) -> tuple[int, Qwen38TTNNVerifyOutput]:
    """Capture the tail after the head whose roots it reads; the draft body is captured after this tail's output."""

    with corruptible_allocation_scope(model.mesh_device):

        def _body():
            with guard(f"verify tail capture catch_up={catch_up}"):
                return forward_verify_tail(model, verify, state, head, catch_up=catch_up)

        trace_id, output = _capture_trace(model.mesh_device, cq_id, _body)
    return trace_id, output


def _verify_head_readback(values: torch.Tensor, *, rows: int) -> Qwen38TTNNVerifyHeadReadback:
    width = head_readback_width(rows)
    if values.numel() != width:
        raise RuntimeError(f"verify head readback has {values.numel()} lanes, expected {width}")
    fixed = len(HEAD_READBACK_FIXED_LANES)
    candidates = values[fixed + CHUNK_ROWS :].reshape(rows, CANDIDATE_LANES_PER_ROW)
    return Qwen38TTNNVerifyHeadReadback(
        accepted=int(values[0].item()),
        next_token=int(values[1].item()),
        argmaxes=tuple(int(value) for value in values[fixed : fixed + rows]),
        candidate_rows=candidates.clone(),
    )


# The per-pass rows (head row, pass row) are read into host tensors allocated once per buffer; the first reads of
# each buffer are checked against ttnn.to_torch, and a mismatch keeps ttnn.to_torch for that buffer.
FAST_READBACK = os.environ.get("QWEN38_MTP_FAST_READBACK", "1") != "0"
FAST_READBACK_CHECKS = 2
_READBACK_HOSTS: dict[tuple[str, int], list[Any]] = {}


def _read_coordinate0(tensor) -> torch.Tensor:
    """Coordinate 0's replica of a persistent FP32 ROW_MAJOR row, blocking."""

    local = ttnn.get_device_tensors(tensor)[0]
    if not FAST_READBACK or not hasattr(ttnn, "copy_device_to_host_tensor"):
        return ttnn.to_torch(local)
    key = _tensor_key(tensor)
    cached = _READBACK_HOSTS.get(key)
    checking = cached is None or (cached[0] is not None and cached[2] < FAST_READBACK_CHECKS)
    try:
        if cached is None:
            host = torch.zeros(tuple(local.shape), dtype=torch.float32)
            cached = _READBACK_HOSTS[key] = [ttnn.from_torch(host, dtype=local.dtype, layout=local.layout), host, 0]
        host_tensor, host, checked = cached
        if host_tensor is None:
            return ttnn.to_torch(local)
        ttnn.copy_device_to_host_tensor(local, host_tensor, blocking=True)
        values = host.clone()
    except Exception:  # noqa: BLE001 - only while the buffer is being checked: then to_torch for good
        if not checking:
            raise
        _READBACK_HOSTS[key] = [None, None, 0]
        return ttnn.to_torch(local)
    if checked < FAST_READBACK_CHECKS:
        expected = ttnn.to_torch(local)
        if not torch.equal(expected.reshape(-1).to(torch.float32), values.reshape(-1)):
            cached[0] = None  # the host tensor does not share the torch storage: read through to_torch
            return expected
        cached[2] = checked + 1
    return values


# The split form's head row, and its and the fused form's pass row, reach the host through D2H sockets on device (0, 0):
# the trace's last program pushes the row into a pinned FIFO the host polls, in place of a command-queue read after the trace.
ROW_PUSH = os.environ.get("QWEN38_MTP_ROW_PUSH", "1") != "0"
ROW_PUSH_PAGES = 2
ROW_PUSH_PAGE_ALIGNMENT = 64


class Qwen38TTNNRowPush:
    """One FP32 ROW_MAJOR row ``[1, 1, 1, width]`` a trace pushes to the host once per replay; :meth:`read` takes
    that replay's page (blocking)."""

    def __init__(self, socket, page: torch.Tensor, width: int) -> None:
        self.socket, self.page, self.width = socket, page, width
        self.pending = 0

    @classmethod
    def open(cls, mesh_device, core: tuple[int, int], width: int) -> "Qwen38TTNNRowPush | None":
        """The socket on ``core`` of device (0, 0); ``None`` when the system cannot map its pinned FIFO."""

        page_bytes = -(-width * 4 // ROW_PUSH_PAGE_ALIGNMENT) * ROW_PUSH_PAGE_ALIGNMENT
        try:
            sender = ttnn.MeshCoreCoord(ttnn.MeshCoordinate(0, 0), ttnn.CoreCoord(*core))
            socket = ttnn.D2HSocket(mesh_device, sender, ROW_PUSH_PAGES * page_bytes, in_process=True)
            socket.set_page_size(page_bytes)
        except RuntimeError as error:
            print(f"RESULT MTP_ROW_PUSH core {core} unavailable: {str(error).strip()[:300]}", file=sys.stderr)
            return None
        return cls(socket, torch.zeros(page_bytes // 4, dtype=torch.float32), width)

    def check(self, row) -> bool:
        """One eager push of ``row`` (outside any trace) against its command-queue read; compiles the push program
        the capture replays."""

        expected = _read_coordinate0(row).reshape(-1)
        self.push(row)
        self.launched()
        return torch.equal(self.read(), expected)

    def push(self, row) -> None:
        if _shape(row) != (1, 1, 1, self.width) or row.dtype != ttnn.float32 or row.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(f"a pushed row must be FP32 ROW_MAJOR [1,1,1,{self.width}], got {tensor_metadata(row)}")
        ttnn.experimental.send_async_d2h(row, self.socket)

    def launched(self) -> None:
        self.pending += 1

    def read(self) -> torch.Tensor:
        if self.pending < 1:
            raise RuntimeError("no pushed row to read")
        self.socket.read_tensor(self.page)
        self.pending -= 1
        return self.page[: self.width].clone()

    def drain(self) -> None:
        """Reads the pages of replays nobody read (a pass that failed between its launch and its read)."""

        while self.pending > 0:
            self.read()

    def close(self) -> None:
        """After the device is synchronized: drops the pages nobody read."""

        self.socket.discard_pending_pages()
        self.pending = 0


def read_verify_head(
    head: Qwen38TTNNVerifyHeadOutput, *, rows: int, push: Qwen38TTNNRowPush | None = None
) -> Qwen38TTNNVerifyHeadReadback:
    """Host readback (outside any trace, after a head replay) of the head row from coordinate 0: blocking, it
    completes the head; the host decides on it and writes before the tail is launched. With ``push`` the replay
    pushed the row."""

    if not head.active:
        raise RuntimeError("verify head tensors were released")
    values = push.read() if push is not None else _read_coordinate0(head.readback).reshape(-1)
    return _verify_head_readback(values, rows=rows)


def decide_greedy(tokens: Sequence[int], head: Qwen38TTNNVerifyHeadReadback) -> Qwen38TTNNVerifyDecision:
    """The greedy path's decision: the device's ``(a, t')`` written back (bitwise the fused body: the alignment
    tokens are the argmax lanes), recomputed on the host from the argmaxes and the drafts ``tokens[1:]`` (the longest
    prefix of drafts equal to their targets, then that row's argmax) and required to agree lane for lane."""

    drafts = [int(token) for token in tokens[1:]]
    if len(drafts) + 1 != len(head.argmaxes):
        raise ValueError(f"{len(drafts)} drafts against {len(head.argmaxes)} verify rows")
    accepted = 0
    while accepted < len(drafts) and head.argmaxes[accepted] == drafts[accepted]:
        accepted += 1
    next_token = head.argmaxes[accepted]
    if (accepted, next_token) != (head.accepted, head.next_token):
        raise RuntimeError(
            f"host greedy accept ({accepted}, {next_token}) vs the device's ({head.accepted}, {head.next_token}) "
            f"on argmaxes {head.argmaxes} and drafts {drafts}"
        )
    return Qwen38TTNNVerifyDecision(accepted, next_token, tuple(head.argmaxes), {"accept_checks": 1})


_ACCEPT_TILE_HOSTS: dict[tuple[int, Any, int], tuple[Any, Any]] = {}


def _accept_tile_host(mesh_device, dtype, accepted: int):
    """The replicated host tile of one accept count, built once per mesh, dtype and count."""

    key = (id(mesh_device), dtype, accepted)
    cached = _ACCEPT_TILE_HOSTS.get(key)
    if cached is not None and cached[0] is mesh_device:
        return cached[1]
    host = ttnn.from_torch(
        torch.full((1, 1, 1, 1), float(accepted)),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=_replicate_mapper(mesh_device),
    )
    _ACCEPT_TILE_HOSTS[key] = (mesh_device, host)
    return host


def write_verify_decision(
    model: Qwen38TTNNTextModel, verify: Qwen38TTNNVerifyState, decision: Qwen38TTNNVerifyDecision
) -> None:
    """Host writes of one pass's decision (outside any trace, between the head and the tail): the accept scalars,
    the next token and the alignment tokens (``rows`` lanes, then ``ZERO_EMBEDDING_TOKEN``)."""

    split = verify.split
    if split is None:
        raise ValueError("the verify state has no split buffers")
    accepted, next_token = decision.accepted, decision.next_token
    if isinstance(accepted, bool) or type(accepted) is not int or not 0 <= accepted < verify.rows:
        raise ValueError(f"accept count must be an int in [0,{verify.rows}), got {accepted!r}")
    if isinstance(next_token, bool) or type(next_token) is not int or next_token < 0:
        raise ValueError(f"next token must be a non-negative int, got {next_token!r}")
    tokens = [int(token) for token in decision.alignment_tokens]
    if len(tokens) != verify.rows or any(token < ZERO_EMBEDDING_TOKEN for token in tokens):
        raise ValueError(f"alignment tokens must be {verify.rows} ids (or the zero-embedding sentinel), got {tokens}")
    if tokens[accepted] != next_token:
        raise ValueError(f"alignment token {tokens[accepted]} at row {accepted} is not the next token {next_token}")
    lanes = torch.full(TOKEN_ROW_SHAPE, float(ZERO_EMBEDDING_TOKEN))
    lanes[..., : verify.rows] = torch.tensor(tokens, dtype=torch.float32)
    replicate = _replicate_mapper(model.mesh_device)
    accept_host = _accept_tile_host(model.mesh_device, split.accept_tile.dtype, accepted)
    ttnn.copy_host_to_device_tensor(accept_host, split.accept_tile)
    writes = [(split.alignment_tokens, lanes, ttnn.ROW_MAJOR_LAYOUT)]
    if not DERIVED_DECISION:
        writes += [
            (split.accept_index, torch.full((1, 1, 1, 1), accepted, dtype=torch.int32), ttnn.ROW_MAJOR_LAYOUT),
            (split.next_token, torch.full((1, 1, 1, 1), float(next_token)), ttnn.ROW_MAJOR_LAYOUT),
        ]
    for target, host, layout in writes:
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(host, dtype=target.dtype, layout=layout, mesh_mapper=replicate), target
        )


# --------------------------------------------------------------------------- the device-decided sampled form

DEVICE_ACCEPT_ARITHMETIC = "device-theta"  # the accept program's law: the sampler tail's table weights, fp32 products


@dataclass(frozen=True)
class Qwen38TTNNAcceptStatistics:
    """The accept program's statistics row parsed (``fused.mtp_accept``'s lanes): ``weights[j]`` = w_j(d_{j+1}) and
    ``totals[j]`` = S_j per evaluated row (the rows up to the first rejection), ``guard_mask`` (bit j: row j's kept
    minimum did not clear the shard floor), ``resampled`` (a draft was rejected and x* drawn from its row), the
    device's ``accepted`` a* and ``token`` x*, ``theta`` (the draw's fp32 product) and ``kept`` (the drawing row's
    kept lanes).  ``row`` is the 16 lanes as read: the pass record's ``statistics``."""

    row: tuple[float, ...]
    weights: tuple[int, ...]
    totals: tuple[int, ...]
    guard_mask: int
    resampled: bool
    accepted: int
    token: int
    theta: float
    kept: int

    @property
    def guard_deviations(self) -> int:
        return bin(self.guard_mask).count("1")


def parse_accept_statistics(values: torch.Tensor) -> Qwen38TTNNAcceptStatistics:
    """The 16-lane row (as ``AcceptReference.statistics_row`` lays it out) parsed; -1 in a total marks an unevaluated
    row."""

    ma = mtp_accept_module
    lanes = values.reshape(-1).to(torch.float32)
    if lanes.numel() != ma.STATS_LANES:
        raise RuntimeError(f"accept statistics row has {lanes.numel()} lanes, expected {ma.STATS_LANES}")
    row = tuple(float(value) for value in lanes.tolist())
    evaluated = [j for j in range(ma.STAT_TOTAL - ma.STAT_WEIGHT) if row[ma.STAT_TOTAL + j] >= 0]
    return Qwen38TTNNAcceptStatistics(
        row=row,
        weights=tuple(int(row[ma.STAT_WEIGHT + j]) for j in evaluated),
        totals=tuple(int(row[ma.STAT_TOTAL + j]) for j in evaluated),
        guard_mask=int(row[ma.STAT_GUARD]),
        resampled=bool(row[ma.STAT_RESAMPLED]),
        accepted=int(row[ma.STAT_ACCEPTED]),
        token=int(row[ma.STAT_TOKEN]),
        theta=row[ma.STAT_THETA],
        kept=int(row[ma.STAT_KEPT]),
    )


def read_accept_statistics(verify: Qwen38TTNNVerifyState, cq_id: int = 0) -> Qwen38TTNNAcceptStatistics:
    """Host readback (outside any trace, after a device-decided pass) of the accept program's statistics row from
    coordinate 0, on queue ``cq_id`` (the early reader's queue reads it while the draft runs)."""

    if verify.split is None:
        raise ValueError("the verify state has no split buffers")
    return parse_accept_statistics(ttnn.to_torch(ttnn.get_device_tensors(verify.split.statistics)[0], cq_id=cq_id))


def read_candidate_rows(verify: Qwen38TTNNVerifyState) -> torch.Tensor:
    """Host readback (outside any trace) of the rows' candidate rows the head landed, fp32 ``[rows, 256]`` from
    coordinate 0: what the device decided on (a ledger's record, or the warm's reference input)."""

    if verify.split is None:
        raise ValueError("the verify state has no split buffers")
    values = ttnn.to_torch(ttnn.get_device_tensors(verify.split.candidates_readback)[0])
    return values.reshape(verify.rows, CANDIDATE_LANES_PER_ROW).to(torch.float32).clone()


def forward_verify_sampled(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNVerifyState,
    state: Qwen38TTNNTextModelGenericState,
    constants: Any,
    *,
    catch_up: bool,
    observer: Callable[[str], Any] | None = None,
) -> Qwen38TTNNVerifyOutput:
    """The device-decided sampled pass, one body: :func:`forward_verify_head`, then ``fused.mtp_accept`` deciding the
    pass on device into the split's decision buffers (as :func:`write_verify_decision` writes them) and
    ``split.statistics``, then :func:`forward_verify_tail`. Same contract as :func:`forward_verify`. The eager warm must
    run this very function: a program the warm did not compile cannot be loaded inside a capture."""

    if verify.split is None:
        raise ValueError("the device-decided sampled pass needs the verify state's split buffers")
    for name in ("policy_row", "uniforms", "weight_table"):
        if not hasattr(constants, name):
            raise TypeError(f"constants need the sampler tail's {name} (Qwen38TTNNSamplerTailConstants, rows = k + 1)")
    split = verify.split
    head = forward_verify_head(model, verify, state, catch_up=catch_up, observer=observer)
    try:
        statistics = mtp_accept_module.mtp_accept(
            split.candidates_readback,
            verify.draft_lanes,
            constants,
            accept_tile=split.accept_tile,
            accept_index=split.accept_index,
            next_token=split.next_token,
            alignment_tokens=split.alignment_tokens,
            statistics=split.statistics,
        )
        if _tensor_key(statistics) != _tensor_key(split.statistics):
            raise RuntimeError("the accept statistics did not land in the split's statistics row")
        if observer is not None:
            observer("verify_sampled:accept")
    except BaseException as error:
        head.release_tensors()
        model._mark_poisoned("forward_verify_sampled", BACKBONE_LAYERS, error)
    output = forward_verify_tail(model, verify, state, head, catch_up=catch_up, observer=observer)
    head.release_tensors()
    return output


def capture_verify_sampled(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNVerifyState,
    state: Qwen38TTNNTextModelGenericState,
    constants: Any,
    *,
    catch_up: bool,
    guard: Callable[[str], AbstractContextManager[Any]],
    cq_id: int = 0,
) -> tuple[int, Qwen38TTNNVerifyOutput]:
    """Capture the device-decided sampled pass as one trace; the draft body is captured after its output (the row it
    lands), the policy and the uniforms the program reads are host-written before every replay."""

    with corruptible_allocation_scope(model.mesh_device):

        def _body():
            with guard(f"verify sampled capture catch_up={catch_up}"):
                return forward_verify_sampled(model, verify, state, constants, catch_up=catch_up)

        trace_id, output = _capture_trace(model.mesh_device, cq_id, _body)
    return trace_id, output


# --------------------------------------------------------------------------- the commit body (split form)


def _commit_histories(model, verify: Qwen38TTNNVerifyState, state: Qwen38TTNNTextModelGenericState) -> bool:
    """:func:`forward_commit` as one program, where every GDN layer's next pass reads slot ``accepted`` itself: what is left
    are the raw key histories of the QSA layers and the PLE history. False: not this pass's form, nothing done."""

    glue = fused_kernels.draft_glue
    layers = list(zip(model.layers, state.layers, verify.layers))
    gdn = [entry for entry in layers if isinstance(entry[0].attention, Qwen38TTNNGDN)]
    free = _commit_free_pairs(model, state, verify)
    if not glue.serves() or verify.rows > glue.ROWS_MAX or len(free) != len(gdn):
        return False
    if any(scan.accepted is not None and scan.accepted is not verify.accepted for _, scan in free):
        return False
    qsa = [
        layer_verify.attention for layer, _, layer_verify in layers if not isinstance(layer.attention, Qwen38TTNNGDN)
    ]
    if verify.alignment is not None:
        qsa.append(verify.alignment.verify_state.attention)
    ple = [(generic_state, layer_verify.ple) for layer, generic_state, layer_verify in layers if layer.ple is not None]
    glue.commit(
        verify.accepted,
        [(own.raw_history, own.raw_rows) for own in qsa],
        [(own.history, own.normalized) for _, own in ple],
        rows=verify.rows,
    )
    for generic_state, _ in ple:
        generic_state.ple.token_context = None
    for gdn_state, scan in free:
        scan.accepted = verify.accepted
        gdn_state.use_slice_order()
        gdn_state.validate()
    return True


def forward_commit(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNVerifyState,
    state: Qwen38TTNNTextModelGenericState,
    *,
    observer: Callable[[str], Any] | None = None,
):
    """The commits of one pass as their own body: every layer's PLE / GDN / QSA commit of the previous pass's
    accepted prefix, then the MTP alignment layer's raw-history commit.

    Lets a pass run ``draft -> commit -> forward_verify(catch_up=False)`` so the commit replay overlaps the host's PLE
    lookup. No host tensor, no position change.
    """

    _validate_verify_state(model, verify)
    if model.poisoned:
        raise RuntimeError("the text model is poisoned")
    processed_layers = 0

    def stage(name: str) -> None:
        if observer is not None:
            observer(f"commit:{name}")

    try:
        if _commit_histories(model, verify, state):
            stage("histories")
            return
        selectors = gdn_module.build_rows_selectors(verify.accepted, verify.rows_constants)
        stage("selectors")
        for layer, generic_state, layer_verify in zip(model.layers, state.layers, verify.layers):
            if layer.ple is not None:
                layer.ple.commit_rows(layer_verify.ple, selectors)
                generic_state.ple.token_context = None
            if isinstance(layer.attention, Qwen38TTNNGDN):
                layer.attention.commit_rows(
                    generic_state.attention,
                    layer_verify.attention,
                    selectors,
                    step_committed_rows=layer_verify.gdn_step_anchor,
                )
            else:
                layer.attention.commit_verify(layer_verify.attention, selectors)
            processed_layers += 1
            stage(f"layer-{layer.layer_index}")
        if verify.alignment is not None:
            verify.alignment.layer.attention.commit_verify(verify.alignment.verify_state.attention, selectors)
        stage("alignment")
        selectors.deallocate()
    except BaseException as error:
        model._mark_poisoned("forward_commit", processed_layers, error)


def capture_commit(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNVerifyState,
    state: Qwen38TTNNTextModelGenericState,
    *,
    guard: Callable[[str], AbstractContextManager[Any]],
    cq_id: int = 0,
) -> int:
    with corruptible_allocation_scope(model.mesh_device):

        def _body():
            with guard("commit capture"):
                forward_commit(model, verify, state)

        trace_id, _ = _capture_trace(model.mesh_device, cq_id, _body)
    return trace_id


# --------------------------------------------------------------------------- the draft body


@dataclass(frozen=True)
class Qwen38TTNNDraftState:
    """Fixed-address buffers of the draft body: the MTP layer at one real row on the verify path's 32-row operands.

    ``qsa_state`` is the MTP layer's own draft raw history (the alignment state keeps its window for the pass's real
    commit); ``advance_selectors`` are the constant a = 0 selectors (the previous draft row joins the history);
    ``pass_row`` is the verify readback row this draft followed, then the next pass's ``[t', d_1 .. d_k, -1 ...]``.
    """

    drafts: int
    qsa_state: Any
    qsa_constants: qsa_module.Qwen38TTNNQSAVerifyConstants
    layer_state: Qwen38TTNNVerifyLayerState
    zero_accept: Any
    advance_selectors: gdn_module.Qwen38TTNNRowsSelectors
    sentinel_rest: Any
    pass_row: Any
    _owner: object = field(repr=False, compare=False)
    # the private form's own generic layer state (the alignment layer's caches, a staging tile and a raw-key ring of its
    # own) and the ring select stack of its device hand-off
    generic_state: Any = None
    ring_select_stack: Any = None
    ring_select_table: Any = None  # the decode form's P % 4 ring selects


def _validate_draft_state(model: Qwen38TTNNTextModel, verify: Qwen38TTNNVerifyState, draft: Qwen38TTNNDraftState):
    _validate_verify_state(model, verify)
    if verify.alignment is None:
        raise ValueError("the draft body needs the verify state's MTP alignment components")
    if not isinstance(draft, Qwen38TTNNDraftState) or draft._owner is not model._state_owner:
        raise ValueError("draft state was not allocated by this model owner")
    if draft.drafts != verify.drafts or draft.qsa_constants.rows != 1 or draft.advance_selectors.rows != verify.rows:
        raise ValueError(f"draft state (k={draft.drafts}) does not match the verify state (k={verify.drafts})")
    if draft.qsa_constants.chunk is not verify.qsa_chunk_constants:
        raise ValueError("draft QSA constants must sit beside the verify state's chunk constants")
    _validate_layer_verify_state(verify.alignment.layer, draft.layer_state, 1, 1)
    if draft.layer_state.attention is not draft.qsa_state or draft.layer_state.moe is not verify.alignment.layer.mlp:
        raise ValueError("draft layer state must run the draft QSA state through the MTP layer's own rows-1 MoE")
    for name, tensor, shape in (
        ("draft sentinel rest", draft.sentinel_rest, (1, 1, 1, CHUNK_ROWS - 1)),
        ("draft pass row", draft.pass_row, (1, 1, 1, PASS_ROW_WIDTH)),
    ):
        if _shape(tensor) != shape or tensor.dtype != ttnn.float32 or tensor.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(f"{name} must be FP32 ROW_MAJOR {shape}, got {tensor_metadata(tensor)}")
    if _shape(draft.zero_accept) != (1, 1, 1, 1) or draft.zero_accept.dtype != ttnn.float32:
        raise RuntimeError(f"draft zero accept must be FP32 [1,1,1,1], got {tensor_metadata(draft.zero_accept)}")


def allocate_draft_state(
    model: Qwen38TTNNTextModel, verify: Qwen38TTNNVerifyState, *, form: str | None = None
) -> Qwen38TTNNDraftState:
    """Allocate the draft body's buffers beside ``verify`` (before any capture); needs the alignment components.
    ``form`` is one of ``DRAFT_FORMS`` (default ``DRAFT_FORM``)."""

    _validate_verify_state(model, verify)
    form = DRAFT_FORM if form is None else form
    if form not in DRAFT_FORMS:
        raise ValueError(f"draft form must be one of {DRAFT_FORMS}, got {form!r}")
    if verify.alignment is None:
        raise ValueError("the draft body needs the verify state's MTP alignment components")
    layer = verify.alignment.layer
    mesh_device, mesh_contract = model.mesh_device, model.mesh_contract
    actions: list[tuple[str, Callable[[], Any]]] = []
    try:
        qsa_state = layer.attention.allocate_verify_state()
        actions.append(("draft QSA state", lambda: layer.attention.release_verify_state(qsa_state)))
        qsa_constants = qsa_module.Qwen38TTNNQSAVerifyConstants.build(
            mesh_device, mesh_contract, verify.qsa_chunk_constants, rows=1
        )
        actions.append(("draft QSA constants", qsa_constants.deallocate))
        moe_input = _allocate_hidden_sharded_zeros(
            mesh_device, mesh_contract, (1, 1, 1, LOCAL_HIDDEN_SIZE), label="draft MoE input"
        )
        actions.append(("draft MoE input", lambda: _deallocate(moe_input)))
        layer_state = Qwen38TTNNVerifyLayerState(
            layer.namespace, layer.layer_index, 1, qsa_state, None, layer.mlp, moe_input
        )
        zero_accept = _upload_replicated(
            mesh_device,
            mesh_contract,
            torch.zeros((1, 1, 1, 1)),
            ttnn.float32,
            ttnn.TILE_LAYOUT,
            label="draft zero accept",
        )
        actions.append(("draft zero accept", lambda: _deallocate(zero_accept)))
        advance_selectors = gdn_module.build_rows_selectors(zero_accept, verify.rows_constants)
        actions.append(("draft advance selectors", advance_selectors.deallocate))
        sentinel_rest = _upload_replicated(
            mesh_device,
            mesh_contract,
            torch.full((1, 1, 1, CHUNK_ROWS - 1), float(ZERO_EMBEDDING_TOKEN)),
            ttnn.float32,
            ttnn.ROW_MAJOR_LAYOUT,
            label="draft sentinel rest",
        )
        actions.append(("draft sentinel rest", lambda: _deallocate(sentinel_rest)))
        pass_row = _upload_replicated(
            mesh_device,
            mesh_contract,
            torch.full((1, 1, 1, PASS_ROW_WIDTH), float(ZERO_EMBEDDING_TOKEN)),
            ttnn.float32,
            ttnn.ROW_MAJOR_LAYOUT,
            label="draft pass row",
        )
        actions.append(("draft pass row", lambda: _deallocate(pass_row)))
        ring_select_table = generic_state = ring_select_stack = None
        if form == "decode":
            ring_select_table = _upload_replicated(
                mesh_device,
                mesh_contract,
                qsa_module.verify_handoff_ring_select_table(),
                ttnn.bfloat16,
                ttnn.ROW_MAJOR_LAYOUT,
                label="draft ring select table",
            )
            actions.append(("draft ring select table", lambda: _deallocate(ring_select_table)))
        elif form == "private":
            base = verify.alignment.generic_state
            private = layer.attention.allocate_draft_generic_state(base.attention)
            actions.append(("draft 1-row QSA state", lambda: layer.attention.release_draft_generic_state(private)))
            generic_state = replace(base, attention=private)
            ring_select_stack = qsa_module.upload_ring_select_stack(mesh_device, mesh_contract)
            actions.append(("draft ring select stack", lambda: _deallocate(ring_select_stack)))
        draft = Qwen38TTNNDraftState(
            drafts=verify.drafts,
            qsa_state=qsa_state,
            qsa_constants=qsa_constants,
            layer_state=layer_state,
            zero_accept=zero_accept,
            advance_selectors=advance_selectors,
            sentinel_rest=sentinel_rest,
            pass_row=pass_row,
            _owner=model._state_owner,
            generic_state=generic_state,
            ring_select_stack=ring_select_stack,
            ring_select_table=ring_select_table,
        )
        _validate_draft_state(model, verify, draft)
        return draft
    except BaseException as error:
        _run_cleanup("draft state allocation", list(reversed(actions)), primary=error)
        raise


def release_draft_state(model: Qwen38TTNNTextModel, verify: Qwen38TTNNVerifyState, draft: Qwen38TTNNDraftState):
    """Release the draft buffers; the MTP layer's own MoE is not owned here and stays."""

    _validate_draft_state(model, verify, draft)
    layer = verify.alignment.layer
    private = []
    if draft.generic_state is not None:
        private = [
            ("draft ring select stack", lambda: _deallocate(draft.ring_select_stack)),
            (
                "draft 1-row QSA state",
                lambda: layer.attention.release_draft_generic_state(draft.generic_state.attention),
            ),
        ]
    _run_cleanup(
        "draft state",
        [
            *private,
            ("draft pass row", lambda: _deallocate(draft.pass_row)),
            ("draft ring select table", lambda: _deallocate(draft.ring_select_table)),
            ("draft sentinel rest", lambda: _deallocate(draft.sentinel_rest)),
            ("draft advance selectors", draft.advance_selectors.deallocate),
            ("draft zero accept", lambda: _deallocate(draft.zero_accept)),
            ("draft MoE input", lambda: _deallocate(draft.layer_state.moe_input)),
            ("draft QSA constants", draft.qsa_constants.deallocate),
            ("draft QSA state", lambda: layer.attention.release_verify_state(draft.qsa_state)),
        ],
    )


def _token_row_from_lane(model: Qwen38TTNNTextModel, lane, sentinel_rest):
    """The FP32 TILE ``[1,1,1,32]`` token row of one device id: lane 0 = the id, lanes 1..31 the zero-embedding
    sentinel (a concat and a relayout: the id is copied, never computed)."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    lanes = ttnn.concat([lane, sentinel_rest], dim=3, memory_config=dram)
    token_row = ttnn.to_layout(lanes, ttnn.TILE_LAYOUT, memory_config=dram)
    _deallocate(lanes)
    model.model_io.embedding.validate_token_row(token_row, label="draft token row")
    return token_row


def _lane(tensor, index: int):
    """A 32-bit copy of lane ``index`` of an FP32 ROW_MAJOR ``[1,1,1,W]`` row as ``[1,1,1,1]``."""

    lane = ttnn.slice(tensor, (0, 0, 0, index), (1, 1, 1, index + 1), memory_config=ttnn.DRAM_MEMORY_CONFIG)
    if _shape(lane) != (1, 1, 1, 1) or lane.dtype != ttnn.float32 or lane.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise RuntimeError(f"lane {index} slice must be FP32 ROW_MAJOR [1,1,1,1], got {tensor_metadata(lane)}")
    return lane


def _land(source, target, *, label: str) -> None:
    landed = ttnn.copy(source, target)
    if landed is not None and _tensor_key(landed) != _tensor_key(target):
        raise RuntimeError(f"{label} did not land in its persistent buffer")


def forward_draft_history(model: Qwen38TTNNTextModel, verify: Qwen38TTNNVerifyState, draft: Qwen38TTNNDraftState):
    """The draft body's first op: the MTP layer's draft raw history <- the alignment window selected with the
    previous pass's accept count (the alignment state is read only).  As its own trace (``derive_history=False``
    on the draft body) it ends the draft's only read of a buffer the commit body rewrites, so a commit on a second
    command queue can start right behind it while the draft rows run (:class:`Qwen38TTNNCommitQueue`)."""

    _validate_draft_state(model, verify, draft)
    if model.poisoned:
        raise RuntimeError("the text model is poisoned")
    alignment = verify.alignment
    try:
        if fused_kernels.draft_glue.serves():
            source = alignment.verify_state.attention
            fused_kernels.draft_glue.history(
                verify.accepted, source.raw_history, source.raw_rows, draft.qsa_state.raw_history, rows=verify.rows
            )
            return
        selectors = gdn_module.build_rows_selectors(verify.accepted, verify.rows_constants)
        alignment.layer.attention.commit_verify(alignment.verify_state.attention, selectors, target=draft.qsa_state)
        selectors.deallocate()
    except BaseException as error:
        model._mark_poisoned("forward_draft_history", 0, error)


def _row_position_inputs(model: Qwen38TTNNTextModel, state: Qwen38TTNNTextModelGenericState, position):
    """The 1-row decode body's RoPE rows and QSA position inputs at the device scalar ``position`` (P + row): the decode
    tail's derive (fused program or chain) on a position view that swaps only the scalar."""

    real = state.position
    view = SimpleNamespace(
        scalar=position,
        shift=real.shift,
        ones_row=real.ones_row,
        index_row=lambda: ttnn.multiply(real.ones_row, position, memory_config=ttnn.DRAM_MEMORY_CONFIG),
        rope_index_row=real.rope_index_row,
        rope_block_start_index_row=real.rope_block_start_index_row,
    )
    if model._position_derive is not None:
        return model._position_derive(model, SimpleNamespace(position=view))
    index_row = view.index_row()
    rope_index_row = view.rope_index_row(index_row)
    rope_block_start_row = view.rope_block_start_index_row(index_row)
    rope = model.rope_table.rows(rope_index_row, rope_block_start_row)
    _deallocate(index_row, rope_index_row, rope_block_start_row)
    return rope, qsa_module.derive_qsa_position_inputs(position, model.qsa_position_constants)


def forward_draft(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNVerifyState,
    draft: Qwen38TTNNDraftState,
    state: Qwen38TTNNTextModelGenericState,
    verify_output: Qwen38TTNNVerifyOutput,
    *,
    derive_history: bool = True,
    observer: Callable[[str], Any] | None = None,
) -> None:
    """The k - 1 draft rows of one pass at the device position ``P`` (after the previous verify's ``P <- P + a + 1``).

    Row i embeds ``d_i`` from the device token chain, mixes it with the previous MTP residual, runs the MTP QSA layer
    at MTP position ``P + i - 1`` (writes by absolute position), the rows-1 MoE, final mixer, LM head and on-device
    resolve, and emits ``d_{i+1}``. Afterwards the next verify pass's ``token_row``, ``draft_lanes`` and
    ``draft.pass_row`` are assembled on device. No host tensor, no position change, no id through an FPU or reduce
    stage. ``derive_history=False`` leaves the history derivation to :func:`forward_draft_history`.

    The decode and private forms (``DRAFT_FORMS``) run the MTP layer's 1-row decode body instead. Its staging tile and
    raw-key ring are synchronized once, at row 0, from the draft raw history and the cache block at ``P & ~31``, then
    advance in place, so no ``commit_verify`` runs between rows. The caches are written by position as in the rows form:
    rows >= P are dead until the next verify pass rewrites them, rows < P % 32 of the block are written back unchanged.
    """

    def stage(name: str) -> None:
        if observer is not None:
            observer(f"draft:{name}")

    _validate_draft_state(model, verify, draft)
    if not isinstance(derive_history, bool):
        raise TypeError(f"derive_history must be a bool, got {derive_history!r}")
    if not isinstance(verify_output, Qwen38TTNNVerifyOutput) or not verify_output.active:
        raise ValueError("the draft body needs the live verify output whose readback row it reads")
    if _shape(verify_output.readback) != (1, 1, 1, READBACK_WIDTH) or verify_output.readback.dtype != ttnn.float32:
        raise RuntimeError(
            f"verify readback must be FP32 [1,1,1,{READBACK_WIDTH}], got {tensor_metadata(verify_output.readback)}"
        )
    if model.poisoned:
        raise RuntimeError("the text model is poisoned")
    alignment = verify.alignment
    qsa = alignment.layer.attention
    lm_head = model.model_io.lm_head
    constants = verify.accept_constants
    chunk_constants = verify.qsa_chunk_constants
    dram = ttnn.DRAM_MEMORY_CONFIG
    processed_rows = 0
    try:
        spanned = (
            draft.generic_state is None and draft.ring_select_table is None and _draft_spans(model, alignment, draft)
        )
        # a row's history, rotary rows and input mixer do not need each other: one program
        joined = spanned and verify.solve is not None and fused_kernels.draft_glue.serves()
        joined = joined and alignment.input_mixer.serves_row()
        beside: list[Any] = []
        if derive_history:
            with fused_kernels.program.collect() if joined else contextlib.nullcontext(beside) as beside:
                forward_draft_history(model, verify, draft)
        glued = fused_kernels.draft_glue.serves() and alignment.first_embedding is not None and verify.drafts > 1
        if glued:
            next_token, drafts = None, []  # the assembly reads both off the readback row
        else:
            next_token = _lane(verify_output.readback, READBACK_FIXED_LANES.index("next_token"))
            drafts = [_lane(verify_output.readback, READBACK_FIXED_LANES.index("first_draft"))]
        # One real row per draft step: the mixers, the LM head and the resolve run their 1-row forms (row 0 of the
        # rows forms bitwise). In the rows form the MTP layer runs its 32-row verify form on the row padded in place;
        # only the layer's input tile and its output are 32 rows.
        residual_row = alignment.residual  # the persistent row: never deallocated here
        stage("history")
        # the 1-row decode forms (None: the rows form)
        generic_state = draft.generic_state
        if draft.ring_select_table is not None:
            # The alignment's generic state: its staging tile and raw-key ring are free in verify mode
            # (leave_verify_mode rebuilds them), the caches are written by position as the rows form does.
            generic_state = alignment.generic_state
            qsa.handoff_verify_state_device(
                generic_state.attention,
                draft.qsa_state,
                position_scalar=state.position.scalar,
                constants=model.qsa_position_constants,
                arange32_lanes=chunk_constants.arange32_lanes,
                ring_select_table=draft.ring_select_table,
            )
            stage("handoff")
        embedding = alignment.first_embedding  # of the first draft (None: from its id)
        for row in range(verify.drafts - 1):
            position = state.position.scalar
            if row and not joined:
                position = ttnn.add(position, row, memory_config=dram)
            if generic_state is not None:
                rope, qsa_inputs = _row_position_inputs(model, state, position)
                if row == 0 and draft.ring_select_stack is not None:
                    qsa.handoff_draft_state_device(
                        generic_state.attention,
                        draft.qsa_state,
                        position,
                        qsa_inputs.kv_block_start,
                        draft.qsa_constants,
                        draft.ring_select_stack,
                    )
            elif joined:
                with fused_kernels.program.collect() as parts:
                    if row:  # the previous draft row joins the history
                        own = draft.qsa_state
                        fused_kernels.draft_glue.history(
                            draft.zero_accept, own.raw_history, own.raw_rows, own.raw_history, rows=1
                        )
                    rope, qsa_inputs = _LaneRows.derive(model, verify.solve, position, state.position, rows=1, step=row)
                beside = [*beside, *parts]
            else:
                if row and fused_kernels.draft_glue.serves():  # the previous draft row joins the history
                    own = draft.qsa_state
                    fused_kernels.draft_glue.history(
                        draft.zero_accept, own.raw_history, own.raw_rows, own.raw_history, rows=1
                    )
                elif row:
                    qsa.commit_verify(draft.qsa_state, draft.advance_selectors)
            if joined:
                pass
            elif generic_state is None and spanned and verify.solve is not None:
                rope, qsa_inputs = _LaneRows.derive(model, verify.solve, position, state.position, rows=1)
            elif generic_state is None:
                shift_row = None
                if DRAFT_LANE_ROPE and _lane_derive_tables(model) is not None:
                    shift_row = ttnn.multiply(state.position.ones_row, state.position.shift, memory_config=dram)
                qsa_inputs = qsa_module.derive_qsa_verify_inputs(
                    position,
                    model.qsa_position_constants,
                    draft.qsa_constants,
                    single_row=True,
                    rope_tables=_lane_derive_tables(model),
                    rope_shift_row=shift_row,
                    lean=qsa_module.verify_derive_lean([qsa]),
                )
                _deallocate(shift_row)
                if qsa_inputs.lane_rope is not None:
                    rope = Qwen38TTNNRoPEInputs(None, *qsa_inputs.lane_rope)
                    qsa_inputs = replace(qsa_inputs, lane_rope=None)
                else:
                    index_row = ttnn.multiply(state.position.ones_row, position, memory_config=dram)
                    rope_index_row = state.position.rope_index_row(index_row)
                    block_start_row = state.position.rope_block_start_index_row(index_row)
                    index_rows = ttnn.add(rope_index_row, chunk_constants.arange32_lanes, memory_config=dram)
                    block_start_rows = ttnn.add(block_start_row, chunk_constants.block_start_lanes, memory_config=dram)
                    rope = model.rope_table.rows_chunk(index_rows, block_start_rows)
                    _deallocate(index_row, rope_index_row, block_start_row, index_rows, block_start_rows)
            stage(f"row-{row}:inputs")
            if embedding is None:
                token_row = _token_row_from_lane(model, drafts[-1], draft.sentinel_rest)
                embedding = model.model_io.embedding.embed_device_token(token_row)
                _deallocate(token_row)
            if joined:
                mixed_row = alignment.input_mixer.row(embedding, residual_row, beside)
                beside = []
            else:
                mixed_row = alignment.input_mixer(embedding, residual_row)
            if embedding is not alignment.first_embedding:
                _deallocate(embedding)
            embedding = None
            hidden = None
            if residual_row is not alignment.residual:
                _deallocate(residual_row)
            stage(f"row-{row}:embed-mixer")
            if generic_state is not None:
                residual_row = alignment.layer.forward_decode_generic(
                    mixed_row, generic_state, prepared_ple=None, rope=rope, qsa_position=qsa_inputs
                )
            else:
                # The layer consumes its input tile: the pad is a view of mixed_row, so the layer's release of the view
                # is the one release of that buffer (mixed_row itself is never deallocated).
                mixed = mixed_row if joined else _pad_rows(mixed_row, 1, label="MTP draft mixed row")
                layer_inputs = dict(
                    prepared_ple_rows=None,
                    rope_rows=rope,
                    qsa_verify=qsa_inputs,
                    qsa_chunk_constants=chunk_constants,
                    selectors=None,
                )
                if spanned:
                    # the rows are updated in place: mixed_row is this draft's residual row afterwards
                    end = _forward_layer_verify_spanned(
                        alignment.layer,
                        mixed,
                        alignment.generic_state,
                        draft.layer_state,
                        final_mixer=alignment.final_mixer,
                        head=_span_head(model, verify, alignment.final_mixer, 1, verify_output.held),
                        **layer_inputs,
                    )
                    residual_row = mixed_row
                    hidden = end.hidden_rows if end.maxima is None else end
                else:
                    residual = _forward_layer_verify(
                        alignment.layer, mixed, alignment.generic_state, draft.layer_state, **layer_inputs
                    )
                    residual_row = ttnn.slice(
                        residual, (0, 0, 0, 0), (1, RESIDUAL_BRANCHES, 1, LOCAL_HIDDEN_SIZE), memory_config=dram
                    )  # row 0: a copy on this runtime (the PLE layer's slice form)
                    residual_row.update_tensor_topology(residual.tensor_topology())
                    _deallocate(residual)
            stage(f"row-{row}:layer")
            if _shape(residual_row) != (RESIDUAL_ROWS_SHAPE if joined else MTP_RESIDUAL_SHAPE):
                raise RuntimeError(
                    f"draft residual row has shape {_shape(residual_row)}, expected {MTP_RESIDUAL_SHAPE}"
                )
            if hidden is None:
                hidden = alignment.final_mixer(residual_row)
            head = _greedy_head(model, verify, hidden, rows=1)
            if head is not None:
                _release_rows(hidden)
                drafts.append(head.lanes)
                embedding = head.embedding
            else:
                logits = lm_head(hidden)
                candidates = lm_head.greedy_candidates(logits, values_by_gather=True)
                _deallocate(logits.tensor, hidden)
                resolved = lm_head.resolve_greedy_on_device(candidates)  # FP32 TILE token row, column 0 = the id
                _deallocate(candidates.local_indices, candidates.local_values)
                resolved_lanes = ttnn.to_layout(resolved, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
                _deallocate(resolved)
                drafts.append(_lane(resolved_lanes, 0))
                _deallocate(resolved_lanes)
            _deallocate(position if row and not joined else None)
            qsa_inputs.deallocate()
            rope.deallocate()
            processed_rows += 1
            stage(f"row-{row}:head")
        verify_output.release_held()
        if embedding is not alignment.first_embedding:
            _deallocate(embedding)  # of the last draft, which the next pass embeds with its token row
        if residual_row is not alignment.residual:
            _deallocate(residual_row)
        if glued:
            fused_kernels.draft_glue.assemble(
                verify_output.readback, drafts, draft.pass_row, verify.token_row, verify.draft_lanes
            )
            _deallocate(*drafts)
            stage("assemble")
            return
        token_lanes = ttnn.concat([next_token, *drafts, constants.sentinel_tail], dim=3, memory_config=dram)
        draft_lanes = ttnn.concat(
            [*drafts, constants.sentinel_tail, constants.sentinel_lane], dim=3, memory_config=dram
        )
        pass_row = ttnn.concat([verify_output.readback, token_lanes], dim=3, memory_config=dram)
        for name, lanes, shape in (
            ("assembled verify token lanes", token_lanes, TOKEN_ROW_SHAPE),
            ("assembled draft lanes", draft_lanes, TOKEN_ROW_SHAPE),
            ("assembled pass row", pass_row, (1, 1, 1, PASS_ROW_WIDTH)),
        ):
            if _shape(lanes) != shape or lanes.dtype != ttnn.float32 or lanes.layout != ttnn.ROW_MAJOR_LAYOUT:
                raise RuntimeError(f"{name} must be FP32 ROW_MAJOR {shape}, got {tensor_metadata(lanes)}")
        _land(pass_row, draft.pass_row, label="assembled pass row")
        token_tile = ttnn.to_layout(token_lanes, ttnn.TILE_LAYOUT, memory_config=dram)
        model.model_io.embedding.validate_token_row(token_tile, label="assembled verify token row")
        _land(token_tile, verify.token_row, label="assembled verify token row")
        _land(draft_lanes, verify.draft_lanes, label="assembled draft lanes")
        _deallocate(token_lanes, token_tile, draft_lanes, pass_row, next_token, *drafts)
        stage("assemble")
    except BaseException as error:
        model._mark_poisoned("forward_draft", processed_rows, error)


def capture_draft_history(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNVerifyState,
    draft: Qwen38TTNNDraftState,
    *,
    guard: Callable[[str], AbstractContextManager[Any]],
    cq_id: int = 0,
) -> int:
    with corruptible_allocation_scope(model.mesh_device):

        def _body():
            with guard(f"draft history capture k={verify.drafts}"):
                forward_draft_history(model, verify, draft)

        trace_id, _ = _capture_trace(model.mesh_device, cq_id, _body)
    return trace_id


def capture_draft(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNVerifyState,
    draft: Qwen38TTNNDraftState,
    state: Qwen38TTNNTextModelGenericState,
    verify_output: Qwen38TTNNVerifyOutput,
    *,
    guard: Callable[[str], AbstractContextManager[Any]],
    cq_id: int = 0,
    derive_history: bool = True,
    push: Qwen38TTNNRowPush | None = None,
) -> int:
    """Capture the draft body (after the verify body whose readback address it reads); returns the trace id. With
    ``push`` the body ends by pushing the pass row."""

    with corruptible_allocation_scope(model.mesh_device):

        def _body():
            with guard(f"draft capture k={verify.drafts}"):
                forward_draft(model, verify, draft, state, verify_output, derive_history=derive_history)
                if push is not None:
                    push.push(draft.pass_row)

        trace_id, _ = _capture_trace(model.mesh_device, cq_id, _body)
    return trace_id


def read_pass_row(
    verify: Qwen38TTNNVerifyState,
    draft: Qwen38TTNNDraftState,
    push: Qwen38TTNNRowPush | None = None,
    reader: Qwen38TTNNEarlyRowsReader | None = None,
) -> tuple[Qwen38TTNNVerifyReadback, tuple[int, ...]]:
    """Host readback (outside any trace, after a verify and the draft that followed it) of the pass row from
    coordinate 0: the verify's ``[a, t', d_1', argmaxes]`` and the assembled next verify tokens ``[t', d_1 .. d_k]``
    (whose first two lanes must be the verify's ``t'`` and ``d_1'``: the device token chain starts there).
    ``push``: the draft pushed it; ``reader``: read on its queue."""

    if push is not None:
        values = push.read()
    elif reader is not None:
        values = reader.read_pass_row(draft.pass_row)
    else:
        values = _read_coordinate0(draft.pass_row).reshape(-1)
    if values.numel() != PASS_ROW_WIDTH:
        raise RuntimeError(f"pass row readback has {values.numel()} lanes, expected {PASS_ROW_WIDTH}")
    readback = _verify_readback(values[:READBACK_WIDTH], rows=verify.rows)
    lanes = [int(value) for value in values[READBACK_WIDTH:].tolist()]
    tokens = tuple(lanes[: verify.rows])
    if min(tokens) < 0 or any(value != ZERO_EMBEDDING_TOKEN for value in lanes[verify.rows :]):
        raise RuntimeError(f"pass row token lanes hold {lanes}, expected {verify.rows} ids then the sentinel")
    if tokens[0] != readback.next_token or tokens[1] != readback.first_draft:
        expected = (readback.next_token, readback.first_draft)
        raise RuntimeError(f"pass row token lanes start {tokens[:2]}, its verify row says {expected}")
    return readback, tokens


def verify_pass_fits(position: int, allocated_context: int) -> bool:
    """The verify path writes the KV block at ``P & ~31`` and the next one; both must exist."""

    return (position & ~(CHUNK_ROWS - 1)) + 2 * CHUNK_ROWS <= allocated_context


# --------------------------------------------------------------------------- the pass loop


@dataclass(frozen=True)
class Qwen38TTNNMTPTraces:
    """The captured traces of one chain; exactly one of ``verify_catch_up`` (``draft -> verify_catch_up``) or
    ``commit`` (``draft -> commit -> verify_first``) is set.

    ``draft_history`` is the history derivation captured on its own (the two-command-queue form's fence point).
    ``verify_opening`` runs in front of ``verify_first``, or of a ``verify_sampled`` that is the same body
    (:func:`forward_verify` with its ``sampler``), when that was captured without its layers before the PLE.
    ``verify_head`` / ``verify_tail`` or ``verify_sampled`` replace ``verify_first`` and need the commit form. One
    object holds one verify form (``form``)."""

    verify_first: int | None
    draft: int
    verify_catch_up: int | None = None
    commit: int | None = None
    draft_history: int | None = None
    verify_head: int | None = None
    verify_tail: int | None = None
    verify_sampled: int | None = None
    verify_opening: int | None = None

    def __post_init__(self) -> None:
        if self.verify_opening is not None and (self.verify_head is not None or self.commit is None):
            raise ValueError("a verify opening belongs to a whole verify body of the commit form")
        if (self.verify_catch_up is None) == (self.commit is None):
            raise ValueError("exactly one of verify_catch_up / commit must be captured")
        if (self.verify_head is None) != (self.verify_tail is None):
            raise ValueError("the split verify captures its head and its tail together")
        forms = [
            name
            for name, captured in (
                ("fused", self.verify_first is not None),
                ("split", self.verify_head is not None),
                ("sampled", self.verify_sampled is not None),
            )
            if captured
        ]
        if len(forms) != 1:
            raise ValueError(
                "exactly one verify form: the fused verify_first, the split verify_head / verify_tail, or the "
                "device-decided verify_sampled"
            )
        if forms[0] != "fused" and self.commit is None:
            raise ValueError("the split verify and the device-decided form run the commit form")

    @property
    def split(self) -> bool:
        return self.verify_head is not None

    @property
    def device_sampled(self) -> bool:
        return self.verify_sampled is not None

    @property
    def whole(self) -> int | None:
        """The verify body that is launched as one, with its opening in front of it: greedy or sampled."""

        return self.verify_sampled if self.verify_opening is not None and self.device_sampled else self.verify_first

    @property
    def form(self) -> str:
        return "split" if self.split else "sampled" if self.device_sampled else "fused"

    def ids(self) -> list[int]:
        """Every captured trace id, for release and the pre-replay allocation check."""

        return [
            trace_id
            for trace_id in (
                self.verify_opening,
                self.verify_first,
                self.verify_head,
                self.verify_tail,
                self.verify_sampled,
                self.verify_catch_up,
                self.commit,
                self.draft_history,
                self.draft,
            )
            if trace_id is not None
        ]


class Qwen38TTNNCommitQueue:
    """The commit trace on its own command queue, overlapping the draft rows on the main queue.

    Two fences: the commit waits for ``history_derived`` (the draft has read the alignment window the commit
    rewrites), and the next verify waits for ``wait_committed``. After the derivation the two touch disjoint buffers,
    but the traces' capture-time transient buffers may still share addresses, so this form is only as exact as the
    run's exactness gates show.
    """

    def __init__(self, mesh_device, *, cq_id: int = 1, main_cq_id: int = 0) -> None:
        if not (isinstance(cq_id, int) and isinstance(main_cq_id, int)) or cq_id == main_cq_id:
            raise ValueError(f"the commit queue needs two distinct command queue ids, got {cq_id} and {main_cq_id}")
        self.mesh_device, self.cq_id, self.main_cq_id = mesh_device, cq_id, main_cq_id
        self._history_event = None
        self._committed_event = None

    def history_derived(self) -> None:
        self._history_event = ttnn.record_event(self.mesh_device, cq_id=self.main_cq_id)

    def enqueue_commit(self, trace_id: int) -> None:
        if self._history_event is None:
            raise RuntimeError("the draft history must be derived (and its event recorded) before the commit")
        ttnn.wait_for_event(self.cq_id, self._history_event)
        ttnn._ttnn_execute_trace(self.mesh_device, trace_id, cq_id=self.cq_id, blocking=False)
        self._committed_event = ttnn.record_event(self.mesh_device, cq_id=self.cq_id)
        self._history_event = None

    def replay_commit(self, trace_id: int) -> None:
        """The blocking form (the segment-measuring probe): the commit on its queue, the host waiting."""

        ttnn._ttnn_execute_trace(self.mesh_device, trace_id, cq_id=self.cq_id, blocking=True)
        self._history_event = None

    def wait_committed(self) -> None:
        if self._committed_event is not None:
            ttnn.wait_for_event(self.main_cq_id, self._committed_event)
            self._committed_event = None


class Qwen38TTNNEarlyRowsReader:
    """The verify readback row's fixed lanes read on a second command queue as soon as the verify is done, while the
    main queue runs the draft.

    The host gets ``(a, t', d_1)`` a draft's length before the pass row and looks up the next pass's PLE rows 0-1
    meanwhile (:func:`lookup_verify_ple_rows_early`). The second queue carries only this buffer read: a program or
    trace there would take the sub-device's workers from the main queue.
    """

    def __init__(self, mesh_device, readback, *, cq_id: int = 1, main_cq_id: int = 0) -> None:
        if not (isinstance(cq_id, int) and isinstance(main_cq_id, int)) or cq_id == main_cq_id:
            raise ValueError(
                f"the early rows reader needs two distinct command queue ids, got {cq_id} and {main_cq_id}"
            )
        if _shape(readback) != (1, 1, 1, READBACK_WIDTH) or readback.dtype != ttnn.float32:
            raise RuntimeError(
                f"verify readback must be FP32 [1,1,1,{READBACK_WIDTH}], got {tensor_metadata(readback)}"
            )
        self.mesh_device, self.readback, self.cq_id, self.main_cq_id = mesh_device, readback, cq_id, main_cq_id
        self._event = None
        self._draft_event = None
        self.argmaxes: tuple[int, ...] = ()

    def verify_launched(self) -> None:
        self._event = ttnn.record_event(self.mesh_device, cq_id=self.main_cq_id)

    def draft_launched(self) -> None:
        self._draft_event = ttnn.record_event(self.mesh_device, cq_id=self.main_cq_id)

    def _read(self, tensor, event) -> torch.Tensor:
        ttnn.wait_for_event(self.cq_id, event)
        return ttnn.to_torch(ttnn.get_device_tensors(tensor)[0], cq_id=self.cq_id).reshape(-1)

    def read_fixed_lanes(self) -> tuple[int, int, int]:
        if self._event is None:
            raise RuntimeError("the verify must be launched (its event recorded) before the early read")
        event, self._event = self._event, None
        values = self._read(self.readback, event)
        if values.numel() != READBACK_WIDTH:
            raise RuntimeError(f"verify readback has {values.numel()} lanes, expected {READBACK_WIDTH}")
        lanes = values.tolist()
        accepted, next_token, first_draft = (int(value) for value in lanes[: len(READBACK_FIXED_LANES)])
        self.argmaxes = tuple(int(value) for value in lanes[len(READBACK_FIXED_LANES) :])
        return accepted, next_token, first_draft

    def read_pass_row(self, pass_row) -> torch.Tensor:
        """The pass row behind its draft, whatever the main queue runs after it."""

        if self._draft_event is None:
            raise RuntimeError("the draft must be launched (its event recorded) before its row is read")
        event, self._draft_event = self._draft_event, None
        return self._read(pass_row, event)

    def write_ple_rows(self, host, target) -> None:
        """The n-gram rows on this queue, beside the main queue's opening; the main queue's next trace waits."""

        ttnn.copy_host_to_device_tensor(host, target, cq_id=self.cq_id)
        ttnn.wait_for_event(self.main_cq_id, ttnn.record_event(self.mesh_device, cq_id=self.cq_id))


@dataclass(frozen=True)
class Qwen38TTNNMTPPassRecord:
    """One pass: its host-mirrored start position, the R verify tokens, the accept count, the a + 1 committed ids
    (cut at the first EOS), the 32 argmaxes, and the wall time of every host segment in ns."""

    index: int
    position: int
    tokens: tuple[int, ...]
    accepted: int
    committed: tuple[int, ...]
    argmaxes: tuple[int, ...]
    next_token: int
    first_draft: int
    finished: bool
    segments_ns: dict[str, int]
    decision: Qwen38TTNNVerifyDecision | None = None  # the split verify's host verdict (its statistics)
    # The device-decided sampled form (``traces.verify_sampled``): the accept program's 16 statistics lanes, its
    # arithmetic (``DEVICE_ACCEPT_ARITHMETIC``), the guard deviations (rows whose kept minimum did not clear the shard
    # floor) and, when the chain records them (QWEN38_MTP_DEVICE_ACCEPT_DUMP), the candidate rows the device decided
    # on (fp32 ``[rows, 256]``); None on the other forms.
    statistics: tuple[float, ...] | None = None
    arithmetic: str | None = None
    guard_deviations: int | None = None
    candidate_rows: Any | None = None


class Qwen38TTNNMTPChain:
    """The pass loop over the captured traces: ``replay(trace_id)`` is the caller's raw blocking replay,
    ``enqueue(trace_id)`` its non-blocking form.

    Pipelined (``enqueue`` given): the commit trace enqueued non-blocking, the pass's R PLE rows looked up and uploaded
    behind it, the verify and the next pass's draft enqueued, then one blocking readback of the pass row; without
    ``enqueue`` every trace replays blocking. ``commit_queue`` runs the commit on its own command queue; the split
    verify adds a host decision between head and tail; the device-decided form runs head, accept program and tail in
    one launch; ``early_reader`` reads the verify (or the split tail's) lanes on a second queue to look up the next
    rows 0-1 under the draft.  With it, traces that carry a ``verify_opening`` and a ``goes_on(committed tokens)`` that
    says so, the chain launches ahead: the commit and the next pass's opening right behind the draft, the rest of that
    pass as soon as its last n-gram rows are up; the next :meth:`step` collects it.
    ``observer(segment)`` is called before every segment.
    """

    def __init__(
        self,
        model: Qwen38TTNNTextModel,
        verify: Qwen38TTNNVerifyState,
        draft: Qwen38TTNNDraftState,
        traces: Qwen38TTNNMTPTraces,
        verify_output: Qwen38TTNNVerifyOutput,
        *,
        replay: Callable[[int], Any],
        position: int,
        eos_token_ids: Sequence[int] = (),
        clock_ns: Callable[[], int] = time.monotonic_ns,
        enqueue: Callable[[int], Any] | None = None,
        observer: Callable[[str], Any] | None = None,
        commit_queue: Qwen38TTNNCommitQueue | None = None,
        head_output: Qwen38TTNNVerifyHeadOutput | None = None,
        decide: Callable[[Sequence[int], Qwen38TTNNVerifyHeadReadback], Qwen38TTNNVerifyDecision] = decide_greedy,
        early_reader: Qwen38TTNNEarlyRowsReader | None = None,
        before_verify_sampled: Callable[[list[int]], Any] | None = None,
        record_candidate_rows: bool = False,
        head_push: Qwen38TTNNRowPush | None = None,
        row_push: Qwen38TTNNRowPush | None = None,
        goes_on: Callable[[Sequence[int]], bool] | None = None,
    ) -> None:
        _validate_draft_state(model, verify, draft)
        if not isinstance(traces, Qwen38TTNNMTPTraces) or not callable(replay):
            raise TypeError("the chain needs the captured traces and a replay callable")
        if isinstance(position, bool) or type(position) is not int or position < 0:
            raise ValueError(f"the chain needs a non-negative int start position, got {position!r}")
        if (enqueue is not None and not callable(enqueue)) or (observer is not None and not callable(observer)):
            raise TypeError("enqueue and observer must be callables or None")
        if commit_queue is not None and (
            not isinstance(commit_queue, Qwen38TTNNCommitQueue) or traces.commit is None or traces.draft_history is None
        ):
            raise ValueError("a commit queue needs the split form with the draft history captured on its own")
        if traces.split != (head_output is not None) or (traces.split and verify.split is None):
            raise ValueError("the split verify needs its head output and the verify state's split buffers")
        if traces.device_sampled and verify.split is None:
            raise ValueError("the device-decided sampled form needs the verify state's split buffers (its statistics)")
        if before_verify_sampled is not None and (not callable(before_verify_sampled) or not traces.device_sampled):
            raise ValueError("before_verify_sampled is the device-decided sampled form's hook, a callable")
        if type(record_candidate_rows) is not bool or (record_candidate_rows and not traces.device_sampled):
            raise ValueError("record_candidate_rows is the device-decided sampled form's option")
        if not callable(decide):
            raise TypeError("decide must be a callable")
        if early_reader is not None and not isinstance(early_reader, Qwen38TTNNEarlyRowsReader):
            raise TypeError("early_reader must be a Qwen38TTNNEarlyRowsReader")
        if (head_push is not None and not traces.split) or (
            row_push is not None and traces.device_sampled and traces.whole is None
        ):
            raise ValueError(
                "the pushed head row belongs to the split form's traces, the pass row to a whole body's or its tail's"
            )
        self.head_push, self.row_push = head_push, row_push
        self._pulled = (
            traces.whole is not None
        )  # the body that takes its n-gram rows itself (``verify.ple_rows.host_rows``)
        self.early_reader = early_reader
        ahead = early_reader is not None and enqueue is not None and commit_queue is None
        self.goes_on = goes_on if ahead and traces.verify_opening is not None else None
        self._ahead: tuple[int, ...] | None = None  # the tokens of the pass in flight that no step has collected
        self._early_rows: Qwen38TTNNPLEEarlyRows | None = None
        self.model, self.verify, self.draft, self.traces = model, verify, draft, traces
        self.verify_output, self.replay, self.clock_ns = verify_output, replay, clock_ns
        self.enqueue, self.observer, self.commit_queue = enqueue, observer, commit_queue
        self.head_output, self.decide = head_output, decide
        self.before_verify_sampled, self.record_candidate_rows = before_verify_sampled, record_candidate_rows
        self.position = position
        self.eos_token_ids = frozenset(int(token) for token in eos_token_ids)
        self.records: list[Qwen38TTNNMTPPassRecord] = []
        self.next_token: int | None = None
        self.first_draft: int | None = None
        self.next_tokens: tuple[int, ...] | None = None  # the next pass's verify tokens, assembled by the draft
        self.finished = False

    def _require_room(self) -> None:
        if self.finished:
            raise RuntimeError("the chain is finished (EOS)")
        if not verify_pass_fits(self.position, self.model.allocated_context):
            raise RuntimeError(
                f"position {self.position} has no room for a verify pass in {self.model.allocated_context} rows"
            )

    def _timed(self, segments: dict[str, int], name: str, action: Callable[[], Any]):
        if self.observer is not None:
            self.observer(name)
        started = self.clock_ns()
        result = action()
        segments[name] = self.clock_ns() - started
        return result

    @property
    def in_flight(self) -> bool:
        """Whether a pass was launched ahead: its predecessor is committed on the device, whole."""

        return self._ahead is not None

    def _launch_draft(self, segments: dict[str, int]) -> None:
        launch, form = (self.replay, "replay") if self.enqueue is None else (self.enqueue, "enqueue")
        self._timed(segments, f"draft_{form}", lambda: launch(self.traces.draft))
        if self.row_push is not None:
            self.row_push.launched()
        elif self.goes_on is not None:
            self.early_reader.draft_launched()

    def _open_ahead(self, accepted: int, segments: dict[str, int]) -> bool:
        """Behind this pass's draft: its commit and the next pass's opening, if the request surely takes that pass."""

        if self.goes_on is None:
            return False
        committed = self.early_reader.argmaxes[: accepted + 1]
        if (
            any(token in self.eos_token_ids for token in committed)
            or not verify_pass_fits(self.position + accepted + 1, self.model.allocated_context)
            or not self.goes_on(committed)
        ):
            return False
        self._timed(segments, "commit_enqueue", lambda: self.enqueue(self.traces.commit))
        self._timed(segments, "opening_enqueue", lambda: self.enqueue(self.traces.verify_opening))
        return True

    def _launch_ahead(self, segments: dict[str, int]) -> None:
        """The rest of the opened pass and its draft, on the tokens the draft assembled."""

        tokens, early_rows, self._early_rows = self.next_tokens, self._early_rows, None
        write = functools.partial(
            write_verify_ple_rows, upload=self.early_reader.write_ple_rows, validate=False, pulled=self._pulled
        )
        self._timed(segments, "ple_rows_late", lambda: write(self.model, self.verify, tokens, early=early_rows))
        self._timed(segments, "verify_enqueue", lambda: self.enqueue(self.traces.whole))
        self.early_reader.verify_launched()
        self._launch_draft(segments)
        self._ahead = tokens

    def _finish_pass(self, tokens: Sequence[int], segments: dict[str, int]) -> Qwen38TTNNMTPPassRecord:
        launch, form = (self.replay, "replay") if self.enqueue is None else (self.enqueue, "enqueue")
        decision = None
        early_reader = self.early_reader
        if self.traces.device_sampled:
            if self.traces.verify_opening is not None:
                self._timed(segments, f"opening_{form}", lambda: launch(self.traces.verify_opening))
            # The device decides: the hook writes the pass's uniforms, one launch runs the head, the accept program
            # and the tail; no host stop, no decision writes (the program wrote the split's buffers).
            if self.before_verify_sampled is not None:
                self._timed(segments, "uniforms", lambda: self.before_verify_sampled(list(tokens)))
            self._timed(segments, f"verify_sampled_{form}", lambda: launch(self.traces.verify_sampled))
            if early_reader is not None:
                early_reader.verify_launched()  # the main queue's event the second queue's read waits for
        elif not self.traces.split:
            verify_trace = (
                self.traces.verify_catch_up if self.records and self.traces.commit is None else self.traces.verify_first
            )
            if self.traces.verify_opening is not None:
                self._timed(segments, f"opening_{form}", lambda: launch(self.traces.verify_opening))
            self._timed(segments, f"verify_{form}", lambda: launch(verify_trace))
            if early_reader is not None:
                early_reader.verify_launched()
        else:
            # The head, the one blocking read of its row, the host's verdict, its four writes, the tail.
            self._timed(segments, f"verify_head_{form}", lambda: launch(self.traces.verify_head))
            if self.head_push is not None:
                self.head_push.launched()
            head = self._timed(
                segments,
                "head_readback",
                lambda: read_verify_head(self.head_output, rows=self.verify.rows, push=self.head_push),
            )
            decision = self._timed(segments, "decision", lambda: self.decide(tokens, head))
            self._timed(segments, "decision_write", lambda: write_verify_decision(self.model, self.verify, decision))
            self._timed(segments, f"verify_tail_{form}", lambda: launch(self.traces.verify_tail))
            if early_reader is not None:
                early_reader.verify_launched()  # the tail lands (a*, x*, d_1') before the draft
        if self.traces.draft_history is not None:
            self._timed(segments, f"draft_history_{form}", lambda: launch(self.traces.draft_history))
            if self.commit_queue is not None:
                self.commit_queue.history_derived()  # the commit of this pass may start here, on its own queue
        self._launch_draft(segments)
        return self._collect_pass(tokens, segments, decision)

    def _collect_pass(self, tokens: Sequence[int], segments: dict[str, int], decision=None) -> Qwen38TTNNMTPPassRecord:
        early_reader = self.early_reader
        early_rows = lanes = statistics = None
        opened = False
        if early_reader is not None:
            # The verify lanes on the second queue while the draft runs, then the next pass's rows 0-1.
            lanes = self._timed(segments, "early_readback", early_reader.read_fixed_lanes)
            opened = self._open_ahead(lanes[0], segments)
            early_rows = self._timed(
                segments,
                "ple_rows_early",
                lambda: lookup_verify_ple_rows_early(
                    self.model, self.verify, accepted=lanes[0], next_token=lanes[1], first_draft=lanes[2]
                ),
            )
            if self.traces.device_sampled and os.environ.get(EARLY_STATISTICS_ENV, "1") != "0":
                # after the early read's event wait on the second queue: the accept program's row is final
                statistics = self._timed(
                    segments, "statistics", lambda: read_accept_statistics(self.verify, cq_id=early_reader.cq_id)
                )
        readback, self.next_tokens = self._timed(
            segments,
            "readback",
            lambda: read_pass_row(
                self.verify, self.draft, self.row_push, reader=None if self.goes_on is None else early_reader
            ),
        )
        if lanes is not None and lanes != (
            readback.accepted,
            readback.next_token,
            ZERO_EMBEDDING_TOKEN if readback.first_draft is None else readback.first_draft,
        ):
            raise RuntimeError(f"the early verify lanes {lanes} are not the pass row's verify lanes")
        if readback.first_draft is None:
            raise RuntimeError("the verify readback carries no first draft; the chain needs the alignment rows")
        if decision is not None and (readback.accepted, readback.next_token) != (
            decision.accepted,
            decision.next_token,
        ):
            raise RuntimeError(
                f"pass row ({readback.accepted}, {readback.next_token}) is not the host decision "
                f"({decision.accepted}, {decision.next_token})"
            )
        candidate_rows = None
        if self.traces.device_sampled:
            if statistics is None:
                statistics = self._timed(segments, "statistics", lambda: read_accept_statistics(self.verify))
            if (readback.accepted, readback.next_token) != (statistics.accepted, statistics.token):
                raise RuntimeError(
                    f"pass row ({readback.accepted}, {readback.next_token}) is not the device decision "
                    f"({statistics.accepted}, {statistics.token})"
                )
            if self.record_candidate_rows:
                candidate_rows = self._timed(segments, "candidate_rows", lambda: read_candidate_rows(self.verify))
        commit_verify_host(self.verify, readback.accepted, validate=False)
        committed = list(readback.argmaxes[: readback.accepted + 1])
        first_eos = next((i for i, token in enumerate(committed) if token in self.eos_token_ids), None)
        if first_eos is not None:
            committed = committed[: first_eos + 1]
            self.finished = True
        if committed[-1] != readback.next_token and first_eos is None:
            raise RuntimeError(f"verify readback next token {readback.next_token} is not argmax {readback.accepted}")
        self._early_rows = early_rows  # the next step's rows 0-1 (None: it looks every row up)
        position, self.position = self.position, self.position + readback.accepted + 1
        self.next_token, self.first_draft = readback.next_token, readback.first_draft
        if opened:
            self._launch_ahead(segments)
        record = Qwen38TTNNMTPPassRecord(
            index=len(self.records),
            position=position,
            tokens=tuple(tokens),
            accepted=readback.accepted,
            committed=tuple(committed),
            argmaxes=readback.argmaxes,
            next_token=readback.next_token,
            first_draft=readback.first_draft,
            finished=self.finished,
            segments_ns=segments,
            decision=decision,
            statistics=None if statistics is None else statistics.row,
            arithmetic=None if statistics is None else DEVICE_ACCEPT_ARITHMETIC,
            guard_deviations=None if statistics is None else statistics.guard_deviations,
            candidate_rows=candidate_rows,
        )
        self.records.append(record)
        return record

    def bootstrap(self, tokens: Sequence[int]) -> Qwen38TTNNMTPPassRecord:
        """The first traced pass after :func:`seed_verify_state_inplace`: host-written ``[t_P, d_1 .. d_k]`` (the
        caller's drafts, any exact ids), ``forward_verify(catch_up=False)``, then the draft of the next pass."""

        if self.records:
            raise RuntimeError("the chain was already bootstrapped")
        ple_request_proof(self.model, "at the request start", defer_after=True)
        self._require_room()
        segments: dict[str, int] = {}
        self._timed(
            segments, "host_inputs", lambda: write_verify_inputs(self.model, self.verify, tokens, pulled=self._pulled)
        )
        return self._finish_pass(tokens, segments)

    def step_forced(self, tokens: Sequence[int]) -> Qwen38TTNNMTPPassRecord:
        """:meth:`step` on host-chosen tokens ``[t_P, d_1 .. d_k]`` instead of the ones the draft landed: the commit
        of the previous pass is enqueued first, then the token row, the draft lanes and the PLE rows are written from
        the host (:func:`write_verify_inputs`; the commit trace reads none of them).  The teacher-forced verify gate's
        pass; the split form's host decision supplies the accept count."""

        return self.step(forced_tokens=tokens)

    def step(self, forced_tokens: Sequence[int] | None = None) -> Qwen38TTNNMTPPassRecord:
        """One traced pass on the tokens the previous pass read: [commit], PLE rows, verify, draft, readback (with
        the early rows reader: [commit], PLE rows 2..k + upload, verify, draft, the lanes, PLE rows 0-1, readback).
        ``forced_tokens`` (see :meth:`step_forced`) replace those tokens."""

        if not self.records:
            raise RuntimeError("bootstrap the chain first")
        self._require_room()
        segments: dict[str, int] = {}
        if self._ahead is not None:
            if forced_tokens is not None:
                raise RuntimeError("the pass in flight runs the draft's tokens")
            tokens, self._ahead = self._ahead, None
            return self._collect_pass(tokens, segments)
        tokens = self.next_tokens if forced_tokens is None else [int(token) for token in forced_tokens]
        early_rows, self._early_rows = self._early_rows, None
        if self.traces.commit is not None and self.commit_queue is not None and self.enqueue is not None:
            self._timed(segments, "commit_enqueue", lambda: self.commit_queue.enqueue_commit(self.traces.commit))
        elif self.traces.commit is not None and self.commit_queue is not None:
            self._timed(segments, "commit_replay", lambda: self.commit_queue.replay_commit(self.traces.commit))
        elif self.traces.commit is not None and self.enqueue is not None:
            self._timed(segments, "commit_enqueue", lambda: self.enqueue(self.traces.commit))
        elif self.traces.commit is not None:
            self._timed(segments, "commit_replay", lambda: self.replay(self.traces.commit))
        if forced_tokens is not None:  # writes every row itself; the early rows belong to the tokens it replaces
            self._timed(
                segments,
                "host_inputs",
                lambda: write_verify_inputs(self.model, self.verify, tokens, pulled=self._pulled),
            )
        elif early_rows is not None:
            self._timed(
                segments,
                "ple_rows_late",
                lambda: write_verify_ple_rows(
                    self.model, self.verify, tokens, early=early_rows, validate=False, pulled=self._pulled
                ),
            )
        else:
            self._timed(
                segments,
                "ple_rows",
                lambda: write_verify_ple_rows(self.model, self.verify, tokens, validate=False, pulled=self._pulled),
            )
        if self.commit_queue is not None:
            self._timed(segments, "commit_wait", self.commit_queue.wait_committed)  # the verify's fence
        return self._finish_pass(tokens, segments)

    def run(self, max_new_tokens: int, *, bootstrap_drafts: Sequence[int]) -> list[int]:
        """Bootstrap, then pass after pass until ``max_new_tokens`` ids are emitted, EOS, or the cache is full."""

        if isinstance(max_new_tokens, bool) or type(max_new_tokens) is not int or max_new_tokens <= 0:
            raise ValueError(f"max_new_tokens must be a positive int, got {max_new_tokens!r}")
        emitted: list[int] = []
        record = self.bootstrap(bootstrap_drafts)
        emitted.extend(record.committed)
        while len(emitted) < max_new_tokens and not self.finished:
            if not verify_pass_fits(self.position, self.model.allocated_context):
                break
            emitted.extend(self.step().committed)
        return emitted[:max_new_tokens]


# --------------------------------------------------------------------------- the served chain
# A chat server drafting with MTP runs the 1-row decode traces for prefill and the verify / draft / commit traces for
# generation. The MTP layer must have consumed every position the target consumed before a pass can align at P: the
# 1-row TAIL carries the MTP layer's row at P and the prefill chunk its 32 rows. enter_verify_mode / leave_verify_mode
# are the eager switches between the modes. A sampled step and a turn's consumed EOS feed the MTP layer the step's
# argmax (draft quality there is approximate; the committed stream stays exact).


@dataclass(frozen=True)
class Qwen38TTNNMTPStepInputs:
    """The MTP layer's host-written operands of one 1-row decode step (fixed addresses): ``host_lane`` FP32
    ROW_MAJOR ``[1,1,1,1]`` holds the token at P + 1 when the host knows it, ``select_index`` UINT32 ``[1,1,1,1]``
    picks it (0) or the step's resolved argmax (1) with a 32-bit gather (no id enters an FPU or reduce stage);
    ``sentinel_tail`` / ``sentinel_rest`` fill the 32-lane rows with ``ZERO_EMBEDDING_TOKEN``."""

    host_lane: Any
    select_index: Any
    sentinel_tail: Any
    sentinel_rest: Any
    mesh_device: Any = field(repr=False, compare=False)

    @classmethod
    def allocate(cls, mesh_device, mesh_contract: Qwen38MeshContract) -> "Qwen38TTNNMTPStepInputs":
        uploaded: list[Any] = []

        def upload(host: torch.Tensor, dtype, label: str):
            tensor = _upload_replicated(mesh_device, mesh_contract, host, dtype, ttnn.ROW_MAJOR_LAYOUT, label=label)
            uploaded.append(tensor)
            return tensor

        lanes = TOKEN_ROW_SHAPE[3]
        try:
            return cls(
                host_lane=upload(torch.zeros((1, 1, 1, 1)), ttnn.float32, "MTP step host lane"),
                select_index=upload(torch.ones((1, 1, 1, 1), dtype=torch.int32), ttnn.uint32, "MTP step select index"),
                sentinel_tail=upload(
                    torch.full((1, 1, 1, lanes - 2), float(ZERO_EMBEDDING_TOKEN)),
                    ttnn.float32,
                    "MTP step sentinel tail",
                ),
                sentinel_rest=upload(
                    torch.full((1, 1, 1, lanes - 1), float(ZERO_EMBEDDING_TOKEN)),
                    ttnn.float32,
                    "MTP step sentinel rest",
                ),
                mesh_device=mesh_device,
            )
        except BaseException:
            _deallocate(*uploaded)
            raise

    def write_next_token(self, next_token: int | None) -> None:
        """Host writes before a step's TAIL: the token at P + 1 (a prompt token) or ``None`` for the step's argmax."""

        if next_token is not None and (isinstance(next_token, bool) or type(next_token) is not int or next_token < 0):
            raise ValueError(f"MTP step next token must be a non-negative int or None, got {next_token!r}")
        replicate = replicate_tensor_2d_mesh_mapper(self.mesh_device)
        for target, host in (
            (self.host_lane, torch.full((1, 1, 1, 1), 0.0 if next_token is None else float(next_token))),
            (self.select_index, torch.full((1, 1, 1, 1), 1 if next_token is None else 0, dtype=torch.int32)),
        ):
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(host, dtype=target.dtype, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=replicate), target
            )

    def deallocate(self) -> None:
        _deallocate(self.host_lane, self.select_index, self.sentinel_tail, self.sentinel_rest)


def forward_mtp_step_row(
    model: Qwen38TTNNTextModel,
    alignment: Qwen38TTNNVerifyAlignment,
    inputs: Qwen38TTNNMTPStepInputs,
    residual,
    resolved_row,
    *,
    rope,
    qsa_position,
) -> None:
    """The MTP layer's row at the position of one 1-row decode step (inside its TAIL, after the greedy resolve).

    ``residual`` is the target's layer-47 residual at P (the alignment root), ``resolved_row`` the step's FP32 TILE
    token row (column 0 = the argmax), ``rope`` / ``qsa_position`` the step's own position inputs; the MTP layer's
    generic state advances in place.  Nothing here is consumed: the caller releases the retained step tensors.
    """

    dram = ttnn.DRAM_MEMORY_CONFIG
    model.model_io.embedding.validate_token_row(resolved_row, label="MTP step resolved token row")
    resolved_lanes = ttnn.to_layout(resolved_row, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
    resolved_lane = _lane(resolved_lanes, 0)
    _deallocate(resolved_lanes)
    select_row = ttnn.concat([inputs.host_lane, resolved_lane, inputs.sentinel_tail], dim=3, memory_config=dram)
    _deallocate(resolved_lane)
    if _shape(select_row) != TOKEN_ROW_SHAPE or select_row.dtype != ttnn.float32:
        raise RuntimeError(f"MTP step select row must be FP32 {TOKEN_ROW_SHAPE}, got {tensor_metadata(select_row)}")
    selected = ttnn.gather(select_row, 3, inputs.select_index, memory_config=dram)
    _deallocate(select_row)
    token_row = _token_row_from_lane(model, selected, inputs.sentinel_rest)
    _deallocate(selected)
    embedding = model.model_io.embedding.embed_device_token(token_row)
    _deallocate(token_row)
    mixed = alignment.input_mixer(embedding, residual)
    _deallocate(embedding)
    out = alignment.layer.forward_decode_generic(
        mixed, alignment.generic_state, prepared_ple=None, rope=rope, qsa_position=qsa_position
    )
    _deallocate(out)


@dataclass(frozen=True)
class Qwen38TTNNMTPSlabForm:
    """The MTP layer's buffers for a prefill slab of ``rows`` rows: the tokens at P + j + 1, their vision feature rows and the
    attention's kept rows (a padded slab's hand-off reads the tile that holds the last real row)."""

    rows: int
    token_row: Any
    feature_rows: Any
    attention: Any


@dataclass(frozen=True)
class Qwen38TTNNMTPChunkExtension:
    """The MTP layer's rows of a prefill chunk (the model's ``mtp`` keyword) in the chunk state's form, 32 or 128 rows.

    ``token_row`` holds the tokens at P + j + 1 (host-written per chunk) and the roots are the chunk's layer-47 residual
    rows. ``feature_rows`` carry the vision feature rows one position ahead; text lanes hold -0.0, so a text prompt's
    rows are bitwise the plain embedding. The 32-row twin owns the chunk buffers and the hand-off; the 128-row twin is
    allocated ``base=`` it and refuses ``finish_chunk``.
    """

    alignment: Qwen38TTNNVerifyAlignment
    layer_chunk_state: Any
    token_row: Any
    rows: int = CHUNK_ROWS
    feature_rows: Any = None  # Qwen38TTNNChunkFeatureRows: the tower's rows at the pad lanes of the tokens ahead
    # The slab forms of the 128-row twin (``forward_slab_rows``), by their rows: the MTP rows of a slab write the MTP layer's
    # caches in one pass.  Empty without slabs.
    slab_forms: tuple[Qwen38TTNNMTPSlabForm, ...] = ()

    @property
    def slab_rows(self) -> tuple[int, ...]:
        return tuple(form.rows for form in self.slab_forms)

    def slab_form(self, rows: int) -> Qwen38TTNNMTPSlabForm:
        for form in self.slab_forms:
            if form.rows == rows:
                return form
        raise ValueError(f"the MTP twin has no {rows}-row form, only {self.slab_rows}")

    @classmethod
    def allocate(
        cls,
        model: Qwen38TTNNTextModel,
        verify: Qwen38TTNNVerifyState,
        chunk_state,
        *,
        base: "Qwen38TTNNMTPChunkExtension | None" = None,
        slab_rows: Sequence[int] = (),
    ) -> "Qwen38TTNNMTPChunkExtension":
        """The extension of ``chunk_state``'s form: the 32-row chunk state takes no ``base``; the 128-row chunk state
        needs ``base``, the chain's 32-row extension (the hand-off form), and lends its shared MoE combine buffer.
        ``slab_rows`` (the 128-row twin only) adds a slab form per row count."""

        _validate_verify_state(model, verify)
        slab_rows = tuple(slab_rows)
        if slab_rows and (not all(map(is_slab_rows, slab_rows)) or int(chunk_state.rows) != LONG_CHUNK_ROWS):
            raise ValueError(
                f"the slab form belongs to the {LONG_CHUNK_ROWS}-row twin and takes a slab row count, "
                f"got {slab_rows!r} on a {chunk_state.rows}-row chunk state"
            )
        if verify.alignment is None:
            raise ValueError("the MTP chunk extension needs the verify state's MTP alignment components")
        rows = int(chunk_state.rows)
        if rows not in CHUNK_ROW_COUNTS:
            raise ValueError(f"the MTP chunk extension takes a {CHUNK_ROW_COUNTS}-row chunk state, got {rows} rows")
        if (base is None) != (rows == CHUNK_ROWS):
            raise ValueError(
                f"the {rows}-row MTP chunk extension {'needs' if rows != CHUNK_ROWS else 'takes no'} base 32-row extension"
            )
        if base is not None and (base.rows != CHUNK_ROWS or base.alignment is not verify.alignment):
            raise ValueError("the base must be this verify state's 32-row MTP chunk extension")
        if (chunk_state.local_combine_output is None) != (rows == CHUNK_ROWS):
            raise ValueError(
                f"the {rows}-row chunk state's shared MoE combine buffer is {chunk_state.local_combine_output}"
            )
        layer_chunk_state = verify.alignment.layer.allocate_chunk_state(
            chunk_state.rows_constants,
            base=None if base is None else base.layer_chunk_state,
            local_combine_output=chunk_state.local_combine_output,
        )
        allocated: list[Any] = []
        layer = verify.alignment.layer
        kept_states: list[Any] = []
        slab_forms: list[Qwen38TTNNMTPSlabForm] = []
        try:
            token_row = model.model_io.embedding.upload_token_rows(rows)
            allocated.append(token_row)
            feature_rows = model._allocate_chunk_feature_rows(rows)
            allocated.append(feature_rows.tensor)
            for count in slab_rows:
                kept_states.append(layer.attention.allocate_chunk_state(count))
                slab_tokens = model.model_io.embedding.upload_token_rows(count)
                allocated.append(slab_tokens)
                slab_features = model._allocate_chunk_feature_rows(count)
                allocated.append(slab_features.tensor)
                slab_forms.append(Qwen38TTNNMTPSlabForm(count, slab_tokens, slab_features, kept_states[-1]))
        except BaseException:
            _deallocate(*allocated)
            for state in kept_states:
                layer.attention.release_chunk_state(state)
            verify.alignment.layer.release_chunk_state(layer_chunk_state)
            raise
        return cls(
            verify.alignment,
            layer_chunk_state,
            token_row,
            rows,
            feature_rows=feature_rows,
            slab_forms=tuple(slab_forms),
        )

    def release(self) -> None:
        _run_cleanup(
            "MTP chunk extension",
            [
                ("MTP chunk token row", lambda: _deallocate(self.token_row)),
                ("MTP chunk feature rows", lambda: _deallocate(self.feature_rows.tensor)),
                ("MTP slab token rows", lambda: _deallocate(*(form.token_row for form in self.slab_forms))),
                ("MTP slab feature rows", lambda: _deallocate(*(form.feature_rows.tensor for form in self.slab_forms))),
                (
                    "MTP slab kept buffers",
                    lambda: [self.alignment.layer.attention.release_chunk_state(f.attention) for f in self.slab_forms],
                ),
                ("MTP layer chunk state", lambda: self.alignment.layer.release_chunk_state(self.layer_chunk_state)),
            ],
        )

    def reset_chunk(self) -> None:
        self.alignment.layer.reset_chunk_state_inplace(self.layer_chunk_state, self.alignment.generic_state)

    def _write_rows(self, model: Qwen38TTNNTextModel, token_ids: list[int], features, token_row, feature_rows) -> None:
        """One tile's worth of MTP tokens with their feature rows: the token row with the zero sentinel at the image
        lanes, the feature rows with the tower's rows there (``features``: one row per pad of ``token_ids`` in
        order, None for text) or the clean image when an earlier chunk left its rows."""

        lanes = vision_splice.image_lanes(token_ids)
        image = vision_splice.feature_rows_image(token_ids, features, hidden=vision_splice.HIDDEN_SIZE)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(
                vision_splice.sentinel_token_rows(model.model_io.embedding.host_token_rows(token_ids), lanes),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=replicate_tensor_2d_mesh_mapper(model.mesh_device),
            ),
            token_row,
        )
        model.write_chunk_feature_rows(feature_rows, None if image is None else model.host_chunk_feature_rows(image))

    def write_tokens(self, model: Qwen38TTNNTextModel, token_ids: Sequence[int], features=None) -> None:
        """Host write of the chunk's ``rows`` MTP tokens (the tokens at P + 1 .. P + rows) into the token row, and of
        their feature rows: ``features`` (BF16 ``[n, 2560]``) holds the tower's row of every image pad among them in
        order (the backbone chunk's features one position ahead), None for text."""

        token_ids = [int(token) for token in token_ids]
        if len(token_ids) != self.rows:
            raise ValueError(f"a {self.rows}-row MTP chunk takes {self.rows} tokens, got {len(token_ids)}")
        self._write_rows(model, token_ids, features, self.token_row, self.feature_rows)

    def write_slab_tokens(self, model: Qwen38TTNNTextModel, token_ids: Sequence[int], features=None) -> None:
        """Host write of a slab's MTP tokens (the tokens at P + 1 .. P + rows) with their feature rows, into the form of
        that many rows (the slab form of :meth:`write_tokens`)."""

        token_ids = [int(token) for token in token_ids]
        form = self.slab_form(len(token_ids))
        self._write_rows(model, token_ids, features, form.token_row, form.feature_rows)

    def forward_slab_rows(
        self, model: Qwen38TTNNTextModel, residual_rows, *, rope_rows, qsa_chunk, qsa_chunk_constants
    ) -> None:
        """The MTP layer's rows of a slab, inside the slab body after layer 47, on the slab's own rotary rows and QSA inputs.

        A prefill reads nothing of these rows but what they leave in the MTP layer's state (KV rows, compressed blocks,
        kept rows): :meth:`forward_chunk_rows` frees the layer's output.  So the pass ends with the cache writes."""

        rows = _shape(residual_rows)[2]
        form = self.slab_form(rows)
        residual_shape = (1, RESIDUAL_BRANCHES, rows, LOCAL_HIDDEN_SIZE)
        if _shape(residual_rows) != residual_shape:
            raise RuntimeError(f"MTP slab roots must be {residual_shape}, got {tensor_metadata(residual_rows)}")
        embedding_rows = model.model_io.embedding.embed_device_token_rows(form.token_row)
        spliced = ttnn.add(embedding_rows, form.feature_rows.tensor, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(embedding_rows)
        mixed = self.alignment.input_mixer.slab_rows(spliced, residual_rows)
        _deallocate(spliced)
        self.alignment.layer.write_slab_caches(
            mixed,
            self.alignment.generic_state,
            form.attention,
            rope_rows=rope_rows,
            qsa_chunk=qsa_chunk,
            qsa_chunk_constants=qsa_chunk_constants,
        )

    def forward_chunk_rows(
        self,
        model: Qwen38TTNNTextModel,
        residual_rows,
        *,
        rope_rows,
        qsa_chunk,
        qsa_chunk_constants,
        selectors,
    ):
        """The MTP layer's rows at the chunk's positions: the token rows' embedding plus their vision feature rows,
        mixed with the chunk's layer-47 residual rows (not consumed), through the layer's chunk body.

        ``selectors`` is the chunk's (None at 128 rows).
        """

        residual_shape = (1, RESIDUAL_BRANCHES, self.rows, LOCAL_HIDDEN_SIZE)
        embedding_shape = (1, 1, self.rows, LOCAL_HIDDEN_SIZE)
        if _shape(residual_rows) != residual_shape:
            raise RuntimeError(f"MTP chunk roots must be {residual_shape}, got {tensor_metadata(residual_rows)}")
        embedding_rows = model.model_io.embedding.embed_device_token_rows(self.token_row)
        if _shape(embedding_rows) != embedding_shape:
            raise RuntimeError(f"MTP chunk embedding rows must be {embedding_shape}, got {_shape(embedding_rows)}")
        features = self.feature_rows.tensor
        if _shape(features) != embedding_shape:
            raise RuntimeError(f"MTP chunk feature rows must be {embedding_shape}, got {tensor_metadata(features)}")
        spliced = ttnn.add(embedding_rows, features, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(embedding_rows)
        embedding_rows = spliced
        mixed = self.alignment.input_mixer.rows(embedding_rows, residual_rows)
        _deallocate(embedding_rows)
        out = self.alignment.layer.forward_chunk_generic(
            mixed,
            self.alignment.generic_state,
            self.layer_chunk_state,
            prepared_ple_rows=None,
            rope_rows=rope_rows,
            qsa_chunk=qsa_chunk,
            qsa_chunk_constants=qsa_chunk_constants,
            selectors=selectors,
        )
        _deallocate(out)

    def finish_chunk(
        self,
        model: Qwen38TTNNTextModel,
        *,
        prefilled: int,
        tail: tuple[Any, int] | None = None,
        long: "Qwen38TTNNMTPChunkExtension | None" = None,
    ) -> None:
        """The MTP layer's hand-off after the last chunk (the model's ``finish_prefill`` form for one layer): the
        32-row twin's, whatever chunk forms the prefill ran.  ``tail`` is the backbone's ``(chunk state, real rows)``
        of a last pass that was a padded 128-row chunk or slab; the kept rows the hand-off reads then come from the
        ``long`` twin's state of that pass, as the backbone's ``hand_off_padded_tail`` takes them from its own."""

        if self.rows != CHUNK_ROWS:
            raise ValueError(f"the MTP hand-off reads the {CHUNK_ROWS}-row chunk extension, got {self.rows} rows")
        if tail is not None:
            tail_state, real_rows = tail
            if long is None or long.rows != LONG_CHUNK_ROWS or long.alignment is not self.alignment:
                raise ValueError("a padded tail hands over from this chain's 128-row MTP twin (long=)")
            rows = int(tail_state.rows)
            source = long.layer_chunk_state.attention if rows == LONG_CHUNK_ROWS else long.slab_form(rows).attention
            if real_rows % CHUNK_ROWS:  # else the prompt ends on a tile boundary: no kept row is read
                kept_select = qsa_module.kept_tile_select(model.mesh_device, rows, (real_rows - 1) // CHUNK_ROWS)
                try:
                    self.alignment.layer.attention.copy_kept_tile(
                        source, self.layer_chunk_state.attention, select=kept_select
                    )
                finally:
                    _deallocate(kept_select)
        ring_select = ttnn.from_torch(
            qsa_module.chunk_handoff_ring_select_rows(prefilled),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=model.mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=replicate_tensor_2d_mesh_mapper(model.mesh_device),
        )
        try:
            self.alignment.layer.finish_chunk_state_inplace(
                self.layer_chunk_state, self.alignment.generic_state, prefilled=prefilled, qsa_ring_select=ring_select
            )
        finally:
            _deallocate(ring_select)


def enter_verify_mode(
    model: Qwen38TTNNTextModel,
    state: Qwen38TTNNTextModelGenericState,
    verify: Qwen38TTNNVerifyState,
    *,
    position: int,
    ple_context: tuple[int, int] | None,
    seed_traces: Qwen38TTNNSeedTraces | None = None,
    enqueue: Callable[[int], Any] | None = None,
) -> str | None:
    """The served chain's switch 1-row -> verify at host-known ``P`` (after traced replays): the GDN ring phase and
    the PLE n-gram context onto the host bookkeeping the seed reads, then the seed: its captured replay
    (:func:`seed_verify_state_traced`, with ``seed_traces`` and ``enqueue``) or :func:`seed_verify_state_inplace`.
    The next pass runs with ``catch_up=False``. Returns why the eager seed ran when traces were given, else None."""

    _validate_verify_state(model, verify)
    for layer, layer_state in zip(model.layers, state.layers):
        if isinstance(layer.attention, Qwen38TTNNGDN):
            layer_state.attention.conv_phase = position % gdn_module.CONV_KERNEL_SIZE
    ple_state = state.layers[PLE_CHECKPOINT_LAYER].ple
    ple_state.token_context = None if ple_context is None else torch.tensor([list(ple_context)], dtype=torch.long)
    eager_reason = None
    if seed_traces is not None:
        eager_reason = seed_verify_state_traced(model, state, verify, seed_traces, position=position, enqueue=enqueue)
    if seed_traces is None or eager_reason is not None:
        seed_verify_state_inplace(model, state, verify, position=position)
    expected = None if ple_context is None else tuple(int(value) for value in ple_context)
    actual = verify.layers[PLE_CHECKPOINT_LAYER].ple.token_context
    if actual != expected:
        raise RuntimeError(f"verify PLE context after the seed is {actual}, expected {expected}")
    return eager_reason


def leave_verify_mode(
    model: Qwen38TTNNTextModel,
    state: Qwen38TTNNTextModelGenericState,
    verify: Qwen38TTNNVerifyState,
    *,
    position: int,
    committed_rows: int,
    commit: Callable[[], Any],
) -> tuple[int, int] | None:
    """The served chain's eager switch verify -> 1-row after the last pass.

    Commits ``committed_rows`` of that pass's rows (fewer than accepted roll the state back to them), sets
    ``P <- position`` and rebuilds every layer's 1-row buffers from the verify buffers. Returns the committed stream's
    n-gram context; synchronizes the device.
    """

    _validate_verify_state(model, verify)
    if isinstance(committed_rows, bool) or type(committed_rows) is not int or not 1 <= committed_rows <= verify.rows:
        raise ValueError(f"committed rows must be an int in [1,{verify.rows}], got {committed_rows!r}")
    if isinstance(position, bool) or type(position) is not int or position < committed_rows:
        raise ValueError(f"position must be an int >= {committed_rows}, got {position!r}")
    contexts = verify.ple_rows.contexts
    if len(contexts) != verify.rows + 1:
        raise RuntimeError(f"verify PLE rows carry {len(contexts)} contexts, expected {verify.rows + 1}")
    write_verify_accepted(model, verify, committed_rows - 1)
    commit()
    for layer, layer_state, layer_verify in zip(model.layers, state.layers, verify.layers):
        if isinstance(layer.attention, Qwen38TTNNGDN):
            layer.attention.materialize_rows_commit_free(layer_state.attention, layer_verify.attention)
    state.position.reset(position)
    ple_state = verify.layers[PLE_CHECKPOINT_LAYER].ple
    ple_state.token_context = contexts[committed_rows]
    for layer, layer_state, layer_verify in zip(model.layers, state.layers, verify.layers):
        _store_layer(layer, layer_state, layer_verify, position=position)
    if verify.alignment is not None:
        alignment = verify.alignment
        _store_layer(alignment.layer, alignment.generic_state, alignment.verify_state, position=position)
    ttnn.synchronize_device(model.mesh_device)
    actual = state.position.read()
    if actual != position:
        raise RuntimeError(f"device position after the verify hand-off is {actual}, expected {position}")
    return ple_state.token_context


def _store_layer(layer, generic_state, layer_verify: Qwen38TTNNVerifyLayerState, *, position: int) -> None:
    if isinstance(layer.attention, Qwen38TTNNGDN):
        # The next token lands in slot P % 4; the history rows are the three before it, oldest first.
        generic_state.attention.conv_phase = position % gdn_module.CONV_KERNEL_SIZE
        layer.attention.sync_state_from_rows_history(layer_verify.attention, generic_state.attention)
    else:
        layer.attention.handoff_verify_state(generic_state.attention, layer_verify.attention, position=position)
    if layer_verify.ple is not None:
        layer_verify.ple.store_to_state(generic_state.ple)
        generic_state.ple.token_context = None  # the generic body's caller owns the n-gram context


__all__ = [
    "accept_rows",
    "allocate_draft_state",
    "allocate_verify_state",
    "CANDIDATE_LANES_PER_ROW",
    "capture_commit",
    "capture_draft",
    "capture_seed",
    "capture_draft_history",
    "capture_verify",
    "capture_verify_opened",
    "capture_verify_head",
    "capture_verify_tail",
    "commit_verify_host",
    "decide_greedy",
    "DEFAULT_DRAFTS",
    "enter_verify_mode",
    "forward_commit",
    "forward_draft",
    "forward_draft_history",
    "forward_mtp_step_row",
    "forward_verify",
    "forward_verify_opening",
    "forward_verify_head",
    "forward_verify_tail",
    "head_readback_width",
    "HEAD_READBACK_FIXED_LANES",
    "leave_verify_mode",
    "lookup_verify_ple_rows_early",
    "moe_rows_for",
    "Qwen38TTNNAcceptConstants",
    "Qwen38TTNNAcceptResult",
    "Qwen38TTNNCommitQueue",
    "Qwen38TTNNDraftState",
    "Qwen38TTNNEarlyRowsReader",
    "Qwen38TTNNMTPChain",
    "Qwen38TTNNMTPChunkExtension",
    "Qwen38TTNNMTPPassRecord",
    "Qwen38TTNNMTPStepInputs",
    "Qwen38TTNNMTPTraces",
    "Qwen38TTNNSeedTraces",
    "Qwen38TTNNPLEEarlyRows",
    "Qwen38TTNNRowPush",
    "Qwen38TTNNVerifyAlignment",
    "Qwen38TTNNVerifyDecision",
    "Qwen38TTNNVerifyHeadOutput",
    "Qwen38TTNNVerifyHeadReadback",
    "Qwen38TTNNVerifyLayerState",
    "Qwen38TTNNVerifyOutput",
    "Qwen38TTNNVerifyReadback",
    "Qwen38TTNNVerifySplit",
    "Qwen38TTNNVerifyState",
    "PASS_ROW_WIDTH",
    "read_pass_row",
    "read_verify_head",
    "read_verify_output",
    "READBACK_WIDTH",
    "release_draft_state",
    "release_verify_state",
    "resolve_moe_rows",
    "seed_verify_state_inplace",
    "seed_verify_state_traced",
    "select_residual_row",
    "SUPPORTED_DRAFTS",
    "verify_pass_fits",
    "write_verify_accepted",
    "write_verify_decision",
    "write_verify_inputs",
    "write_verify_ple_rows",
    "capture_verify_sampled",
    "DEVICE_ACCEPT_ARITHMETIC",
    "forward_verify_sampled",
    "parse_accept_statistics",
    "Qwen38TTNNAcceptStatistics",
    "read_accept_statistics",
    "read_candidate_rows",
]

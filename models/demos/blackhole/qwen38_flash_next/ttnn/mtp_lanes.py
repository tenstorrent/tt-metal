# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""MTP lanes: B lanes verify R = k + 1 rows each in one 32-row tile (speculative drafting with exact acceptance on the
batched lane body).

Rows are lane-major: row ``u*R + j`` is lane u's row j (j = 0 the pending token, 1 .. k the drafts); rows ``B*R .. 31``
are pad rows that never touch a cache. Row-independent ops run unchanged on the tile; per-lane state work (GDN, QSA,
PLE, the alignment layer) runs on a batch axis behind exact 0/1 selects. Positions live in one UINT32 row and every
position-dependent input is derived from it on device, so one trace serves every combination of lane positions.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import os
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import torch
from ttnn.tools.trace_allocation_tracker import corruptible_allocation_scope

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn import fused
from models.demos.blackhole.qwen38_flash_next.ttnn import gdn as gdn_module
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import (
    BLOCK_START_LANE_MASK,
    CHUNK_ROWS,
    MESH_SHAPE,
    POSITION_INDEX_ROW_SHAPE,
    UINT32_LIMIT,
    Qwen38MeshContract,
    TensorPlacement,
    replicate_tensor_2d_mesh_mapper,
    require_lane_count,
    require_rope_shift,
    tensor_metadata,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import TOKEN_ROW_SHAPE, ZERO_EMBEDDING_TOKEN
from models.demos.blackhole.qwen38_flash_next.ttnn.final_mixer import Qwen38TTNNFinalMixer
from models.demos.blackhole.qwen38_flash_next.ttnn.gdn import Qwen38TTNNGDN
from models.demos.blackhole.qwen38_flash_next.ttnn.gr import Qwen38TTNNGatedResidualState
from models.demos.blackhole.qwen38_flash_next.ttnn.lanes import (
    KV_STAGINGS,
    KV_WIDTH,
    RECURRENT_ROWS,
    Qwen38LaneHostSlot,
    Qwen38LaneLayout,
    Qwen38TTNNLanePager,
    slice_owned,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.layer import (
    BACKBONE_LAYERS,
    HIDDEN_SIZE,
    LOCAL_HIDDEN_SIZE,
    PLE_CHECKPOINT_LAYER,
    RESIDUAL_BRANCHES,
    Qwen38TTNNDecoderLayer,
    Qwen38TTNNLayerNamespace,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.model import Qwen38TTNNRoPEInputs, Qwen38TTNNTextModel
from models.demos.blackhole.qwen38_flash_next.ttnn.moe import SUPPORTED_ROWS, Qwen38TTNNMoE
from models.demos.blackhole.qwen38_flash_next.ttnn.mtp import Qwen38TTNNMTPInput
from models.demos.blackhole.qwen38_flash_next.ttnn.mtp_v2 import (
    BLOCK_ROWS_SHAPE,
    RESIDUAL_ROWS_SHAPE,
    SUPPORTED_DRAFTS,
    Qwen38TTNNVerifyOutput,
    _allocate_hidden_sharded_zeros,
    _deallocate,
    _embed_rows,
    _land,
    _lane,
    _pad_rows,
    _resolve_rows,
    _run_cleanup,
    _shape,
    _tensor_key,
    _upload_replicated,
    _validate_mtp_components,
    resolve_moe_rows,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.ple import CONV_STATE_LENGTH, Qwen38TTNNPLERowsPreparedInput

# The KV slab import writes ``update_padded_kv_cache`` chunks of this many rows. The op needs the cache rows to be a
# multiple of the rows one call writes (``cache_seq % written_seq == 0``), so the scratch region past the last lane is
# exactly one chunk; an inactive lane's two block writes land in its first 64 rows.
KV_IMPORT_CHUNK_ROWS = 4096


def kv_scratch_rows(allocated_context: int) -> int:
    """The scratch rows past the last lane of a lane KV cache at ``allocated_context`` rows per lane: one import chunk
    (the context is a whole number of chunks; a context below the chunk is one chunk itself)."""

    chunk = min(KV_IMPORT_CHUNK_ROWS, int(allocated_context))
    if allocated_context % chunk or chunk % (2 * qsa_module.CACHE_WRITE_ROWS):
        raise ValueError(
            f"lane KV context {allocated_context} is not a whole number of {chunk}-row import chunks of two blocks"
        )
    return chunk


# The lane counts an MTP lane width view serves: a W-lane pass of the 8-lane parent state (W = 8 is the parent itself).
LANE_VIEW_WIDTHS = (2, 4)

MTP_LANE_BUCKETS_VARIABLE = "QWEN38_MTP_LANE_BUCKETS"
DEFAULT_LANE_BUCKETS = (2, 4, 8)
VIEW_PARENT_LANES = 8  # the width buckets exist for 8-lane sessions only
FREE_DRAM_FLOOR_BYTES_PER_BANK = 150 * 1024 * 1024  # below this after the captures the 4- and 2-lane widths are dropped
# Rows a lane needs below a context-width set's context: the pass scores rows up to P + 2K - 1, plus the index window tile.
LANE_CONTEXT_MARGIN = 256
MTP_CONTEXT_BUCKETS_VARIABLE = "QWEN38_MTP_CONTEXT_BUCKETS"
DEFAULT_CONTEXT_BUCKETS = (32768, 65536, 131072)


def mtp_lane_buckets_from_env(lanes: int, drafts: int, environ: Mapping[str, str] | None = None) -> tuple[int, ...]:
    """The lane widths of a session: ``QWEN38_MTP_LANE_BUCKETS`` unset or empty = ``2,4,8``; ``off`` or ``0`` = ``(8,)``
    (one set, no views); else a comma list of widths from ``{2, 4, 8}`` that contains the session's lane count (sorted
    here; a repeat is refused).  Only an 8-lane session has buckets: any other lane count runs ``(lanes,)`` and the
    variable is not read.  Every width must fit one verify tile (``W * (drafts + 1) <= 32``).  Anything else is a
    ValueError naming the variable."""

    if lanes != VIEW_PARENT_LANES:
        return (lanes,)
    environ = os.environ if environ is None else environ
    text = environ.get(MTP_LANE_BUCKETS_VARIABLE, "").strip()
    if text.lower() in ("off", "0"):
        return (lanes,)
    if not text:
        widths = list(DEFAULT_LANE_BUCKETS)
    else:
        try:
            widths = [int(item.strip()) for item in text.split(",")]
        except ValueError:
            raise ValueError(
                f"{MTP_LANE_BUCKETS_VARIABLE} must be off, 0 or a comma list of widths, got {text!r}"
            ) from None
    allowed = (*LANE_VIEW_WIDTHS, VIEW_PARENT_LANES)
    if len(set(widths)) != len(widths) or any(width not in allowed for width in widths):
        raise ValueError(f"{MTP_LANE_BUCKETS_VARIABLE} widths must be distinct values of {allowed}, got {text!r}")
    widths.sort()
    if lanes not in widths:
        raise ValueError(f"{MTP_LANE_BUCKETS_VARIABLE} must contain the session's {lanes} lanes, got {text!r}")
    if any(width * (drafts + 1) > CHUNK_ROWS for width in widths):
        raise ValueError(
            f"{MTP_LANE_BUCKETS_VARIABLE} widths {widths} x {drafts + 1} rows do not fit one {CHUNK_ROWS}-row tile"
        )
    return tuple(widths)


def mtp_context_buckets_from_env(
    allocated_context: int, paged: bool, environ: Mapping[str, str] | None = None
) -> tuple[int, ...]:
    """The narrower contexts of a session's context-width sets: ``QWEN38_MTP_CONTEXT_BUCKETS`` unset or empty = the
    default contexts (``32768,65536,131072``) below ``allocated_context`` on shared pools, none on a flat cache; ``off``
    or ``0`` = none; else a comma list of contexts, each a positive multiple of ``qsa.LANE_CONTEXT_STEP`` below
    ``allocated_context`` (sorted here; a repeat is dropped), and only on shared pools.  Anything else is a ValueError
    naming the variable."""

    environ = os.environ if environ is None else environ
    text = environ.get(MTP_CONTEXT_BUCKETS_VARIABLE, "").strip()
    if text.lower() in ("off", "0"):
        return ()
    if not text:
        return tuple(context for context in DEFAULT_CONTEXT_BUCKETS if context < allocated_context) if paged else ()
    try:
        contexts = [int(item.strip()) for item in text.split(",")]
    except ValueError:
        raise ValueError(
            f"{MTP_CONTEXT_BUCKETS_VARIABLE} must be off, 0 or a comma list of contexts, got {text!r}"
        ) from None
    step = qsa_module.LANE_CONTEXT_STEP
    if any(context <= 0 or context % step or context >= allocated_context for context in contexts):
        raise ValueError(
            f"{MTP_CONTEXT_BUCKETS_VARIABLE} contexts must be positive multiples of {step} below the allocated "
            f"{allocated_context}, got {text!r}"
        )
    if not paged:
        raise ValueError(
            f"{MTP_CONTEXT_BUCKETS_VARIABLE} context sets need shared pools (a paged session), got {text!r}"
        )
    return tuple(sorted(set(contexts)))


# The lane-state tensors with a lane per ROW of one 32-row tile (a width view's tile-granular write would also rewrite
# the rows of lanes W..7), and what the lane code does with each: ("scratch", ...) = written by every pass before it
# is read and never aliased (one own tensor per width); ("unused", ...) = no MTP lane path reads or writes it, so its
# alias is never written.  There is no per-lane persistent tensor of this kind: every persistent per-lane tensor keeps
# its lane on an outer axis or in whole tiles (checked on the device by test_lane_prefix_view_device.py, kinds k1-k4).
K5_LANE_STATE_TENSORS = (
    ("GDN state conv slots [1,1,B,2560] (4)", "unused"),
    ("GDN state zero_conv [1,1,B,2560]", "unused"),
    ("alignment residual [1,4,B,640]", "scratch"),
    ("MoE input [1,1,moe_rows,640] (per layer and draft)", "scratch"),
)


def _ceil_tile(value: int) -> int:
    return -(-value // 32) * 32


def lane_prefix_view(tensor, *, lanes: int, parent_lanes: int, lane_dim: int, per_lane: int = 1):
    """The first ``lanes`` lanes of ``tensor`` as an alias of the same device buffer on every device.

    ``tensor`` holds ``parent_lanes`` lanes on ``lane_dim`` of its local shape, ``per_lane`` entries each (rows for a
    row-major or tile-row layout, 32 for a lane tile).  The alias is ``ttnn.reshape(tensor, logical, padded)`` (the
    device probe ``test_lane_prefix_view_device.py``: ``ttnn.experimental.view`` refuses a prefix, its volume check
    fails): lane u sits at the same offset, so every op sees exactly the shapes of a separate ``lanes``-lane state.
    Rules of the alias: NEVER ``ttnn.deallocate`` it (that frees the parent's buffer; drop the reference instead);
    a row-major alias takes ``ttnn.copy`` for any write (``ttnn.add(output_tensor=)`` refuses row-major); a tile
    alias with the lane on the row axis would rewrite the rows of the lanes past ``lanes``
    (:data:`K5_LANE_STATE_TENSORS`).
    """

    if any(isinstance(count, bool) or type(count) is not int for count in (lanes, parent_lanes)):
        raise TypeError("lane prefix view lane counts must be ints")
    if not 1 <= lanes < parent_lanes:
        raise ValueError(f"a lane prefix view takes 1 <= lanes < {parent_lanes}, got {lanes}")
    shape = [int(item) for item in tensor.shape]
    if not 0 <= lane_dim < len(shape) or per_lane < 1:
        raise ValueError(f"lane dim {lane_dim} / per-lane {per_lane} do not fit a rank {len(shape)} tensor")
    if shape[lane_dim] != parent_lanes * per_lane:
        raise ValueError(
            f"lane prefix view: dim {lane_dim} of {shape} is not {parent_lanes} lanes x {per_lane} "
            "(the parent's lane axis)"
        )
    shape[lane_dim] = lanes * per_lane
    padded = list(shape)
    if tensor.layout == ttnn.TILE_LAYOUT:
        padded[-2], padded[-1] = _ceil_tile(padded[-2]), _ceil_tile(padded[-1])
    view = ttnn.reshape(tensor, shape, padded)
    view.update_tensor_topology(tensor.tensor_topology())
    return view


PAD_DRAFT_COUNT = 64.0  # a running accept count no pad column reaches: its prefix flag is 0
READBACK_FIXED_LANES = ("accepted", "next_token", "first_draft")


def lane_of_rows(lanes: int, rows: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """``lane_of(r)`` and ``draft_of(r)`` for the 32 lane-major rows (pad rows: lane 0, draft ``R - 1``)."""

    real = lanes * rows
    lane_of = tuple(row // rows if row < real else 0 for row in range(CHUNK_ROWS))
    draft_of = tuple(row % rows if row < real else rows - 1 for row in range(CHUNK_ROWS))
    return lane_of, draft_of


def _validate_lane_geometry(lanes: int, drafts: int) -> tuple[int, int]:
    lanes = require_lane_count(lanes, label="MTP lanes")
    if drafts not in SUPPORTED_DRAFTS:
        raise ValueError(f"MTP lanes admit k in {SUPPORTED_DRAFTS}, got {drafts!r}")
    rows = drafts + 1
    if lanes * rows > CHUNK_ROWS:
        raise ValueError(f"MTP lanes admit B x R <= {CHUNK_ROWS} rows in one tile, got {lanes} x {rows}")
    return lanes, rows


def mtp_lane_constant_rows(lanes: int, drafts: int) -> dict[str, torch.Tensor]:
    """Host images of the accept and alignment constants of ``lanes`` lanes at ``drafts`` drafts (R = k + 1).

    ``prefix_upper_block`` ``[32, 32]`` (``U[i, c] = 1`` iff same real lane and ``i <= c``) gives the per-lane running
    match counts in one matmul; ``draft_plus_one_row`` is ``draft_of(c) + 1`` with 64 on the pad columns so no pad
    prefix flag is ever 1; ``block_sum`` ``[32, B]`` sums per lane (``block_sum_t`` its transpose);
    ``draft_match_row`` is ``draft_of(c)`` (-1 on pads); ``lane_base_row`` is ``u*R``.
    """

    lanes, rows = _validate_lane_geometry(lanes, drafts)
    real = lanes * rows
    lane_of, draft_of = lane_of_rows(lanes, rows)
    prefix = torch.zeros(CHUNK_ROWS, CHUNK_ROWS)
    block_sum = torch.zeros(CHUNK_ROWS, lanes)
    for row in range(real):
        block_sum[row, lane_of[row]] = 1.0
        for column in range(row, real):
            if lane_of[column] == lane_of[row]:
                prefix[row, column] = 1.0
    as_row = lambda values: torch.tensor(values, dtype=torch.float32).reshape(1, CHUNK_ROWS)  # noqa: E731
    return {
        "prefix_upper_block": prefix,
        "draft_plus_one_row": as_row([draft_of[c] + 1 if c < real else PAD_DRAFT_COUNT for c in range(CHUNK_ROWS)]),
        "block_sum": block_sum,
        "block_sum_t": block_sum.t().contiguous(),
        "draft_match_row": as_row([draft_of[c] if c < real else ZERO_EMBEDDING_TOKEN for c in range(CHUNK_ROWS)]),
        "lane_base_row": torch.tensor([lane * rows for lane in range(lanes)], dtype=torch.int64).reshape(1, lanes),
    }


@dataclass(frozen=True)
class Qwen38TTNNMTPLaneConstants:
    """Replicated accept / alignment constants of one ``(lanes, drafts)`` (see :func:`mtp_lane_constant_rows`).

    FP32 TILE: ``prefix_upper_block`` ``[1,1,32,32]``, ``draft_plus_one_row`` ``[1,1,1,32]``, ``block_sum``
    ``[1,1,32,B]``, ``draft_match_row`` ``[1,1,1,32]``; BF16 TILE ``block_sum_t`` ``[1,1,B,32]``; UINT32 ROW_MAJOR
    ``lane_base_row`` ``[1,1,1,B]``; FP32 ROW_MAJOR ``sentinel_tail`` ``[1,1,1,32-B*R]`` (``ZERO_EMBEDDING_TOKEN``,
    the resolve's pad lanes; None at 32 rows).
    """

    lanes: int
    drafts: int
    rows: int
    lane_of: tuple[int, ...]
    draft_of: tuple[int, ...]
    prefix_upper_block: Any
    draft_plus_one_row: Any
    block_sum: Any
    block_sum_t: Any
    draft_match_row: Any
    lane_base_row: Any
    sentinel_tail: Any
    compute_config: Any

    @classmethod
    def build(cls, mesh_device, mesh_contract: Qwen38MeshContract, *, lanes: int, drafts: int):
        mesh_contract.validate_mesh(mesh_device)
        lanes, rows = _validate_lane_geometry(lanes, drafts)
        host = mtp_lane_constant_rows(lanes, drafts)
        lane_of, draft_of = lane_of_rows(lanes, rows)
        uploaded: list[Any] = []

        def upload(values: torch.Tensor, dtype, layout, label: str):
            tensor = _upload_replicated(mesh_device, mesh_contract, values, dtype, layout, label=label)
            uploaded.append(tensor)
            return tensor

        tile, row_major = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
        tail = CHUNK_ROWS - lanes * rows
        try:
            return cls(
                lanes=lanes,
                drafts=drafts,
                rows=rows,
                lane_of=lane_of,
                draft_of=draft_of,
                prefix_upper_block=upload(
                    host["prefix_upper_block"].reshape(1, 1, CHUNK_ROWS, CHUNK_ROWS),
                    ttnn.float32,
                    tile,
                    "lane accept prefix matrix",
                ),
                draft_plus_one_row=upload(
                    host["draft_plus_one_row"].reshape(1, 1, 1, CHUNK_ROWS), ttnn.float32, tile, "lane accept counts"
                ),
                block_sum=upload(
                    host["block_sum"].reshape(1, 1, CHUNK_ROWS, lanes), ttnn.float32, tile, "lane block sum"
                ),
                block_sum_t=upload(
                    host["block_sum_t"].reshape(1, 1, lanes, CHUNK_ROWS).to(torch.bfloat16),
                    ttnn.bfloat16,
                    tile,
                    "lane block sum rows",
                ),
                draft_match_row=upload(
                    host["draft_match_row"].reshape(1, 1, 1, CHUNK_ROWS), ttnn.float32, tile, "lane draft index row"
                ),
                lane_base_row=upload(
                    host["lane_base_row"].reshape(1, 1, 1, lanes).to(torch.uint32),
                    ttnn.uint32,
                    row_major,
                    "lane row base",
                ),
                sentinel_tail=(
                    None
                    if tail == 0
                    else upload(
                        torch.full((1, 1, 1, tail), float(ZERO_EMBEDDING_TOKEN)),
                        ttnn.float32,
                        row_major,
                        "lane sentinel tail",
                    )
                ),
                compute_config=ttnn.WormholeComputeKernelConfig(
                    math_fidelity=ttnn.MathFidelity.HiFi4,
                    math_approx_mode=False,
                    fp32_dest_acc_en=True,
                    packer_l1_acc=False,
                ),
            )
        except BaseException:
            _deallocate(*uploaded)
            raise

    def deallocate(self) -> None:
        _deallocate(
            self.prefix_upper_block,
            self.draft_plus_one_row,
            self.block_sum,
            self.block_sum_t,
            self.draft_match_row,
            self.lane_base_row,
            *(() if self.sentinel_tail is None else (self.sentinel_tail,)),
        )


# --------------------------------------------------------------------------- the lane positions (any residues)


def _uint32_row(values: Sequence[int]) -> torch.Tensor:
    return (
        torch.tensor([int(value) for value in values], dtype=torch.int64)
        .reshape(POSITION_INDEX_ROW_SHAPE)
        .to(torch.uint32)
    )


def _host_row_tensor(mesh_device, host: torch.Tensor, dtype, layout):
    return ttnn.from_torch(host, dtype=dtype, layout=layout, mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device))


@dataclass
class Qwen38TTNNMTPLanePositions:
    """The lanes' positions: one UINT32 ROW_MAJOR ``[1,1,1,32]`` row (lane u = P_u for u < B, the pad lanes lane 0's
    P) and its host mirror, plus the ``P & ~3`` mask row.  Unlike ``Qwen38TTNNDevicePositionRow`` no residue is
    shared: the MTP lane bodies bind no GDN ring phase.  The body advances lane u by ``(a_u + 1) * active_u`` as its
    last op; the host mirror follows from the readback (:meth:`advance_mirror`)."""

    row: Any
    block_start_mask_row: Any
    lanes: int
    positions: list[int]
    mesh_device: Any = field(repr=False, compare=False)
    mesh_contract: Qwen38MeshContract = field(repr=False, compare=False)
    # Lane u's rotary shift ``S_u`` (UINT32 ROW_MAJOR ``[1,1,1,32]``, pad lanes 0, ``S_u <= P_u & ~3``) and its host
    # mirror: lane u's RoPE row is ``P_u - S_u``; caches and masks stay on P_u. Written at an admission; a rewind keeps
    # it. None means plain rotary rows.
    shift_row: Any = None
    shifts: list[int] = field(default_factory=list)

    @staticmethod
    def _lane_values(positions: Sequence[int], lanes: int) -> list[int]:
        values = [int(value) for value in positions]
        if len(values) != lanes or any(not 0 <= value < UINT32_LIMIT for value in values):
            raise ValueError(f"lane positions need {lanes} ints in [0, 2^32), got {positions!r}")
        return values

    @staticmethod
    def _lane_shifts(shifts: Sequence[int] | None, positions: Sequence[int], lanes: int) -> list[int]:
        """The lanes' rotary shifts (None: all 0), each an int in ``[0, P_u]`` so ``P_u - S_u`` never wraps."""

        values = [0] * lanes if shifts is None else [int(value) for value in shifts]
        if len(values) != lanes:
            raise ValueError(f"lane shifts need {lanes} ints, got {shifts!r}")
        for shift, position in zip(values, positions):
            require_rope_shift(shift, int(position))  # the lane's block-start row (P_u & ~3) - S_u stays >= 0
        return values

    def _host_row(self, values: Sequence[int], pad: int) -> torch.Tensor:
        return _uint32_row(list(values) + [pad] * (CHUNK_ROWS - self.lanes))

    @classmethod
    def allocate(
        cls,
        mesh_device,
        mesh_contract: Qwen38MeshContract,
        positions: Sequence[int],
        *,
        lanes: int,
        shifts: Sequence[int] | None = None,
    ):
        mesh_contract.validate_mesh(mesh_device)
        lanes = require_lane_count(lanes, label="MTP lane positions lanes")
        values = cls._lane_values(positions, lanes)
        shift_values = cls._lane_shifts(shifts, values, lanes)
        row = _upload_replicated(
            mesh_device,
            mesh_contract,
            _uint32_row(values + [values[0]] * (CHUNK_ROWS - lanes)),
            ttnn.uint32,
            ttnn.ROW_MAJOR_LAYOUT,
            label="lane positions",
        )
        owned = [row]
        try:
            mask = _upload_replicated(
                mesh_device,
                mesh_contract,
                _uint32_row([BLOCK_START_LANE_MASK] * CHUNK_ROWS),
                ttnn.uint32,
                ttnn.ROW_MAJOR_LAYOUT,
                label="lane block-start mask row",
            )
            owned.append(mask)
            shift_row = _upload_replicated(
                mesh_device,
                mesh_contract,
                _uint32_row(shift_values + [0] * (CHUNK_ROWS - lanes)),
                ttnn.uint32,
                ttnn.ROW_MAJOR_LAYOUT,
                label="lane rotary shifts",
            )
        except BaseException:
            _deallocate(*owned)
            raise
        return cls(row, mask, lanes, values, mesh_device, mesh_contract, shift_row, shift_values)

    def write(self, positions: Sequence[int], shifts: Sequence[int] | None = None) -> None:
        """Host write of every lane's position, and of every lane's rotary shift when ``shifts`` is given (outside
        any trace); a rewind of the positions alone keeps the shifts (a request's shift is fixed at its admission)."""

        values = self._lane_values(positions, self.lanes)
        current = list(self.shifts) if self.shifts else [0] * self.lanes
        shift_values = current if shifts is None else self._lane_shifts(shifts, values, self.lanes)
        self._lane_shifts(shift_values, values, self.lanes)
        ttnn.copy_host_to_device_tensor(
            _host_row_tensor(self.mesh_device, self._host_row(values, values[0]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            self.row,
        )
        if self.shift_row is None:
            if any(shift_values):
                raise RuntimeError("these lane positions carry no rotary shift row")
        elif shifts is not None or shift_values != current:
            ttnn.copy_host_to_device_tensor(
                _host_row_tensor(self.mesh_device, self._host_row(shift_values, 0), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
                self.shift_row,
            )
        self.positions = values
        self.shifts = shift_values

    def write_lane(self, lane: int, position: int, rope_shift: int = 0) -> None:
        """Host write of one lane's position and rotary shift (an admission; outside any trace): the rows from the
        updated mirrors."""

        if isinstance(lane, bool) or type(lane) is not int or not 0 <= lane < self.lanes:
            raise ValueError(f"lane must be an int in [0, {self.lanes}), got {lane!r}")
        values = list(self.positions)
        values[lane] = int(position)
        shifts = list(self.shifts)
        shifts[lane] = int(rope_shift)
        self.write(values, shifts)

    def advance_mirror(self, committed: Sequence[int]) -> None:
        """The mirror after a body advanced lane u by ``committed[u]`` rows."""

        if len(committed) != self.lanes or any(int(count) < 0 for count in committed):
            raise ValueError(f"lane advance needs {self.lanes} non-negative counts, got {committed!r}")
        self.positions = [value + int(count) for value, count in zip(self.positions, committed)]

    def read(self) -> list[int]:
        """Diagnostic readback of the B lanes from coordinate 0 (outside any trace)."""

        values = ttnn.to_torch(ttnn.get_device_tensors(self.row)[0]).reshape(-1).to(torch.int64) & (UINT32_LIMIT - 1)
        return [int(value) for value in values.tolist()[: self.lanes]]

    def read_shifts(self) -> list[int]:
        """Diagnostic readback of the B lanes' rotary shifts from coordinate 0 (outside any trace)."""

        values = ttnn.to_torch(ttnn.get_device_tensors(self.shift_row)[0]).reshape(-1).to(torch.int64)
        return [int(value) & (UINT32_LIMIT - 1) for value in values.tolist()[: self.lanes]]

    def rope_rows(self, row_positions, block_start_rows, lane_of_row, block_lane_of_row):
        """The RoPE index rows of the verify rows: ``row_positions`` (UINT32 ``[1,1,1,32]``, row r = P_u + d_r) and
        ``block_start_rows`` (row r = (P_u & ~3) + 4 i) less the shift of the row's lane (gathered like the
        positions were, ``lane_of_row`` / ``block_lane_of_row``): exact UINT32 subtracts.  Returns the two rows;
        the caller deallocates them."""

        dram = ttnn.DRAM_MEMORY_CONFIG
        if self.shift_row is None:  # no shift row: the plain rows, as fresh tensors (the caller releases them)
            return ttnn.add(row_positions, 0, memory_config=dram), ttnn.add(block_start_rows, 0, memory_config=dram)
        row_shifts = ttnn.gather(self.shift_row, 3, lane_of_row, memory_config=dram)
        block_shifts = ttnn.gather(self.shift_row, 3, block_lane_of_row, memory_config=dram)
        rope_rows = ttnn.subtract(row_positions, row_shifts, memory_config=dram)
        rope_block_rows = ttnn.subtract(block_start_rows, block_shifts, memory_config=dram)
        _deallocate(row_shifts, block_shifts)
        return rope_rows, rope_block_rows

    def deallocate(self) -> None:
        _deallocate(self.row, self.block_start_mask_row, *(() if self.shift_row is None else (self.shift_row,)))


# --------------------------------------------------------------------------- states


@dataclass(frozen=True)
class Qwen38TTNNMTPLaneLayerState:
    """One layer's lane verify buffers: the B-lane attention state (the GDN lane state with ``recurrent
    [B,12,128,128]`` or the QSA lane state with its scratch rows) and its rows / verify companion (the GDN lane rows
    state or the QSA lane verify state), the PLE lane rows state (layer 1), the MoE instance at the verify's row
    count with its persistent input slice (None when it takes the whole tile)."""

    namespace: Qwen38TTNNLayerNamespace
    layer_index: int
    attention_state: Any
    attention_rows: Any
    ple: Any
    moe: Qwen38TTNNMoE
    moe_input: Any


@dataclass(frozen=True)
class Qwen38TTNNMTPLaneAlignment:
    """The MTP alignment layer over the lanes: its lane layer state (its own lane QSA cache and raw history) and
    ``residual`` ``[1,4,B,640]`` = row ``u*R + a_u`` of the alignment residuals per lane (the draft body's start)."""

    layer: Qwen38TTNNDecoderLayer
    input_mixer: Qwen38TTNNMTPInput
    final_mixer: Qwen38TTNNFinalMixer
    layer_state: Qwen38TTNNMTPLaneLayerState
    residual: Any


@dataclass(frozen=True)
class Qwen38TTNNMTPLaneVerifyState:
    """Everything a lane verify pass reads or writes, allocated before any capture (the traces bake every address).

    Host-written per pass: ``token_row`` (lane-major ``[t_u, d_1 .. d_k]`` blocks, then ``ZERO_EMBEDDING_TOKEN``),
    ``draft_lanes`` and ``ple_rows``; when they change, the per-lane accept counts, the active mask (an inactive lane's
    KV writes go to the scratch rows and its position holds) and the commit mask (the active mask of the pass being
    committed). ``pass_contexts[u]`` holds lane u's R + 1 n-gram contexts of the current pass.
    """

    lanes: int
    drafts: int
    rows: int
    moe_rows: int
    constants: Qwen38TTNNMTPLaneConstants
    gdn_rows_constants: gdn_module.Qwen38TTNNGDNRowsConstants
    gdn_lane_constants: gdn_module.Qwen38TTNNGDNLaneRowsConstants
    qsa_chunk_constants: qsa_module.Qwen38TTNNQSAChunkConstants
    qsa_verify_constants: qsa_module.Qwen38TTNNQSAVerifyConstants
    qsa_lane_constants: qsa_module.Qwen38TTNNQSALaneConstants
    qsa_lane_verify_constants: qsa_module.Qwen38TTNNQSALaneVerifyConstants
    layers: tuple[Qwen38TTNNMTPLaneLayerState, ...]
    alignment: Qwen38TTNNMTPLaneAlignment
    positions: Qwen38TTNNMTPLanePositions
    token_row: Any
    draft_lanes: Any
    ple_rows: Qwen38TTNNPLERowsPreparedInput
    accepted_lanes: Any
    accepted_row: Any
    active_lanes: Any
    active_row: Any
    inactive_row: Any
    commit_lanes: Any
    k_eff_mask_row: Any
    pass_contexts: list[tuple[tuple[int, int] | None, ...]]
    _owner: object = field(repr=False, compare=False)
    # The last pass's committed rows per lane (uint32 ROW_MAJOR [1, 1, 1, 32]), which the layers that commit inside the
    # next pass read (``fused.gdn_lanes``); written by the commit body.  None when no layer does.
    commit_counts: Any = None
    # ``fused.gr_span``'s resources when the pass runs its layer boundaries on it (:func:`_lanes_span`), else None.
    span: Any = None
    # A width view (:func:`allocate_lane_width_view`) runs ``lanes`` lanes on the buffers of ``storage_lanes`` lanes
    # (0 = the state owns its ``lanes``): its lane tensors are lane-prefix aliases of ``parent``'s, the position row, the
    # token / draft / accept / active rows, the chunk and verify constants, the host mirrors (``positions``,
    # ``pass_contexts``) are the parent's own objects, and ``views`` (on the parent) lists its live width views.
    storage_lanes: int = 0
    parent: Any = field(default=None, repr=False, compare=False)
    views: list = field(default_factory=list, repr=False, compare=False)

    @property
    def stored_lanes(self) -> int:
        return self.storage_lanes or self.lanes

    @property
    def is_view(self) -> bool:
        return self.stored_lanes != self.lanes


def _allocate_lane_moe(layer: Qwen38TTNNDecoderLayer, moe_rows: int) -> Qwen38TTNNMoE:
    """The lane MoE instance of ``layer`` at ``moe_rows`` rows (its own persistent buffers: release it with
    ``release_owned_buffers``)."""

    return Qwen38TTNNMoE(
        layer.mlp.mesh_device,
        layer.mlp.mesh_contract,
        layer.mlp.weights,
        tt_ccl=layer.mlp.tt_ccl,
        collective_topology=layer.mlp.collective_topology,
        rows=moe_rows,
        synchronization_policy=layer.mlp.synchronization_policy,
        admitted_rows=SUPPORTED_ROWS if moe_rows in SUPPORTED_ROWS else (moe_rows,),
    )


def _allocate_layer_lane_state(
    layer: Qwen38TTNNDecoderLayer,
    lanes: int,
    rows: int,
    gdn_rows_constants,
    gdn_lane_constants,
    *,
    moe_rows: int,
    pools=None,
    spanned: bool = False,
) -> Qwen38TTNNMTPLaneLayerState:
    """``spanned``: the pass runs :func:`_forward_layer_lanes_spanned`. ``pools``: the shared pools of this QSA layer (:meth:`Qwen38TTNNQSA.allocate_paged_pools`): its lane caches
    are the pools (no scratch rows: an inactive lane's page-table row is all zeros, its writes land in block 0)."""

    actions: list[tuple[str, Callable[[], Any]]] = []
    try:
        if isinstance(layer.attention, Qwen38TTNNGDN):
            attention_state = layer.attention.allocate_lane_state(lanes)
            actions.append(("GDN lane state", attention_state.deallocate))
            attention_rows = layer.attention.allocate_lane_rows_state(
                gdn_rows_constants, gdn_lane_constants, spanned=spanned
            )
            actions.append(("GDN lane rows state", attention_rows.deallocate))
        else:
            if pools is None:
                attention_state = layer.attention.allocate_lane_state(
                    lanes, kv_scratch_rows=kv_scratch_rows(layer.attention.allocated_context)
                )
            else:
                attention_state = layer.attention.allocate_lane_state(lanes, pools=pools)
            actions.append(("QSA lane state", lambda: layer.attention.release_lane_state(attention_state)))
            attention_rows = layer.attention.allocate_lane_verify_state(lanes)
            actions.append(("QSA lane verify state", lambda: layer.attention.release_lane_verify_state(attention_rows)))
        ple = None
        if layer.ple is not None:
            ple = layer.ple.allocate_lane_rows_state(lanes, rows)
            actions.append(("PLE lane rows state", ple.deallocate))
        moe = _allocate_lane_moe(layer, moe_rows)
        actions.append(("lane MoE buffers", moe.release_owned_buffers))
        moe_input = None
        if moe_rows != CHUNK_ROWS:
            moe_input = _allocate_hidden_sharded_zeros(
                layer.mlp.mesh_device,
                layer.mlp.mesh_contract,
                (1, 1, moe_rows, LOCAL_HIDDEN_SIZE),
                label=f"layer {layer.layer_index} lane MoE input",
            )
        return Qwen38TTNNMTPLaneLayerState(
            layer.namespace, layer.layer_index, attention_state, attention_rows, ple, moe, moe_input
        )
    except BaseException as error:
        _run_cleanup("decoder-layer lane verify state allocation", list(reversed(actions)), primary=error)
        raise


def _release_layer_lane_state(layer: Qwen38TTNNDecoderLayer, state: Qwen38TTNNMTPLaneLayerState) -> None:
    actions: list[tuple[str, Callable[[], Any]]] = [("lane MoE buffers", state.moe.release_owned_buffers)]
    if state.moe_input is not None:
        actions.append(("lane MoE input", lambda: _deallocate(state.moe_input)))
    if state.ple is not None:
        actions.append(("PLE lane rows state", state.ple.deallocate))
    if isinstance(layer.attention, Qwen38TTNNGDN):
        actions.append(("GDN lane rows state", state.attention_rows.deallocate))
        actions.append(("GDN lane state", state.attention_state.deallocate))
    else:
        actions.append(
            ("QSA lane verify state", lambda: layer.attention.release_lane_verify_state(state.attention_rows))
        )
        actions.append(("QSA lane state", lambda: layer.attention.release_lane_state(state.attention_state)))
    _run_cleanup("decoder-layer lane verify state", actions)


def _mask_row_host(values: Sequence[int], lanes: int) -> torch.Tensor:
    """``[1,1,1,32]`` int64 0/1 row; the pad lanes take 1 (their positions never advance: their counts are -1)."""

    if len(values) != lanes or any(value not in (0, 1) for value in values):
        raise ValueError(f"lane mask needs {lanes} 0/1 values, got {values!r}")
    return torch.tensor(list(values) + [1] * (CHUNK_ROWS - lanes), dtype=torch.int64).reshape(POSITION_INDEX_ROW_SHAPE)


def _accepted_row_host(values: Sequence[int], lanes: int) -> torch.Tensor:
    if len(values) != lanes:
        raise ValueError(f"lane accept counts need {lanes} values, got {values!r}")
    return torch.tensor(
        [float(value) for value in values] + [float(ZERO_EMBEDDING_TOKEN)] * (CHUNK_ROWS - lanes), dtype=torch.float32
    ).reshape(TOKEN_ROW_SHAPE)


def _allocate_lane_ple_rows(
    mesh_device, mesh_contract: Qwen38MeshContract, rows: int
) -> Qwen38TTNNPLERowsPreparedInput:
    """The persistent ROW_MAJOR BF16 ``[1,1,B*R,640]`` per device the lanes' n-gram rows are written into (the
    rows form's upload at B*R rows; the per-lane contexts live on the lane verify state)."""

    tensor = ttnn.from_torch(
        torch.zeros((1, 1, rows, HIDDEN_SIZE), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 3)),
    )
    if _shape(tensor) != (1, 1, rows, LOCAL_HIDDEN_SIZE):
        raise RuntimeError(
            f"lane PLE rows must be [1,1,{rows},{LOCAL_HIDDEN_SIZE}] local, got {tensor_metadata(tensor)}"
        )
    mesh_contract.validate_tensor(tensor, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
    return Qwen38TTNNPLERowsPreparedInput(tensor, (0,) * rows, ())


def _validate_shared_pools(model, mtp_layer, pools, mtp_pools, paging) -> None:
    if paging is None:
        if pools is not None or mtp_pools is not None:
            raise ValueError("shared lane pools require the lane paging (paging=)")
        return
    if pools is None or mtp_pools is None:
        raise ValueError("lane paging needs the chain's pools and the MTP layer's pools (pools=, mtp_pools=)")
    missing = [
        layer.layer_index
        for layer in model.layers
        if not isinstance(layer.attention, Qwen38TTNNGDN) and layer.layer_index not in pools
    ]
    if missing:
        raise ValueError(f"shared lane pools must cover QSA layers {missing}")
    if isinstance(mtp_layer.attention, Qwen38TTNNGDN):
        raise ValueError("the MTP alignment layer must be a QSA layer to run on shared pools")


def lane_verify_paged(verify) -> bool:
    """Whether the lane verify state runs on shared pools (paged lane constants)."""

    return verify.qsa_lane_constants.paging is not None


def lane_page_table_host(verify, lane_rows_host, active_lanes: Sequence[int]) -> torch.Tensor:
    """The lane page table image: int32 ``[32, W]`` from ``lane_rows_host`` (``[u][...]`` block ids, or a tensor of
    ``[32, W]`` / ``[1,1,32,W]``; short rows and missing lanes are padding), with every row of a lane outside
    ``active_lanes`` (and every row past ``verify.lanes``) forced to zeros: an inactive, parked or released lane
    writes into the null block 0."""

    paging = verify.qsa_lane_constants.paging
    if paging is None:
        raise ValueError("the lane verify state is not paged")
    width = paging.max_blocks
    active = sorted({int(lane) for lane in active_lanes})
    if any(not 0 <= lane < verify.lanes for lane in active):
        raise ValueError(f"active lanes must be in [0, {verify.lanes}), got {active}")
    host = torch.zeros(CHUNK_ROWS, width, dtype=torch.int32)
    if isinstance(lane_rows_host, torch.Tensor):
        table = lane_rows_host.to(torch.int32).reshape(-1, lane_rows_host.shape[-1])
        if table.shape[0] > CHUNK_ROWS or table.shape[1] > width:
            raise ValueError(f"the lane page table must fit [{CHUNK_ROWS}, {width}], got {tuple(table.shape)}")
        host[: table.shape[0], : table.shape[1]] = table
    else:
        if len(lane_rows_host) > CHUNK_ROWS:
            raise ValueError(f"the page table has {CHUNK_ROWS} rows, got {len(lane_rows_host)}")
        for lane, pages in enumerate(lane_rows_host):
            pages = [int(page) for page in pages]
            if len(pages) > width:
                raise ValueError(f"lane {lane} holds {len(pages)} blocks, the table {width}")
            host[lane, : len(pages)] = torch.tensor(pages, dtype=torch.int32)
    if bool((host < 0).any()) or bool((host >= paging.num_pages).any()):
        raise ValueError(f"lane page table block ids must be in [0, {paging.num_pages})")
    keep_rows = torch.zeros(CHUNK_ROWS, dtype=torch.bool)
    keep_rows[active] = True
    host[~keep_rows] = 0
    return host


def write_lane_page_table(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNMTPLaneVerifyState,
    lane_rows_host,
    active_lanes: Sequence[int],
    keep: list | None = None,
    *,
    draft: Qwen38TTNNMTPLaneDraftState | None = None,
) -> torch.Tensor:
    """Host upload, in place (outside any trace), of every page table of the lane verify on shared pools: the
    ``[1,1,32,W]`` lane table (read by the lane body, the verify's page-table starts and the draft), the verify's row
    table (row r = lane ``r // R``'s row, ``R = k + 1``) and, with ``draft``, the draft's R = 1 row table.  The rows
    of the lanes outside ``active_lanes`` are zeros (:func:`lane_page_table_host`), so their writes land in the null
    block.  Width views share these tables: write through the parent state.  ``keep`` collects the host tensors of
    the uploads (they must outlive a replay enqueued without blocking; write only between passes).  Returns the
    ``[32, W]`` image that was written."""

    _validate_lane_verify_state(model, verify)
    _require_parent(verify, "write_lane_page_table")
    if draft is not None:
        _validate_lane_draft_state(model, verify, draft)
        if draft.is_view:
            raise RuntimeError("write_lane_page_table takes the parent draft state, not a width view")
    host = lane_page_table_host(verify, lane_rows_host, active_lanes)
    table = verify.qsa_lane_constants.page_table
    uploaded = ttnn.from_torch(
        host.reshape(1, 1, CHUNK_ROWS, host.shape[1]),
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=replicate_tensor_2d_mesh_mapper(model.mesh_device),
    )
    ttnn.copy_host_to_device_tensor(uploaded, table)
    if keep is not None:
        keep.append(uploaded)
    verify.qsa_lane_verify_constants.write_row_page_table(model.mesh_device, host, keep)
    if draft is not None:
        draft.qsa_lane_verify_constants.write_row_page_table(model.mesh_device, host, keep)
    return host


def _gdn_lane_buffers(layer_state: Qwen38TTNNMTPLaneLayerState):
    """The layer's ``fused.gdn_lanes`` buffers when its GDN commits inside the next pass, else None."""

    return getattr(layer_state.attention_rows, "lane_buffers", None)


def _write_commit_counts(verify: Qwen38TTNNMTPLaneVerifyState) -> None:
    """The last pass's committed rows per lane into ``verify.commit_counts`` (part of the commit body)."""

    if verify.commit_counts is not None:
        fused.gdn_lanes.commit_counts(
            verify.accepted_row, verify.commit_lanes, verify.commit_counts, lanes=verify.lanes, rows=verify.rows
        )


def allocate_lane_verify_state(
    model: Qwen38TTNNTextModel,
    *,
    lanes: int,
    drafts: int,
    mtp_components,
    moe_rows: int | None = None,
    positions: Sequence[int] | None = None,
    pools: Mapping[int, Any] | None = None,
    mtp_pools: Any = None,
    paging: qsa_module.Qwen38LanePaging | None = None,
) -> Qwen38TTNNMTPLaneVerifyState:
    """Allocate every constant and buffer of a B-lane verify at k drafts beside the resident weights (before any
    capture).  ``moe_rows`` (default the exact ``B*R`` instance; 32 = the proven 32-row form) sets every layer's
    verify MoE row count.  The MTP components (the builder's) give the alignment layer its lane state.  Lanes start
    at ``positions`` (default 0), active, with ``accepted_u = R - 1``.

    ``paging`` (with ``pools``: QSA layer index -> the chain's shared pools, and ``mtp_pools``: the MTP layer's) runs
    the lanes on the shared pools: the lane and verify constants are paged (one ``[1,1,32,W]`` lane page table, the
    MTP layer reading the same one, and the verify's row table), no layer has scratch rows, and a lane's blocks are
    named by its page-table row (:func:`write_lane_page_table`; an inactive lane's rows are all zeros)."""

    model._require_healthy()
    lanes, rows = _validate_lane_geometry(lanes, drafts)
    total = lanes * rows
    moe_rows = resolve_moe_rows(total, total if moe_rows is None else moe_rows)
    if model.rope_table is None or model.qsa_position_constants is None:
        raise RuntimeError("generic constants are missing; allocate a generic or lane state through this owner first")
    mtp_layer, input_mixer, final_mixer = _validate_mtp_components(model, mtp_components)
    _validate_shared_pools(model, mtp_layer, pools, mtp_pools, paging)
    gdn = next(layer.attention for layer in model.layers if isinstance(layer.attention, Qwen38TTNNGDN))
    qsa = next(layer.attention for layer in model.layers if not isinstance(layer.attention, Qwen38TTNNGDN))
    mesh_device, mesh_contract = model.mesh_device, model.mesh_contract
    actions: list[tuple[str, Callable[[], Any]]] = []

    def keep(label: str, value, release: Callable[[], Any]):
        actions.append((label, release))
        return value

    def upload(values: torch.Tensor, dtype, layout, label: str):
        tensor = _upload_replicated(mesh_device, mesh_contract, values, dtype, layout, label=label)
        return keep(label, tensor, lambda: _deallocate(tensor))

    try:
        lanes_l1 = (
            fused.transient_l1.group(mesh_device)
            if paging is None and fused.gr_span.serves(mesh_device, total)
            else None
        )
        if fused.lane_ccl.prepare(mesh_device, lanes_l1):
            keep("lane collectives", mesh_device, lambda: fused.lane_ccl.release(mesh_device))
        span = _lanes_span(model, lanes, rows, mtp_layer, final_mixer) if paging is None else None
        constants = Qwen38TTNNMTPLaneConstants.build(mesh_device, mesh_contract, lanes=lanes, drafts=drafts)
        keep("lane accept constants", constants, constants.deallocate)
        gdn_rows_constants = gdn.allocate_rows_constants(rows)
        keep("GDN rows constants", gdn_rows_constants, gdn_rows_constants.deallocate)
        gdn_lane_constants = gdn.allocate_lane_rows_constants(lanes, rows)
        keep("GDN lane rows constants", gdn_lane_constants, gdn_lane_constants.deallocate)
        chunk_constants = qsa_module.Qwen38TTNNQSAChunkConstants.build(
            mesh_device, mesh_contract, qsa.allocated_compressed_blocks
        )
        keep("QSA chunk constants", chunk_constants, chunk_constants.deallocate)
        verify_constants = qsa_module.Qwen38TTNNQSAVerifyConstants.build(
            mesh_device, mesh_contract, chunk_constants, rows=rows
        )
        keep("QSA verify constants", verify_constants, verify_constants.deallocate)
        lane_constants = qsa_module.Qwen38TTNNQSALaneConstants.build(
            mesh_device, mesh_contract, lanes=lanes, allocated_context=model.allocated_context, paging=paging
        )
        keep("QSA lane constants", lane_constants, lane_constants.deallocate)
        lane_verify_constants = qsa_module.Qwen38TTNNQSALaneVerifyConstants.build(
            mesh_device,
            mesh_contract,
            lanes=lanes,
            rows=rows,
            allocated_context=model.allocated_context,
            paging=paging,
        )
        keep("QSA lane verify constants", lane_verify_constants, lane_verify_constants.deallocate)
        layers: list[Qwen38TTNNMTPLaneLayerState] = []
        for layer in (*model.layers, mtp_layer):
            layer_pools = None
            if paging is not None and not isinstance(layer.attention, Qwen38TTNNGDN):
                layer_pools = mtp_pools if layer is mtp_layer else pools[layer.layer_index]
            layer_state = _allocate_layer_lane_state(
                layer,
                lanes,
                rows,
                gdn_rows_constants,
                gdn_lane_constants,
                moe_rows=moe_rows,
                pools=layer_pools,
                spanned=span is not None,
            )
            layers.append(layer_state)
            keep(
                f"{layer.namespace.value} layer {layer.layer_index} lane verify state",
                layer_state,
                lambda layer=layer, layer_state=layer_state: _release_layer_lane_state(layer, layer_state),
            )
        residual = _allocate_hidden_sharded_zeros(
            mesh_device, mesh_contract, (1, RESIDUAL_BRANCHES, lanes, LOCAL_HIDDEN_SIZE), label="MTP lane residual"
        )
        keep("MTP lane residual", residual, lambda: _deallocate(residual))
        alignment = Qwen38TTNNMTPLaneAlignment(mtp_layer, input_mixer, final_mixer, layers.pop(), residual)
        position_row = Qwen38TTNNMTPLanePositions.allocate(
            mesh_device, mesh_contract, [0] * lanes if positions is None else positions, lanes=lanes
        )
        keep("lane positions", position_row, position_row.deallocate)
        token_row = model.model_io.embedding.upload_token_row(0)
        keep("lane token row", token_row, lambda: _deallocate(token_row))
        tile, row_major = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
        draft_lanes = upload(
            torch.full(TOKEN_ROW_SHAPE, float(ZERO_EMBEDDING_TOKEN)), ttnn.float32, row_major, "lane drafts"
        )
        accepted_lanes = upload(torch.full((1, lanes, 1, 1), float(rows - 1)), ttnn.float32, tile, "lane accept counts")
        accepted_row = upload(_accepted_row_host([rows - 1] * lanes, lanes), ttnn.float32, row_major, "lane accept row")
        active_lanes = upload(torch.ones(1, lanes, 1, 1), ttnn.float32, tile, "lane active mask")
        commit_lanes = upload(torch.ones(1, lanes, 1, 1), ttnn.float32, tile, "lane commit mask")
        active_row = upload(
            _mask_row_host([1] * lanes, lanes).to(torch.uint32), ttnn.uint32, row_major, "lane active row"
        )
        inactive_row = upload(
            _mask_row_host([0] * lanes, lanes).to(torch.uint32), ttnn.uint32, row_major, "lane inactive row"
        )
        k_eff_mask_row = upload(torch.ones(TOKEN_ROW_SHAPE), ttnn.float32, row_major, "lane k_eff mask row")
        if model.layers[PLE_CHECKPOINT_LAYER].ple is None or layers[PLE_CHECKPOINT_LAYER].ple is None:
            raise RuntimeError("checkpoint layer 1 PLE owner/lane rows state is unavailable")
        ple_rows = _allocate_lane_ple_rows(mesh_device, mesh_contract, total)
        keep("lane PLE rows", ple_rows, ple_rows.release)
        commit_counts = None
        solved = [buffers for buffers in map(_gdn_lane_buffers, layers) if buffers is not None]
        if solved:
            commit_counts = upload(
                torch.zeros(POSITION_INDEX_ROW_SHAPE, dtype=torch.uint32), ttnn.uint32, row_major, "lane commit counts"
            )
            for buffers in solved:
                buffers.counts = commit_counts
        return Qwen38TTNNMTPLaneVerifyState(
            lanes=lanes,
            drafts=drafts,
            rows=rows,
            moe_rows=moe_rows,
            constants=constants,
            gdn_rows_constants=gdn_rows_constants,
            gdn_lane_constants=gdn_lane_constants,
            qsa_chunk_constants=chunk_constants,
            qsa_verify_constants=verify_constants,
            qsa_lane_constants=lane_constants,
            qsa_lane_verify_constants=lane_verify_constants,
            layers=tuple(layers),
            alignment=alignment,
            positions=position_row,
            token_row=token_row,
            draft_lanes=draft_lanes,
            ple_rows=ple_rows,
            accepted_lanes=accepted_lanes,
            accepted_row=accepted_row,
            active_lanes=active_lanes,
            active_row=active_row,
            inactive_row=inactive_row,
            commit_lanes=commit_lanes,
            k_eff_mask_row=k_eff_mask_row,
            pass_contexts=[(None,) * (rows + 1) for _ in range(lanes)],
            _owner=model._state_owner,
            commit_counts=commit_counts,
            span=span,
        )
    except BaseException as error:
        _run_cleanup("lane verify state allocation", list(reversed(actions)), primary=error)
        raise


def release_lane_verify_state(model: Qwen38TTNNTextModel, verify: Qwen38TTNNMTPLaneVerifyState) -> None:
    _validate_lane_verify_state(model, verify)
    if verify.is_view:
        raise RuntimeError(
            f"lane verify state ({verify.lanes} of {verify.stored_lanes} lanes) is a width view whose tensors alias "
            "the parent's buffers (a deallocate frees the parent); use release_lane_width_view"
        )
    if any(view.active for view in verify.views):
        raise RuntimeError("release the lane width views of this lane verify state before the state")
    actions: list[tuple[str, Callable[[], Any]]] = [("lane PLE rows", verify.ple_rows.release)]
    for label, tensor in (
        ("lane commit counts", verify.commit_counts),
        ("lane k_eff mask row", verify.k_eff_mask_row),
        ("lane commit mask", verify.commit_lanes),
        ("lane inactive row", verify.inactive_row),
        ("lane active row", verify.active_row),
        ("lane active mask", verify.active_lanes),
        ("lane accept row", verify.accepted_row),
        ("lane accept counts", verify.accepted_lanes),
        ("lane drafts", verify.draft_lanes),
        ("lane token row", verify.token_row),
    ):
        actions.append((label, lambda tensor=tensor: _deallocate(tensor)))
    actions.append(("lane positions", verify.positions.deallocate))
    alignment = verify.alignment
    actions.append(("MTP lane residual", lambda: _deallocate(alignment.residual)))
    for layer, layer_state in reversed((*zip(model.layers, verify.layers), (alignment.layer, alignment.layer_state))):
        actions.append(
            (
                f"{layer.namespace.value} layer {layer.layer_index} lane verify state",
                lambda layer=layer, layer_state=layer_state: _release_layer_lane_state(layer, layer_state),
            )
        )
    for label, constants in (
        ("QSA lane verify constants", verify.qsa_lane_verify_constants),
        ("QSA lane constants", verify.qsa_lane_constants),
        ("QSA verify constants", verify.qsa_verify_constants),
        ("QSA chunk constants", verify.qsa_chunk_constants),
        ("GDN lane rows constants", verify.gdn_lane_constants),
        ("GDN rows constants", verify.gdn_rows_constants),
        ("lane accept constants", verify.constants),
    ):
        actions.append((label, constants.deallocate))
    _run_cleanup("lane verify state", actions)


def _validate_lane_verify_state(model: Qwen38TTNNTextModel, verify: Qwen38TTNNMTPLaneVerifyState) -> None:
    if not isinstance(verify, Qwen38TTNNMTPLaneVerifyState) or verify._owner is not model._state_owner:
        raise ValueError("lane verify state was not allocated by this model owner")
    if verify.rows != verify.drafts + 1 or len(verify.layers) != BACKBONE_LAYERS:
        raise ValueError("lane verify state is incomplete")
    if (verify.constants.lanes, verify.constants.drafts) != (verify.lanes, verify.drafts):
        raise ValueError("lane accept constants were built for another lane count or draft count")
    if verify.qsa_lane_verify_constants.rows != verify.rows or verify.gdn_lane_constants.rows != verify.rows:
        raise ValueError("lane constants were built for another row count")
    if verify.is_view:
        parent = verify.parent
        if (
            not isinstance(parent, Qwen38TTNNMTPLaneVerifyState)
            or parent.is_view
            or parent.lanes != verify.stored_lanes
        ):
            raise ValueError("lane verify width view has no parent state of its stored lanes")
        if not parent.ple_rows.active:
            raise RuntimeError("the parent of this lane verify width view was released")
        if verify.positions is not parent.positions or verify.pass_contexts is not parent.pass_contexts:
            raise ValueError("a lane verify width view shares its parent's positions and contexts (one host owner)")
    if verify.positions.lanes != verify.stored_lanes or len(verify.pass_contexts) != verify.stored_lanes:
        raise ValueError("lane positions or contexts do not match the lane count")
    if not verify.ple_rows.active:
        raise RuntimeError("lane PLE rows were released")


# --------------------------------------------------------------------------- host writes (outside any trace)


def _require_parent(verify: Qwen38TTNNMTPLaneVerifyState, what: str) -> None:
    """Host writes and lane admission take the parent's full lane count: every host mirror lives on the parent and a
    width view would write its W values into a tensor of the parent's lanes."""

    if getattr(verify, "is_view", False):  # duck-typed verify stand-ins of the lifecycle tests carry no view fields
        raise ValueError(f"{what}: host writes take the {verify.stored_lanes}-lane parent state, not a width view")


def _copy_host(mesh_device, host: torch.Tensor, dtype, layout, target) -> None:
    ttnn.copy_host_to_device_tensor(_host_row_tensor(mesh_device, host, dtype, layout), target)


def write_lane_accepted(model: Qwen38TTNNTextModel, verify: Qwen38TTNNMTPLaneVerifyState, accepted: Sequence[int]):
    """Host write of the per-lane accept counts (``-1 .. R - 1``; -1 = a seeded lane that commits nothing)."""

    _validate_lane_verify_state(model, verify)
    _require_parent(verify, "write_lane_accepted")
    values = [int(value) for value in accepted]
    if len(values) != verify.lanes or any(not -1 <= value < verify.rows for value in values):
        raise ValueError(f"lane accept counts need {verify.lanes} ints in [-1, {verify.rows}), got {accepted!r}")
    column = torch.tensor(values, dtype=torch.float32).reshape(1, verify.lanes, 1, 1)
    _copy_host(model.mesh_device, column, ttnn.float32, ttnn.TILE_LAYOUT, verify.accepted_lanes)
    _copy_host(
        model.mesh_device,
        _accepted_row_host(values, verify.lanes),
        ttnn.float32,
        ttnn.ROW_MAJOR_LAYOUT,
        verify.accepted_row,
    )


def write_lane_active(
    model: Qwen38TTNNTextModel, verify: Qwen38TTNNMTPLaneVerifyState, active: Sequence[int], *, commit: Sequence[int]
):
    """Host write of this pass's active mask (0/1 per lane: an inactive lane's KV writes go to the scratch rows and
    its position does not advance) and of the commit mask (0/1 per lane: the active mask of the pass whose rows the
    next commit takes -- the previous pass in the fused form, this pass for the split form's commit body)."""

    _validate_lane_verify_state(model, verify)
    _require_parent(verify, "write_lane_active")
    values = [int(value) for value in active]
    mask = _mask_row_host(values, verify.lanes)
    commits = [int(value) for value in commit]
    _mask_row_host(commits, verify.lanes)
    column = torch.tensor(values, dtype=torch.float32).reshape(1, verify.lanes, 1, 1)
    _copy_host(model.mesh_device, column, ttnn.float32, ttnn.TILE_LAYOUT, verify.active_lanes)
    _copy_host(model.mesh_device, mask.to(torch.uint32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, verify.active_row)
    _copy_host(model.mesh_device, (1 - mask).to(torch.uint32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, verify.inactive_row)
    commit_column = torch.tensor(commits, dtype=torch.float32).reshape(1, verify.lanes, 1, 1)
    _copy_host(model.mesh_device, commit_column, ttnn.float32, ttnn.TILE_LAYOUT, verify.commit_lanes)


def _lane_tokens(verify: Qwen38TTNNMTPLaneVerifyState, tokens_by_lane: Sequence[Sequence[int]]) -> list[list[int]]:
    lanes, rows = verify.lanes, verify.rows
    if len(tokens_by_lane) != lanes or any(len(tokens) != rows for tokens in tokens_by_lane):
        raise ValueError(f"lane verify inputs need {lanes} lanes of {rows} tokens, got {tokens_by_lane!r}")
    return [[int(token) for token in tokens] for tokens in tokens_by_lane]


def write_lane_tokens(
    model: Qwen38TTNNTextModel, verify: Qwen38TTNNMTPLaneVerifyState, tokens_by_lane: Sequence[Sequence[int]]
) -> None:
    """Host writes of one pass's token row (lane u's R tokens ``[t_u, d_1 .. d_k]`` in its block) and draft lanes
    (its k drafts at ``u*R .. u*R + k - 1``): the ``draft_inputs`` segment of a pass on recorded drafts."""

    _validate_lane_verify_state(model, verify)
    _require_parent(verify, "write_lane_tokens")
    tokens_by_lane = _lane_tokens(verify, tokens_by_lane)
    rows = verify.rows
    token_row = model.model_io.embedding.host_verify_token_rows(
        [token for tokens in tokens_by_lane for token in tokens]
    )
    drafts = torch.full(TOKEN_ROW_SHAPE, float(ZERO_EMBEDDING_TOKEN))
    for lane, tokens in enumerate(tokens_by_lane):
        drafts[..., lane * rows : lane * rows + verify.drafts] = torch.tensor(tokens[1:], dtype=torch.float32)
    _copy_host(model.mesh_device, token_row, ttnn.float32, ttnn.TILE_LAYOUT, verify.token_row)
    _copy_host(model.mesh_device, drafts, ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, verify.draft_lanes)


@dataclass(frozen=True)
class Qwen38TTNNLanePLERowsAhead:
    """The PLE rows of the first tokens of every lane's next block, looked up before the rest of the block is known
    (:func:`look_up_lane_ple_rows`): the tokens, the contexts in front of them, the rows, the contexts of the lookup."""

    tokens: tuple[tuple[int, ...], ...]
    contexts: tuple[tuple[int, int] | None, ...]
    host: torch.Tensor
    lane_contexts: tuple[tuple[tuple[int, int] | None, ...], ...]


def look_up_lane_ple_rows(
    model: Qwen38TTNNTextModel, verify: Qwen38TTNNMTPLaneVerifyState, tokens_by_lane: Sequence[Sequence[int]]
) -> Qwen38TTNNLanePLERowsAhead:
    """The rows of the first tokens of the leading lanes' next blocks for :func:`write_lane_ple_rows` (``ahead``)."""

    ple, ple_state = model.layers[PLE_CHECKPOINT_LAYER].ple, verify.layers[PLE_CHECKPOINT_LAYER].ple
    tokens = tuple(tuple(int(token) for token in block) for block in tokens_by_lane)
    contexts, proofs = tuple(ple_state.token_contexts[: len(tokens)]), []
    host, lane_contexts = ple.host_rows_lanes(tokens, contexts, proofs)
    ple.resident_lookup.prove_deferred(proofs)
    return Qwen38TTNNLanePLERowsAhead(tokens, contexts, host, lane_contexts)


def _lane_ple_host_rows(ple, tokens_by_lane, contexts, proofs, ahead: Qwen38TTNNLanePLERowsAhead | None):
    """``host_rows_lanes``, the first tokens' rows from ``ahead`` when it was looked up for these."""

    known = 0 if ahead is None else len(ahead.tokens[0])
    if (
        known == 0
        or ahead.contexts != tuple(contexts)
        or ahead.tokens != tuple(tuple(tokens[:known]) for tokens in tokens_by_lane)
    ):
        return ple.host_rows_lanes(tokens_by_lane, contexts, proofs)
    rest, rest_contexts = ple.host_rows_lanes(
        [tokens[known:] for tokens in tokens_by_lane], [chain[-1] for chain in ahead.lane_contexts], proofs
    )
    lanes = len(tokens_by_lane)
    parts = [part.reshape(1, lanes, -1, part.shape[-1]) for part in (ahead.host, rest)]
    host = torch.cat(parts, dim=2).reshape(1, 1, -1, rest.shape[-1])
    return host, tuple((*first, *then[1:]) for first, then in zip(ahead.lane_contexts, rest_contexts))


def write_lane_ple_rows(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNMTPLaneVerifyState,
    tokens_by_lane: Sequence[Sequence[int]],
    *,
    view: Qwen38TTNNMTPLaneVerifyState | None = None,
    proofs: list | None = None,
    ahead: Qwen38TTNNLanePLERowsAhead | None = None,
) -> None:
    """Host writes of one pass's PLE rows: every lane's R n-gram rows looked up from its committed context in ONE
    table read (``host_rows_lanes``) and uploaded as one ``[1,1,B*R,640]`` per device; ``verify.pass_contexts[u]``
    takes lane u's R + 1 contexts (the ``ple_rows`` segment).  ``view`` (a width view of ``verify``): only the first
    ``view.lanes`` lanes are looked up and uploaded, into the view's alias of the persistent rows (``[1,1,W*R,640]``);
    the rows and the contexts of the lanes past the width stay as they are (they hold no request).  ``proofs`` takes
    the table's identity proofs instead of running them; the caller runs them before the pass's result is used.
    ``ahead``: rows :func:`look_up_lane_ple_rows` read already."""

    _validate_lane_verify_state(model, verify)
    _require_parent(verify, "write_lane_ple_rows")
    tokens_by_lane = _lane_tokens(verify, tokens_by_lane)
    width, target = verify.lanes, verify.ple_rows.embedding_rows
    if view is not None:
        _validate_lane_verify_state(model, view)
        if not view.is_view or view.parent is not verify:
            raise ValueError("write_lane_ple_rows: view must be a width view of this verify state")
        width, target = view.lanes, view.ple_rows.embedding_rows
    ple, ple_state = model.layers[PLE_CHECKPOINT_LAYER].ple, verify.layers[PLE_CHECKPOINT_LAYER].ple
    contexts = ple_state.token_contexts[:width]
    host, lane_contexts = _lane_ple_host_rows(ple, tokens_by_lane[:width], contexts, proofs, ahead)
    for lane, contexts in enumerate(lane_contexts):
        verify.pass_contexts[lane] = tuple(contexts)
    ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(
            host.contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(model.mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 3)),
        ),
        target,
    )


def write_lane_verify_inputs(
    model: Qwen38TTNNTextModel, verify: Qwen38TTNNMTPLaneVerifyState, tokens_by_lane: Sequence[Sequence[int]]
) -> None:
    """Host writes of the inputs of a pass that commits nothing (a bootstrap): the token row and draft lanes, the PLE rows
    (both segments) and zero commit counts."""

    if verify.commit_counts is not None:
        _copy_host(
            model.mesh_device,
            torch.zeros(POSITION_INDEX_ROW_SHAPE, dtype=torch.uint32),
            ttnn.uint32,
            ttnn.ROW_MAJOR_LAYOUT,
            verify.commit_counts,
        )

    write_lane_tokens(model, verify, tokens_by_lane)
    write_lane_ple_rows(model, verify, tokens_by_lane)


def commit_lane_verify_host(
    model: Qwen38TTNNTextModel, verify: Qwen38TTNNMTPLaneVerifyState, committed: Sequence[int]
) -> None:
    """Host bookkeeping after a pass committed ``committed[u]`` rows per lane (``(a_u + 1) * active_u``): the
    checkpoint layer's per-lane n-gram context moves to ``pass_contexts[u][committed[u]]`` and the position mirror
    advances."""

    _validate_lane_verify_state(model, verify)
    _require_parent(verify, "commit_lane_verify_host")
    counts = [int(count) for count in committed]
    if len(counts) != verify.lanes or any(not 0 <= count <= verify.rows for count in counts):
        raise ValueError(f"lane commits need {verify.lanes} counts in [0, {verify.rows}], got {committed!r}")
    ple_state = verify.layers[PLE_CHECKPOINT_LAYER].ple
    ple_state.token_contexts = tuple(verify.pass_contexts[lane][count] for lane, count in enumerate(counts))
    ple_state.validate()
    verify.positions.advance_mirror(counts)


# --------------------------------------------------------------------------- admission: the 1-lane image into lane u


def _slice0(tensor, index: int):
    """Entry ``index`` of a pack stacked on dim 0, owned (a 1-layer pack's only entry is a clone, not the pack)."""

    end = list(_shape(tensor))
    start = [0, 0, 0, 0]
    start[0], end[0] = index, index + 1
    return slice_owned(tensor, start, end)


def _fill_lane(target_view, part, lane: int, *, label: str) -> None:
    try:
        result = ttnn.fill_cache(target_view, part, batch_idx=lane)
    except Exception as error:
        raise RuntimeError(
            f"{label}: fill_cache into lane {lane} failed (target {tensor_metadata(target_view)}, part "
            f"{tensor_metadata(part)}, allocated {part.is_allocated()}): {error}"
        ) from error
    if result is not None and _tensor_key(result) != _tensor_key(target_view):
        raise RuntimeError(f"{label} did not land in lane {lane}")


def _history_tile(rows: Sequence[Any], *, width: int, label: str):
    """Three ``[1,1,1,W]`` TILE rows into a ``[1,1,32,W]`` tile (rows 3..31 zero): the concat, then ``ttnn.pad`` inside
    the concat's own tile, which returns a view of it on this runtime (the ``sync_*_history`` forms).  Returns the tile
    and the owner to release after the tile was consumed (never the view)."""

    combined = ttnn.concat(list(rows), dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    _deallocate(*rows)
    if combined.layout != ttnn.TILE_LAYOUT:
        raise RuntimeError(f"{label} rows must be TILE (tilize the pack once), got {combined.layout}")
    padded = ttnn.pad(
        combined, [(0, 0), (0, 0), (0, CHUNK_ROWS - len(rows)), (0, 0)], 0.0, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    if _shape(padded) != (1, 1, CHUNK_ROWS, width):
        raise RuntimeError(f"{label} tile has shape {_shape(padded)}, expected [1,1,32,{width}]")
    return padded, combined


def load_lane_image(pager: Qwen38TTNNLanePager, slot: Qwen38LaneHostSlot) -> None:
    """The host slot's small families into the pager's device pack buffers (the KV slabs go per layer)."""

    for name, pack in pager.packs.items():
        ttnn.copy_host_to_device_tensor(slot.tensors[name][0], pack)


def import_gdn_lane(
    state, rows_state, pager: Qwen38TTNNLanePager, conv_tiles, index: int, *, phase: int, lane: int
) -> None:
    """Lane ``lane`` of a GDN layer from image ``index`` of the loaded packs: the recurrent state (``fill_cache`` at
    batch u through the pager's rows view) and the FIR history rows 0..2 <- the ring's three history slots at
    ``phase`` (``sync_rows_history_from_state`` landing in batch u).  ``conv_tiles`` is the conv pack tilized once
    (``[1, 4 * layers, 1, W]``: layer l's ring slot s at row 4l + s)."""

    part = _slice0(pager.packs["recurrent"], index)
    filled = ttnn.experimental.view(part, (1, 1, RECURRENT_ROWS, gdn_module.HEAD_DIM))
    lanes = state.batch_size
    _fill_lane(
        ttnn.experimental.view(state.recurrent, (lanes, 1, RECURRENT_ROWS, gdn_module.HEAD_DIM)),
        filled,
        lane,
        label=f"GDN layer image {index} recurrent",
    )
    _deallocate(part)
    width = _shape(rows_state.history)[3]
    kernel = gdn_module.CONV_KERNEL_SIZE
    rows = []
    for i in range(gdn_module.CONV_HISTORY_ROWS):
        row = kernel * index + (phase + 1 + i) % kernel
        rows.append(
            ttnn.slice(conv_tiles, (0, row, 0, 0), (1, row + 1, 1, width), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        )
    tile, owner = _history_tile(rows, width=width, label=f"GDN layer image {index} history")
    _fill_lane(
        ttnn.experimental.view(rows_state.history, (rows_state.lanes, 1, CHUNK_ROWS, width)),
        tile,
        lane,
        label=f"GDN layer image {index} history",
    )
    _deallocate(owner)


def write_kv_slab_lane(cache, staging, lane: int, allocated_context: int, *, label: str) -> None:
    """``staging`` (a lane's ``[1, 1, C, 2*HEAD_DIM]`` KV slab on device) into lane ``lane`` of the lane cache
    (``[1, 1, B*C + scratch, 2*HEAD_DIM]``) as ``update_padded_kv_cache`` writes of :func:`kv_scratch_rows` rows each
    at row ``u*C + start`` (the pager's re-admission write, chunked to the cache's block-cyclic invariant)."""

    chunk = kv_scratch_rows(allocated_context)
    for start in range(0, allocated_context, chunk):
        part = staging
        if chunk != allocated_context:
            part = ttnn.slice(
                staging, (0, 0, start, 0), (1, 1, start + chunk, KV_WIDTH), memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
        result = ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            cache, part, 0, 0, 1, lane * allocated_context + start, qsa_module.STAGING_AXIS
        )
        if result is not None and _tensor_key(result) != _tensor_key(cache):
            raise RuntimeError(f"{label}: KV slab rows {start}..{start + chunk} did not land in lane {lane}")
        if part is not staging:
            _deallocate(part)


def import_qsa_lane(
    state,
    verify_state,
    pager: Qwen38TTNNLanePager,
    slot: Qwen38LaneHostSlot,
    index: int,
    *,
    position: int,
    lane: int,
    allocated_context: int,
) -> None:
    """Lane ``lane`` of a QSA layer from image ``index``: the KV slab at row ``u*C`` (the pager's re-admission write
    through its staging), the compressed blocks (``fill_cache`` at batch u) and the raw history rows 0..2 <- ring slots
    ``(P - 3 .. P - 1) % 4`` (``sync_verify_raw_history_from_ring`` landing in batch u).  On shared pools
    (``state.pools_shared``) the KV and the compressed blocks are already in the pools (the chain prefilled into the
    blocks the lane's page-table row names): only the raw history lands."""

    if not getattr(state, "pools_shared", False):
        staging = pager.kv_stagings[index % KV_STAGINGS]
        ttnn.copy_host_to_device_tensor(slot.tensors["kv"][index], staging)
        write_kv_slab_lane(state.packed_kv_cache, staging, lane, allocated_context, label=f"QSA layer image {index}")
        part = _slice0(pager.packs["compressed"], index)
        _fill_lane(state.compressed_index_cache, part, lane, label=f"QSA layer image {index} compressed blocks")
        _deallocate(part)
    ring = _slice0(pager.packs["ring"], index)  # [1,1,32,128]: slot s at row s
    rows = []
    for back in range(qsa_module.RAW_HISTORY_ROWS, 0, -1):  # positions P - 3, P - 2, P - 1
        slot_row = (position - back) % qsa_module.COMPRESS_RATIO
        rows.append(
            ttnn.slice(
                ring,
                (0, 0, slot_row, 0),
                (1, 1, slot_row + 1, qsa_module.INDEX_HEAD_DIM),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        )
    _deallocate(ring)
    tile, owner = _history_tile(rows, width=qsa_module.INDEX_HEAD_DIM, label=f"QSA layer image {index} raw history")
    _fill_lane(
        ttnn.experimental.view(
            verify_state.raw_history, (verify_state.lanes, 1, CHUNK_ROWS, qsa_module.INDEX_HEAD_DIM)
        ),
        tile,
        lane,
        label=f"QSA layer image {index} raw history",
    )
    _deallocate(owner)


def import_ple_lane(lanes_state, pager: Qwen38TTNNLanePager, *, lane: int, context: tuple[int, int] | None) -> None:
    """Lane ``lane`` of the PLE lane rows state: the nine slots of the image into its history (``load_from_state``
    landing in batch u) and its n-gram context."""

    lanes = lanes_state.lanes
    history_view = ttnn.experimental.view(
        lanes_state.history, (lanes * CONV_STATE_LENGTH, 1, *tuple(_shape(lanes_state.history))[2:])
    )
    for slot_index in range(CONV_STATE_LENGTH):
        part = _slice0(pager.packs["ple"], slot_index)
        _fill_lane(history_view, part, lane * CONV_STATE_LENGTH + slot_index, label=f"PLE slot {slot_index}")
        _deallocate(part)
    contexts = list(lanes_state.token_contexts)
    contexts[lane] = None if context is None else tuple(int(value) for value in context)
    lanes_state.token_contexts = tuple(contexts)
    lanes_state.validate()


def lane_alignment_layout(alignment_generic, allocated_context: int, *, shared: bool) -> Qwen38LaneLayout:
    """The 1-lane layout of the alignment (MTP) layer's generic state for its pager.  ``shared`` (the lanes run on
    shared pools): no KV and no compressed cache (the pools hold them; the pager never moves them), the staging tile
    and the raw-key ring only, as ``model.generic_lane_layout(chain_state, exclude_kv=True, exclude_compressed=True)``
    does for the backbone."""

    return Qwen38LaneLayout(
        lanes=1,
        allocated_context=allocated_context,
        kv=() if shared else (alignment_generic.packed_kv_cache,),
        compressed=() if shared else (alignment_generic.compressed_index_cache,),
        staging=(alignment_generic.kv_staging,),
        ring=(alignment_generic.raw_key_ring,),
        recurrent=(),
        conv=(),
        ple=(),
    )


def import_lane_state(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNMTPLaneVerifyState,
    lane: int,
    *,
    position: int,
    ple_context: tuple[int, int] | None,
    gdn_phases: Sequence[int],
    backbone_slot: Qwen38LaneHostSlot,
    backbone_pager: Qwen38TTNNLanePager,
    alignment_slot: Qwen38LaneHostSlot,
    alignment_pager: Qwen38TTNNLanePager,
    rope_shift: int = 0,
    shared: bool | None = None,
) -> None:
    """Admit a prefilled sequence into lane ``lane`` from its 1-lane images: the pager's host slot of the generic
    state (``model.generic_lane_layout``) and of the alignment layer's generic state, evicted after the prompt's
    prefill at host-known ``position``; ``gdn_phases`` are the generic GDN states' ring phases at that moment (in
    GDN-layer order).  Device -> device through the pagers' pack buffers, every family landing in lane u alone; the
    phase-bound families are converted at P into the MTP-lane families (the B=1 seed forms of ``mtp_v2`` per lane).
    Then the lane's position, rotary shift (``rope_shift``: the prompt's ``mrope`` shift, 0 for text) and n-gram
    context.  Eager, never traced; the caller writes the lane's accept count (-1: the next commit keeps everything)
    and active flag, and warms every (lane) variant before the captures.

    ``shared`` (default: whether ``verify`` runs on shared pools): both pagers' layouts carry no KV and no compressed
    cache (``model.generic_lane_layout(chain.state, exclude_kv=True, exclude_compressed=True)`` and
    :func:`lane_alignment_layout` ``(..., shared=True)``), the slots hold none and the import lands only the raw
    history of each QSA layer.  The caller writes the lane's row of the page table (:func:`write_lane_page_table`,
    the blocks the chain prefilled) before the next pass."""

    _validate_lane_verify_state(model, verify)
    _require_parent(verify, "import_lane_state")
    if shared is None:
        shared = lane_verify_paged(verify)
    if shared != lane_verify_paged(verify):
        raise ValueError(f"shared={shared} does not match the lane verify state (paged: {lane_verify_paged(verify)})")
    if shared:
        for name, pager in (("backbone", backbone_pager), ("alignment", alignment_pager)):
            layout = pager.layout
            if layout.kv or layout.compressed:
                raise ValueError(f"the {name} pager layout must drop the KV and compressed caches on shared pools")
    if isinstance(lane, bool) or type(lane) is not int or not 0 <= lane < verify.lanes:
        raise ValueError(f"lane must be an int in [0, {verify.lanes}), got {lane!r}")
    if isinstance(position, bool) or type(position) is not int or position < 0:
        raise ValueError(f"position must be a non-negative int, got {position!r}")
    require_rope_shift(rope_shift, position)
    gdn_layers = [layer for layer in model.layers if isinstance(layer.attention, Qwen38TTNNGDN)]
    if len(gdn_phases) != len(gdn_layers):
        raise ValueError(f"gdn_phases needs one ring phase per GDN layer ({len(gdn_layers)}), got {len(gdn_phases)}")
    context = model.allocated_context
    load_lane_image(backbone_pager, backbone_slot)
    conv_tiles = ttnn.to_layout(backbone_pager.packs["conv"], ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    gdn_index = qsa_index = 0
    for layer, layer_state in zip(model.layers, verify.layers):
        if isinstance(layer.attention, Qwen38TTNNGDN):
            import_gdn_lane(
                layer_state.attention_state,
                layer_state.attention_rows,
                backbone_pager,
                conv_tiles,
                gdn_index,
                phase=int(gdn_phases[gdn_index]),
                lane=lane,
            )
            gdn_index += 1
        else:
            import_qsa_lane(
                layer_state.attention_state,
                layer_state.attention_rows,
                backbone_pager,
                backbone_slot,
                qsa_index,
                position=position,
                lane=lane,
                allocated_context=context,
            )
            qsa_index += 1
        if layer_state.ple is not None:
            import_ple_lane(layer_state.ple, backbone_pager, lane=lane, context=ple_context)
    _deallocate(conv_tiles)
    load_lane_image(alignment_pager, alignment_slot)
    alignment = verify.alignment
    import_qsa_lane(
        alignment.layer_state.attention_state,
        alignment.layer_state.attention_rows,
        alignment_pager,
        alignment_slot,
        0,
        position=position,
        lane=lane,
        allocated_context=context,
    )
    verify.positions.write_lane(lane, position, rope_shift)
    verify.pass_contexts[lane] = (ple_context,) * (verify.rows + 1)


# --------------------------------------------------------------------------- the body


def _row_form_rows(state) -> int | None:
    """The B*R rows of a lane body when the GR's row forms serve them (the tile's upper faces), else None."""

    rows = state.lanes * state.rows
    return rows if rows <= CHUNK_ROWS // 2 else None


def _qsa_rows_fused(layers, lane_verify) -> bool:
    return all(
        layer.attention.lane_rows_fused(layer_state.attention_state, lane_verify)
        for layer, layer_state in layers
        if not isinstance(layer.attention, Qwen38TTNNGDN)
    )


def _ids_fused(verify, layers, lane_verify) -> bool:
    """Whether the pass's integer steps (rows, accept counts, positions, assembly) run as ``fused.lane_ids`` programs: a
    counted state whose QSA layers need no derived inputs."""

    return (
        _counted(verify) and fused.lane_ids.serves(verify.lanes, verify.rows) and _qsa_rows_fused(layers, lane_verify)
    )


def _lane_qsa_inputs(layers, lanes: int, position_row, active_row, lane_verify, derive: Callable[[], Any]):
    """The QSA inputs of a lane body over ``layers`` ((layer, layer state) pairs): the position and active rows alone when
    every QSA layer runs the fused lane programs, which derive the rest themselves; else ``derive()``."""

    if _qsa_rows_fused(layers, lane_verify):
        return qsa_module.Qwen38TTNNQSALaneVerifyInputs.rows_only(lanes, position_row, active_row)
    return derive()


@dataclass
class _LaneSpanCarry:
    """The next layer's attention input as the boundary program of the MoE half before it left it."""

    residual: Any  # the residual rows, updated in place from here on
    residual_owner: Any  # the tensor that owns their buffer
    injection: Any  # that attention half's coefficient rows
    projected: Any = None  # its landed input projection
    ahead: Any = None  # ``fused.lanes_ahead.Ahead``: more of its inputs


@dataclass
class _LaneSpanEnd:
    """The rows after a last layer whose MoE half ended in the final mixer's read."""

    residual: Any
    residual_owner: Any
    hidden_rows: Any  # the final mixer's output [1, 1, 32, 640], or None with
    maxima: Any = None  # every row's largest logit on each device (``fused.lanes_head``)


def _lanes_span(model, lanes: int, rows: int, mtp_layer, final_mixer) -> Any:
    """``fused.gr_span``'s resources when the pass runs its layer boundaries on it (:func:`_forward_layer_lanes_spanned`):
    the program, the lanes' GDN solve and their collectives serve ``lanes`` x ``rows`` rows and every read has its weights
    in that program's layout; else None."""

    mesh, total = model.mesh_device, lanes * rows
    reads = [gr.weights.span for layer in (*model.layers, mtp_layer) for gr in (layer.attention_gr, layer.mlp_gr)]
    if (
        any(weights is None for weights in reads)
        or model.final_mixer.span_read is None
        or final_mixer.span_read is None
        or not fused.gr_span.serves(mesh, total)
        or not fused.gdn_rows_solve.serves_lanes(mesh, lanes, rows)
        or not fused.lane_ccl.prepared(mesh)
    ):
        return None
    span = fused.gr_span.resources(mesh, total)
    span.reserve_preload(fused.split_routed.ROUTER_RUN_BYTES)
    fused.expert_rows.Prediction.prepare(mesh, fused.gdn_rows_solve.lane_resources(mesh, lanes).idle)
    return span


def _lane_span(span, partial, gr_state, gr, *, keep_injection=False, **output) -> tuple[Any, Any]:
    """The boundary program from a finished half's local partial to the next read ``gr``; the residual of ``gr_state`` is
    updated in place, its injection consumed (unless ``keep_injection``). Returns ``(hidden, injection)``."""

    weights = gr.weights
    result = fused.gr_span.gr_span(
        span,
        partial,
        gr_state.residual,
        gr_state.injection,
        weights.span,
        weights.norm_scale_rows,
        epsilon=weights.epsilon,
        **output,
    )
    if not keep_injection:
        _deallocate(gr_state.injection)
    return result


def _lane_projection(layer):
    """The weight of ``layer``'s attention input projection."""

    weights = layer.attention.weights
    return weights.qkvzab if isinstance(layer.attention, Qwen38TTNNGDN) else weights.projections


def _lane_span_into(span, verify, layer, layer_state, partial, gr_state, residual_owner, held=None) -> _LaneSpanCarry:
    """The boundary program into ``layer``'s attention half, with its input projection and reads ahead. ``partial`` None:
    the residual of ``gr_state`` is whole already (its injection is unused). ``held``: the projection's
    ``fused.gdn_in.WeightAhead`` (consumed)."""

    whole = partial is None
    if whole:
        partial, injection = span.nothing
        gr_state = Qwen38TTNNGatedResidualState(residual=gr_state.residual, injection=injection)
    carry = _LaneSpanCarry(gr_state.residual, residual_owner, None)
    solve = None
    with contextlib.nullcontext() if held is None else held.above():
        consumer, carry.projected = fused.gdn_in.lanes_consumer(_lane_projection(layer), span.rows, held)
        if isinstance(layer.attention, Qwen38TTNNGDN):
            rows_state = layer_state.attention_rows
            solve = rows_state.lane_buffers, layer_state.attention_state.recurrent, rows_state.history
        prediction = layer_state.moe.lanes_prediction(span)
        if prediction is not None or solve is not None:
            busy = set(consumer.cores)
            free = [c for c in span.beside if c not in busy]
            res = fused.gdn_rows_solve.lane_resources(span.mesh, verify.lanes)
            carry.ahead = fused.lanes_ahead.Ahead(free, res, prediction, solve)
            consumer = carry.ahead.extend(consumer)
    _, carry.injection = _lane_span(
        span, partial, gr_state, layer.attention_gr, consumer=consumer, keep_injection=whole, held=held
    )
    if held is not None:
        ttnn.deallocate(held.region)
    return carry


def _forward_layer_lanes_spanned(
    layer: Qwen38TTNNDecoderLayer,
    residual,
    layer_state: Qwen38TTNNMTPLaneLayerState,
    verify: Qwen38TTNNMTPLaneVerifyState,
    *,
    prepared_ple_rows,
    rope_rows,
    qsa_inputs,
    following=None,
    final_mixer=None,
    head=None,
):
    """:func:`_forward_layer_verify_lanes` with each half's reduce-scatter, GR write, next GR read and gather as one
    program (``mtp_v2._forward_layer_verify_spanned`` for the lanes). ``residual``: the residual rows (consumed) or the
    layer before's :class:`_LaneSpanCarry`. A draft step runs its row per lane as the first of the program's rows; the others
    hold no valid values. ``following``: the next layer and its state, when this one's MoE half ends in the boundary
    into its attention half (then a carry is returned); ``final_mixer``: it ends in that mixer's read (then a
    :class:`_LaneSpanEnd`), with ``head`` = (the LM head, its rows) beside it; neither: the residual rows are returned.
    """

    span, rows = verify.span, verify.lanes * verify.rows
    attention, l1, model_mesh = layer.attention, ttnn.L1_MEMORY_CONFIG, span.mesh
    if isinstance(residual, _LaneSpanCarry):
        if layer.ple is not None or prepared_ple_rows is not None:
            raise RuntimeError("the PLE injection reads the residual rows in front of the attention half")
        carry, residual_owner = residual, residual.residual_owner
    else:
        residual, residual_owner = _inject_lane_ple(layer, residual, layer_state, rows, prepared_ple_rows, None)
        whole = Qwen38TTNNGatedResidualState(residual=residual, injection=None)
        carry = _lane_span_into(span, verify, layer, layer_state, None, whole, residual_owner)
    gr_state = Qwen38TTNNGatedResidualState(residual=carry.residual, injection=carry.injection)
    moe = layer_state.moe
    ends = following is not None or final_mixer is not None  # the MoE half's rows go to a boundary program: packed
    ahead = carry.ahead
    prediction = None if ahead is None else ahead.prediction
    if isinstance(attention, Qwen38TTNNGDN):
        attention.forward_rows_lanes_partial(
            layer_state.attention_state,
            layer_state.attention_rows,
            span.packed,
            hidden_rows=None,
            projected=carry.projected,
            prediction=prediction,
            held=None if ahead is None else ahead.items,
        )
        partial = span.packed
    else:
        solve = fused.gdn_rows_solve.lane_resources(model_mesh, verify.lanes)
        partial = attention.forward_verify_lanes(
            None,
            layer_state.attention_state,
            layer_state.attention_rows,
            cos=rope_rows.cos,
            sin=rope_rows.sin,
            block_start_cos=rope_rows.block_start_cos,
            block_start_sin=rope_rows.block_start_sin,
            inputs=qsa_inputs,
            constants=verify.qsa_chunk_constants,
            lane_constants=verify.qsa_lane_constants,
            lane_verify=verify.qsa_lane_verify_constants,
            projected=carry.projected,
            project=(solve, span.packed, prediction),
        )
    if ahead is not None:
        ahead.deallocate()

    held = None
    with layer.expert_streamer.layer(layer.layer_index, namespace=layer.namespace.value) as packed_experts:
        preload = moe.lanes_preload(span, *packed_experts)
        into = dict(out_memory_config=l1, out_rows=rows) if preload is None else dict(preload=preload)
        full_hidden, injection = _lane_span(span, partial, gr_state, layer.mlp_gr, **into)
        gr_state = Qwen38TTNNGatedResidualState(residual=gr_state.residual, injection=injection)
        if preload is not None:
            if following is not None:
                held = fused.gdn_in.WeightAhead.allocate(
                    _lane_projection(following[0]), span, following[0].attention_gr.weights.span
                )
            moe_partial = moe.forward_lanes_staged(span, *packed_experts, preload.loading, held, tile_output=not ends)
            partial = span.packed
        elif moe.lanes_partial:
            moe_partial, partial = moe.forward_lanes_partial(full_hidden, *packed_experts, span.packed), span.packed
        else:  # the draft's rows: few enough for the verify rows' program, whose packed rows are not the span's
            moe_partial = partial = moe.forward_rows_partial(full_hidden, *packed_experts)
    if following is not None:
        carry = _lane_span_into(span, verify, *following, partial, gr_state, residual_owner, held)
        _deallocate(moe_partial)
        return carry
    if final_mixer is not None and head is not None:
        lm_head, head_rows = head
        consumer, maxima = fused.lanes_head.consumer(span, lm_head.weights.lm_head_blocked, head_rows)
        _, injection = _lane_span(span, partial, gr_state, final_mixer.span_read, consumer=consumer)
        _deallocate(moe_partial, injection)
        return _LaneSpanEnd(gr_state.residual, residual_owner, None, maxima)
    if final_mixer is not None:
        hidden, injection = _lane_span(
            span, partial, gr_state, final_mixer.span_read, out_memory_config=l1, out_rows=CHUNK_ROWS, gathered=False
        )
        _deallocate(moe_partial, injection)  # the final mixer writes nothing back
        return _LaneSpanEnd(gr_state.residual, residual_owner, hidden)
    block = fused.lane_ccl.reduce_scatter(moe_partial, rows, out_rows=CHUNK_ROWS)
    residual = layer.mlp_gr.write_rows(block, gr_state, valid_rows=rows)
    _deallocate(moe_partial, block, residual_owner, gr_state.injection)
    return residual


def _lane_layer_forward(layer, residual, layer_state, verify, *, selectors, **inputs):
    """One layer of the pass in the form the state was allocated for; ``following`` and ``final_mixer`` reach the spanned
    form only."""

    if getattr(verify, "span", None) is not None:
        return _forward_layer_lanes_spanned(layer, residual, layer_state, verify, **inputs)
    for boundary in ("following", "final_mixer", "head"):
        inputs.pop(boundary, None)
    return _forward_layer_verify_lanes(layer, residual, layer_state, verify, selectors=selectors, **inputs)


def _lane_head(model, verify, rows: int) -> Any:
    """``head`` of :func:`_forward_layer_lanes_spanned` for the first ``rows`` rows, None where the LM head runs by itself."""

    span, lm_head = getattr(verify, "span", None), model.model_io.lm_head
    if span is None or not fused.lanes_head.serves(span, lm_head.weights.lm_head_blocked, rows):
        return None
    return lm_head, rows


def _lane_final_ids(
    model, output, final_mixer, valid_rows, rows: int, sentinel_tail, observer=None
) -> tuple[Any, Any, Any]:
    """``(residual rows, the tensor that owns their buffer, the row of the first rows' greedy ids)`` of a last layer's
    output. ``observer`` sees the final mixer's rows."""

    if getattr(output, "maxima", None) is not None:
        return output.residual, output.residual_owner, model.model_io.lm_head.global_rows(output.maxima, rows)
    residual, owner, hidden = _lane_final_rows(output, final_mixer, valid_rows)
    if observer is not None:
        observer(hidden)
    ids = _resolve_rows(model, hidden, rows=rows, sentinel_tail=sentinel_tail)
    _deallocate(hidden)
    return residual, owner, ids


def _lane_final_rows(output, final_mixer, valid_rows) -> tuple[Any, Any, Any]:
    """``(residual rows, the tensor that owns their buffer, final mixer output rows)`` of a last layer's output."""

    if isinstance(output, _LaneSpanEnd):
        return output.residual, output.residual_owner, output.hidden_rows
    return output, output, final_mixer.rows(output, flat_views=True, valid_rows=valid_rows)


def _inject_lane_ple(layer, residual, layer_state, rows: int, prepared_ple_rows, selectors) -> tuple[Any, Any]:
    """The PLE layer's injection into the residual rows (any other layer: the rows as they are); returns the rows and the
    tensor that owns their buffer."""

    if layer.ple is None:
        if prepared_ple_rows is not None:
            raise ValueError("prepared PLE rows were supplied outside checkpoint layer 1")
        return residual, residual
    if prepared_ple_rows is None:
        raise ValueError("the PLE layer's lane verify pass needs its prepared persistent PLE rows")
    if selectors is not None:
        layer.ple.commit_rows_lanes(layer_state.ple, selectors)
    dram = ttnn.DRAM_MEMORY_CONFIG
    head = ttnn.slice(residual, (0, 0, 0, 0), (1, RESIDUAL_BRANCHES, rows, LOCAL_HIDDEN_SIZE), memory_config=dram)
    head.update_tensor_topology(residual.tensor_topology())
    injected = layer.ple.inject_rows_lanes(head, prepared_ple_rows, layer_state.ple)  # consumes head
    _deallocate(residual)
    return _pad_rows(injected, rows, label="PLE-injected lane verify rows"), injected


def _lane_rope(model, positions, *, lanes: int, rows: int, step: int = 0) -> tuple[Any, Any]:
    """The lanes' positions moved on by ``step`` (a new row) and the RoPE inputs of their rows and pooled blocks there."""

    table = model.rope_table
    moved, *looked_up = fused.lane_ids.rope(
        positions.row, positions.shift_row, table.cos_table, table.sin_table, lanes=lanes, rows=rows, step=step
    )
    return moved, Qwen38TTNNRoPEInputs(None, *looked_up)


def _embed_lane_ids(model, ids, rows: int, copies: int = 1):
    """The hidden-sharded embedding tile row (``copies`` of it on dim 1) of the first ``rows`` ids of an fp32 id row (ROW_MAJOR or TILE) from the
    column-sharded decode table, or None where that table is absent or the ids' programs do not serve the row count."""

    table = getattr(model.model_io.embedding, "decode_columns", None)
    if table is None or rows > CHUNK_ROWS // 2:
        return None
    return fused.lane_ids.embed(ids, table, rows=rows, copies=copies)


def _forward_layer_verify_lanes(
    layer: Qwen38TTNNDecoderLayer,
    residual,
    layer_state: Qwen38TTNNMTPLaneLayerState,
    verify: Qwen38TTNNMTPLaneVerifyState,
    *,
    prepared_ple_rows: Qwen38TTNNPLERowsPreparedInput | None,
    rope_rows,
    qsa_inputs: qsa_module.Qwen38TTNNQSALaneVerifyInputs,
    selectors: gdn_module.Qwen38TTNNRowsSelectorsLanes | None,
):
    """One layer of the lane verify on the lane-major 32-row tile (``mtp_v2._forward_layer_verify`` with the lane
    forms); the input rows are consumed.  Commit first (with ``selectors``: every lane's previous pass out of its own
    persistent buffers), then the new rows: the PLE lane rows on the ``B*R`` real rows, the GDN lane rows or the QSA
    lane verify, the MoE on its admitted row count; both slices come back to the tile through the in-place pad."""

    rows = verify.lanes * verify.rows
    if _shape(residual) != RESIDUAL_ROWS_SHAPE or residual.dtype != ttnn.bfloat16:
        raise RuntimeError(
            f"lane verify residual rows must be BF16 {RESIDUAL_ROWS_SHAPE}, got {tensor_metadata(residual)}"
        )
    residual, residual_owner = _inject_lane_ple(layer, residual, layer_state, rows, prepared_ple_rows, selectors)

    gr_rows = _row_form_rows(verify)
    attention_input, attention_gr_state = layer.attention_gr.read_rows(residual, flat_views=True, valid_rows=gr_rows)
    if isinstance(layer.attention, Qwen38TTNNGDN):
        if selectors is not None:
            layer.attention.commit_rows_lanes(layer_state.attention_state, layer_state.attention_rows, selectors)
        result = layer.attention.forward_rows_lanes(
            attention_input, layer_state.attention_state, layer_state.attention_rows
        )
        _deallocate(result.final_state)
        attention_hidden = result.hidden_rows
    else:
        if selectors is not None:
            layer.attention.commit_verify_lanes(layer_state.attention_rows, selectors)
        attention_hidden = layer.attention.forward_verify_lanes(
            attention_input,
            layer_state.attention_state,
            layer_state.attention_rows,
            cos=rope_rows.cos,
            sin=rope_rows.sin,
            block_start_cos=rope_rows.block_start_cos,
            block_start_sin=rope_rows.block_start_sin,
            inputs=qsa_inputs,
            constants=verify.qsa_chunk_constants,
            lane_constants=verify.qsa_lane_constants,
            lane_verify=verify.qsa_lane_verify_constants,
        )
    _deallocate(attention_input)
    if _shape(attention_hidden) != BLOCK_ROWS_SHAPE:
        raise RuntimeError(
            f"lane verify attention output has shape {_shape(attention_hidden)}, expected {BLOCK_ROWS_SHAPE}"
        )
    residual = layer.attention_gr.write_rows(attention_hidden, attention_gr_state, valid_rows=gr_rows)
    _deallocate(attention_hidden, residual_owner, attention_gr_state.injection)

    mlp_input, mlp_gr_state = layer.mlp_gr.read_rows(residual, flat_views=True, valid_rows=gr_rows)
    # the lane collectives read the MoE rows from the tile and write them back into one: no slice and no pad
    tile_io = gr_rows is not None and layer_state.moe_input is not None and layer_state.moe.tile_io
    if layer_state.moe_input is None or tile_io:
        moe_input = mlp_input
    else:
        moe_rows = layer_state.moe.rows
        landed = ttnn.slice(
            mlp_input, (0, 0, 0, 0), (1, 1, moe_rows, LOCAL_HIDDEN_SIZE), output_tensor=layer_state.moe_input
        )
        if landed is not None and _tensor_key(landed) != _tensor_key(layer_state.moe_input):
            raise RuntimeError("lane verify MoE input slice did not land in its persistent buffer")
        moe_input = layer_state.moe_input
        moe_input.update_tensor_topology(mlp_input.tensor_topology())
    with layer.expert_streamer.layer(layer.layer_index, namespace=layer.namespace.value) as packed_experts:
        if not isinstance(packed_experts, tuple) or len(packed_experts) != 2:
            raise RuntimeError("BF4 streamer must yield exactly (packed_w0_w1, packed_w2)")
        mlp_result = layer_state.moe.forward(moe_input, packed_experts[0], packed_experts[1], tile_io=tile_io)
    _deallocate(mlp_input)
    moe_hidden = mlp_result.hidden_sharded
    if layer_state.moe_input is not None and not tile_io:
        moe_hidden = _pad_rows(moe_hidden, layer_state.moe.rows, label="lane verify MoE output rows")
    if _shape(moe_hidden) != BLOCK_ROWS_SHAPE:
        raise RuntimeError(f"lane verify MoE output has shape {_shape(moe_hidden)}, expected {BLOCK_ROWS_SHAPE}")
    residual = layer.mlp_gr.write_rows(moe_hidden, mlp_gr_state, valid_rows=gr_rows)
    _deallocate(mlp_result.hidden_sharded, mlp_gr_state.residual, mlp_gr_state.injection)
    if _shape(residual) != RESIDUAL_ROWS_SHAPE:
        raise RuntimeError(f"lane verify layer output has shape {_shape(residual)}, expected {RESIDUAL_ROWS_SHAPE}")
    return residual


def accept_rows_lanes(argmax_row, draft_lanes, k_eff_mask_row, constants: Qwen38TTNNMTPLaneConstants):
    """The per-lane accept counts from the 32 argmaxes and the draft lanes, exact integers (``mtp_v2.accept_rows``
    per lane): the match flags (the pad columns' flags are 1: sentinel == sentinel) times the per-lane draft mask,
    the running counts per lane through the block-diagonal prefix matmul, the prefix flags (0 on the pad columns by
    their count 64), summed per lane by the block sum whose pad columns are zero.  Returns the FP32 ROW_MAJOR
    ``[1,1,1,B]`` row; no id enters an FPU."""

    for name, row in (
        ("verify argmax row", argmax_row),
        ("draft lanes", draft_lanes),
        ("k_eff mask row", k_eff_mask_row),
    ):
        if _shape(row) != TOKEN_ROW_SHAPE or row.dtype != ttnn.float32 or row.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(f"{name} must be FP32 ROW_MAJOR {TOKEN_ROW_SHAPE}, got {tensor_metadata(row)}")
    dram = ttnn.DRAM_MEMORY_CONFIG
    flags = ttnn.eq(argmax_row, draft_lanes, dtype=ttnn.float32, memory_config=dram)
    masked = ttnn.multiply(flags, k_eff_mask_row, memory_config=dram)
    flags_tile = ttnn.to_layout(masked, ttnn.TILE_LAYOUT, memory_config=dram)
    _deallocate(flags, masked)
    running = ttnn.matmul(
        flags_tile, constants.prefix_upper_block, memory_config=dram, compute_kernel_config=constants.compute_config
    )
    _deallocate(flags_tile)
    prefix = ttnn.eq(running, constants.draft_plus_one_row, dtype=ttnn.float32, memory_config=dram)
    _deallocate(running)
    accepted_tile = ttnn.matmul(
        prefix, constants.block_sum, memory_config=dram, compute_kernel_config=constants.compute_config
    )
    _deallocate(prefix)
    if _shape(accepted_tile) != (1, 1, 1, constants.lanes) or accepted_tile.dtype != ttnn.float32:
        raise RuntimeError(
            f"lane accept counts must be FP32 [1,1,1,{constants.lanes}], got {tensor_metadata(accepted_tile)}"
        )
    accepted_row = ttnn.to_layout(accepted_tile, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
    _deallocate(accepted_tile)
    return accepted_row


def _lane_gather_index(verify: Qwen38TTNNMTPLaneVerifyState):
    """``u*R + a_u`` per lane as a UINT32 ROW_MAJOR ``[1,1,1,B]`` row from the persistent accept row (small exact
    fp32 integers; the typecast and the add move no id through an FPU)."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    counts = ttnn.slice(verify.accepted_row, (0, 0, 0, 0), (1, 1, 1, verify.lanes), memory_config=dram)
    counts_u32 = ttnn.typecast(counts, ttnn.uint32, memory_config=dram)
    index = ttnn.add(counts_u32, verify.constants.lane_base_row, memory_config=dram)
    _deallocate(counts, counts_u32)
    return index


def _select_lane_residual_rows(verify: Qwen38TTNNMTPLaneVerifyState, residual) -> None:
    """``alignment.residual[:, :, u] <- residual[:, :, u*R + a_u]`` for every lane, as one equal-batch matmul by the
    per-lane one-hot select ``[1,1,B,32]`` whose rows are copied into the persistent buffer. Exact: every output
    element is one bf16 value times 1.0 plus exact zeros under the fp32-accumulating HiFi4 config."""

    constants = verify.constants
    dram = ttnn.DRAM_MEMORY_CONFIG
    matched = ttnn.gather(verify.accepted_row, 3, verify.qsa_lane_verify_constants.lane_of_row, memory_config=dram)
    matched_tile = ttnn.to_layout(matched, ttnn.TILE_LAYOUT, memory_config=dram)
    onehot_row = ttnn.eq(constants.draft_match_row, matched_tile, dtype=ttnn.bfloat16, memory_config=dram)
    _deallocate(matched, matched_tile)
    select = ttnn.multiply(constants.block_sum_t, onehot_row, memory_config=dram)
    _deallocate(onehot_row)
    select_branches = ttnn.repeat_interleave(select, repeats=RESIDUAL_BRANCHES, dim=1, memory_config=dram)
    _deallocate(select)
    if _shape(select_branches) != (1, RESIDUAL_BRANCHES, verify.lanes, CHUNK_ROWS):
        raise RuntimeError(
            f"lane residual select has shape {_shape(select_branches)}, expected [1,4,{verify.lanes},32]"
        )
    # The matmul's own output, then the copy into the persistent rows: at M = B rows the matmul's
    # ``optional_output_tensor`` can come back under another tensor id.
    selected = ttnn.matmul(
        select_branches, residual, memory_config=dram, compute_kernel_config=constants.compute_config
    )
    target = verify.alignment.residual
    if _shape(selected) != _shape(target):
        raise RuntimeError(f"selected lane residual rows have shape {_shape(selected)}, expected {_shape(target)}")
    landed = ttnn.copy(selected, target)
    if landed is not None and _tensor_key(landed) != _tensor_key(target):
        raise RuntimeError("selected lane residual rows did not land in their persistent buffer")
    _deallocate(select_branches, selected)


def _alignment_argmax_lanes(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNMTPLaneVerifyState,
    roots,
    argmax_row,
    *,
    rope_rows,
    qsa_inputs,
    selectors,
):
    """The alignment layer over the lanes' rows (row ``u*R + j``: lane u's root at ``P_u + j`` and the token predicted there):
    the row of its argmaxes and its residual."""

    alignment, total = verify.alignment, verify.lanes * verify.rows
    dram = ttnn.DRAM_MEMORY_CONFIG
    embedding_rows = _embed_lane_ids(model, argmax_row, total)
    if embedding_rows is None:
        shifted_tile = ttnn.to_layout(argmax_row, ttnn.TILE_LAYOUT, memory_config=dram)
        embedding_rows = model.model_io.embedding.embed_device_token_rows(shifted_tile)
        _deallocate(shifted_tile)
    mixed = alignment.input_mixer.rows(embedding_rows, roots, valid_rows=total, lanes=True)
    _deallocate(embedding_rows)
    output = _lane_layer_forward(
        alignment.layer,
        mixed,
        alignment.layer_state,
        verify,
        prepared_ple_rows=None,
        rope_rows=rope_rows,
        qsa_inputs=qsa_inputs,
        selectors=selectors,
        final_mixer=alignment.final_mixer,
        head=_lane_head(model, verify, total),
    )
    residual, _, lanes_row = _lane_final_ids(
        model, output, alignment.final_mixer, _row_form_rows(verify), total, verify.constants.sentinel_tail
    )
    return lanes_row, residual


def _accept_and_align_fused(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNMTPLaneVerifyState,
    roots,
    argmax_row,
    *,
    rope_rows,
    qsa_inputs,
    selectors,
):
    """The rest of a verify pass from the backbone's argmaxes, its integer steps on ``fused.lane_ids``: the accept counts
    (landed), the alignment rows, the first drafts, the alignment residual, the position advance.  Returns the readback
    row; the same values in the same tensors as the op chain of :func:`forward_verify_lanes`."""

    lanes, rows, alignment = verify.lanes, verify.rows, verify.alignment
    accepts = fused.lane_ids.accept(
        argmax_row,
        verify.draft_lanes,
        verify.k_eff_mask_row,
        verify.accepted_row,
        verify.accepted_lanes,
        lanes=lanes,
        rows=rows,
    )
    alignment_row, residual = _alignment_argmax_lanes(
        model, verify, roots, argmax_row, rope_rows=rope_rows, qsa_inputs=qsa_inputs, selectors=selectors
    )
    readback = fused.lane_ids.tail(
        accepts,
        argmax_row,
        alignment_row,
        residual,
        verify.active_row,
        verify.positions.row,
        alignment.residual,
        lanes=lanes,
        rows=rows,
    )
    _deallocate(accepts, alignment_row, residual)
    return readback


def _forward_alignment_lanes(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNMTPLaneVerifyState,
    roots,
    argmax_row,
    gather_index,
    *,
    rope_rows,
    qsa_inputs,
    selectors,
):
    """The alignment rows of every lane at ``P_u .. P_u + k`` (``mtp_v2._forward_alignment`` on the lane tile): row
    ``u*R + j`` takes lane u's root at ``P_u + j`` and the target's own prediction there (``argmax_{u*R + j}``)
    through the MTP layer's lane state; returns ``d_1'`` per lane (the alignment argmax at row ``u*R + a_u``, a
    32-bit gather) with the whole alignment argmax row, and lands row ``u*R + a_u`` of the alignment residuals per
    lane in ``alignment.residual``.  The pad rows carry the sentinel token and never reach a cache."""

    lanes_row, residual = _alignment_argmax_lanes(
        model, verify, roots, argmax_row, rope_rows=rope_rows, qsa_inputs=qsa_inputs, selectors=selectors
    )
    dram = ttnn.DRAM_MEMORY_CONFIG
    first_draft = ttnn.gather(lanes_row, 3, gather_index, memory_config=dram)
    _select_lane_residual_rows(verify, residual)
    _deallocate(residual)
    return first_draft, lanes_row


def _land_accept_rows(verify: Qwen38TTNNMTPLaneVerifyState, accepted_row) -> None:
    """The device accept counts into the two persistent forms the commit selects, the gather index and the position
    advance read: the ``[1,1,1,32]`` ROW_MAJOR row (pad lanes keep -1) and the ``[1,B,1,1]`` TILE counts."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    tail = ttnn.slice(verify.accepted_row, (0, 0, 0, verify.lanes), (1, 1, 1, CHUNK_ROWS), memory_config=dram)
    padded = ttnn.concat([accepted_row, tail], dim=3, memory_config=dram)
    landed = ttnn.copy(padded, verify.accepted_row)
    if landed is not None and _tensor_key(landed) != _tensor_key(verify.accepted_row):
        raise RuntimeError("lane accept row did not land in its persistent buffer")
    column = ttnn.reshape(accepted_row, (1, verify.lanes, 1, 1))
    column_tile = ttnn.to_layout(column, ttnn.TILE_LAYOUT, memory_config=dram)
    landed = ttnn.copy(column_tile, verify.accepted_lanes)
    if landed is not None and _tensor_key(landed) != _tensor_key(verify.accepted_lanes):
        raise RuntimeError("lane accept counts did not land in their persistent buffer")
    _deallocate(tail, padded, column, column_tile)


def _advance_lane_positions(verify: Qwen38TTNNMTPLaneVerifyState) -> None:
    """``P_u <- P_u + (a_u + 1) * active_u``: exact UINT32 arithmetic into the resident row (the pad lanes' -1
    counts give 0)."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    row = verify.positions.row
    plus_one = ttnn.add(verify.accepted_row, 1.0, memory_config=dram)
    increments = ttnn.typecast(plus_one, ttnn.uint32, memory_config=dram)
    active_increments = ttnn.multiply(increments, verify.active_row, memory_config=dram)
    key = _tensor_key(row)
    advanced = ttnn.add(row, active_increments, memory_config=dram)
    copied = ttnn.copy(advanced, row)
    if _tensor_key(row) != key or (copied is not None and _tensor_key(copied) != key):
        raise RuntimeError("lane verify position advance did not write the resident row in place")
    _deallocate(plus_one, increments, active_increments, advanced)


def forward_verify_lanes(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNMTPLaneVerifyState,
    *,
    catch_up: bool,
    land_accept: bool = False,
    before_ple: Callable[[], Any] | None = None,
    observer: Callable[[str], Any] | None = None,
    hidden_observer: Callable[[Any], Any] | None = None,
) -> Qwen38TTNNVerifyOutput:
    """One lane verify pass at the lanes' positions: fixed op sequence, fixed shapes, no host ints, no host I/O.

    ``catch_up=True`` first commits every lane's previous pass (``c_u = (a_u + 1) * commit_u`` rows); the first pass
    after a seed uses ``catch_up=False``. With ``land_accept`` the computed accept counts replace the per-lane accept
    rows. ``P_u <- P_u + (a_u + 1) * active_u`` is the body's last op; any failure poisons the model owner.
    ``before_ple`` runs ahead of the first op that reads the PLE rows (the split of the capture).
    ``observer`` / ``hidden_observer`` are eager diagnostics only.
    """

    _validate_lane_verify_state(model, verify)
    if not isinstance(catch_up, bool) or not isinstance(land_accept, bool):
        raise TypeError("catch_up and land_accept must be bools")
    if model.poisoned:
        raise RuntimeError("the text model is poisoned")
    dram = ttnn.DRAM_MEMORY_CONFIG
    lane_verify = verify.qsa_lane_verify_constants
    positions = verify.positions
    processed_layers = 0

    def stage(name: str) -> None:
        if observer is not None:
            observer(f"verify_lanes:{name}")

    try:
        selectors = (
            gdn_module.build_rows_selectors_lanes(verify.accepted_lanes, verify.commit_lanes, verify.gdn_lane_constants)
            if catch_up
            else None
        )
        if catch_up:
            _write_commit_counts(verify)
        layers = [*zip(model.layers, verify.layers), (verify.alignment.layer, verify.alignment.layer_state)]
        ids_fused = land_accept and _ids_fused(verify, layers, lane_verify)
        # Row r's position P_{lane_of(r)} + draft_of(r) and the pooled compressed tile's block starts (rows 2u + i =
        # (P_u & ~3) + 4i): 32-bit gathers and UINT32 adds on the resident row, then the RoPE lookups.
        row_positions = None
        if ids_fused:
            unmoved, rope = _lane_rope(model, positions, lanes=verify.lanes, rows=verify.rows)
            _deallocate(unmoved)
        else:
            lane_rows = ttnn.gather(positions.row, 3, lane_verify.lane_of_row, memory_config=dram)
            row_positions = ttnn.add(lane_rows, lane_verify.draft_of_row, memory_config=dram)
            block_start_lanes = ttnn.bitwise_and(positions.row, positions.block_start_mask_row, memory_config=dram)
            block_lane_starts = ttnn.gather(block_start_lanes, 3, lane_verify.block_lane_of_row, memory_config=dram)
            block_start_rows = ttnn.add(block_lane_starts, lane_verify.block_offset_row, memory_config=dram)
            # The RoPE rows read the table at the rows' positions less their lanes' rotary shifts (0 for text).
            rope_rows, rope_block_rows = positions.rope_rows(
                row_positions, block_start_rows, lane_verify.lane_of_row, lane_verify.block_lane_of_row
            )
            rope = model.rope_table.rows_chunk(rope_rows, rope_block_rows)
            _deallocate(lane_rows, block_start_lanes, block_lane_starts, block_start_rows, rope_rows, rope_block_rows)
        qsa_inputs = _lane_qsa_inputs(
            layers,
            verify.lanes,
            positions.row,
            verify.active_row,
            lane_verify,
            lambda: qsa_module.derive_qsa_lane_verify_inputs(
                positions.row,
                verify.active_row,
                verify.inactive_row,
                row_positions,
                model.qsa_position_constants,
                verify.qsa_chunk_constants,
                verify.qsa_verify_constants,
                verify.qsa_lane_constants,
                lane_verify,
            ),
        )
        if row_positions is not None:
            _deallocate(row_positions)
        total = verify.lanes * verify.rows
        residual = _embed_lane_ids(model, verify.token_row, total, RESIDUAL_BRANCHES)
        if residual is None:
            residual = _embed_rows(model, verify.token_row)
        stage("prologue")
        for layer_index in range(BACKBONE_LAYERS):
            if layer_index == PLE_CHECKPOINT_LAYER and before_ple is not None:
                before_ple()
            last = layer_index + 1 == BACKBONE_LAYERS
            residual = _lane_layer_forward(
                model.layers[layer_index],
                residual,
                verify.layers[layer_index],
                verify,
                prepared_ple_rows=verify.ple_rows if layer_index == PLE_CHECKPOINT_LAYER else None,
                rope_rows=rope,
                qsa_inputs=qsa_inputs,
                selectors=selectors,
                # the PLE layer reads the residual rows themselves
                following=None
                if last or layer_index + 1 == PLE_CHECKPOINT_LAYER
                else (model.layers[layer_index + 1], verify.layers[layer_index + 1]),
                final_mixer=model.final_mixer if last else None,
                head=_lane_head(model, verify, total) if last and hidden_observer is None else None,
            )
            processed_layers += 1
            stage(f"layer-{layer_index}")
        residual, residual_owner, argmax_row = _lane_final_ids(
            model,
            residual,
            model.final_mixer,
            _row_form_rows(verify),
            total,
            verify.constants.sentinel_tail,
            hidden_observer,
        )
        stage("head")
        if ids_fused:
            readback = _accept_and_align_fused(
                model, verify, residual, argmax_row, rope_rows=rope, qsa_inputs=qsa_inputs, selectors=selectors
            )
            stage("alignment")
            _deallocate(residual_owner, argmax_row)
            qsa_inputs.deallocate()
            rope.deallocate()
            if selectors is not None:
                selectors.deallocate()
            stage("epilogue")
            return Qwen38TTNNVerifyOutput(readback)
        accepted_row = accept_rows_lanes(argmax_row, verify.draft_lanes, verify.k_eff_mask_row, verify.constants)
        if land_accept:
            _land_accept_rows(verify, accepted_row)
        stage("accept")
        gather_index = _lane_gather_index(verify)
        next_token = ttnn.gather(argmax_row, 3, gather_index, memory_config=dram)
        first_draft, alignment_row = _forward_alignment_lanes(
            model,
            verify,
            residual,
            argmax_row,
            gather_index,
            rope_rows=rope,
            qsa_inputs=qsa_inputs,
            selectors=selectors,
        )
        _deallocate(gather_index, residual_owner)
        stage("alignment")
        readback = ttnn.concat(
            [accepted_row, next_token, first_draft, argmax_row, alignment_row], dim=3, memory_config=dram
        )
        width = len(READBACK_FIXED_LANES) * verify.lanes + 2 * CHUNK_ROWS
        if _shape(readback) != (1, 1, 1, width) or readback.dtype != ttnn.float32:
            raise RuntimeError(f"lane verify readback must be FP32 [1,1,1,{width}], got {tensor_metadata(readback)}")
        _deallocate(accepted_row, next_token, first_draft, argmax_row, alignment_row)
        _advance_lane_positions(verify)  # the body's last device op
        qsa_inputs.deallocate()
        rope.deallocate()
        if selectors is not None:
            selectors.deallocate()
        stage("epilogue")
        return Qwen38TTNNVerifyOutput(readback)
    except BaseException as error:
        model._mark_poisoned("forward_verify_lanes", processed_layers, error)


def _counted(verify) -> bool:
    """Whether the state holds the committed rows per lane as counts (``fused.gdn_lanes.commit_counts``)."""

    return getattr(verify, "commit_counts", None) is not None


def _commits_by_count(model: Qwen38TTNNTextModel, verify: Qwen38TTNNMTPLaneVerifyState) -> bool:
    """Whether the committed counts alone move every layer's histories: each GDN layer applies them in its next pass."""

    return _counted(verify) and all(
        _gdn_lane_buffers(layer_state) is not None
        for layer, layer_state in zip(model.layers, verify.layers)
        if isinstance(layer.attention, Qwen38TTNNGDN)
    )


def _commit_lanes_by_count(model: Qwen38TTNNTextModel, verify: Qwen38TTNNMTPLaneVerifyState) -> None:
    """The commits of :func:`forward_commit_lanes` as copies: the counts, the PLE's token history, then the raw key
    histories of every QSA layer and of the alignment layer in one program."""

    _write_commit_counts(verify)
    states = [*zip(model.layers, verify.layers), (verify.alignment.layer, verify.alignment.layer_state)]
    counts, lanes, rows = verify.commit_counts, verify.lanes, verify.rows
    for layer, layer_state in states:
        if layer.ple is not None:
            ple = layer_state.ple
            fused.lane_history.token_tiles(ple.history, ple.normalized, counts, lanes=lanes, rows=rows)
    raw = [state.attention_rows for layer, state in states if not isinstance(layer.attention, Qwen38TTNNGDN)]
    moves = [(state.raw_history, state.raw_rows, state.raw_history) for state in raw]
    fused.lane_history.raw_keys(moves, counts, lanes=lanes, rows=rows)


def forward_commit_lanes(
    model: Qwen38TTNNTextModel, verify: Qwen38TTNNMTPLaneVerifyState, *, observer: Callable[[str], Any] | None = None
) -> None:
    """The commits of one pass as their own body (the split form, ``mtp_v2.forward_commit``): every layer's PLE /
    GDN / QSA lane commit of the last pass's rows per lane (``(a_u + 1) * commit_u`` of them), then the alignment
    layer's raw-history commit.  No host tensor, no position change."""

    _validate_lane_verify_state(model, verify)
    if model.poisoned:
        raise RuntimeError("the text model is poisoned")
    processed_layers = 0

    def stage(name: str) -> None:
        if observer is not None:
            observer(f"commit_lanes:{name}")

    try:
        if _commits_by_count(model, verify):
            _commit_lanes_by_count(model, verify)
            stage("counts")
            return
        selectors = gdn_module.build_rows_selectors_lanes(
            verify.accepted_lanes, verify.commit_lanes, verify.gdn_lane_constants
        )
        _write_commit_counts(verify)
        stage("selectors")
        for layer, layer_state in zip(model.layers, verify.layers):
            if layer.ple is not None:
                layer.ple.commit_rows_lanes(layer_state.ple, selectors)
            if isinstance(layer.attention, Qwen38TTNNGDN):
                layer.attention.commit_rows_lanes(layer_state.attention_state, layer_state.attention_rows, selectors)
            else:
                layer.attention.commit_verify_lanes(layer_state.attention_rows, selectors)
            processed_layers += 1
            stage(f"layer-{layer.layer_index}")
        alignment = verify.alignment
        alignment.layer.attention.commit_verify_lanes(alignment.layer_state.attention_rows, selectors)
        stage("alignment")
        selectors.deallocate()
    except BaseException as error:
        model._mark_poisoned("forward_commit_lanes", processed_layers, error)


def capture_verify_lanes(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNMTPLaneVerifyState,
    *,
    catch_up: bool,
    guard: Callable[[str], AbstractContextManager[Any]],
    land_accept: bool = False,
    cq_id: int = 0,
) -> tuple[tuple[int, int], Qwen38TTNNVerifyOutput]:
    """Capture one lane verify body (the model's capture discipline: ``corruptible_allocation_scope`` and the
    caller's no-host-I/O ``guard``) as two traces that replay in order: the ops ahead of the PLE layer, which read no
    host rows of the pass, and the rest.  Returns the two trace ids and the output whose readback address every replay
    rewrites.  Capture records without executing, so the device state is unchanged."""

    mesh = model.mesh_device
    with corruptible_allocation_scope(mesh):
        trace_ids = [ttnn.begin_trace_capture(mesh, cq_id=cq_id)]

        def split() -> None:
            ttnn.end_trace_capture(mesh, trace_ids[-1], cq_id=cq_id)
            trace_ids.append(ttnn.begin_trace_capture(mesh, cq_id=cq_id))

        with guard(f"lane verify capture catch_up={catch_up}"):
            output = forward_verify_lanes(model, verify, catch_up=catch_up, land_accept=land_accept, before_ple=split)
        ttnn.end_trace_capture(mesh, trace_ids[-1], cq_id=cq_id)
    head, rest = trace_ids
    return (head, rest), output


def capture_commit_lanes(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNMTPLaneVerifyState,
    *,
    guard: Callable[[str], AbstractContextManager[Any]],
    cq_id: int = 0,
) -> int:
    with corruptible_allocation_scope(model.mesh_device):
        trace_id = ttnn.begin_trace_capture(model.mesh_device, cq_id=cq_id)
        with guard("lane commit capture"):
            forward_commit_lanes(model, verify)
        ttnn.end_trace_capture(model.mesh_device, trace_id, cq_id=cq_id)
    return trace_id


# --------------------------------------------------------------------------- the readback

PASS_ROW_SPIN_SECONDS = 1.0  # polling past this falls back to the sleeping event wait


@dataclass(frozen=True)
class Qwen38TTNNLaneVerifyReadback:
    """One pass's readback per lane: ``accepted[u]``, ``next_token[u]`` (= argmax ``u*R + a_u`` at the accept row
    the body read), ``first_draft[u]`` (the alignment argmax there), ``argmaxes[u]`` (lane u's R per-row argmaxes) and
    ``alignment_argmaxes[u]`` (lane u's R alignment argmaxes: row j = the draft after the token at ``P_u + j + 1``)."""

    accepted: tuple[int, ...]
    next_token: tuple[int, ...]
    first_draft: tuple[int, ...]
    argmaxes: tuple[tuple[int, ...], ...]
    alignment_argmaxes: tuple[tuple[int, ...], ...]


def parse_lane_readback(values: torch.Tensor, *, lanes: int, rows: int) -> Qwen38TTNNLaneVerifyReadback:
    width = len(READBACK_FIXED_LANES) * lanes + 2 * CHUNK_ROWS
    if values.numel() != width:
        raise RuntimeError(f"lane verify readback has {values.numel()} lanes, expected {width}")
    ints = [int(value) for value in values.reshape(-1).tolist()]
    fixed = [tuple(ints[index * lanes : (index + 1) * lanes]) for index in range(len(READBACK_FIXED_LANES))]
    rows_start = len(READBACK_FIXED_LANES) * lanes
    argmax = ints[rows_start : rows_start + CHUNK_ROWS]
    alignment = ints[rows_start + CHUNK_ROWS :]
    per_lane = lambda row: tuple(tuple(row[lane * rows : (lane + 1) * rows]) for lane in range(lanes))  # noqa: E731
    return Qwen38TTNNLaneVerifyReadback(
        accepted=fixed[0],
        next_token=fixed[1],
        first_draft=fixed[2],
        argmaxes=per_lane(argmax),
        alignment_argmaxes=per_lane(alignment),
    )


def read_lane_verify_output(output: Qwen38TTNNVerifyOutput, *, lanes: int, rows: int) -> Qwen38TTNNLaneVerifyReadback:
    """Host readback (outside any trace) of the lane verify row from coordinate 0."""

    if not output.active:
        raise RuntimeError("lane verify output tensors were released")
    return parse_lane_readback(ttnn.to_torch(ttnn.get_device_tensors(output.readback)[0]), lanes=lanes, rows=rows)


def verify_pass_fits_lanes(positions: Sequence[int], active: Sequence[int], allocated_context: int) -> bool:
    """Every active lane's verify pass writes its KV block at ``P_u & ~31`` and the next one; both must exist."""

    return all(
        not flag or mtp_v2.verify_pass_fits(int(position), allocated_context)
        for position, flag in zip(positions, active)
    )


# --------------------------------------------------------------------------- the draft body (k - 1 rows per lane)
# forward_draft_lanes is mtp_v2.forward_draft on the lane tile: row u of a B-row tile is lane u's next draft. The
# resolved ids chain on device, and the next verify pass's token row, draft lanes and pass row are assembled by slices
# and concats (no id through an FPU, no host tensor).

# Placeholder drafts of the bootstrap pass (the chain's ``[t_P, 0 .. 0]``; any exact ids would do).
BOOTSTRAP_DRAFT_TOKEN = 0


def lane_readback_width(lanes: int) -> int:
    """Lanes of the lane verify readback row: ``[accepted(B), next_token(B), first_draft(B), argmaxes(32),
    alignment(32)]``."""

    return len(READBACK_FIXED_LANES) * lanes + 2 * CHUNK_ROWS


def lane_pass_row_width(lanes: int) -> int:
    """The pass row: the readback row, then the assembled token lanes of the next pass."""

    return lane_readback_width(lanes) + CHUNK_ROWS


@dataclass
class Qwen38TTNNMTPLaneDraftState:
    """Fixed-address buffers of the lane draft body: the MTP layer at one real row per lane (row u = lane u) on the
    lane verify path's 32-row operands.

    ``qsa_state`` is the MTP layer's draft raw history per lane (the alignment lane state keeps its windows for the
    pass's real commit); ``step_offset_rows[i]`` places draft step i at ``P_u' + i``; ``pass_row`` is the verify
    readback row this draft followed, then the next pass's token lanes (the pass's one host readback)."""

    lanes: int
    drafts: int
    rows: int
    qsa_chunk_constants: qsa_module.Qwen38TTNNQSAChunkConstants
    qsa_verify_constants: qsa_module.Qwen38TTNNQSAVerifyConstants
    qsa_lane_constants: qsa_module.Qwen38TTNNQSALaneConstants
    qsa_lane_verify_constants: qsa_module.Qwen38TTNNQSALaneVerifyConstants
    qsa_state: Any
    layer_state: Qwen38TTNNMTPLaneLayerState
    zero_accepted_lanes: Any
    ones_lanes: Any
    advance_selectors: gdn_module.Qwen38TTNNRowsSelectorsLanes
    step_offset_rows: tuple[Any, ...]
    sentinel_tail: Any
    sentinel_lane: Any
    pass_row: Any
    _owner: object = field(repr=False, compare=False)
    span: Any = None  # the verify state's: the MTP layer's boundaries run on the same programs
    # A width view (:func:`allocate_lane_width_view`): ``storage_lanes`` lanes of the ``parent`` draft state's buffers
    # (see :class:`Qwen38TTNNMTPLaneVerifyState`); 0 = the state owns its ``lanes``.
    storage_lanes: int = 0
    parent: Any = field(default=None, repr=False, compare=False)

    @property
    def stored_lanes(self) -> int:
        return self.storage_lanes or self.lanes

    @property
    def is_view(self) -> bool:
        return self.stored_lanes != self.lanes


def _validate_lane_draft_state(
    model: Qwen38TTNNTextModel, verify: Qwen38TTNNMTPLaneVerifyState, draft: Qwen38TTNNMTPLaneDraftState
) -> None:
    _validate_lane_verify_state(model, verify)
    if not isinstance(draft, Qwen38TTNNMTPLaneDraftState) or draft._owner is not model._state_owner:
        raise ValueError("lane draft state was not allocated by this model owner")
    if draft.lanes != verify.lanes or draft.drafts != verify.drafts or draft.rows != 1:
        raise ValueError(
            f"lane draft state ({draft.lanes} lanes, k={draft.drafts}, rows {draft.rows}) does not match the verify "
            f"state ({verify.lanes} lanes, k={verify.drafts})"
        )
    if draft.qsa_verify_constants.rows != 1 or draft.qsa_lane_verify_constants.rows != 1:
        raise ValueError("lane draft constants must be the rows = 1 forms")
    if (
        draft.qsa_chunk_constants is not verify.qsa_chunk_constants
        or draft.qsa_lane_constants is not verify.qsa_lane_constants
    ):
        raise ValueError("lane draft state must share the verify state's chunk and lane constants")
    alignment = verify.alignment
    if draft.layer_state.attention_state is not alignment.layer_state.attention_state:
        raise ValueError("lane draft rows must run on the alignment layer's lane QSA state (the shared caches)")
    if draft.layer_state.attention_rows is not draft.qsa_state or draft.layer_state.ple is not None:
        raise ValueError("lane draft layer state must run the draft QSA lane state through the MTP layer, no PLE")
    if len(draft.step_offset_rows) != draft.drafts - 1:
        raise ValueError(
            f"lane draft state needs {draft.drafts - 1} step offset rows, got {len(draft.step_offset_rows)}"
        )
    for name, tensor, shape in (
        ("lane draft sentinel tail", draft.sentinel_tail, (1, 1, 1, CHUNK_ROWS - draft.lanes)),
        ("lane draft sentinel lane", draft.sentinel_lane, (1, 1, 1, 1)),
        ("lane draft pass row", draft.pass_row, (1, 1, 1, lane_pass_row_width(draft.lanes))),
    ):
        if _shape(tensor) != shape or tensor.dtype != ttnn.float32 or tensor.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(f"{name} must be FP32 ROW_MAJOR {shape}, got {tensor_metadata(tensor)}")


def allocate_lane_draft_state(
    model: Qwen38TTNNTextModel, verify: Qwen38TTNNMTPLaneVerifyState
) -> Qwen38TTNNMTPLaneDraftState:
    """Allocate the lane draft body's buffers beside ``verify`` (before any capture): the rows = 1 QSA verify and
    lane verify constants, the draft raw history per lane, the MTP layer's rows-B MoE instance, the a = 0 lane
    selectors, the step offset rows, the sentinels and the pass row.  On shared pools the draft's verify constants
    are paged: its row table (R = 1: row u = lane u's row) is written by :func:`write_lane_page_table`."""

    _validate_lane_verify_state(model, verify)
    alignment = verify.alignment
    layer = alignment.layer
    qsa = layer.attention
    mesh_device, mesh_contract = model.mesh_device, model.mesh_contract
    lanes, drafts = verify.lanes, verify.drafts
    actions: list[tuple[str, Callable[[], Any]]] = []

    def keep(label: str, value, release: Callable[[], Any]):
        actions.append((label, release))
        return value

    def upload(values: torch.Tensor, dtype, layout, label: str):
        tensor = _upload_replicated(mesh_device, mesh_contract, values, dtype, layout, label=label)
        return keep(label, tensor, lambda: _deallocate(tensor))

    try:
        verify_constants = qsa_module.Qwen38TTNNQSAVerifyConstants.build(
            mesh_device, mesh_contract, verify.qsa_chunk_constants, rows=1
        )
        keep("lane draft QSA verify constants", verify_constants, verify_constants.deallocate)
        lane_verify_constants = qsa_module.Qwen38TTNNQSALaneVerifyConstants.build(
            mesh_device,
            mesh_contract,
            lanes=lanes,
            rows=1,
            allocated_context=model.allocated_context,
            paging=verify.qsa_lane_constants.paging,
        )
        keep("lane draft QSA lane verify constants", lane_verify_constants, lane_verify_constants.deallocate)
        qsa_state = qsa.allocate_lane_verify_state(lanes)
        keep("lane draft QSA lane state", qsa_state, lambda: qsa.release_lane_verify_state(qsa_state))
        moe_rows = resolve_moe_rows(lanes, lanes)  # the exact rows-B instance (the lane rule)
        moe = _allocate_lane_moe(layer, moe_rows)
        keep("lane draft MoE buffers", moe, moe.release_owned_buffers)
        moe_input = _allocate_hidden_sharded_zeros(
            mesh_device, mesh_contract, (1, 1, moe_rows, LOCAL_HIDDEN_SIZE), label="lane draft MoE input"
        )
        keep("lane draft MoE input", moe_input, lambda: _deallocate(moe_input))
        layer_state = Qwen38TTNNMTPLaneLayerState(
            layer.namespace, layer.layer_index, alignment.layer_state.attention_state, qsa_state, None, moe, moe_input
        )
        tile, row_major = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
        zero_accepted = upload(torch.zeros(1, lanes, 1, 1), ttnn.float32, tile, "lane draft zero accept counts")
        ones = upload(torch.ones(1, lanes, 1, 1), ttnn.float32, tile, "lane draft commit mask")
        advance_selectors = gdn_module.build_rows_selectors_lanes(zero_accepted, ones, verify.gdn_lane_constants)
        keep("lane draft advance selectors", advance_selectors, advance_selectors.deallocate)
        step_offset_rows = tuple(
            upload(
                _uint32_row([step] * lanes + [0] * (CHUNK_ROWS - lanes)),
                ttnn.uint32,
                row_major,
                f"lane draft step {step} offsets",
            )
            for step in range(drafts - 1)
        )
        sentinel_tail = upload(
            torch.full((1, 1, 1, CHUNK_ROWS - lanes), float(ZERO_EMBEDDING_TOKEN)),
            ttnn.float32,
            row_major,
            "lane draft sentinel tail",
        )
        sentinel_lane = upload(
            torch.full((1, 1, 1, 1), float(ZERO_EMBEDDING_TOKEN)), ttnn.float32, row_major, "lane draft sentinel lane"
        )
        pass_row = upload(
            torch.full((1, 1, 1, lane_pass_row_width(lanes)), float(ZERO_EMBEDDING_TOKEN)),
            ttnn.float32,
            row_major,
            "lane draft pass row",
        )
        draft = Qwen38TTNNMTPLaneDraftState(
            lanes=lanes,
            drafts=drafts,
            rows=1,
            qsa_chunk_constants=verify.qsa_chunk_constants,
            qsa_verify_constants=verify_constants,
            qsa_lane_constants=verify.qsa_lane_constants,
            qsa_lane_verify_constants=lane_verify_constants,
            qsa_state=qsa_state,
            layer_state=layer_state,
            zero_accepted_lanes=zero_accepted,
            ones_lanes=ones,
            advance_selectors=advance_selectors,
            step_offset_rows=step_offset_rows,
            sentinel_tail=sentinel_tail,
            sentinel_lane=sentinel_lane,
            pass_row=pass_row,
            _owner=model._state_owner,
            span=getattr(verify, "span", None),
        )
        _validate_lane_draft_state(model, verify, draft)
        return draft
    except BaseException as error:
        _run_cleanup("lane draft state allocation", list(reversed(actions)), primary=error)
        raise


def release_lane_draft_state(
    model: Qwen38TTNNTextModel, verify: Qwen38TTNNMTPLaneVerifyState, draft: Qwen38TTNNMTPLaneDraftState
) -> None:
    """Release the lane draft buffers; the alignment layer's lane caches and its MoE weights are not owned here."""

    _validate_lane_draft_state(model, verify, draft)
    if draft.is_view:
        raise RuntimeError(
            f"lane draft state ({draft.lanes} of {draft.stored_lanes} lanes) is a width view whose tensors alias the "
            "parent's buffers (a deallocate frees the parent); use release_lane_width_view"
        )
    live_views = getattr(verify, "views", ())
    if any(view.active and view.draft is not None and view.draft.parent is draft for view in live_views):
        raise RuntimeError("release the lane width views of this lane draft state before the state")
    qsa = verify.alignment.layer.attention
    _run_cleanup(
        "lane draft state",
        [
            ("lane draft pass row", lambda: _deallocate(draft.pass_row)),
            ("lane draft sentinels", lambda: _deallocate(draft.sentinel_tail, draft.sentinel_lane)),
            ("lane draft step offsets", lambda: _deallocate(*draft.step_offset_rows)),
            ("lane draft advance selectors", draft.advance_selectors.deallocate),
            ("lane draft masks", lambda: _deallocate(draft.zero_accepted_lanes, draft.ones_lanes)),
            ("lane draft MoE input", lambda: _deallocate(draft.layer_state.moe_input)),
            ("lane draft MoE buffers", draft.layer_state.moe.release_owned_buffers),
            ("lane draft QSA lane state", lambda: qsa.release_lane_verify_state(draft.qsa_state)),
            ("lane draft QSA lane verify constants", draft.qsa_lane_verify_constants.deallocate),
            ("lane draft QSA verify constants", draft.qsa_verify_constants.deallocate),
        ],
    )


# --------------------------------------------------------------------------- width views (a W-lane pass of the parent)


class _ViewLedger:
    """What one width view holds: the lane-prefix aliases it made (never released: a ``ttnn.deallocate`` of an alias
    frees the parent's buffer, the view lets go of them by dropping its references) and the release actions of the
    objects it owns (the per-width constants, MoE instances and scratch tensors).  An alias can never be registered as
    owned."""

    def __init__(self, lanes: int, parent_lanes: int):
        self.lanes, self.parent_lanes = lanes, parent_lanes
        self.aliases: list[Any] = []
        self.owned: list[tuple[str, Callable[[], Any]]] = []

    def alias(self, tensor, *, lane_dim: int, per_lane: int = 1):
        view = lane_prefix_view(
            tensor, lanes=self.lanes, parent_lanes=self.parent_lanes, lane_dim=lane_dim, per_lane=per_lane
        )
        self.aliases.append(view)
        return view

    def is_alias(self, tensor) -> bool:
        return any(tensor is alias for alias in self.aliases)

    def keep(self, label: str, value, release: Callable[[], Any]):
        self.owned.append((label, release))
        return value

    def own_tensor(self, label: str, tensor):
        if self.is_alias(tensor):
            raise ValueError(f"{label}: a lane-prefix alias cannot be owned (its deallocate frees the parent's buffer)")
        return self.keep(label, tensor, lambda: _deallocate(tensor))


@dataclass(eq=False)
class Qwen38TTNNMTPLaneWidthView:
    """A ``lanes``-lane pass of the ``parent`` lane state: ``verify`` (and ``draft`` when the parent draft state was
    given) are the width-view states the lane bodies run on; ``owned`` is what releasing the view frees (the aliases
    are never freed: the parent owns the buffers)."""

    lanes: int
    parent: Qwen38TTNNMTPLaneVerifyState
    verify: Qwen38TTNNMTPLaneVerifyState
    draft: Qwen38TTNNMTPLaneDraftState | None
    owned: list = field(repr=False)
    aliases: list = field(repr=False)
    active: bool = True


def _lane_layer_state_view(
    layer: Qwen38TTNNDecoderLayer,
    parent_state: Qwen38TTNNMTPLaneLayerState,
    lanes: int,
    gdn_lane_constants,
    moe_rows: int,
    ledger: _ViewLedger,
) -> Qwen38TTNNMTPLaneLayerState:
    alias = ledger.alias
    if isinstance(layer.attention, Qwen38TTNNGDN):
        attention_state = layer.attention.lane_state_view(parent_state.attention_state, lanes, alias)
        attention_rows = parent_state.attention_rows.width_view(lanes, gdn_lane_constants, alias)
    else:
        attention_state = layer.attention.lane_state_view(parent_state.attention_state, lanes, alias)
        attention_rows = layer.attention.lane_verify_state_view(parent_state.attention_rows, lanes, alias)
    ple = None if parent_state.ple is None else layer.ple.lane_rows_state_view(parent_state.ple, lanes, alias)
    moe = _allocate_lane_moe(layer, moe_rows)
    ledger.keep(f"layer {layer.layer_index} lane MoE buffers", moe, moe.release_owned_buffers)
    moe_input = None
    if moe_rows != CHUNK_ROWS:
        moe_input = ledger.own_tensor(
            f"layer {layer.layer_index} lane MoE input",
            _allocate_hidden_sharded_zeros(
                layer.mlp.mesh_device,
                layer.mlp.mesh_contract,
                (1, 1, moe_rows, LOCAL_HIDDEN_SIZE),
                label=f"layer {layer.layer_index} lane MoE input (width {lanes})",
            ),
        )
    return Qwen38TTNNMTPLaneLayerState(
        layer.namespace, layer.layer_index, attention_state, attention_rows, ple, moe, moe_input
    )


def _build_view_lane_verify_constants(
    mesh_device,
    mesh_contract,
    parent_constants,
    *,
    lanes: int,
    rows: int,
    allocated_context: int,
    storage_lanes: int,
    paging,
):
    """The width view's lane verify constants.  Paged parent: they share the parent's row page table (its rows
    ``0 .. W*R - 1`` are lane-major identical at any width, the pad rows only feed discarded rows) and do not own it
    (``release`` frees every other tensor).  Returns ``(constants, release)``."""

    if not parent_constants.paged:
        built = qsa_module.Qwen38TTNNQSALaneVerifyConstants.build(
            mesh_device,
            mesh_contract,
            lanes=lanes,
            rows=rows,
            allocated_context=allocated_context,
            storage_lanes=storage_lanes,
        )
        return built, built.deallocate
    built = qsa_module.Qwen38TTNNQSALaneVerifyConstants.build(
        mesh_device,
        mesh_contract,
        lanes=lanes,
        rows=rows,
        allocated_context=allocated_context,
        storage_lanes=storage_lanes,
        paging=paging,
    )
    _deallocate(built.row_page_table)
    shared = replace(built, row_page_table=parent_constants.row_page_table)
    return shared, replace(shared, row_page_table=None).deallocate


def _check_width_view_parent(model, parent: Qwen38TTNNMTPLaneVerifyState, lanes: int) -> None:
    _validate_lane_verify_state(model, parent)
    if parent.is_view:
        raise ValueError("a lane width view is built over the parent lane verify state, not over a view")
    if isinstance(lanes, bool) or type(lanes) is not int or lanes not in LANE_VIEW_WIDTHS:
        raise ValueError(
            f"lane width views exist for widths {LANE_VIEW_WIDTHS} (the parent is the widest), got {lanes!r}"
        )
    if lanes >= parent.lanes:
        raise ValueError(f"a lane width view must be narrower than its {parent.lanes}-lane parent, got {lanes}")
    for layer, state in zip(model.layers, parent.layers):
        folded = fused.gdn_rows_scan.lane_buffers_of(state.attention_rows) is not None
        if isinstance(layer.attention, Qwen38TTNNGDN) and not folded:
            raise RuntimeError(
                "a lane width view needs the verify-rows fold's lanes buffers on every GDN layer "
                "(QWEN38_FUSED_OFF=gdn_rows_scan runs the composed commit, which has no width view)"
            )


def allocate_lane_width_view(
    model: Qwen38TTNNTextModel,
    parent: Qwen38TTNNMTPLaneVerifyState,
    lanes: int,
    *,
    parent_draft: Qwen38TTNNMTPLaneDraftState | None = None,
) -> Qwen38TTNNMTPLaneWidthView:
    """The first ``lanes`` lanes of ``parent`` (and of ``parent_draft``) as a width view, so a pass with free lanes
    past ``lanes`` runs on ``lanes`` lanes: every lane tensor is a lane-prefix alias of the parent's buffer
    (:func:`lane_prefix_view`), the flat KV cache is the parent's tensor unchanged (its scratch rows stay after the
    parent's last lane), and what depends on the width is built per width: the accept / GDN / QSA lane constants, one
    MoE instance per layer at ``lanes * R`` rows with its input rows, the alignment residual and the draft pair
    scratch.  Shared with the parent (one object): the position row and its host mirror, the token / draft / accept /
    active rows, the chunk and verify constants.  Lanes ``>= lanes`` must hold no request while a pass of this width
    runs (the bucket pick guarantees it): the pass rewrites whole tiles of the k5 tensors
    (:data:`K5_LANE_STATE_TENSORS`) and the sentinel tail of the token rows.  Allocate before any capture; release
    with :func:`release_lane_width_view` (the aliases are only dropped, never deallocated)."""

    _check_width_view_parent(model, parent, lanes)
    if parent_draft is not None:
        _validate_lane_draft_state(model, parent, parent_draft)
        if parent_draft.is_view:
            raise ValueError("a lane draft width view is built over the parent draft state, not over a view")
    rows, total = parent.rows, lanes * parent.rows
    moe_rows = resolve_moe_rows(total, total)
    mesh_device, mesh_contract = model.mesh_device, model.mesh_contract
    gdn = next(layer.attention for layer in model.layers if isinstance(layer.attention, Qwen38TTNNGDN))
    ledger = _ViewLedger(lanes, parent.lanes)
    alias = ledger.alias
    try:
        constants = Qwen38TTNNMTPLaneConstants.build(mesh_device, mesh_contract, lanes=lanes, drafts=parent.drafts)
        ledger.keep("lane accept constants", constants, constants.deallocate)
        gdn_lane_constants = gdn.allocate_lane_rows_constants(lanes, rows)
        ledger.keep("GDN lane rows constants", gdn_lane_constants, gdn_lane_constants.deallocate)
        if lane_verify_paged(parent):
            lane_constants = qsa_module.Qwen38TTNNQSALaneConstants.build_view(
                mesh_device, mesh_contract, parent.qsa_lane_constants, lanes=lanes
            )
        else:
            lane_constants = qsa_module.Qwen38TTNNQSALaneConstants.build(
                mesh_device, mesh_contract, lanes=lanes, allocated_context=model.allocated_context
            )
        ledger.keep("QSA lane constants", lane_constants, lane_constants.deallocate)
        lane_verify_constants, release_verify_constants = _build_view_lane_verify_constants(
            mesh_device,
            mesh_contract,
            parent.qsa_lane_verify_constants,
            lanes=lanes,
            rows=rows,
            allocated_context=model.allocated_context,
            storage_lanes=parent.lanes,
            paging=parent.qsa_lane_constants.paging,
        )
        ledger.keep("QSA lane verify constants", lane_verify_constants, release_verify_constants)
        layers = [
            _lane_layer_state_view(layer, state, lanes, gdn_lane_constants, moe_rows, ledger)
            for layer, state in zip(model.layers, parent.layers)
        ]
        parent_alignment = parent.alignment
        alignment_state = _lane_layer_state_view(
            parent_alignment.layer, parent_alignment.layer_state, lanes, gdn_lane_constants, moe_rows, ledger
        )
        # the pair scratch of one pass (verify writes it, the draft of the same pass reads it): one own tensor per width
        residual = ledger.own_tensor(
            "MTP lane residual",
            _allocate_hidden_sharded_zeros(
                mesh_device,
                mesh_contract,
                (1, RESIDUAL_BRANCHES, lanes, LOCAL_HIDDEN_SIZE),
                label=f"MTP lane residual (width {lanes})",
            ),
        )
        alignment = Qwen38TTNNMTPLaneAlignment(
            parent_alignment.layer,
            parent_alignment.input_mixer,
            parent_alignment.final_mixer,
            alignment_state,
            residual,
        )
        parent_rows = parent.ple_rows
        ple_rows = Qwen38TTNNPLERowsPreparedInput(
            ledger.alias(parent_rows.embedding_rows, lane_dim=2, per_lane=rows),
            (0,) * total,
            (),
            True,
            True,
        )
        verify = Qwen38TTNNMTPLaneVerifyState(
            lanes=lanes,
            drafts=parent.drafts,
            rows=rows,
            moe_rows=moe_rows,
            constants=constants,
            gdn_rows_constants=parent.gdn_rows_constants,
            gdn_lane_constants=gdn_lane_constants,
            qsa_chunk_constants=parent.qsa_chunk_constants,
            qsa_verify_constants=parent.qsa_verify_constants,
            qsa_lane_constants=lane_constants,
            qsa_lane_verify_constants=lane_verify_constants,
            layers=tuple(layers),
            alignment=alignment,
            positions=parent.positions,
            token_row=parent.token_row,
            draft_lanes=parent.draft_lanes,
            ple_rows=ple_rows,
            accepted_lanes=alias(parent.accepted_lanes, lane_dim=1),
            accepted_row=parent.accepted_row,
            active_lanes=alias(parent.active_lanes, lane_dim=1),
            active_row=parent.active_row,
            inactive_row=parent.inactive_row,
            commit_lanes=alias(parent.commit_lanes, lane_dim=1),
            k_eff_mask_row=parent.k_eff_mask_row,
            pass_contexts=parent.pass_contexts,
            _owner=parent._owner,
            storage_lanes=parent.lanes,
            parent=parent,
        )
        _validate_lane_verify_state(model, verify)
        draft = None
        if parent_draft is not None:
            draft = _lane_draft_state_view(model, parent, parent_draft, verify, ledger)
        view = Qwen38TTNNMTPLaneWidthView(
            lanes=lanes,
            parent=parent,
            verify=verify,
            draft=draft,
            owned=list(ledger.owned),
            aliases=list(ledger.aliases),
        )
    except BaseException as error:
        _run_cleanup("lane width view allocation", list(reversed(ledger.owned)), primary=error)
        raise
    parent.views.append(view)
    return view


def _lane_draft_state_view(
    model: Qwen38TTNNTextModel,
    parent: Qwen38TTNNMTPLaneVerifyState,
    parent_draft: Qwen38TTNNMTPLaneDraftState,
    verify: Qwen38TTNNMTPLaneVerifyState,
    ledger: _ViewLedger,
) -> Qwen38TTNNMTPLaneDraftState:
    """The draft state of a width view: the draft QSA lane verify state aliased, the rows = 1 constants and the MTP
    layer's rows-W MoE built per width, the a = 0 lane selectors and the step / sentinel rows at the view's width, the
    pass row per width (device-written by the view's draft body, read back from it)."""

    lanes, drafts = verify.lanes, verify.drafts
    mesh_device, mesh_contract = model.mesh_device, model.mesh_contract
    alignment = verify.alignment
    layer = alignment.layer
    qsa = layer.attention

    def upload(values: torch.Tensor, dtype, layout, label: str):
        tensor = _upload_replicated(mesh_device, mesh_contract, values, dtype, layout, label=label)
        return ledger.own_tensor(label, tensor)

    lane_verify_constants, release_verify_constants = _build_view_lane_verify_constants(
        mesh_device,
        mesh_contract,
        parent_draft.qsa_lane_verify_constants,
        lanes=lanes,
        rows=1,
        allocated_context=model.allocated_context,
        storage_lanes=parent.lanes,
        paging=parent.qsa_lane_constants.paging,
    )
    ledger.keep("lane draft QSA lane verify constants", lane_verify_constants, release_verify_constants)
    qsa_state = qsa.lane_verify_state_view(parent_draft.qsa_state, lanes, ledger.alias)
    moe_rows = resolve_moe_rows(lanes, lanes)
    moe = _allocate_lane_moe(layer, moe_rows)
    ledger.keep("lane draft MoE buffers", moe, moe.release_owned_buffers)
    moe_input = ledger.own_tensor(
        "lane draft MoE input",
        _allocate_hidden_sharded_zeros(
            mesh_device,
            mesh_contract,
            (1, 1, moe_rows, LOCAL_HIDDEN_SIZE),
            label=f"lane draft MoE input (width {lanes})",
        ),
    )
    layer_state = Qwen38TTNNMTPLaneLayerState(
        layer.namespace, layer.layer_index, alignment.layer_state.attention_state, qsa_state, None, moe, moe_input
    )
    tile, row_major = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
    zero_accepted = upload(torch.zeros(1, lanes, 1, 1), ttnn.float32, tile, "lane draft zero accept counts")
    ones = upload(torch.ones(1, lanes, 1, 1), ttnn.float32, tile, "lane draft commit mask")
    advance_selectors = gdn_module.build_rows_selectors_lanes(zero_accepted, ones, verify.gdn_lane_constants)
    ledger.keep("lane draft advance selectors", advance_selectors, advance_selectors.deallocate)
    step_offset_rows = tuple(
        upload(
            _uint32_row([step] * lanes + [0] * (CHUNK_ROWS - lanes)),
            ttnn.uint32,
            row_major,
            f"lane draft step {step} offsets",
        )
        for step in range(drafts - 1)
    )
    sentinel_tail = upload(
        torch.full((1, 1, 1, CHUNK_ROWS - lanes), float(ZERO_EMBEDDING_TOKEN)),
        ttnn.float32,
        row_major,
        "lane draft sentinel tail",
    )
    pass_row = upload(
        torch.full((1, 1, 1, lane_pass_row_width(lanes)), float(ZERO_EMBEDDING_TOKEN)),
        ttnn.float32,
        row_major,
        "lane draft pass row",
    )
    draft = Qwen38TTNNMTPLaneDraftState(
        lanes=lanes,
        drafts=drafts,
        rows=1,
        qsa_chunk_constants=verify.qsa_chunk_constants,
        qsa_verify_constants=parent_draft.qsa_verify_constants,
        qsa_lane_constants=verify.qsa_lane_constants,
        qsa_lane_verify_constants=lane_verify_constants,
        qsa_state=qsa_state,
        layer_state=layer_state,
        zero_accepted_lanes=zero_accepted,
        ones_lanes=ones,
        advance_selectors=advance_selectors,
        step_offset_rows=step_offset_rows,
        sentinel_tail=sentinel_tail,
        sentinel_lane=parent_draft.sentinel_lane,
        pass_row=pass_row,
        _owner=model._state_owner,
        storage_lanes=parent_draft.lanes,
        parent=parent_draft,
    )
    _validate_lane_draft_state(model, verify, draft)
    return draft


def release_lane_width_view(model: Qwen38TTNNTextModel, view: Qwen38TTNNMTPLaneWidthView) -> None:
    """Free what the width view owns (its constants, MoE instances, scratch tensors).  The lane-prefix aliases are
    never deallocated -- that would free the parent's buffers -- the view only drops its references to them."""

    if not isinstance(view, Qwen38TTNNMTPLaneWidthView) or view.verify._owner is not model._state_owner:
        raise ValueError("lane width view was not allocated by this model owner")
    if not view.active:
        raise RuntimeError("lane width view was already released")
    view.active = False
    owned, view.owned = view.owned, []
    view.aliases = []
    view.parent.views[:] = [live for live in view.parent.views if live is not view]
    _run_cleanup("lane width view", list(reversed(owned)))


@dataclass(eq=False)
class Qwen38TTNNMTPLaneContextView:
    """A context-width copy of a lane verify / draft state pair: ``verify`` and ``draft`` are the states of the base
    pair (a width view or the parent) with the QSA constants rebuilt at ``context``; ``owned`` is what releasing the
    view frees (never the shared page tables or states)."""

    context: int
    verify: Qwen38TTNNMTPLaneVerifyState
    draft: Qwen38TTNNMTPLaneDraftState
    owned: list = field(repr=False)


def allocate_lane_context_view(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNMTPLaneVerifyState,
    draft: Qwen38TTNNMTPLaneDraftState,
    context: int,
) -> Qwen38TTNNMTPLaneContextView:
    """The lane state pair ``verify`` / ``draft`` (a width view's or the parent's) scored at ``context`` rows per lane
    instead of the model's allocation, so a pass over short lanes reads fewer compressed blocks and index windows.
    Built per context: the QSA chunk constants (at ``context / 4`` compressed blocks), the rows = R and rows = 1 verify
    constants, the QSA lane constants (a view of the base's, sharing its page table) and the two lane verify constants
    (sharing the base's row page tables).  Shared with the base (the same objects in the copies): every lane state
    and alias, the positions and their host mirror, the page tables, the token / draft / accept / active rows, the MoE
    instances, the alignment state and the pass row.  The commit trace is the base set's (it reads no context-bound
    constant); capture only the verify and draft traces on the view.  Shared pools only; allocate before any capture;
    release with :func:`release_lane_context_view`."""

    _validate_lane_draft_state(model, verify, draft)
    if not lane_verify_paged(verify):
        raise ValueError("a lane context view needs shared pools (paged lane constants)")
    if not 0 < context < model.allocated_context or context % qsa_module.LANE_CONTEXT_STEP:
        raise ValueError(
            f"a lane context view takes a multiple of {qsa_module.LANE_CONTEXT_STEP} below the model's "
            f"{model.allocated_context} rows, got {context!r}"
        )
    mesh_device, mesh_contract = model.mesh_device, model.mesh_contract
    actions: list[tuple[str, Callable[[], Any]]] = []

    def keep(label: str, value, release: Callable[[], Any]):
        actions.append((label, release))
        return value

    try:
        chunk = qsa_module.Qwen38TTNNQSAChunkConstants.build(
            mesh_device, mesh_contract, context // qsa_module.COMPRESS_RATIO
        )
        keep("QSA chunk constants", chunk, chunk.deallocate)
        verify_constants = qsa_module.Qwen38TTNNQSAVerifyConstants.build(
            mesh_device, mesh_contract, chunk, rows=verify.rows
        )
        keep("QSA verify constants", verify_constants, verify_constants.deallocate)
        draft_verify_constants = qsa_module.Qwen38TTNNQSAVerifyConstants.build(
            mesh_device, mesh_contract, chunk, rows=1
        )
        keep("lane draft QSA verify constants", draft_verify_constants, draft_verify_constants.deallocate)
        lane_constants = qsa_module.Qwen38TTNNQSALaneConstants.build_view(
            mesh_device, mesh_contract, verify.qsa_lane_constants, lanes=verify.lanes, allocated_context=context
        )
        keep("QSA lane constants", lane_constants, lane_constants.deallocate)
        paging = verify.qsa_lane_constants.paging
        lane_verify_constants, release_verify_constants = _build_view_lane_verify_constants(
            mesh_device,
            mesh_contract,
            verify.qsa_lane_verify_constants,
            lanes=verify.lanes,
            rows=verify.rows,
            allocated_context=context,
            storage_lanes=verify.stored_lanes,
            paging=paging,
        )
        keep("QSA lane verify constants", lane_verify_constants, release_verify_constants)
        draft_lane_verify_constants, release_draft_verify_constants = _build_view_lane_verify_constants(
            mesh_device,
            mesh_contract,
            draft.qsa_lane_verify_constants,
            lanes=verify.lanes,
            rows=1,
            allocated_context=context,
            storage_lanes=verify.stored_lanes,
            paging=paging,
        )
        keep("lane draft QSA lane verify constants", draft_lane_verify_constants, release_draft_verify_constants)
        verify_ctx = replace(
            verify,
            qsa_chunk_constants=chunk,
            qsa_verify_constants=verify_constants,
            qsa_lane_constants=lane_constants,
            qsa_lane_verify_constants=lane_verify_constants,
        )
        draft_ctx = replace(
            draft,
            qsa_chunk_constants=chunk,
            qsa_verify_constants=draft_verify_constants,
            qsa_lane_constants=lane_constants,
            qsa_lane_verify_constants=draft_lane_verify_constants,
        )
        _validate_lane_verify_state(model, verify_ctx)
        _validate_lane_draft_state(model, verify_ctx, draft_ctx)
        return Qwen38TTNNMTPLaneContextView(context, verify_ctx, draft_ctx, list(actions))
    except BaseException as error:
        _run_cleanup("lane context view allocation", list(reversed(actions)), primary=error)
        raise


def release_lane_context_view(model: Qwen38TTNNTextModel, view: Qwen38TTNNMTPLaneContextView) -> None:
    """Free what the context view owns (its rebuilt QSA constants).  The page tables, the states and every shared
    buffer belong to the base pair and stay."""

    if not isinstance(view, Qwen38TTNNMTPLaneContextView) or view.verify._owner is not model._state_owner:
        raise ValueError("lane context view was not allocated by this model owner")
    if not view.owned:
        raise RuntimeError("lane context view was already released")
    owned, view.owned = view.owned, []
    _run_cleanup("lane context view", list(reversed(owned)))


def forward_draft_history_lanes(
    model: Qwen38TTNNTextModel, verify: Qwen38TTNNMTPLaneVerifyState, draft: Qwen38TTNNMTPLaneDraftState
) -> None:
    """The lane draft body's first op: every lane's draft raw history <- its alignment window selected with this
    pass's accept count and active flag (``c_u = (a_u + 1) * active_u``; the alignment state is read only)."""

    _validate_lane_draft_state(model, verify, draft)
    if model.poisoned:
        raise RuntimeError("the text model is poisoned")
    alignment = verify.alignment
    try:
        if _counted(verify):
            lanes, rows = verify.lanes, verify.rows
            counts = fused.gdn_lanes.commit_counts(verify.accepted_row, verify.active_lanes, lanes=lanes, rows=rows)
            state = alignment.layer_state.attention_rows
            moves = [(state.raw_history, state.raw_rows, draft.qsa_state.raw_history)]
            fused.lane_history.raw_keys(moves, counts, lanes=lanes, rows=rows)
            _deallocate(counts)
            return
        selectors = gdn_module.build_rows_selectors_lanes(
            verify.accepted_lanes, verify.active_lanes, verify.gdn_lane_constants
        )
        alignment.layer.attention.commit_verify_lanes(
            alignment.layer_state.attention_rows, selectors, target=draft.qsa_state
        )
        selectors.deallocate()
    except BaseException as error:
        model._mark_poisoned("forward_draft_history_lanes", 0, error)


def forward_draft_lanes(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNMTPLaneVerifyState,
    draft: Qwen38TTNNMTPLaneDraftState,
    verify_output: Qwen38TTNNVerifyOutput,
    *,
    derive_history: bool = True,
    observer: Callable[[str], Any] | None = None,
) -> None:
    """The k - 1 draft rows of every lane after a lane verify (``P_u'`` = the position it advanced to).

    Step i embeds lane u's current draft at row u of a B-row tile, mixes it with the lane's alignment residual and runs
    the MTP QSA layer at ``P_u' + i`` (writes by absolute position into the alignment lane caches; an inactive lane's
    KV write is redirected), the MoE, final mixer, LM head and on-device resolve, emitting ``d_{u,i+2}``. Afterwards
    the next verify pass's ``token_row``, ``draft_lanes`` and ``draft.pass_row`` are assembled on device. No host
    tensor, no position change, no id through an FPU or reduce stage.
    """

    def stage(name: str) -> None:
        if observer is not None:
            observer(f"draft_lanes:{name}")

    _validate_lane_draft_state(model, verify, draft)
    if not isinstance(derive_history, bool):
        raise TypeError(f"derive_history must be a bool, got {derive_history!r}")
    if not isinstance(verify_output, Qwen38TTNNVerifyOutput) or not verify_output.active:
        raise ValueError("the lane draft body needs the live lane verify output whose readback row it reads")
    lanes, drafts = verify.lanes, verify.drafts
    width = lane_readback_width(lanes)
    if _shape(verify_output.readback) != (1, 1, 1, width) or verify_output.readback.dtype != ttnn.float32:
        raise RuntimeError(
            f"lane verify readback must be FP32 [1,1,1,{width}], got {tensor_metadata(verify_output.readback)}"
        )
    if model.poisoned:
        raise RuntimeError("the text model is poisoned")
    alignment = verify.alignment
    qsa = alignment.layer.attention
    positions = verify.positions
    lane_verify = draft.qsa_lane_verify_constants
    dram = ttnn.DRAM_MEMORY_CONFIG
    processed_rows = 0
    try:
        if derive_history:
            forward_draft_history_lanes(model, verify, draft)
        readback = verify_output.readback
        next_token = ttnn.slice(readback, (0, 0, 0, lanes), (1, 1, 1, 2 * lanes), memory_config=dram)
        first_draft = ttnn.slice(readback, (0, 0, 0, 2 * lanes), (1, 1, 1, 3 * lanes), memory_config=dram)
        first_tokens = ttnn.concat([first_draft, draft.sentinel_tail], dim=3, memory_config=dram)
        token_lanes_row = first_tokens
        step_rows: list[Any] = []  # step i's resolved row: lane u = d_{u, i+2}, the pad lanes -1
        # The roots of step 0: the persistent alignment residual rows padded to the tile (a view: never released).
        roots = _pad_rows(alignment.residual, lanes, label="MTP lane draft roots")
        owned_roots = None
        ids_fused = _ids_fused(verify, [(alignment.layer, draft.layer_state)], lane_verify)
        stage("history")
        for step in range(drafts - 1):
            if step and _counted(verify):  # the previous row joins the history
                state = draft.qsa_state
                moves = [(state.raw_history, state.raw_rows, state.raw_history)]
                fused.lane_history.raw_keys(moves, None, lanes=lanes, rows=1, every=1)
            elif step:
                qsa.commit_verify_lanes(draft.qsa_state, draft.advance_selectors)
            row_positions = None
            if ids_fused:
                position_row, rope = _lane_rope(model, positions, lanes=lanes, rows=1, step=step)
            else:
                position_row = ttnn.add(positions.row, draft.step_offset_rows[step], memory_config=dram)
                lane_rows = ttnn.gather(position_row, 3, lane_verify.lane_of_row, memory_config=dram)
                row_positions = ttnn.add(lane_rows, lane_verify.draft_of_row, memory_config=dram)
                block_start_lanes = ttnn.bitwise_and(position_row, positions.block_start_mask_row, memory_config=dram)
                block_lane_starts = ttnn.gather(block_start_lanes, 3, lane_verify.block_lane_of_row, memory_config=dram)
                block_start_rows = ttnn.add(block_lane_starts, lane_verify.block_offset_row, memory_config=dram)
                rope_rows, rope_block_rows = positions.rope_rows(
                    row_positions, block_start_rows, lane_verify.lane_of_row, lane_verify.block_lane_of_row
                )
                rope = model.rope_table.rows_chunk(rope_rows, rope_block_rows)
                _deallocate(
                    lane_rows, block_start_lanes, block_lane_starts, block_start_rows, rope_rows, rope_block_rows
                )
            qsa_inputs = _lane_qsa_inputs(
                [(alignment.layer, draft.layer_state)],
                lanes,
                position_row,
                verify.active_row,
                lane_verify,
                lambda: qsa_module.derive_qsa_lane_verify_inputs(
                    position_row,
                    verify.active_row,
                    verify.inactive_row,
                    row_positions,
                    model.qsa_position_constants,
                    draft.qsa_chunk_constants,
                    draft.qsa_verify_constants,
                    draft.qsa_lane_constants,
                    lane_verify,
                    single_row=True,
                ),
            )
            if row_positions is not None:
                _deallocate(row_positions)
            stage(f"row-{step}:inputs")
            embedding_rows = _embed_lane_ids(model, token_lanes_row, lanes)
            if embedding_rows is None:
                token_tile = ttnn.to_layout(token_lanes_row, ttnn.TILE_LAYOUT, memory_config=dram)
                embedding_rows = model.model_io.embedding.embed_device_token_rows(token_tile)
                _deallocate(token_tile)
            if token_lanes_row is first_tokens:
                _deallocate(first_tokens)
            mixed = alignment.input_mixer.rows(embedding_rows, roots, valid_rows=lanes, lanes=True)
            _deallocate(embedding_rows)
            if owned_roots is not None:
                _deallocate(owned_roots)
                owned_roots = None
            stage(f"row-{step}:embed-mixer")
            residual = _lane_layer_forward(
                alignment.layer,
                mixed,
                draft.layer_state,
                draft,
                prepared_ple_rows=None,
                rope_rows=rope,
                qsa_inputs=qsa_inputs,
                selectors=None,
                final_mixer=alignment.final_mixer,
                head=_lane_head(model, draft, lanes),
            )
            stage(f"row-{step}:layer")
            residual, _, resolved = _lane_final_ids(
                model, residual, alignment.final_mixer, lanes, lanes, draft.sentinel_tail
            )
            step_rows.append(resolved)
            token_lanes_row = resolved
            roots = owned_roots = residual
            qsa_inputs.deallocate()
            _deallocate(position_row)  # the layer's lane programs read it through qsa_inputs
            rope.deallocate()
            processed_rows += 1
            stage(f"row-{step}:head")
        if owned_roots is not None:
            _deallocate(owned_roots)
        if ids_fused:
            fused.lane_ids.assemble(
                readback, step_rows, draft.pass_row, verify.token_row, verify.draft_lanes, lanes=lanes, rows=verify.rows
            )
            _deallocate(next_token, first_draft, *step_rows)
            stage("assemble")
            return
        # Assembly: lane u's block ``[t'_u, d_{u,1} .. d_{u,k}]`` and ``[d_{u,1} .. d_{u,k}, -1]`` from 32-bit lane
        # copies, one concat each, the sentinel tail past B*R; the pass row = the readback then the token lanes.
        token_pieces: list[Any] = []
        draft_pieces: list[Any] = []
        for lane in range(lanes):
            ids = [_lane(first_draft, lane), *(_lane(row, lane) for row in step_rows)]
            token_pieces += [_lane(next_token, lane), *ids]
            draft_pieces += [*ids, draft.sentinel_lane]
        # the tail past B*R is absent when the lanes fill the tile (B * R == 32: 8 lanes at k = 3)
        tail = [] if verify.constants.sentinel_tail is None else [verify.constants.sentinel_tail]
        token_lanes = ttnn.concat([*token_pieces, *tail], dim=3, memory_config=dram)
        draft_lanes = ttnn.concat([*draft_pieces, *tail], dim=3, memory_config=dram)
        pass_row = ttnn.concat([readback, token_lanes], dim=3, memory_config=dram)
        for name, row, shape in (
            ("assembled lane verify token lanes", token_lanes, TOKEN_ROW_SHAPE),
            ("assembled lane draft lanes", draft_lanes, TOKEN_ROW_SHAPE),
            ("assembled lane pass row", pass_row, (1, 1, 1, lane_pass_row_width(lanes))),
        ):
            if _shape(row) != shape or row.dtype != ttnn.float32 or row.layout != ttnn.ROW_MAJOR_LAYOUT:
                raise RuntimeError(f"{name} must be FP32 ROW_MAJOR {shape}, got {tensor_metadata(row)}")
        _land(pass_row, draft.pass_row, label="assembled lane pass row")
        token_tile = ttnn.to_layout(token_lanes, ttnn.TILE_LAYOUT, memory_config=dram)
        model.model_io.embedding.validate_token_row(token_tile, label="assembled lane verify token row")
        _land(token_tile, verify.token_row, label="assembled lane verify token row")
        _land(draft_lanes, verify.draft_lanes, label="assembled lane draft lanes")
        pieces = {_tensor_key(piece): piece for piece in (*token_pieces, *draft_pieces)}
        pieces.pop(_tensor_key(draft.sentinel_lane), None)
        _deallocate(
            token_lanes, token_tile, draft_lanes, pass_row, next_token, first_draft, *pieces.values(), *step_rows
        )
        stage("assemble")
    except BaseException as error:
        model._mark_poisoned("forward_draft_lanes", processed_rows, error)


def capture_draft_lanes(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNMTPLaneVerifyState,
    draft: Qwen38TTNNMTPLaneDraftState,
    verify_output: Qwen38TTNNVerifyOutput,
    *,
    guard: Callable[[str], AbstractContextManager[Any]],
    cq_id: int = 0,
    derive_history: bool = True,
) -> int:
    """Capture the lane draft body (after the lane verify whose readback address it reads); returns the trace id."""

    with corruptible_allocation_scope(model.mesh_device):
        trace_id = ttnn.begin_trace_capture(model.mesh_device, cq_id=cq_id)
        with guard(f"lane draft capture k={verify.drafts}"):
            forward_draft_lanes(model, verify, draft, verify_output, derive_history=derive_history)
        ttnn.end_trace_capture(model.mesh_device, trace_id, cq_id=cq_id)
    return trace_id


def parse_lane_pass_row(
    verify: Qwen38TTNNMTPLaneVerifyState, host_values: torch.Tensor
) -> tuple[Qwen38TTNNLaneVerifyReadback, tuple[tuple[int, ...], ...]]:
    """The host side of :func:`read_lane_pass_row`: the pass row's values (coordinate 0) as the verify's per-lane
    ``[a_u, t'_u, d_1'_u, argmaxes, alignment]`` and every lane's assembled next verify tokens ``[t'_u, d_{u,1} ..
    d_{u,k}]`` (whose first two must be the verify's ``t'_u`` and ``d_1'_u``)."""

    lanes, rows = verify.lanes, verify.rows
    values = host_values.reshape(-1)
    width = lane_pass_row_width(lanes)
    if values.numel() != width:
        raise RuntimeError(f"lane pass row readback has {values.numel()} lanes, expected {width}")
    split = lane_readback_width(lanes)
    readback = parse_lane_readback(values[:split], lanes=lanes, rows=rows)
    return readback, parse_lane_pass_tokens(values[split:].tolist(), readback.next_token, readback.first_draft, verify)


def parse_lane_pass_tokens(
    values: Sequence[float], next_token: Sequence[int], first_draft: Sequence[int], verify: Qwen38TTNNMTPLaneVerifyState
) -> tuple[tuple[int, ...], ...]:
    """The token lanes of a pass row (``values``, behind its readback) as every lane's next verify tokens."""

    lanes, rows = verify.lanes, verify.rows
    ids = [int(value) for value in values]
    tokens = tuple(tuple(ids[lane * rows : (lane + 1) * rows]) for lane in range(lanes))
    if any(token < 0 for block in tokens for token in block) or any(
        value != ZERO_EMBEDDING_TOKEN for value in ids[lanes * rows :]
    ):
        raise RuntimeError(f"lane pass row token lanes hold {ids}, expected {lanes} x {rows} ids then the sentinel")
    for lane, block in enumerate(tokens):
        expected = (next_token[lane], first_draft[lane])
        if block[:2] != expected:
            raise RuntimeError(f"lane {lane} pass row token lanes start {block[:2]}, its verify row says {expected}")
    return tokens


def read_lane_pass_row(
    verify: Qwen38TTNNMTPLaneVerifyState, draft: Qwen38TTNNMTPLaneDraftState
) -> tuple[Qwen38TTNNLaneVerifyReadback, tuple[tuple[int, ...], ...]]:
    """Host readback (outside any trace, after a lane verify and the draft that followed it) of the pass row from
    coordinate 0: the verify's per-lane ``[a_u, t'_u, d_1'_u, argmaxes, alignment]`` and every lane's assembled next
    verify tokens ``[t'_u, d_{u,1} .. d_{u,k}]`` (whose first two must be the verify's ``t'_u`` and ``d_1'_u``)."""

    return parse_lane_pass_row(verify, ttnn.to_torch(ttnn.get_device_tensors(draft.pass_row)[0]))


def enqueue_lane_pass_row_read(draft: Qwen38TTNNMTPLaneDraftState) -> tuple[Any, Any]:
    """The async form of :func:`read_lane_pass_row`'s copy (device 0's shard of the pass row): a non-blocking copy into
    a fresh host tensor of NaNs, then an event on cq 0 after it.  Returns ``(host, event)``; the caller waits with
    :func:`wait_lane_pass_row`, then ``parse_lane_pass_row(verify, ttnn.to_torch(host))``."""

    shard = ttnn.get_device_tensors(draft.pass_row)[0]
    blank = torch.full((1, 1, 1, lane_pass_row_width(draft.lanes)), float("nan"))
    host = ttnn.from_torch(blank, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT)
    ttnn.copy_device_to_host_tensor(shard, host, blocking=False)
    return host, ttnn.record_event(draft.pass_row.device(), cq_id=0)


def wait_lane_pass_row(host, event) -> None:
    """Wait for the copy :func:`enqueue_lane_pass_row_read` started.  A sleeping wait lets the CPU clock drop, and the
    host work between two passes then runs at a fraction of its speed, so this polls the row (every value it can hold
    is an integer) and gives the interpreter lock away between polls; the event then covers the whole copy."""

    deadline = time.monotonic() + PASS_ROW_SPIN_SECONDS
    while math.isnan(host.to_numpy().item(0)) and time.monotonic() < deadline:
        time.sleep(0)
    ttnn.event_synchronize(event)


def enqueue_row_read(row) -> Any:
    """A non-blocking copy of ``row`` (device 0's shard of an FP32 row of integers) into a fresh host tensor of NaNs, for
    :func:`wait_row`."""

    shard = ttnn.get_device_tensors(row)[0]
    host = ttnn.from_torch(torch.full(_shape(shard), float("nan")), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT)
    ttnn.copy_device_to_host_tensor(shard, host, blocking=False)
    return host


def wait_row(host) -> np.ndarray:
    """Poll the copy of :func:`enqueue_row_read` (see :func:`wait_lane_pass_row`) until every value landed; its values. No
    event: one would sit in the queue between two traces."""

    deadline = time.monotonic() + PASS_ROW_SPIN_SECONDS
    while np.isnan(host.to_numpy()).any():
        if time.monotonic() > deadline:
            raise TimeoutError(f"a row of the lane pass did not land in {PASS_ROW_SPIN_SECONDS} s")
        time.sleep(0)
    return host.to_numpy().reshape(-1)


# --------------------------------------------------------------------------- the pass loop


@dataclass(frozen=True)
class Qwen38TTNNMTPLaneTraces:
    """The captured traces of a lane chain (the B=1 split form): ``verify_first`` (``catch_up=False``,
    ``land_accept=True``), ``commit``, ``draft``.  ``verify_head``: the verify's ops ahead of the PLE layer when they
    are a trace of their own (``verify_first`` is then the rest), launched while the host looks the PLE rows up."""

    verify_first: int
    commit: int
    draft: int
    verify_head: int | None = None

    @property
    def verify_ids(self) -> tuple[int, ...]:
        """The verify's traces in replay order."""

        return (self.verify_first,) if self.verify_head is None else (self.verify_head, self.verify_first)


@dataclass(frozen=True)
class Qwen38TTNNMTPLanePassRecord:
    """One pass of every lane: the host-mirrored start positions, the R verify tokens per lane, the accept counts,
    the ``a_u + 1`` committed ids, the R argmaxes and alignment argmaxes per lane, the next tokens the draft
    assembled (None until :meth:`Qwen38TTNNMTPLaneChain.settle`, when the pass landed ahead of its draft), and the wall of
    every segment in ns (``commit_enqueue`` or ``commit_replay``, ``ple_rows``,
    ``verify_enqueue`` / ``draft_enqueue`` or the ``_replay`` forms, ``readback``; the bootstrap pass has
    ``host_inputs`` instead of the first two)."""

    index: int
    positions: tuple[int, ...]
    tokens: tuple[tuple[int, ...], ...]
    accepted: tuple[int, ...]
    committed: tuple[tuple[int, ...], ...]
    argmaxes: tuple[tuple[int, ...], ...]
    alignment_argmaxes: tuple[tuple[int, ...], ...]
    next_token: tuple[int, ...]
    first_draft: tuple[int, ...]
    next_tokens: tuple[tuple[int, ...], ...] | None
    segments_ns: dict[str, int]
    width: int = 0  # the lane width of the trace set that ran the pass (0: a record of a chain without width sets)
    context: int = 0  # the scored context of that set (0: the model's allocation)


@dataclass
class Qwen38TTNNMTPLanePending:
    """A lane pass launched by :meth:`Qwen38TTNNMTPLaneChain.step_enqueue` and not yet landed: the width set that runs
    it, its verify tokens, the host-mirrored start positions, the segment walls so far, and the pass row's async read
    (``host`` and ``event``; both None when the pass reads it blocking at :meth:`~Qwen38TTNNMTPLaneChain.finish`).
    ``verify_row``: the verify row's own async read; the pass then lands on it, ahead of its draft, and ``host`` has no
    event."""

    current: Qwen38TTNNMTPLaneWidthSet
    tokens: Any
    positions: tuple[int, ...]
    segments: dict[str, int]
    host: Any = None
    event: Any = None
    verify_row: Any = None


@dataclass
class Qwen38TTNNMTPLaneWidthSet:
    """The device side of one lane width: the lane verify / draft states the traces were captured on (the parent's own
    for the full width, a width view's for a narrower one) and the captured traces.  ``view`` is the
    :class:`Qwen38TTNNMTPLaneWidthView` container of a narrow width (None for the full width); ``output`` the verify
    trace's output (its readback tensor).  ``context`` is the context the set scores (0: the model's allocation); a
    context-width set holds the base width's states with the QSA constants rebuilt at ``context``
    (``context_view``, a :class:`Qwen38TTNNMTPLaneContextView`) and shares the base set's commit trace."""

    width: int
    verify: Qwen38TTNNMTPLaneVerifyState
    draft: Qwen38TTNNMTPLaneDraftState
    traces: Qwen38TTNNMTPLaneTraces
    view: Any = None
    output: Any = None
    context: int = 0
    context_view: Any = None


class Qwen38TTNNMTPLaneChain:
    """The lane pass loop over the three traces (``mtp_v2.Qwen38TTNNMTPChain`` with per-lane bookkeeping).

    Per pass: the commit trace enqueued non-blocking, every lane's R n-gram rows looked up and uploaded, the verify and
    the next draft enqueued, then one blocking readback of the pass row. ``replay`` is the caller's blocking replay,
    ``enqueue`` its non-blocking form (without it every trace replays blocking). A pass that would not fit any lane is
    refused, never truncated.

    With ``output`` (the full width's verify output) a pass can land on its verify row (``step_enqueue(drafts_later=
    True)``): what it committed is known while its draft runs, so the next pass's commit and first layer are launched
    behind that draft and the device does not wait for the host. The drafts follow at :meth:`settle`."""

    def __init__(
        self,
        model: Qwen38TTNNTextModel,
        verify: Qwen38TTNNMTPLaneVerifyState,
        draft: Qwen38TTNNMTPLaneDraftState,
        traces: Qwen38TTNNMTPLaneTraces,
        *,
        output: Qwen38TTNNVerifyOutput | None = None,
        replay: Callable[[int], Any],
        enqueue: Callable[[int], Any] | None = None,
        clock_ns: Callable[[], int] = time.monotonic_ns,
        observer: Callable[[str], Any] | None = None,
        next_tokens: Sequence[Sequence[int]] | None = None,
        width_sets: Mapping[int, Qwen38TTNNMTPLaneWidthSet] | None = None,
        context_sets: Mapping[tuple[int, int], Qwen38TTNNMTPLaneWidthSet] | None = None,
    ) -> None:
        _validate_lane_draft_state(model, verify, draft)
        if not isinstance(traces, Qwen38TTNNMTPLaneTraces) or not callable(replay):
            raise TypeError("the lane chain needs the captured traces and a replay callable")
        if (enqueue is not None and not callable(enqueue)) or (observer is not None and not callable(observer)):
            raise TypeError("enqueue and observer must be callables or None")
        self.model, self.verify, self.draft, self.traces = model, verify, draft, traces
        self.replay, self.enqueue, self.clock_ns, self.observer = replay, enqueue, clock_ns, observer
        # The trace sets by width: the full width is the parent's own (``verify`` / ``draft`` / ``traces``), a narrower
        # width a view of it.  Every host write and mirror stays on the parent; a pass runs on the smallest width above
        # its highest held lane, its commit on the width of the PREVIOUS pass (it reads the buffers that pass wrote).
        full = Qwen38TTNNMTPLaneWidthSet(verify.lanes, verify, draft, traces, output=output)
        self.width_sets: dict[int, Qwen38TTNNMTPLaneWidthSet] = {verify.lanes: full}
        for width, width_set in (width_sets or {}).items():
            if width_set.width != width or width_set.verify.parent is not verify or not 1 < width < verify.lanes:
                raise ValueError(f"width set {width} is not a width view of the {verify.lanes}-lane parent")
            self.width_sets[int(width)] = width_set
        # The context-width sets by (width, context): a narrower scored context of a width's states.  The commit trace
        # is the width's own (the commit reads no context-bound constant), so the commit after a pass of a context set
        # is the base set's and a context set captures no commit.
        self.context_sets: dict[tuple[int, int], Qwen38TTNNMTPLaneWidthSet] = {}
        for (width, context), context_set in (context_sets or {}).items():
            base = self.width_sets.get(width)
            if (
                base is None
                or context_set.width != width
                or context_set.context != context
                or not 0 < context < model.allocated_context
                or context_set.traces.commit != base.traces.commit
            ):
                raise ValueError(f"context set ({width}, {context}) is not a context set of a width set of this chain")
            self.context_sets[(int(width), int(context))] = context_set
        self.prev_set: Qwen38TTNNMTPLaneWidthSet = full  # the pass before the first step is an 8-lane eager pass
        self.pass_set: Qwen38TTNNMTPLaneWidthSet = full  # the set of the pass in flight
        self.pending: Qwen38TTNNMTPLanePending | None = None  # the pass step_enqueue launched and finish has not landed
        self.drafts_later = False  # the pass in flight lands on its verify row
        self._drafting: Qwen38TTNNMTPLanePending | None = None  # a landed pass whose drafts are still to come
        self.held: list[int] | None = None  # lanes holding a request (None: the active lanes)
        self.records: list[Qwen38TTNNMTPLanePassRecord] = []
        self.active: list[int] = [1] * verify.lanes  # the host's copy of the device masks (:meth:`set_active`)
        self.commit_mask: list[int] = [
            1
        ] * verify.lanes  # the device's commit mask: the mask of the pass being committed
        # ``next_tokens``: the tokens an earlier (eager) pass assembled; the chain then continues with ``step``
        # (its commit replay commits that pass) instead of a bootstrap.
        self.next_tokens: tuple[tuple[int, ...], ...] | None = (
            None if next_tokens is None else tuple(tuple(int(t) for t in block) for block in next_tokens)
        )
        if self.next_tokens is not None and (
            len(self.next_tokens) != verify.lanes or any(len(block) != verify.rows for block in self.next_tokens)
        ):
            raise ValueError(f"next_tokens need {verify.lanes} lanes of {verify.rows} tokens, got {next_tokens!r}")

    @property
    def buckets(self) -> tuple[int, ...]:
        return tuple(sorted(self.width_sets))

    @property
    def contexts(self) -> tuple[int, ...]:
        return tuple(sorted({context for _, context in self.context_sets}))

    def set_held(self, held: Sequence[int] | None) -> None:
        """The lanes that hold a request (host mask; None: the active mask).  A pass runs on a width above every held
        lane: a parked lane's state is untouched only while it sits inside the width."""

        if held is None:
            self.held = None
            return
        flags = [int(flag) for flag in held]
        if len(flags) != self.verify.lanes or any(flag not in (0, 1) for flag in flags):
            raise ValueError(f"held needs {self.verify.lanes} 0/1 flags, got {held!r}")
        self.held = flags

    def width_for(self, active: Sequence[int] | None = None, held: Sequence[int] | None = None) -> int:
        """The smallest bucket width above the highest lane that is active or held (the smallest bucket for none)."""

        active = self.active if active is None else active
        held = self.held if held is None else held
        top = max((lane for lane, flag in enumerate(active) if flag), default=-1)
        if held is not None:
            top = max(top, max((lane for lane, flag in enumerate(held) if flag), default=-1))
        return next((width for width in self.buckets if width > top), self.buckets[-1])

    def _need_rows(self, width: int, active: Sequence[int], held: Sequence[int] | None) -> int | None:
        """The rows the longest active or held lane below ``width`` needs (its position plus
        :data:`LANE_CONTEXT_MARGIN`); None when no lane is active or held."""

        positions = self.verify.positions.positions
        needs = [
            positions[lane] + LANE_CONTEXT_MARGIN
            for lane in range(min(width, self.verify.lanes))
            if active[lane] or (held is not None and held[lane])
        ]
        return max(needs, default=None)

    def context_for(self, width: int, active: Sequence[int] | None = None, held: Sequence[int] | None = None) -> int:
        """The smallest context of a ``(width, context)`` set that covers the longest active or held lane below
        ``width``; 0 (the full width set) when no context set covers it or no lane is active or held."""

        need = self._need_rows(width, self.active if active is None else active, self.held if held is None else held)
        if need is None:
            return 0
        return next((context for context in self.contexts_of(width) if need <= context), 0)

    def contexts_of(self, width: int) -> tuple[int, ...]:
        """The contexts of the context sets of ``width``, ascending."""

        return tuple(sorted(context for set_width, context in self.context_sets if set_width == width))

    def drop_width(self, width: int) -> Qwen38TTNNMTPLaneWidthSet:
        """Forget a narrow width's set and its context sets (the session releases their traces and views).  Refused
        for the full width and for the width of the pass whose commit is still to come."""

        if width == self.verify.lanes or width not in self.width_sets:
            raise ValueError(f"cannot drop width {width} of {self.buckets}")
        if self.prev_set.width == width:
            raise RuntimeError(f"width {width} holds the pending commit of the last pass")
        for key in [key for key in self.context_sets if key[0] == width]:
            del self.context_sets[key]
        return self.width_sets.pop(width)

    def drop_context(self, width: int, context: int) -> Qwen38TTNNMTPLaneWidthSet:
        """Forget one context set (the session releases its traces and view).  Refused for the set of the pass whose
        commit is still to come."""

        if (width, context) not in self.context_sets:
            raise ValueError(f"no context set ({width}, {context}) of {sorted(self.context_sets)}")
        if self.prev_set is self.context_sets[(width, context)]:
            raise RuntimeError(f"context set ({width}, {context}) is the set of the last pass")
        return self.context_sets.pop((width, context))

    def _require_room(self) -> None:
        positions = self.verify.positions.positions
        if not verify_pass_fits_lanes(positions, self.active, self.model.allocated_context):
            raise RuntimeError(
                f"lane positions {positions} have no room for a verify pass in {self.model.allocated_context} rows"
            )

    def set_active(self, active: Sequence[int]) -> None:
        """The active mask of the coming pass (host write between passes): the commit mask stays the mask of the pass
        being committed (the previous one), so a lane parked now still commits its last real pass and a lane admitted
        now commits nothing (its accept count is -1).  A parked lane's state is bitwise held by the selects."""

        flags = [int(flag) for flag in active]
        if len(flags) != self.verify.lanes or any(flag not in (0, 1) for flag in flags):
            raise ValueError(f"active needs {self.verify.lanes} 0/1 flags, got {active!r}")
        write_lane_active(self.model, self.verify, flags, commit=self.active)
        self.commit_mask = list(self.active)
        self.active = flags

    def set_next_tokens(self, tokens_by_lane: Sequence[Sequence[int]]) -> None:
        """The host rewrites the next pass's token row and draft lanes (an admission's bootstrap block, a parked
        lane's held block) and takes them as the tokens the next ``step`` runs on."""

        self.settle()
        write_lane_tokens(self.model, self.verify, tokens_by_lane)
        self.next_tokens = tuple(tuple(int(token) for token in block) for block in tokens_by_lane)

    @property
    def next_tokens(self) -> tuple[tuple[int, ...], ...] | None:
        """The next pass's verify tokens per lane (:meth:`settle` first)."""

        self.settle()
        return self._next_tokens

    @next_tokens.setter
    def next_tokens(self, blocks: tuple[tuple[int, ...], ...] | None) -> None:
        self._next_tokens = blocks

    def settle(self) -> None:
        """Land the drafts of a pass that landed ahead of them: wait for its pass row and take the next tokens."""

        drafting, self._drafting = self._drafting, None
        if drafting is None:
            return

        def read():
            ids = wait_row(drafting.host)[lane_readback_width(drafting.current.width) :].tolist()
            return parse_lane_pass_tokens(ids, record.next_token, record.first_draft, drafting.current.verify)

        record, held = self.records[-1], drafting.tokens[drafting.current.width :]
        next_tokens = self._timed(drafting.segments, "drafts", read)
        self._next_tokens = (*next_tokens, *(tuple(int(t) for t in block) for block in held))
        self.records[-1] = replace(record, next_tokens=self._next_tokens)

    def _timed(self, segments: dict[str, int], name: str, action: Callable[[], Any]):
        if self.observer is not None:
            self.observer(name)
        started = self.clock_ns()
        result = action()
        segments[name] = self.clock_ns() - started
        return result

    def _pad_readback(self, readback, next_tokens, held_tokens, width: int):
        """A ``width``-lane readback as the 8-lane one the callers read: the lanes past the width did not run (accepted
        -1, no argmaxes; their held blocks stay what they were)."""

        lanes, extra = self.verify.lanes, self.verify.lanes - width
        held = [tuple(int(t) for t in block) for block in held_tokens]
        padded = Qwen38TTNNLaneVerifyReadback(
            accepted=(*readback.accepted, *([-1] * extra)),
            next_token=(*readback.next_token, *(held[lane][0] for lane in range(width, lanes))),
            first_draft=(*readback.first_draft, *(held[lane][1] for lane in range(width, lanes))),
            argmaxes=(*readback.argmaxes, *([()] * extra)),
            alignment_argmaxes=(*readback.alignment_argmaxes, *([()] * extra)),
        )
        return padded, (*(tuple(block) for block in next_tokens), *held[width:])

    def _select_set(self, force_width: int | None, force_context: int | None = None) -> Qwen38TTNNMTPLaneWidthSet:
        width = self.width_for() if force_width is None else force_width
        if width not in self.width_sets:
            raise ValueError(f"no trace set of width {width}: buckets {self.buckets}")
        top = max((lane for lane, flag in enumerate(self.active) if flag), default=-1)
        if self.held is not None:
            top = max(top, max((lane for lane, flag in enumerate(self.held) if flag), default=-1))
        if top >= width:
            raise RuntimeError(f"lane {top} is active or held, outside the width {width} of this pass")
        context = self.context_for(width) if force_context is None else force_context
        if not context:
            return self.width_sets[width]
        if (width, context) not in self.context_sets:
            raise ValueError(f"no context set ({width}, {context}): contexts {self.contexts_of(width)}")
        need = self._need_rows(width, self.active, self.held)
        if need is not None and need > context:
            raise RuntimeError(f"a lane needs {need} rows, past the {context} rows of the context set of this pass")
        return self.context_sets[(width, context)]

    def _launch_verify_head(self, current: Qwen38TTNNMTPLaneWidthSet, segments: dict[str, int]) -> None:
        """The verify's ops that need no PLE rows, launched ahead of the host's row lookup."""

        if current.traces.verify_head is not None:
            launch, form = (self.replay, "replay") if self.enqueue is None else (self.enqueue, "enqueue")
            self._timed(segments, f"verify_head_{form}", lambda: launch(current.traces.verify_head))

    def _launch_pass(self, tokens, segments: dict[str, int], *, defer_read: bool) -> Qwen38TTNNMTPLanePending:
        current = self.pass_set  # the width set the pass runs on (picked by step_enqueue / bootstrap)
        positions = tuple(self.verify.positions.positions)
        launch, form = (self.replay, "replay") if self.enqueue is None else (self.enqueue, "enqueue")
        self._timed(segments, f"verify_{form}", lambda: launch(current.traces.verify_first))
        host = event = verify_row = None
        if defer_read and self.drafts_later:
            verify_row = enqueue_row_read(current.output.readback)
        self._timed(segments, f"draft_{form}", lambda: launch(current.traces.draft))
        if verify_row is not None:
            host = self._timed(segments, "readback_enqueue", lambda: enqueue_row_read(current.draft.pass_row))
        elif defer_read:
            host, event = self._timed(segments, "readback_enqueue", lambda: enqueue_lane_pass_row_read(current.draft))
        return Qwen38TTNNMTPLanePending(current, tokens, positions, segments, host, event, verify_row)

    def _land_pass(self, pending: Qwen38TTNNMTPLanePending) -> Qwen38TTNNMTPLanePassRecord:
        lanes = self.verify.lanes
        current, tokens, segments, positions = pending.current, pending.tokens, pending.segments, pending.positions
        width = current.width
        if pending.verify_row is not None:

            def read():
                row = torch.from_numpy(wait_row(pending.verify_row).copy())
                return parse_lane_readback(row, lanes=current.verify.lanes, rows=current.verify.rows), ()

        elif pending.event is None:
            read = lambda: read_lane_pass_row(current.verify, current.draft)  # noqa: E731
        else:

            def read():
                wait_lane_pass_row(pending.host, pending.event)
                return parse_lane_pass_row(current.verify, ttnn.to_torch(pending.host))

        readback, next_tokens = self._timed(segments, "readback", read)
        if width < lanes:
            readback, next_tokens = self._pad_readback(readback, next_tokens, tokens, width)
        if pending.verify_row is None:
            self._next_tokens = tuple(tuple(block) for block in next_tokens)
        else:
            self._drafting = pending
        # An inactive lane's rows are junk: it commits nothing and its position holds (the device advance is
        # (a_u + 1) * active_u); its readback fields are recorded as read.
        committed = tuple(
            tuple(readback.argmaxes[u][: readback.accepted[u] + 1]) if self.active[u] else () for u in range(lanes)
        )
        for lane, block in enumerate(committed):
            if self.active[lane] and (not block or block[-1] != readback.next_token[lane]):
                raise RuntimeError(
                    f"lane {lane} readback next token {readback.next_token[lane]} is not argmax {readback.accepted[lane]}"
                )
        commit_lane_verify_host(self.model, self.verify, [len(block) for block in committed])
        self.prev_set = current
        record = Qwen38TTNNMTPLanePassRecord(
            index=len(self.records),
            positions=positions,
            tokens=tuple(tuple(int(t) for t in block) for block in tokens),
            accepted=tuple(readback.accepted),
            committed=committed,
            argmaxes=readback.argmaxes,
            alignment_argmaxes=readback.alignment_argmaxes,
            next_token=tuple(readback.next_token),
            first_draft=tuple(readback.first_draft),
            next_tokens=None if self._drafting is not None else self._next_tokens,
            segments_ns=segments,
            width=width,
            context=current.context,
        )
        self.records.append(record)
        return record

    def _finish_pass(self, tokens, segments: dict[str, int]) -> Qwen38TTNNMTPLanePassRecord:
        return self._land_pass(self._launch_pass(tokens, segments, defer_read=False))

    def bootstrap(
        self,
        tokens_by_lane: Sequence[Sequence[int]],
        *,
        force_width: int | None = None,
        force_context: int | None = None,
    ) -> Qwen38TTNNMTPLanePassRecord:
        """The first traced pass after the imports: host-written ``[t_u, d_1 .. d_k]`` per lane (the caller's drafts,
        any exact ids) and the PLE rows, the verify (``catch_up=False`` form: the accept rows hold -1, nothing
        commits), then the draft of the next pass."""

        if self.records or self.next_tokens is not None:
            raise RuntimeError("the lane chain was already bootstrapped (or continues an eager pass)")
        if self.pending is not None:
            raise RuntimeError("a lane pass is pending: finish it before the bootstrap")
        self._require_room()
        current = self._select_set(force_width, force_context)
        segments: dict[str, int] = {}
        self._timed(segments, "host_inputs", lambda: write_lane_verify_inputs(self.model, self.verify, tokens_by_lane))
        self.pass_set = current
        self._launch_verify_head(current, segments)
        return self._finish_pass(tokens_by_lane, segments)

    def step(self, *, force_width: int | None = None, force_context: int | None = None) -> Qwen38TTNNMTPLanePassRecord:
        """One traced pass with a blocking readback: :meth:`finish` of :meth:`step_enqueue` (the pass row is read with
        the blocking :func:`read_lane_pass_row`, not the async copy)."""

        return self.finish(self.step_enqueue(force_width=force_width, force_context=force_context, defer_read=False))

    def step_enqueue(
        self,
        *,
        force_width: int | None = None,
        force_context: int | None = None,
        defer_read: bool = True,
        drafts_later: bool = False,
    ) -> Qwen38TTNNMTPLanePending:
        """The launch half of one traced pass on the tokens the previous pass assembled: commit, PLE rows, verify, draft,
        then (``defer_read``) the non-blocking copy of the pass row and its event.  The commit replays at the width of
        the PREVIOUS pass (``prev_set``), the verify and draft at this pass's width (:meth:`width_for`, or
        ``force_width``) and context (:meth:`context_for`, or ``force_context``).  The pass lands in :meth:`finish`;
        no other pass starts before it.  ``drafts_later``: :meth:`finish` lands it on its verify row, ahead of its draft;
        the previous pass's drafts, if they are still to come, land here behind the launch of the first layer."""

        if self._next_tokens is None and self._drafting is None:
            raise RuntimeError("bootstrap the lane chain first")
        if self.pending is not None:
            raise RuntimeError("a lane pass is pending: finish it before the next step_enqueue")
        self._require_room()
        current = self._select_set(force_width, force_context)
        segments: dict[str, int] = {}
        commit_trace = self.prev_set.traces.commit
        if self.enqueue is not None:
            self._timed(segments, "commit_enqueue", lambda: self.enqueue(commit_trace))
        else:
            self._timed(segments, "commit_replay", lambda: self.replay(commit_trace))
        if self.commit_mask != self.active:
            # The commit just launched used the mask of the pass it commits; from the next commit on the mask is this
            # pass's (the host write queues behind the commit). Left stale, a parked lane's junk pass would be
            # committed and an admitted lane's first pass never.
            self._timed(
                segments,
                "mask_refresh",
                lambda: write_lane_active(self.model, self.verify, self.active, commit=self.active),
            )
            self.commit_mask = list(self.active)
        if current.width > self.prev_set.width:
            # The previous (narrower) draft landed the sentinel past its lanes: the blocks of the lanes it did not run
            # come back from the host copy before this wider pass reads them (the held blocks, the same values).
            self._timed(segments, "widen_tokens", lambda: write_lane_tokens(self.model, self.verify, self.next_tokens))
        self._launch_verify_head(current, segments)
        ahead = {}
        if self._drafting is not None:  # its next token and first draft are known, the other drafts still run
            record = self.records[-1]
            known = [*zip(record.next_token, record.first_draft)][: min(current.width, self._drafting.current.width)]
            if len(known) == current.width:
                look_up = lambda: look_up_lane_ple_rows(self.model, self.verify, known)  # noqa: E731
                ahead = dict(ahead=self._timed(segments, "ple_rows_ahead", look_up))
        tokens = self.next_tokens
        # host rows only for the lanes the pass runs (a narrower view's alias takes them)
        view = current.verify if current.width < self.verify.lanes else None
        proofs: list[Any] = []
        self._timed(
            segments,
            "ple_rows",
            lambda: write_lane_ple_rows(self.model, self.verify, tokens, view=view, proofs=proofs, **ahead),
        )
        self.pass_set = current
        self.drafts_later = drafts_later and current.output is not None
        self.pending = self._launch_pass(tokens, segments, defer_read=defer_read)
        # the table files' identity proofs run beside the device; a failed one raises before the pass lands
        if proofs:
            lookup = self.model.layers[PLE_CHECKPOINT_LAYER].ple.resident_lookup
            self._timed(segments, "ple_proofs", lambda: lookup.prove_deferred(proofs))
        return self.pending

    def finish(self, pending: Qwen38TTNNMTPLanePending) -> Qwen38TTNNMTPLanePassRecord:
        """The landing half of a pass :meth:`step_enqueue` launched: wait the pass row's event, parse it, commit the host
        mirrors, record the pass."""

        if pending is not self.pending:
            raise RuntimeError("finish needs the pending pass step_enqueue returned (was it already finished?)")
        try:
            return self._land_pass(pending)
        finally:
            self.pending = None


# --------------------------------------------------------------------------- lifecycle: the MTP lane image
# An MTP lane's parked image is the lane's slice of every MTP-lane family as per-device host shards, written back
# through the import's landing forms. It holds the derived histories (no phase-bound ring, no residue conversion) and
# only the used KV prefix, which is exact because rows at or past the committed position are rewritten before any
# sparse row can name them. Eager, never traced: warm every eviction and import before the captures.


@dataclass
class Qwen38MTPLaneImage:
    """One lane's image on the host: per family the per-device torch shards (``kv[i][d]`` = QSA layer i's slab rows
    ``[0, kv_rows)`` on device d; ``compressed[i][d]`` its whole compressed cache; ``recurrent[j][d]`` GDN layer j's
    ``[H, 128, 128]`` fp32; ``gdn_history[j][d]`` its three FIR rows; ``raw_history[i][d]`` QSA layer i's three raw
    history rows; ``alignment_*`` the MTP layer's; ``ple_history[d]`` the nine slots ``[9, 4, 640]``), the position,
    the PLE n-gram context and the accept count the lane parks with.  An image of a lane on shared pools holds no KV
    and no compressed rows (``kv``, ``compressed``, ``alignment_kv``, ``alignment_compressed`` empty, ``kv_rows`` 0):
    the blocks stay in the pools under the request's page-table row."""

    position: int
    kv_rows: int
    ple_context: tuple[int, int] | None
    accepted: int
    kv: list[list[torch.Tensor]]
    compressed: list[list[torch.Tensor]]
    recurrent: list[list[torch.Tensor]]
    gdn_history: list[list[torch.Tensor]]
    raw_history: list[list[torch.Tensor]]
    alignment_kv: list[torch.Tensor] | None
    alignment_compressed: list[torch.Tensor] | None
    alignment_raw_history: list[torch.Tensor]
    ple_history: list[torch.Tensor]
    rope_shift: int = 0  # the lane's rotary shift (mrope; 0 for text)

    def digest(self) -> str:
        """sha256 over the committed state's bytes and the host record: the KV rows below the position, the compressed
        rows of the complete blocks below it (``position // 4``; the open block and the ones past it are rewritten by
        the lane's next pass, and a parked lane's redirected verify pools junk into them), the recurrent states and the
        history rows whole.  Two images of one committed state are equal iff equal here."""

        digest = hashlib.sha256(
            f"{self.position}:{self.kv_rows}:{self.ple_context}:{self.accepted}:{self.rope_shift}".encode()
        )
        blocks = self.position // qsa_module.COMPRESS_RATIO

        def update(shard: torch.Tensor) -> None:
            digest.update(shard.contiguous().view(torch.uint8).numpy().tobytes())

        for shards in (*self.kv, *(() if self.alignment_kv is None else (self.alignment_kv,))):
            for shard in shards:
                update(shard[:, :, : self.position])
        for shards in (*self.compressed, *(() if self.alignment_compressed is None else (self.alignment_compressed,))):
            for shard in shards:
                update(shard[:, :, :blocks])
        for family in (
            self.recurrent,
            self.gdn_history,
            self.raw_history,
            [self.alignment_raw_history],
            [self.ple_history],
        ):
            for shards in family:
                for shard in shards:
                    update(shard)
        return digest.hexdigest()


def _read_shards(tensor) -> list[torch.Tensor]:
    """A small device tensor's per-device torch shards; the tensor is released."""

    shards = [ttnn.to_torch(shard).clone() for shard in ttnn.get_device_tensors(tensor)]
    _deallocate(tensor)
    return shards


def _lane_slice(tensor, lane_axis: int, lane: int, *, rows: int | None = None, row_axis: int = 2):
    """Lane ``lane`` of ``tensor`` along ``lane_axis`` (rows ``[0, rows)`` along ``row_axis`` when given), owned."""

    start, end = [0] * 4, list(_shape(tensor))
    start[lane_axis], end[lane_axis] = lane, lane + 1
    if rows is not None:
        end[row_axis] = rows
    return slice_owned(tensor, start, end)


def kv_image_rows(position: int, allocated_context: int) -> int:
    """The KV rows an image carries: the committed prefix rounded up to whole import chunks (rows past the
    position are junk the next pass rewrites; whole chunks are what the slab write lands)."""

    chunk = kv_scratch_rows(allocated_context)
    rows = -(-max(1, int(position)) // chunk) * chunk
    return min(rows, allocated_context)


def _upload_shards(mesh_device, shards: Sequence[torch.Tensor], dtype, layout, shard_dim: int | None):
    """The per-device shards back on the mesh as one device tensor (sharded along ``shard_dim`` or replicated)."""

    if shard_dim is None:
        host = shards[0]
        mapper = replicate_tensor_2d_mesh_mapper(mesh_device)
    else:
        host = torch.cat(list(shards), dim=shard_dim)
        mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, shard_dim))
    return ttnn.from_torch(
        host, dtype=dtype, layout=layout, device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mapper
    )


def _qsa_lane_layers(verify: Qwen38TTNNMTPLaneVerifyState) -> list[Qwen38TTNNMTPLaneLayerState]:
    return [s for s in verify.layers if isinstance(s.attention_state, qsa_module.Qwen38TTNNQSALaneState)]


def _gdn_lane_layers(verify: Qwen38TTNNMTPLaneVerifyState) -> list[Qwen38TTNNMTPLaneLayerState]:
    return [s for s in verify.layers if not isinstance(s.attention_state, qsa_module.Qwen38TTNNQSALaneState)]


def evict_lane(
    model: Qwen38TTNNTextModel, verify: Qwen38TTNNMTPLaneVerifyState, lane: int, *, accepted: int
) -> Qwen38MTPLaneImage:
    """Lane ``lane``'s image to the host (outside any trace, between passes, after the host commit of the last pass
    the lane ran): its KV prefix rows, compressed caches, recurrent states, FIR / raw / PLE history rows, position,
    n-gram context and ``accepted`` (the accept count the lane parks with: -1 for a lane whose last pass is already
    committed).  The device state is left as it is.  On shared pools the image holds no KV and no compressed rows (the
    pools keep them; the caller keeps the request's blocks)."""

    _validate_lane_verify_state(model, verify)
    _require_parent(verify, "evict_lane")
    if isinstance(lane, bool) or type(lane) is not int or not 0 <= lane < verify.lanes:
        raise ValueError(f"lane must be an int in [0, {verify.lanes}), got {lane!r}")
    context = model.allocated_context
    position = int(verify.positions.positions[lane])
    shared = lane_verify_paged(verify)
    kv_rows = 0 if shared else kv_image_rows(position, context)
    width = 2 * qsa_module.HEAD_DIM
    history_rows = gdn_module.CONV_HISTORY_ROWS

    def kv_rows_of(state):
        base = lane * context
        return _read_shards(slice_owned(state.packed_kv_cache, (0, 0, base, 0), (1, 1, base + kv_rows, width)))

    def raw_history_of(rows_state):
        return _read_shards(_lane_slice(rows_state.raw_history, 1, lane, rows=qsa_module.RAW_HISTORY_ROWS))

    qsa_layers, gdn_layers = _qsa_lane_layers(verify), _gdn_lane_layers(verify)
    alignment = verify.alignment.layer_state
    ple_state = verify.layers[PLE_CHECKPOINT_LAYER].ple

    def gdn_image(layer_state):
        rows_state, buffers = layer_state.attention_rows, _gdn_lane_buffers(layer_state)
        if isinstance(buffers, fused.gdn_rows_solve.LaneBuffers):
            return buffers.settled(layer_state.attention_state.recurrent, rows_state.history, lane)
        if buffers is not None:  # the last pass's counted rows are not in the device state yet
            return fused.gdn_lanes.settled_lane(
                layer_state.attention_state.recurrent, rows_state.history, rows_state.qkv, buffers, lane
            )
        return (
            _read_shards(_lane_slice(layer_state.attention_state.recurrent, 0, lane)),
            _read_shards(_lane_slice(rows_state.history, 1, lane, rows=history_rows)),
        )

    gdn_images = [gdn_image(layer_state) for layer_state in gdn_layers]
    image = Qwen38MTPLaneImage(
        position=position,
        kv_rows=kv_rows,
        ple_context=ple_state.token_contexts[lane],
        accepted=int(accepted),
        rope_shift=int(verify.positions.shifts[lane]),
        kv=[] if shared else [kv_rows_of(s.attention_state) for s in qsa_layers],
        compressed=(
            []
            if shared
            else [_read_shards(_lane_slice(s.attention_state.compressed_index_cache, 0, lane)) for s in qsa_layers]
        ),
        recurrent=[states for states, _ in gdn_images],
        gdn_history=[histories for _, histories in gdn_images],
        raw_history=[raw_history_of(s.attention_rows) for s in qsa_layers],
        alignment_kv=None if shared else kv_rows_of(alignment.attention_state),
        alignment_compressed=(
            None if shared else _read_shards(_lane_slice(alignment.attention_state.compressed_index_cache, 0, lane))
        ),
        alignment_raw_history=raw_history_of(alignment.attention_rows),
        ple_history=_read_shards(_lane_slice(ple_state.history, 0, lane)),
    )
    return image


def readmit_lane(
    model: Qwen38TTNNTextModel, verify: Qwen38TTNNMTPLaneVerifyState, lane: int, image: Qwen38MTPLaneImage
) -> None:
    """``image`` into lane ``lane`` (outside any trace, between passes): every family through the import's landing
    forms, then the lane's position and n-gram context.  The caller writes the accept count (``image.accepted``, -1
    for a seeded lane), the active mask and the lane's next tokens before the next pass.

    On shared pools (``lane_verify_paged``) the image holds no KV or compressed rows and none is landed: the pools
    keep them.  The caller must write the lane's page-table row (:func:`write_lane_page_table`: the request's blocks;
    the row is all zeros while the lane is parked or released) before the next pass."""

    _validate_lane_verify_state(model, verify)
    _require_parent(verify, "readmit_lane")
    if isinstance(lane, bool) or type(lane) is not int or not 0 <= lane < verify.lanes:
        raise ValueError(f"lane must be an int in [0, {verify.lanes}), got {lane!r}")
    if not isinstance(image, Qwen38MTPLaneImage):
        raise TypeError("readmit_lane takes a Qwen38MTPLaneImage")
    mesh, context = model.mesh_device, model.allocated_context
    lanes = verify.lanes
    chunk = kv_scratch_rows(context)
    shared = lane_verify_paged(verify)
    if shared and (image.kv or image.compressed or image.alignment_kv is not None or image.kv_rows):
        raise ValueError("an image carrying KV or compressed rows cannot be re-admitted into lanes on shared pools")
    if not shared and image.alignment_kv is None:
        raise ValueError("an image without KV rows cannot be re-admitted into flat lanes")
    if image.kv_rows % chunk or image.kv_rows > context:
        raise ValueError(f"image KV rows {image.kv_rows} are not whole {chunk}-row chunks of the {context}-row lane")
    width = 2 * qsa_module.HEAD_DIM
    dram = ttnn.DRAM_MEMORY_CONFIG
    bf16, tile, row_major = ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT

    def land_kv(state, shards):
        for start in range(0, image.kv_rows, chunk):
            part = _upload_shards(mesh, [s[:, :, start : start + chunk] for s in shards], bf16, row_major, 1)
            result = ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                state.packed_kv_cache, part, 0, 0, 1, lane * context + start, qsa_module.STAGING_AXIS
            )
            if result is not None and _tensor_key(result) != _tensor_key(state.packed_kv_cache):
                raise RuntimeError(f"lane {lane} image KV rows {start}..{start + chunk} did not land")
            _deallocate(part)

    def land_rows(target, shards, rows: int, width_: int, shard_dim: int | None, label: str):
        # ``rows`` real rows padded to the tile with zeros, landed at the lane's batch index through the tile view.
        padded = [torch.zeros((1, 1, CHUNK_ROWS, s.shape[-1]), dtype=s.dtype) for s in shards]
        for pad, s in zip(padded, shards):
            pad[0, 0, :rows] = s.reshape(rows, s.shape[-1])
        part = _upload_shards(mesh, padded, bf16, tile, shard_dim)
        _fill_lane(ttnn.experimental.view(target, (lanes, 1, CHUNK_ROWS, width_)), part, lane, label=label)
        _deallocate(part)

    qsa_layers, gdn_layers = _qsa_lane_layers(verify), _gdn_lane_layers(verify)
    for index, layer_state in enumerate(qsa_layers):
        state = layer_state.attention_state
        if not shared:
            land_kv(state, image.kv[index])
            part = _upload_shards(mesh, image.compressed[index], bf16, tile, None)
            _fill_lane(state.compressed_index_cache, part, lane, label=f"lane {lane} image compressed {index}")
            _deallocate(part)
        land_rows(
            layer_state.attention_rows.raw_history,
            image.raw_history[index],
            qsa_module.RAW_HISTORY_ROWS,
            qsa_module.INDEX_HEAD_DIM,
            None,
            f"lane {lane} image raw history {index}",
        )
    for index, layer_state in enumerate(gdn_layers):
        state = layer_state.attention_state
        part = _upload_shards(mesh, image.recurrent[index], ttnn.float32, tile, 1)
        filled = ttnn.experimental.view(part, (1, 1, RECURRENT_ROWS, gdn_module.HEAD_DIM))
        _fill_lane(
            ttnn.experimental.view(state.recurrent, (lanes, 1, RECURRENT_ROWS, gdn_module.HEAD_DIM)),
            filled,
            lane,
            label=f"lane {lane} image recurrent {index}",
        )
        _deallocate(part)
        rows_state = layer_state.attention_rows
        land_rows(
            rows_state.history,
            image.gdn_history[index],
            gdn_module.CONV_HISTORY_ROWS,
            _shape(rows_state.history)[3],
            3,
            f"lane {lane} image FIR history {index}",
        )
    alignment = verify.alignment.layer_state
    if not shared:
        land_kv(alignment.attention_state, image.alignment_kv)
        part = _upload_shards(mesh, image.alignment_compressed, bf16, tile, None)
        _fill_lane(
            alignment.attention_state.compressed_index_cache,
            part,
            lane,
            label=f"lane {lane} image alignment compressed",
        )
        _deallocate(part)
    land_rows(
        alignment.attention_rows.raw_history,
        image.alignment_raw_history,
        qsa_module.RAW_HISTORY_ROWS,
        qsa_module.INDEX_HEAD_DIM,
        None,
        f"lane {lane} image alignment raw history",
    )
    ple_state = verify.layers[PLE_CHECKPOINT_LAYER].ple
    history_view = ttnn.experimental.view(
        ple_state.history, (lanes * CONV_STATE_LENGTH, 1, *tuple(_shape(ple_state.history))[2:])
    )
    for slot in range(CONV_STATE_LENGTH):
        part = _upload_shards(mesh, [s[:, slot : slot + 1] for s in image.ple_history], bf16, tile, 3)
        _fill_lane(history_view, part, lane * CONV_STATE_LENGTH + slot, label=f"lane {lane} image PLE slot {slot}")
        _deallocate(part)
    contexts = list(ple_state.token_contexts)
    contexts[lane] = None if image.ple_context is None else tuple(int(v) for v in image.ple_context)
    ple_state.token_contexts = tuple(contexts)
    ple_state.validate()
    verify.positions.write_lane(lane, image.position, image.rope_shift)
    verify.pass_contexts[lane] = (contexts[lane],) * (verify.rows + 1)

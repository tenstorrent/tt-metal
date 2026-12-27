# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Exact host-lookup/device-compute PLE for Qwen3.8-Flash-Next.

The 51.2B-parameter n-gram table stays on the host: one token's sixteen 160-wide rows are read, concatenated and
uploaded as four 640-wide ROW_MAJOR BF16 shards, which the captured body tilizes first. Projection, gating, dilated
convolution and residual arithmetic run on the 1x4 mesh.
"""

from __future__ import annotations

import ctypes
import functools
import mmap
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.checkpoint import (
    INDEX_SHA256,
    Qwen38Checkpoint,
    Qwen38CheckpointRowReader,
)
from models.demos.blackhole.qwen38_flash_next.reference import ngram_token_ids
from models.demos.blackhole.qwen38_flash_next.tp import TP_SIZES
from models.demos.blackhole.qwen38_flash_next.tt.ple import Qwen38HostPLEEmbedding, Qwen38PLEWeights
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import (
    LONG_CHUNK_ROWS,
    MESH_SHAPE,
    TP_SIZE,
    Qwen38MeshContract,
    TensorPlacement,
    is_slab_rows,
    replicate_tensor_2d_mesh_mapper,
    require_lane_count,
    slab_l1_memory_config,
    slab_working_memory_config,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import (
    dram_sharded_matmul_configs,
    dram_sharded_weight_memory_config,
    qualify_decode_dram_workers,
    validate_dram_sharded_weight,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import slab_ple
from models.demos.blackhole.qwen38_flash_next.ttnn.gdn import Qwen38TTNNRowsSelectors, Qwen38TTNNRowsSelectorsLanes
from models.demos.blackhole.qwen38_flash_next.ttnn.prefill_dense import wide_prefill_matmul_program_config

TP_AXIS = 1
HIDDEN_SIZE = 2560
LOCAL_HIDDEN_SIZE = HIDDEN_SIZE // TP_SIZE
RESIDUAL_BRANCHES = 4
RESIDUAL_WIDTH = RESIDUAL_BRANCHES * HIDDEN_SIZE
EMBEDDING_WIDTH = 2560
NGRAM_SIZE = 3
CONV_KERNEL_SIZE = 4
CONV_DILATION = NGRAM_SIZE
CONV_STATE_LENGTH = (CONV_KERNEL_SIZE - 1) * CONV_DILATION
RMS_NORM_EPS = 1.0e-6
# Table reads of at least this many distinct rows (prompt batches) fault with read-around; smaller reads without.
PLE_READ_AROUND_MIN_ROWS = 1024
# Smaller reads first ask for every row's page at once (MADV_WILLNEED), so cold rows read from disk concurrently
# instead of one fault at a time (QWEN38_PLE_PAGE_IN=0: fault each row in turn).
PLE_PAGE_IN = os.environ.get("QWEN38_PLE_PAGE_IN", "1") != "0"
FEW_TOKENS = 5  # up to a verify pass's rows: see _lookup_few
RESIDUAL_LOCAL_SHAPE = (1, 1, RESIDUAL_BRANCHES, LOCAL_HIDDEN_SIZE)
# At TP=4 the one-row decode projections stream DRAM-sharded copies of the key and value weights
# (QWEN38_PLE_DRAM_SHARDED=0: the interleaved weights, as the rows path).
PLE_DRAM_SHARDED_ENV = "QWEN38_PLE_DRAM_SHARDED"
KEY_DECODE_WORKERS_PER_BANK = 2
DECODE_ACTIVATION_CORES = 8


def _key_decode_workers(mesh_device) -> int:
    return qualify_decode_dram_workers(mesh_device, KEY_DECODE_WORKERS_PER_BANK)[0]


def _shape(tensor) -> tuple[int, ...]:
    return tuple(int(value) for value in tensor.shape)


def _tensor_key(tensor) -> tuple[str, int]:
    tensor_id = getattr(tensor, "tensor_id", None)
    if callable(tensor_id):
        tensor_id = tensor_id()
    return ("ttnn", int(tensor_id)) if tensor_id is not None else ("python", id(tensor))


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


def _copy_inplace(source, target, *, label: str) -> None:
    target_key = _tensor_key(target)
    copied = ttnn.copy(source, target)
    if _tensor_key(target) != target_key:
        raise RuntimeError(f"{label} changed the persistent target address")
    if copied is not None and _tensor_key(copied) != target_key:
        raise RuntimeError(f"{label} returned a different tensor")


def _require_hex_revision(value: str, *, label: str) -> None:
    if len(value) != 40 or any(character not in "0123456789abcdef" for character in value):
        raise ValueError(f"{label} must be a lowercase 40-hex revision, got {value!r}")


def _cache_directory(
    root: str | Path,
    checkpoint: Qwen38Checkpoint,
    mesh_contract: Qwen38MeshContract,
    tt_metal_sha: str,
) -> Path:
    _require_hex_revision(tt_metal_sha, label="tt_metal_sha")
    physical = "-".join(str(value) for value in mesh_contract.physical_ids)
    path = (
        Path(root).resolve()
        / "ple"
        / f"index-{INDEX_SHA256}"
        / f"config-{checkpoint.config.config_sha256}"
        / f"tt-metal-{tt_metal_sha}"
        / f"mesh-1x{TP_SIZE}-physical-{physical}"
        / "layer-01"
    )
    path.mkdir(parents=True, exist_ok=True)
    return path


def _validate_source(weights: Qwen38PLEWeights, checkpoint: Qwen38Checkpoint) -> None:
    config = checkpoint.config
    exact = {
        "layer_idx": (weights.layer_idx, 1),
        "hidden_size": (weights.hidden_size, HIDDEN_SIZE),
        "residual_branches": (weights.residual_branches, RESIDUAL_BRANCHES),
        "embedding_width": (weights.embedding_width, EMBEDDING_WIDTH),
        "conv_kernel": (weights.conv_kernel, CONV_KERNEL_SIZE),
        "conv_dilation": (weights.conv_dilation, CONV_DILATION),
        "rms_norm_eps": (weights.rms_norm_eps, RMS_NORM_EPS),
        "config_ple_layer": (config.ple_checkpoint_layer, 1),
        "config_ngram_size": (config.ngram_size, NGRAM_SIZE),
        "config_heads_per_ngram": (config.heads_per_ngram, 8),
        "config_ngram_shards": (config.ngram_shards, 128),
    }
    for name, (actual, expected) in exact.items():
        if actual != expected:
            raise ValueError(f"pinned PLE {name} must be {expected!r}, got {actual!r}")


def _prepare_key_weight(source: torch.Tensor) -> torch.Tensor:
    """Reorder N so each mesh column receives all four local branch slices."""

    branches = source.reshape(RESIDUAL_BRANCHES, HIDDEN_SIZE, EMBEDDING_WIDTH)
    local_weights = []
    for device_index in range(TP_SIZE):
        start = device_index * LOCAL_HIDDEN_SIZE
        end = start + LOCAL_HIDDEN_SIZE
        local = branches[:, start:end, :].reshape(RESIDUAL_BRANCHES * LOCAL_HIDDEN_SIZE, EMBEDDING_WIDTH)
        local_weights.append(local.transpose(0, 1).contiguous())
    result = torch.cat(local_weights, dim=1).reshape(1, 1, EMBEDDING_WIDTH, RESIDUAL_WIDTH)
    if tuple(result.shape) != (1, 1, EMBEDDING_WIDTH, RESIDUAL_WIDTH):
        raise AssertionError("PLE key packing changed shape")
    return result


_MADV_POPULATE_READ = 22


@dataclass(frozen=True)
class Qwen38TTNNPLEWeights:
    """Resident BF16 weights for the one exact PLE layer."""

    key: Any
    value: Any
    norm_key: Any
    norm_query: Any
    norm_conv: Any
    conv_taps: tuple[Any, Any, Any, Any]
    replicated_anchor: Any
    layer_index: int
    key_decode: Any = None
    value_decode: Any = None

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: Qwen38Checkpoint,
        mesh_device,
        mesh_contract: Qwen38MeshContract,
        cache_root: str | Path,
        *,
        tt_metal_sha: str,
    ) -> "Qwen38TTNNPLEWeights":
        mesh_contract.validate_mesh(mesh_device)
        source = Qwen38PLEWeights.from_checkpoint(checkpoint)
        _validate_source(source, checkpoint)
        cache = _cache_directory(cache_root, checkpoint, mesh_contract, tt_metal_sha)
        output_mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 3))

        def upload(value: torch.Tensor, name: str, mapper=output_mapper, *, dtype=ttnn.bfloat16):
            host_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
            return ttnn.as_tensor(
                value.to(host_dtype).contiguous(),
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=mapper,
                cache_file_name=cache / name,
            )

        key_host = _prepare_key_weight(source.key)
        value_host = source.value.transpose(0, 1).reshape(1, 1, EMBEDDING_WIDTH, HIDDEN_SIZE)
        key = upload(key_host, "key.bf16")
        value = upload(value_host, "value.bf16")
        key_decode = value_decode = None
        if TP_SIZE == 4 and os.environ.get(PLE_DRAM_SHARDED_ENV, "1") != "0":
            key_workers = _key_decode_workers(mesh_device)
            key_decode = ttnn.as_tensor(
                key_host.to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=dram_sharded_weight_memory_config(
                    mesh_device,
                    EMBEDDING_WIDTH,
                    RESIDUAL_WIDTH // TP_SIZE,
                    num_workers_per_dram_bank=key_workers,
                ),
                mesh_mapper=output_mapper,
                cache_file_name=cache / f"key_dram_sharded_w{key_workers}.bf16",
            )
            value_decode = ttnn.as_tensor(
                value_host.to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=dram_sharded_weight_memory_config(
                    mesh_device, EMBEDDING_WIDTH, LOCAL_HIDDEN_SIZE, num_workers_per_dram_bank=key_workers
                ),
                mesh_mapper=output_mapper,
                cache_file_name=cache / f"value_dram_sharded_w{key_workers}.bf16",
            )
        # Qwen4ExpTextRMSNorm is zero-centred: the checkpoint stores the
        # additive offset while TTNN rms_norm consumes the effective scale.
        norm_key = upload(
            (1.0 + source.norm_key.float()).reshape(1, 1, RESIDUAL_BRANCHES, HIDDEN_SIZE),
            "norm-key.fp32",
            dtype=ttnn.float32,
        )
        norm_query = upload(
            (1.0 + source.norm_query.float()).reshape(1, 1, RESIDUAL_BRANCHES, HIDDEN_SIZE),
            "norm-query.fp32",
            dtype=ttnn.float32,
        )
        norm_conv = upload(
            (1.0 + source.norm_conv.float()).reshape(1, 1, RESIDUAL_BRANCHES, HIDDEN_SIZE),
            "norm-conv.fp32",
            dtype=ttnn.float32,
        )
        conv = source.conv.reshape(RESIDUAL_BRANCHES, HIDDEN_SIZE, CONV_KERNEL_SIZE)
        conv_taps = tuple(
            upload(conv[:, :, tap].reshape(1, 1, RESIDUAL_BRANCHES, HIDDEN_SIZE), f"conv-tap-{tap}.bf16")
            for tap in range(CONV_KERNEL_SIZE)
        )
        replicated_anchor = ttnn.from_torch(
            torch.zeros((1, 1, 1, 1), dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
        )
        result = cls(
            key,
            value,
            norm_key,
            norm_query,
            norm_conv,
            conv_taps,
            replicated_anchor,
            source.layer_idx,
            key_decode=key_decode,
            value_decode=value_decode,
        )
        result.validate(mesh_contract)
        return result

    def validate(self, mesh_contract: Qwen38MeshContract) -> None:
        expected = {
            "key": ((1, 1, EMBEDDING_WIDTH, RESIDUAL_WIDTH // TP_SIZE), ttnn.bfloat16),
            "value": ((1, 1, EMBEDDING_WIDTH, LOCAL_HIDDEN_SIZE), ttnn.bfloat16),
            "norm_key": (RESIDUAL_LOCAL_SHAPE, ttnn.float32),
            "norm_query": (RESIDUAL_LOCAL_SHAPE, ttnn.float32),
            "norm_conv": (RESIDUAL_LOCAL_SHAPE, ttnn.float32),
        }
        for name, (shape, dtype) in expected.items():
            tensor = getattr(self, name)
            if _shape(tensor) != shape or tensor.dtype != dtype or tensor.layout != ttnn.TILE_LAYOUT:
                raise RuntimeError(
                    f"PLE {name} must be TILE {dtype} {shape}, got {tensor.layout} {tensor.dtype} {_shape(tensor)}"
                )
            mesh_contract.validate_tensor(tensor, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        for index, tensor in enumerate(self.conv_taps):
            if _shape(tensor) != RESIDUAL_LOCAL_SHAPE or tensor.dtype != ttnn.bfloat16:
                raise RuntimeError(f"PLE conv tap {index} has invalid shape/dtype")
            mesh_contract.validate_tensor(tensor, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        mesh_contract.validate_tensor(self.replicated_anchor, placement=TensorPlacement.REPLICATED)
        if _shape(self.replicated_anchor) != (1, 1, 1, 1):
            raise RuntimeError("PLE replicated anchor must be [1,1,1,1]")
        if self.layer_index != 1:
            raise RuntimeError(f"PLE checkpoint layer must be zero-based 1, got {self.layer_index}")
        if (self.key_decode is None) != (self.value_decode is None):
            raise RuntimeError("PLE decode key and value copies must both be present or both absent")
        if self.key_decode is not None:
            mesh_device = self.key.device()
            validate_dram_sharded_weight(
                self.key_decode,
                mesh_device,
                EMBEDDING_WIDTH,
                RESIDUAL_WIDTH // TP_SIZE,
                num_workers_per_dram_bank=_key_decode_workers(mesh_device),
            )
            validate_dram_sharded_weight(
                self.value_decode,
                mesh_device,
                EMBEDDING_WIDTH,
                LOCAL_HIDDEN_SIZE,
                num_workers_per_dram_bank=_key_decode_workers(mesh_device),
            )

    def deallocate(self) -> None:
        _deallocate(
            self.key,
            self.value,
            self.norm_key,
            self.norm_query,
            self.norm_conv,
            *self.conv_taps,
            self.replicated_anchor,
            self.key_decode,
            self.value_decode,
        )


@dataclass
class Qwen38TTNNPLESnapshot:
    conv: tuple[Any, ...]
    token_context: torch.Tensor | None = None
    captured: bool = False

    def validate(self, mesh_contract: Qwen38MeshContract) -> None:
        if len(self.conv) != CONV_STATE_LENGTH:
            raise RuntimeError(f"PLE snapshot must contain {CONV_STATE_LENGTH} rows")
        for index, tensor in enumerate(self.conv):
            if _shape(tensor) != RESIDUAL_LOCAL_SHAPE or tensor.dtype != ttnn.bfloat16:
                raise RuntimeError(f"PLE snapshot row {index} has invalid shape/dtype")
            mesh_contract.validate_tensor(tensor, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        if self.token_context is not None and (
            self.token_context.device.type != "cpu"
            or self.token_context.dtype != torch.long
            or tuple(self.token_context.shape) != (1, NGRAM_SIZE - 1)
        ):
            raise RuntimeError("PLE snapshot token context must be host int64 [1,2]")

    def deallocate(self) -> None:
        _deallocate(*self.conv)


@dataclass
class Qwen38TTNNPLEState:
    """Host token history plus nine fixed-address hidden-sharded conv rows."""

    conv: tuple[Any, ...]
    zero_conv: Any
    mesh_contract: Qwen38MeshContract
    token_context: torch.Tensor | None = None

    @classmethod
    def allocate(cls, mesh_device, mesh_contract: Qwen38MeshContract) -> "Qwen38TTNNPLEState":
        mesh_contract.validate_mesh(mesh_device)
        mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 3))
        host = torch.zeros((1, 1, RESIDUAL_BRANCHES, HIDDEN_SIZE), dtype=torch.bfloat16)

        def upload_zero():
            return ttnn.from_torch(
                host,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=mapper,
            )

        state = cls(tuple(upload_zero() for _ in range(CONV_STATE_LENGTH)), upload_zero(), mesh_contract)
        state.validate()
        return state

    def validate(self) -> None:
        if len(self.conv) != CONV_STATE_LENGTH:
            raise RuntimeError(f"PLE conv state must contain {CONV_STATE_LENGTH} rows")
        for index, tensor in enumerate((*self.conv, self.zero_conv)):
            if _shape(tensor) != RESIDUAL_LOCAL_SHAPE or tensor.dtype != ttnn.bfloat16:
                raise RuntimeError(f"PLE state row {index} has invalid shape/dtype")
            self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        if self.token_context is not None:
            if self.token_context.device.type != "cpu" or self.token_context.dtype != torch.long:
                raise RuntimeError("PLE token context must be a host int64 tensor")
            if tuple(self.token_context.shape) != (1, NGRAM_SIZE - 1):
                raise RuntimeError(f"PLE token context must be [1,{NGRAM_SIZE - 1}]")

    def reset_inplace(self) -> None:
        self.validate()
        for index, tensor in enumerate(self.conv):
            _copy_inplace(self.zero_conv, tensor, label=f"PLE conv[{index}] reset")
        self.token_context = None

    def allocate_snapshot(self) -> Qwen38TTNNPLESnapshot:
        conv = tuple(
            ttnn.empty_like(
                tensor,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for tensor in self.conv
        )
        snapshot = Qwen38TTNNPLESnapshot(conv)
        snapshot.validate(self.mesh_contract)
        return snapshot

    def capture_into(self, snapshot: Qwen38TTNNPLESnapshot) -> None:
        snapshot.validate(self.mesh_contract)
        for index, (source, target) in enumerate(zip(self.conv, snapshot.conv)):
            _copy_inplace(source, target, label=f"PLE conv[{index}] snapshot capture")
        snapshot.token_context = None if self.token_context is None else self.token_context.clone()
        snapshot.captured = True

    def restore_from(self, snapshot: Qwen38TTNNPLESnapshot) -> None:
        if not snapshot.captured:
            raise RuntimeError("cannot restore an uncaptured PLE snapshot")
        snapshot.validate(self.mesh_contract)
        for index, (source, target) in enumerate(zip(snapshot.conv, self.conv)):
            _copy_inplace(source, target, label=f"PLE conv[{index}] snapshot restore")
        self.token_context = None if snapshot.token_context is None else snapshot.token_context.clone()

    def deallocate(self) -> None:
        _deallocate(*self.conv, self.zero_conv)


@dataclass(frozen=True)
class Qwen38TTNNPLEResult:
    residual_delta: Any
    state: Qwen38TTNNPLEState


@dataclass
class Qwen38TTNNPLEPreparedInput:
    """Host-resolved PLE row uploaded before a captured device decode body.

    ``embedding_sharded`` is the persistent ROW_MAJOR BF16 ``[1,1,1,640]`` input
    per device; a runner rewrites it in place with ``copy_host_to_device_tensor``
    between replays and the body tilizes it.
    """

    embedding_sharded: Any
    source_token_context: torch.Tensor | None
    next_token_context: torch.Tensor
    active: bool = True

    def release(self) -> None:
        if not self.active:
            raise RuntimeError("prepared PLE input was already released")
        _deallocate(self.embedding_sharded)
        self.active = False


def _rows_residual_shape(rows: int) -> tuple[int, int, int, int]:
    return (1, rows, RESIDUAL_BRANCHES, LOCAL_HIDDEN_SIZE)


@dataclass
class Qwen38TTNNPLERowsState:
    """Persistent state of the ``rows``-row PLE path (MTP v2 verify): one history buffer, not nine slots.

    ``history`` holds the CONV_STATE_LENGTH normalized rows before the first new row (token-major ``[1,9,4,640]``);
    ``normalized`` keeps this pass's conv input rows for the commit's history select. ``token_context`` is the
    committed stream's host n-gram context (``None`` = fresh EOS history). Fixed addresses.
    """

    rows: int
    history: Any
    normalized: Any
    mesh_contract: Qwen38MeshContract
    token_context: tuple[int, int] | None = None
    owns_history: bool = (
        True  # False: ``history`` is another rows state's history buffer (the long chunk shares the 32-row one)
    )
    slab: "Qwen38TTNNPLESlabBuffers | None" = None  # the slab pass's own buffers (its rows state is this 128-row one)

    @classmethod
    def allocate(
        cls, mesh_device, mesh_contract: Qwen38MeshContract, *, rows: int, history=None, slab=None
    ) -> "Qwen38TTNNPLERowsState":
        """``history`` hands over another rows state's history buffer: the two row forms then carry one history
        (and one host context, kept by the caller) and need no sync between them.  ``slab``: the buffers of a slab that
        carries this history (owned by this state)."""

        mesh_contract.validate_mesh(mesh_device)
        if not 1 <= rows <= 32 and rows != LONG_CHUNK_ROWS and not is_slab_rows(rows):
            raise ValueError(f"PLE rows path admits 1..32 rows, {LONG_CHUNK_ROWS} or a slab row count, got {rows}")
        mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 3))

        def upload_zero(token_rows: int):
            return ttnn.from_torch(
                torch.zeros((1, token_rows, RESIDUAL_BRANCHES, HIDDEN_SIZE), dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=mapper,
            )

        owns_history = history is None
        if owns_history:
            history = upload_zero(CONV_STATE_LENGTH)
        try:
            state = cls(rows, history, upload_zero(rows), mesh_contract, owns_history=owns_history, slab=slab)
            state.validate()
            return state
        except BaseException:
            if owns_history:
                _deallocate(history)
            raise

    def validate(self) -> None:
        for name, tensor, token_rows in (
            ("history", self.history, CONV_STATE_LENGTH),
            ("normalized", self.normalized, self.rows),
        ):
            expected = _rows_residual_shape(token_rows)
            if _shape(tensor) != expected or tensor.dtype != ttnn.bfloat16:
                raise RuntimeError(f"PLE rows {name} must be BF16 {expected}, got {tensor.dtype} {_shape(tensor)}")
            self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        if _tensor_key(self.history) == _tensor_key(self.normalized):
            raise RuntimeError("PLE rows history and normalized rows must be distinct buffers")
        if self.token_context is not None and (
            len(self.token_context) != NGRAM_SIZE - 1
            or any(isinstance(value, bool) or type(value) is not int for value in self.token_context)
        ):
            raise RuntimeError(
                f"PLE rows token context must be {NGRAM_SIZE - 1} ints or None, got {self.token_context!r}"
            )

    def load_from_state(self, state: Qwen38TTNNPLEState) -> None:
        """Eager mode switch (1-row -> rows): the nine slots become the history buffer; host context copied."""

        self.validate()
        state.validate()
        combined = ttnn.concat(list(state.conv), dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _copy_inplace(combined, self.history, label="PLE rows history load")
        _deallocate(combined)
        self.token_context = None if state.token_context is None else tuple(int(v) for v in state.token_context[0])

    def store_to_state(self, state: Qwen38TTNNPLEState) -> None:
        """Eager mode switch (rows -> 1-row): the history buffer rows become the nine slots; host context copied."""

        self.validate()
        state.validate()
        for index, slot in enumerate(state.conv):
            row = ttnn.slice(
                self.history,
                (0, index, 0, 0),
                (1, index + 1, RESIDUAL_BRANCHES, LOCAL_HIDDEN_SIZE),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            _copy_inplace(row, slot, label=f"PLE rows history store {index}")
            _deallocate(row)
        state.token_context = (
            None if self.token_context is None else torch.tensor([list(self.token_context)], dtype=torch.long)
        )
        state.validate()

    def deallocate(self) -> None:
        _deallocate(
            *((self.history,) if self.owns_history else ()),
            self.normalized,
            *(() if self.slab is None else self.slab.tensors()),
        )


@dataclass(frozen=True)
class Qwen38TTNNPLESlabBuffers:
    """The slab pass's constants on branch-major tiles (one weight row repeated over 32) and its normalized rows, which a
    padded pass's hand-off reads."""

    rows: int
    dot_scale: Any  # [1, 4, 32, 640]: the key norm's scale times the query norm's
    conv_scale: Any  # [1, 4, 32, 640]: the convolution norm's scale
    taps: Any  # [1, 16, 32, 640]: tap by branch
    load_history: Any  # [1, 4, 32, 9]: rows 0..8 to rows 23..31, the place of the nine rows before a tile
    store_history: Any  # [1, 4, 32, 32]: back
    normalized: Any  # [1, 4, rows, 640]

    def tensors(self) -> tuple[Any, ...]:
        return (
            self.dot_scale,
            self.conv_scale,
            self.taps,
            self.load_history,
            self.store_history,
            self.normalized,
        )

    @classmethod
    def allocate(cls, mesh_device, weights: "Qwen38TTNNPLEWeights", rows: int) -> "Qwen38TTNNPLESlabBuffers":
        def host(tensor) -> torch.Tensor:  # [4, 2560]: the devices' columns side by side
            return torch.cat([ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(tensor)], dim=-1).reshape(
                RESIDUAL_BRANCHES, HIDDEN_SIZE
            )

        def upload(value: torch.Tensor, mapper):
            return ttnn.from_torch(
                value.to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=mapper,
            )

        sharded = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 3))
        repeated = lambda value: upload(value.reshape(1, -1, 1, HIDDEN_SIZE).expand(-1, -1, 32, -1), sharded)
        shift = torch.zeros(32, CONV_STATE_LENGTH)
        for index in range(CONV_STATE_LENGTH):
            shift[32 - CONV_STATE_LENGTH + index, index] = 1.0
        select = lambda value: upload(
            value.reshape(1, 1, *value.shape).expand(-1, RESIDUAL_BRANCHES, -1, -1),
            replicate_tensor_2d_mesh_mapper(mesh_device),
        )
        return cls(
            rows,
            repeated(host(weights.norm_key) * host(weights.norm_query)),
            repeated(host(weights.norm_conv)),
            repeated(torch.cat([host(tap) for tap in weights.conv_taps])),
            select(shift),
            select(torch.cat([shift.t(), torch.zeros(32 - CONV_STATE_LENGTH, 32)])),
            upload(torch.zeros(1, RESIDUAL_BRANCHES, rows, HIDDEN_SIZE), sharded),
        )


@dataclass
class Qwen38TTNNPLERowsPreparedInput:
    """Host-resolved PLE rows for one verify pass: the ``rows`` tokens ``[t_p, d_1 .. d_k]`` looked up with their own
    contexts, uploaded as one persistent ROW_MAJOR BF16 ``[1,1,rows,640]`` per device.

    ``contexts[c]`` is the host n-gram context after committing ``c`` rows; the commit picks ``contexts[accepted + 1]``.
    """

    embedding_rows: Any
    tokens: tuple[int, ...]
    contexts: tuple[tuple[int, int] | None, ...]
    active: bool = True
    # True on an MTP lane width view: ``embedding_rows`` is a lane-prefix alias of the parent's persistent rows, which
    # only the parent releases (a deallocate of the alias frees the parent's buffer).
    lane_alias: bool = False
    # ``fused.host_rows.HostRows`` of ``embedding_rows`` when the verify body (``mtp_v2``'s fused form) pulls the rows from
    # the host itself: every run of it takes what one ``write_verify_ple_rows(pulled=True)`` sent
    host_rows: Any = None

    def release(self) -> None:
        if self.lane_alias:
            raise RuntimeError(
                "a prepared PLE rows width view aliases the parent's rows (a deallocate frees the parent); "
                "release the parent input"
            )
        if not self.active:
            raise RuntimeError("prepared PLE rows input was already released")
        _deallocate(self.embedding_rows)
        self.active = False


@dataclass(frozen=True)
class Qwen38TTNNPLERowsResult:
    residual_delta: Any
    rows_state: Qwen38TTNNPLERowsState


@dataclass
class Qwen38TTNNPLELaneRowsState:
    """The rows state (:class:`Qwen38TTNNPLERowsState`) of B lanes, the MTP lanes verify: ``history`` ``[B,9,4,640]``
    holds lane u's CONV_STATE_LENGTH normalized rows before its first new row, ``normalized`` ``[B,R,4,640]`` lane u's
    conv input rows of this pass (kept for the commit's history select), one host n-gram context per lane.  Fixed
    addresses; every op of the lane rows body is per row or per element, so lane u is the rows path on its stream."""

    lanes: int
    rows: int
    history: Any
    normalized: Any
    mesh_contract: Qwen38MeshContract
    token_contexts: tuple[tuple[int, int] | None, ...]
    # True on an MTP lane width view (:meth:`width_view`): ``history`` / ``normalized`` alias the parent's buffers.
    lane_alias: bool = False

    def width_view(self, lanes: int, alias) -> "Qwen38TTNNPLELaneRowsState":
        """The first ``lanes`` lanes as lane-prefix aliases of the same buffers (``alias(tensor, *, lane_dim,
        per_lane=1)`` is ``mtp_lanes.lane_prefix_view`` with the widths bound).  The host n-gram contexts stay on the
        parent (one owner: every host write goes through it); the view's are placeholders no view path reads."""

        if self.lane_alias:
            raise ValueError("a PLE lane rows width view cannot be viewed again")
        if isinstance(lanes, bool) or type(lanes) is not int or not 1 <= lanes < self.lanes:
            raise ValueError(f"a PLE lane rows width view takes 1 <= lanes < {self.lanes}, got {lanes!r}")
        view = Qwen38TTNNPLELaneRowsState(
            lanes,
            self.rows,
            alias(self.history, lane_dim=0),
            alias(self.normalized, lane_dim=0),
            self.mesh_contract,
            (None,) * lanes,
            lane_alias=True,
        )
        view.validate()
        return view

    @classmethod
    def allocate(
        cls, mesh_device, mesh_contract: Qwen38MeshContract, *, lanes: int, rows: int
    ) -> "Qwen38TTNNPLELaneRowsState":
        mesh_contract.validate_mesh(mesh_device)
        lanes = require_lane_count(lanes, label="PLE lane rows lanes")
        if not 1 <= rows <= ttnn.TILE_SIZE or lanes * rows > ttnn.TILE_SIZE:
            raise ValueError(f"PLE lane rows admit B x R <= {ttnn.TILE_SIZE} rows in one tile, got {lanes} x {rows}")
        mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 3))

        def upload_zero(token_rows: int):
            return ttnn.from_torch(
                torch.zeros((lanes, token_rows, RESIDUAL_BRANCHES, HIDDEN_SIZE), dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=mapper,
            )

        history = upload_zero(CONV_STATE_LENGTH)
        try:
            state = cls(lanes, rows, history, upload_zero(rows), mesh_contract, (None,) * lanes)
            state.validate()
            return state
        except BaseException:
            _deallocate(history)
            raise

    def validate(self) -> None:
        lanes = require_lane_count(self.lanes, label="PLE lane rows lanes", error_type=RuntimeError)
        for name, tensor, token_rows in (
            ("history", self.history, CONV_STATE_LENGTH),
            ("normalized", self.normalized, self.rows),
        ):
            expected = (lanes, token_rows, RESIDUAL_BRANCHES, LOCAL_HIDDEN_SIZE)
            if _shape(tensor) != expected or tensor.dtype != ttnn.bfloat16:
                raise RuntimeError(f"PLE lane rows {name} must be BF16 {expected}, got {tensor.dtype} {_shape(tensor)}")
            self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        if _tensor_key(self.history) == _tensor_key(self.normalized):
            raise RuntimeError("PLE lane rows history and normalized rows must be distinct buffers")
        self.token_contexts = _validate_lane_contexts(self.token_contexts, lanes, label="PLE lane rows token contexts")

    def deallocate(self) -> None:
        if self.lane_alias:
            raise RuntimeError(
                "a PLE lane rows width view aliases the parent's buffers (a deallocate frees the parent); "
                "release the parent state"
            )
        _deallocate(self.history, self.normalized)


def _lanes_residual_shape(lanes: int) -> tuple[int, int, int, int]:
    return (1, lanes, RESIDUAL_BRANCHES, LOCAL_HIDDEN_SIZE)


def _validate_lane_contexts(contexts, lanes: int, *, label: str) -> tuple[tuple[int, int] | None, ...]:
    values = tuple(contexts)
    if len(values) != lanes:
        raise ValueError(f"{label} needs one n-gram context per lane: got {len(values)}, expected {lanes}")
    for lane, context in enumerate(values):
        if context is not None and (
            len(context) != NGRAM_SIZE - 1
            or any(isinstance(value, bool) or type(value) is not int for value in context)
        ):
            raise ValueError(f"{label} lane {lane} must be {NGRAM_SIZE - 1} ints or None, got {context!r}")
    return values


@dataclass
class Qwen38TTNNPLELanesState:
    """The 1-row PLE state over ``lanes`` users: nine fixed-address conv slots of token-major ``[1,lanes,4,640]``
    (lane u = dim-1 index u, each lane its own nine-row dilated history, shifted per step exactly as the 1-row
    ring) and one host n-gram context per lane.  Lanes are independent: every op of the lanes body is per row or
    per element, so lane u is the 1-row path on user u's stream."""

    lanes: int
    conv: tuple[Any, ...]
    zero_conv: Any
    mesh_contract: Qwen38MeshContract
    token_contexts: tuple[tuple[int, int] | None, ...]
    # Lanes of the tensors this state holds.  0 = the state owns ``lanes`` lanes; > ``lanes`` = a bucket view over a
    # parent state of ``storage_lanes`` lanes (lanes 0..lanes-1 used; the tensors belong to the parent).
    storage_lanes: int = 0

    @property
    def stored_lanes(self) -> int:
        return self.storage_lanes or self.lanes

    @property
    def is_view(self) -> bool:
        return self.stored_lanes != self.lanes

    def _refuse_view(self, what: str) -> None:
        if self.is_view:
            raise RuntimeError(
                f"PLE lanes state {what} ({self.lanes} of {self.stored_lanes} lanes) "
                "is a bucket view; use the parent state"
            )

    @classmethod
    def allocate(cls, mesh_device, mesh_contract: Qwen38MeshContract, *, lanes: int) -> "Qwen38TTNNPLELanesState":
        mesh_contract.validate_mesh(mesh_device)
        lanes = require_lane_count(lanes, label="PLE lanes")
        mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 3))
        host = torch.zeros((1, lanes, RESIDUAL_BRANCHES, HIDDEN_SIZE), dtype=torch.bfloat16)

        def upload_zero():
            return ttnn.from_torch(
                host,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=mapper,
            )

        state = cls(
            lanes, tuple(upload_zero() for _ in range(CONV_STATE_LENGTH)), upload_zero(), mesh_contract, (None,) * lanes
        )
        state.validate()
        return state

    def validate(self) -> None:
        lanes = require_lane_count(self.lanes, label="PLE lanes", error_type=RuntimeError)
        stored = require_lane_count(self.stored_lanes, label="PLE stored lanes", error_type=RuntimeError)
        if stored < lanes:
            raise RuntimeError(f"PLE lanes state stores {stored} lanes, fewer than its {lanes} lanes")
        if len(self.conv) != CONV_STATE_LENGTH:
            raise RuntimeError(f"PLE lanes conv state holds {len(self.conv)} slots, expected {CONV_STATE_LENGTH}")
        expected = _lanes_residual_shape(stored)
        for index, tensor in enumerate((*self.conv, self.zero_conv)):
            if _shape(tensor) != expected or tensor.dtype != ttnn.bfloat16:
                raise RuntimeError(
                    f"PLE lanes slot {index} must be BF16 {expected}, got {tensor.dtype} {_shape(tensor)}"
                )
            self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        if len({_tensor_key(tensor) for tensor in (*self.conv, self.zero_conv)}) != CONV_STATE_LENGTH + 1:
            raise RuntimeError("PLE lanes slots must be distinct buffers")
        self.token_contexts = _validate_lane_contexts(self.token_contexts, lanes, label="PLE lanes token contexts")

    def reset_inplace(self) -> None:
        self._refuse_view("reset_inplace")
        self.validate()
        for index, tensor in enumerate(self.conv):
            _copy_inplace(self.zero_conv, tensor, label=f"PLE lanes conv[{index}] reset")
        self.token_contexts = (None,) * self.lanes

    def reset_lane_inplace(self, lane: int) -> None:
        """Zero lane ``lane`` of every slot (a keep-mask multiply, the other lanes x 1.0) and clear its context, no
        address change.  Eager host upload: a lifecycle op between steps, never traced."""

        self._refuse_view("reset_lane_inplace")
        self.validate()
        if isinstance(lane, bool) or type(lane) is not int or not 0 <= lane < self.lanes:
            raise ValueError(f"PLE lane must be an int in [0,{self.lanes}), got {lane!r}")
        keep = torch.ones(1, self.lanes, 1, 1, dtype=torch.bfloat16)
        keep[0, lane] = 0.0
        device = self.zero_conv.device()
        keep_lanes = ttnn.from_torch(
            keep,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=replicate_tensor_2d_mesh_mapper(device),
        )
        try:
            for index, slot in enumerate(self.conv):
                # A select (not slot * keep) keeps NaN/Inf in the admitted lane's old rows out of its new state; bit-identical for finite values.
                kept = ttnn.where(keep_lanes, slot, 0.0, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                _copy_inplace(kept, slot, label=f"PLE lane {lane} conv[{index}] reset")
                _deallocate(kept)
        finally:
            _deallocate(keep_lanes)
        contexts = list(self.token_contexts)
        contexts[lane] = None
        self.token_contexts = tuple(contexts)

    def deallocate(self) -> None:
        self._refuse_view("deallocate")
        _deallocate(*self.conv, self.zero_conv)


@dataclass
class Qwen38TTNNPLELanesPreparedInput:
    """Host-resolved PLE rows of one batched step: lane u's token looked up with lane u's own context, uploaded as
    one persistent ROW_MAJOR BF16 ``[1,1,lanes,640]`` per device (rewritten in place between replays from
    :meth:`Qwen38TTNNPLE.host_lanes`; the body tilizes it).  ``next_contexts[u]`` is lane u's context after
    this step."""

    embedding_rows: Any
    tokens: tuple[int, ...]
    source_contexts: tuple[tuple[int, int] | None, ...]
    next_contexts: tuple[tuple[int, int], ...]
    active: bool = True

    def release(self) -> None:
        if not self.active:
            raise RuntimeError("prepared PLE lanes input was already released")
        _deallocate(self.embedding_rows)
        self.active = False


def ngram_token_ids_decode_step(
    token_id: int,
    context: tuple[int, int] | None,
    *,
    eos_token_id: int,
    multipliers: Sequence[int],
    head_vocab_sizes: Sequence[int],
    head_offsets: Sequence[int],
) -> tuple[list[int], tuple[int, int]]:
    """``reference.ngram_token_ids`` for one decode step, in plain integers.

    ``context`` is the raw history ``(c0, c1)``; ``None`` is a fresh EOS history. Every ``token * multiplier`` is below
    2**63 (``build_ngram_hash_spec``), so Python ints reproduce the int64 mix bit for bit. Returns the head ids (bigram
    heads first) and the next context ``(c1, x)``.
    """

    c0, c1 = (eos_token_id, eos_token_id) if context is None else context
    bigram = (token_id * multipliers[0]) ^ (c1 * multipliers[1])
    trigram = bigram ^ ((eos_token_id if c1 == eos_token_id else c0) * multipliers[2])
    heads_per_ngram = len(head_vocab_sizes) // 2
    ids = [bigram % head_vocab_sizes[head] + head_offsets[head] for head in range(heads_per_ngram)]
    ids += [
        trigram % head_vocab_sizes[head] + head_offsets[head] for head in range(heads_per_ngram, 2 * heads_per_ngram)
    ]
    return ids, (c1, token_id)


HOST_ROW_SLOTS = 3  # host buffers of a pass's rows: one being filled, one queued, one that the device may still read
HEAD_WORDS = 40  # int64 words of a table row
GATHER_THREADS = 8  # threads of a pass's table gather (Qwen38ResidentPLELookup._gather_batch)


class Qwen38ResidentPLELookup:
    """``Qwen38HostPLEEmbedding.lookup`` over one persistent descriptor per table part.

    Same hashed ids, same bytes, same row order as the host oracle; the 128
    parts are opened once through the checkpoint file guard and every token's
    sixteen rows are advised together before they are read.  ``lookup_token``
    is the decode-step form: the hash in plain integers, the rows as one
    payload, no torch.  The rows are gathered from read-only memory maps of the
    shard files.

    Identity proofs are fail-closed in both modes.  ``defer_proofs=False`` (default): every batch read through
    :meth:`_read_rows` proves each touched shard file before and after its reads, inline, and returns only a proven
    payload.  ``defer_proofs=True`` (for a caller that runs :meth:`prove_touched` at its request boundaries): the
    batch is a fast mmap gather whose proofs are left outstanding until :meth:`prove_touched` (the caller's request
    boundary); reads may continue while deferral is on; a read after deferral is switched off raises while any proof is
    outstanding, and a proof that failed refuses every later read.
    """

    def __init__(self, host_embedding: Qwen38HostPLEEmbedding, *, defer_proofs: bool = False) -> None:
        self.host_embedding = host_embedding
        self.defer_proofs = defer_proofs
        self._outstanding: dict[str, Any] = {}  # shard file -> reader, for ``defer_proofs`` reads not yet proved
        self._proof_failed = False
        self._proof_lists: list[list] = []  # caller ``proofs`` lists a read appended to
        self._gather_pool: ThreadPoolExecutor | None = None
        self._flat: tuple[np.ndarray, np.ndarray] | None = None  # (_flat_rows)
        self.readers = tuple(
            Qwen38CheckpointRowReader(host_embedding.checkpoint, name) for name in host_embedding.table_names
        )
        for reader in self.readers:
            if reader.rows != host_embedding.rows_per_shard or reader.row_shape != (host_embedding.embedding_head_dim,):
                raise RuntimeError(f"PLE table part {reader.name} disagrees with the host table geometry")
        self._maps: list[mmap.mmap] | None = None
        spec = host_embedding.spec
        if spec.ngram_size != NGRAM_SIZE or spec.layer_multipliers.numel() != NGRAM_SIZE:
            raise RuntimeError(f"PLE decode-step hash requires n-gram size {NGRAM_SIZE}, got {spec.ngram_size}")
        self._row_bytes = self.readers[0].row_bytes
        if any(reader.row_bytes != self._row_bytes for reader in self.readers):
            raise RuntimeError("PLE table parts disagree on the row size")
        self._proven: dict[str, Any] = {}  # shard file -> the reader that proved its identity
        self.eos_token_id = int(host_embedding.config.eos_token_id)
        self.vocab_size = int(host_embedding.config.vocab_size)
        self.multipliers = tuple(int(value) for value in spec.layer_multipliers.tolist())
        self.head_vocab_sizes = tuple(int(value) for value in spec.head_vocab_sizes.tolist())
        self.head_offsets = tuple(int(value) for value in spec.head_offsets.tolist())
        if len(self.head_vocab_sizes) != (NGRAM_SIZE - 1) * spec.heads_per_ngram or len(self.head_offsets) != len(
            self.head_vocab_sizes
        ):
            raise RuntimeError("PLE hash spec head tables disagree with heads_per_ngram")
        if (self.vocab_size - 1) * max(self.multipliers) >= 1 << 63:
            raise RuntimeError("PLE hash multipliers would overflow int64 for this vocabulary")

    def prove_touched(self, when: str) -> None:
        """One identity proof per shard file the reads touched (call at a request's start and end; one ``fstat`` per
        file).  Discharges the proofs a ``defer_proofs`` read left outstanding, only if every proof passes."""

        self._proof_failed = True
        for reader in self._proven.values():
            reader.prove_identity(when)
        self._outstanding.clear()
        self._proof_failed = False

    def _require_proofs_run(self) -> None:
        """Raise unless every deferred proof an earlier read left was run and passed (the payloads of that read were not
        to be trusted before)."""

        if getattr(self, "_closed", False):
            raise RuntimeError("PLE resident lookup is closed")
        if getattr(self, "_proof_failed", False):
            raise RuntimeError("a PLE table identity proof failed: every later read is refused")
        outstanding = getattr(self, "_outstanding", None)
        if outstanding and not self.defer_proofs:
            raise RuntimeError(
                f"PLE table reads of {sorted(outstanding)} have identity proofs outstanding: run prove_touched() "
                "(or prove_deferred) before the next read; a failed proof leaves them outstanding"
            )
        lists = getattr(self, "_proof_lists", None)
        if lists:
            lists[:] = [proofs for proofs in lists if proofs]
            if lists:
                raise RuntimeError(
                    "PLE table reads have deferred identity proofs outstanding: run prove_deferred(proofs) "
                    "before the next read; a failed proof leaves them outstanding"
                )

    def _part_maps(self) -> list[mmap.mmap]:
        """The map of each part's shard file (:meth:`_mmap_tables`), advised for random access on first use: a cold row
        reads its page, not the ~128 KB around it."""

        if self._maps is None:
            self._mmap_tables()
            self._advise_maps("MADV_RANDOM")
            self._maps = [self._mm_maps[reader.shard] for reader in self.readers]
        return self._maps

    def _advise_maps(self, advice: str) -> None:
        value = getattr(mmap, advice, None)
        if value is not None:
            for shard_map in self._mm_maps.values():
                shard_map.madvise(value)

    def _page_in(self, maps: Sequence[mmap.mmap], indices) -> None:
        """Starts the reads of every row's page of ``indices`` before any row is sliced."""

        rows_per_shard = self.host_embedding.rows_per_shard
        readers = self.readers
        for index in indices:
            part = index // rows_per_shard
            offset = readers[part]._offset(index % rows_per_shard)
            start = offset - offset % mmap.PAGESIZE
            maps[part].madvise(mmap.MADV_WILLNEED, start, offset + readers[part].row_bytes - start)

    def _read_rows(self, hashed: Sequence[int]) -> bytearray:
        """The rows ``hashed`` in request order as one contiguous BF16 payload.

        ``defer_proofs=False``: one identity proof per touched shard file before and after the batch, each distinct row
        sliced once from its shard's map; same bytes in the same order as the per-part checked calls.
        ``defer_proofs=True``: a file's first touch proves its identity and the proof after the reads is left
        outstanding for :meth:`prove_touched`."""

        self._require_proofs_run()
        if self.defer_proofs:
            return self._gather_mmap(np.asarray(hashed, dtype=np.int64), fast=True)
        rows_per_shard = self.host_embedding.rows_per_shard
        readers = self.readers
        distinct = dict.fromkeys(hashed)
        proving = {readers[index // rows_per_shard].shard: readers[index // rows_per_shard] for index in distinct}
        for reader in proving.values():
            reader.prove_identity("before")
        maps = self._part_maps()
        read_around = len(distinct) >= PLE_READ_AROUND_MIN_ROWS
        if read_around:
            self._advise_maps("MADV_NORMAL")
        elif PLE_PAGE_IN:
            self._page_in(maps, distinct)
        payload_by_index: dict[int, bytes] = {}
        try:
            for index in distinct:
                part = index // rows_per_shard
                offset = readers[part]._offset(index % rows_per_shard)
                payload_by_index[index] = maps[part][offset : offset + readers[part].row_bytes]
        finally:
            if read_around:
                self._advise_maps("MADV_RANDOM")
        for reader in proving.values():
            reader.prove_identity("after")
        return bytearray().join(payload_by_index[index] for index in hashed)

    def lookup(
        self, input_ids: torch.Tensor, previous_context: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if input_ids.device.type != "cpu":
            raise ValueError("PLE hash and table lookup are host-resident")
        host = self.host_embedding
        ids, next_context = ngram_token_ids(input_ids, previous_context, host.config.eos_token_id, host.spec)
        payload = self._read_rows(ids.reshape(-1).tolist())
        embeddings = torch.frombuffer(payload, dtype=torch.bfloat16).reshape(*ids.shape, host.embedding_head_dim)
        return embeddings.flatten(-2), next_context

    def lookup_token(
        self, token_id: int, context: tuple[int, int] | None, proofs: list | None = None
    ) -> tuple[bytearray, tuple[int, int]]:
        """One decode step: the sixteen hashed rows as one 5,120 B payload and the next ``(c1, x)`` context.  ``proofs``
        (a list): the per-shard identity proofs after the reads are not run here but appended to it, for a caller that
        runs them later (``prove_deferred``) and must not trust the payload before that."""

        for value in (token_id, *(() if context is None else context)):
            if isinstance(value, bool) or type(value) is not int or not 0 <= value < self.vocab_size:
                raise ValueError(
                    f"PLE decode-step tokens must be exact integers in [0,{self.vocab_size}), got {value!r}"
                )
        ids, next_context = ngram_token_ids_decode_step(
            token_id,
            context,
            eos_token_id=self.eos_token_id,
            multipliers=self.multipliers,
            head_vocab_sizes=self.head_vocab_sizes,
            head_offsets=self.head_offsets,
        )
        return self._read_token_rows(ids, proofs), next_context

    def _mmap_tables(self) -> list:
        """One read-only ``[rows, row_bytes/2]`` uint16 view per part over a shared mmap per shard file (the mmap is
        made from the reader's admitted descriptor, so it maps the proven inode)."""

        tables = getattr(self, "_mm_tables", None)
        if tables is None:
            maps: dict[str, mmap.mmap] = {}
            tables = []
            width = self._row_bytes // 2
            for reader in self.readers:
                descriptor = reader._descriptor
                if descriptor is None:
                    raise RuntimeError(f"sparse row reader for {reader.name} is closed")
                if reader.shard not in maps:
                    maps[reader.shard] = mmap.mmap(descriptor, 0, prot=mmap.PROT_READ)
                tables.append(
                    np.frombuffer(
                        maps[reader.shard], dtype=np.uint16, count=reader.rows * width, offset=reader._tensor_base
                    ).reshape(reader.rows, width)
                )
            self._mm_maps = maps
            self._mm_tables = tables
        return tables

    def populate_mmaps(self) -> float:
        """Pre-fault every shard mmap (``madvise(MADV_POPULATE_READ)``, one thread per map) so decode-step gathers take
        no minor page faults.  A speed hint only: failures are logged, never raised.  Run it before decode (a populate
        in a background thread blocks lookups).  Idempotent: later calls do nothing and return 0.0.  Returns wall seconds.
        """

        if getattr(self, "_mm_populated", False):
            return 0.0
        self._mm_populated = True
        self._mmap_tables()
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        libc.madvise.restype = ctypes.c_int
        maps = list(self._mm_maps.values())
        errors: list[int] = []

        def one(mm) -> None:
            address = np.frombuffer(mm, dtype=np.uint8).ctypes.data
            if libc.madvise(address, len(mm), _MADV_POPULATE_READ) == -1:
                errors.append(ctypes.get_errno())

        started = time.perf_counter()
        if maps:
            with ThreadPoolExecutor(max_workers=min(32, len(maps))) as pool:
                list(pool.map(one, maps))
        seconds = time.perf_counter() - started
        if errors:
            logger.warning("PLE mmap populate: madvise(MADV_POPULATE_READ) failed: {}", os.strerror(errors[0]))
        logger.info(
            "PLE mmap populate: {} maps, {:.1f} GB, {:.2f} s", len(maps), sum(len(m) for m in maps) / 1e9, seconds
        )
        return seconds

    def _gather_mmap(
        self, ids: np.ndarray, proofs: list | None = None, fast: bool = False, vectorized: bool = False
    ) -> bytearray:
        """Rows ``ids`` (int64, request order) as one payload, byte-identical to the ``preadv`` readers.
        ``vectorized``: one numpy fancy-index copy per touched part instead of one python
        iteration per row; the same bytes."""

        require = getattr(self, "_require_proofs_run", None)
        if require is not None:
            require()
        tables = self._mmap_tables()
        rows_per_shard = self.host_embedding.rows_per_shard
        if vectorized:
            parts_np, rows_np = np.divmod(ids, rows_per_shard)
            count = len(parts_np)
            payload = bytearray(self._row_bytes * count)
            out = np.frombuffer(payload, dtype=np.uint16).reshape(count, self._row_bytes // 2)
            order = np.argsort(parts_np, kind="stable")
            uniq, starts = np.unique(parts_np[order], return_index=True)
            ends = np.append(starts[1:], count)
            for part, start, end in zip(uniq.tolist(), starts.tolist(), ends.tolist()):
                sel = order[start:end]
                out[sel] = tables[part][rows_np[sel]]
            touched = set(uniq.tolist())
        else:
            parts, rows = np.divmod(ids, rows_per_shard)
            parts = parts.tolist()
            rows = rows.tolist()
            payload = bytearray(self._row_bytes * len(parts))
            out = np.frombuffer(payload, dtype=np.uint16).reshape(len(parts), self._row_bytes // 2)
            for index, (part, row) in enumerate(zip(parts, rows)):
                out[index] = tables[part][row]
            touched = set(parts)
        if fast:
            for part in touched:
                reader = self.readers[part]
                if reader.shard not in self._proven:
                    reader.prove_identity("before the first fast read of")
                    self._proven[reader.shard] = reader
                outstanding = getattr(self, "_outstanding", None)
                if outstanding is not None:
                    outstanding[reader.shard] = reader  # the proof after the reads: run by prove_touched
        else:
            proving = {self.readers[part].shard: self.readers[part] for part in touched}
            if proofs is not None:
                proofs.extend(proving.values())
                lists = getattr(self, "_proof_lists", None)
                if lists is not None and not any(known is proofs for known in lists):
                    lists.append(proofs)
            else:
                for reader in proving.values():
                    reader.prove_identity("after")
        return payload

    def _hash_lanes_np(self, tokens: Sequence[int], contexts: Sequence[tuple[int, int] | None]):
        """:func:`ngram_token_ids_decode_step` over all lanes in numpy int64 (products are below 2**63, checked in
        ``__init__``, so the int64 mix equals the Python-int mix).  Returns ids ``[lanes * heads]`` lane-major."""

        eos = self.eos_token_id
        x = np.asarray(tokens, dtype=np.int64)
        c = (
            contexts
            if isinstance(contexts, np.ndarray)
            else np.array([(eos, eos) if ctx is None else ctx for ctx in contexts], dtype=np.int64).reshape(-1, 2)
        )
        c0, c1 = c[:, 0], c[:, 1]
        m = self.multipliers
        bigram = (x * m[0]) ^ (c1 * m[1])
        trigram = bigram ^ (np.where(c1 == eos, eos, c0) * m[2])
        hv = np.asarray(self.head_vocab_sizes, dtype=np.int64)
        ho = np.asarray(self.head_offsets, dtype=np.int64)
        half = hv.shape[0] // 2
        ids = np.concatenate(
            [bigram[:, None] % hv[None, :half] + ho[None, :half], trigram[:, None] % hv[None, half:] + ho[None, half:]],
            axis=1,
        )
        return ids.reshape(-1), np.stack([c1, x], axis=1)

    def _read_token_rows(self, hashed: Sequence[int], proofs: list | None = None) -> bytearray:
        """The decode step's few rows as one payload; the identity proofs after the reads are appended to ``proofs`` when
        given (:meth:`prove_deferred`), else run here.  The proof after the reads covers everything since the open: the
        identity holds the size, mtime and ctime, which a write can only move forward, so a drift between the open and
        the end of the batch is seen here and the payload is dropped."""

        return self._gather_mmap(np.asarray(hashed, dtype=np.int64), proofs)

    @staticmethod
    def prove_deferred(proofs: list) -> None:
        """Run the identity proofs ``lookup_token(..., proofs)`` left (same check, same error as the inline form).  A proof
        is removed from ``proofs`` only once it passed, so a failed one stays and the next read refuses."""

        while proofs:
            proofs[0].prove_identity("after")
            proofs.pop(0)

    def lookup_token_into(self, token_id: int, context: tuple[int, int] | None, out: memoryview) -> tuple[int, int]:
        """:meth:`lookup_token` written into ``out`` (5,120 B) without identity proofs; the caller calls
        :meth:`prove_parts` before it uses anything computed from the rows. Returns the next ``(c1, x)`` context."""

        for value in (token_id, *(() if context is None else context)):
            if isinstance(value, bool) or type(value) is not int or not 0 <= value < self.vocab_size:
                raise ValueError(
                    f"PLE decode-step tokens must be exact integers in [0,{self.vocab_size}), got {value!r}"
                )
        ids, next_context = ngram_token_ids_decode_step(
            token_id,
            context,
            eos_token_id=self.eos_token_id,
            multipliers=self.multipliers,
            head_vocab_sizes=self.head_vocab_sizes,
            head_offsets=self.head_offsets,
        )
        self._require_proofs_run()
        rows_per_shard = self.host_embedding.rows_per_shard
        readers = self.readers
        maps = self._part_maps()
        row_bytes = readers[0].row_bytes
        if len(out) != len(ids) * row_bytes:
            raise ValueError(f"PLE decode-step output must hold {len(ids) * row_bytes} B, got {len(out)}")
        if PLE_PAGE_IN:
            self._page_in(maps, ids)
        for slot, index in enumerate(ids):
            part = index // rows_per_shard
            offset = readers[part]._offset(index % rows_per_shard)
            out[slot * row_bytes : (slot + 1) * row_bytes] = maps[part][offset : offset + row_bytes]
        return next_context

    def prove_parts(self, when: str) -> None:
        """One identity proof per table shard file: after a :meth:`lookup_token_into` batch, before the next."""

        for reader in {reader.shard: reader for reader in self.readers}.values():
            reader.prove_identity(when)

    def lookup_tokens(
        self, tokens: Sequence[int], context: tuple[int, int] | None
    ) -> tuple[bytearray, tuple[tuple[int, int] | None, ...]]:
        """:meth:`lookup_token` over a token stream in one read: the contexts chained as the steps chain them
        (``contexts[c]`` after c tokens), every row in one ``_read_rows`` batch; same bytes as the per-token calls."""

        self._require_tokens(tokens, context)
        if self.defer_proofs and len(tokens) <= FEW_TOKENS:
            return self._lookup_few(tokens, context)
        hashed, contexts = self._hash_tokens_np(tokens, context)
        payload = bytearray(self._row_bytes * len(hashed))
        self._gather_batch(
            hashed.reshape(len(tokens), -1),
            [np.frombuffer(payload, dtype=np.int64).reshape(len(tokens), -1, self._row_bytes // 8)],
        )
        return payload, contexts

    def _lookup_few(self, tokens: Sequence[int], context: tuple[int, int] | None):
        """:meth:`lookup_tokens` by :meth:`gather_few`."""

        rows, contexts = self.gather_few(tokens, context)
        return bytearray(rows.tobytes()), contexts

    def gather_few(self, tokens: Sequence[int], context: tuple[int, int] | None):
        """The few rows of a verify pass, which the device waits for, as int64 words ``[tokens * heads, row words]``: hashed in
        Python integers and gathered at once (a third of the array form's time at this size). The caller checked the
        tokens, and runs :meth:`prove_touched` at its request boundaries (``defer_proofs``). Also the contexts."""

        if not self.defer_proofs:
            raise RuntimeError("PLE rows without their proofs need a caller that defers them (defer_proofs)")
        self._require_proofs_run()
        table, _ = self._flat_rows()
        first, shards = self._part_places
        words, rows_per_shard, eos = table.shape[1], self.host_embedding.rows_per_shard, self.eos_token_id
        m0, m1, m2 = self.multipliers
        heads = tuple(zip(self.head_vocab_sizes, self.head_offsets))
        half = len(heads) // 2
        c0, c1 = (eos, eos) if context is None else context
        places, parts, contexts = [], [], [context]
        for token in tokens:
            bigram = (token * m0) ^ (c1 * m1)
            trigram = bigram ^ ((eos if c1 == eos else c0) * m2)
            for mixed, block in ((bigram, heads[:half]), (trigram, heads[half:])):
                for size, offset in block:
                    part, row = divmod(mixed % size + offset, rows_per_shard)
                    parts.append(part)
                    places.append(first[part] + row * words)
            c0, c1 = c1, token
            contexts.append((c0, c1))
        proving = {shards[part]: self.readers[part] for part in parts}
        for shard, reader in proving.items():
            if shard not in self._proven:
                reader.prove_identity("before")
        rows = table[places]
        self._proven.update(proving)
        self._outstanding.update(proving)  # the proofs after the reads: run by prove_touched
        return rows, tuple(contexts)

    def _require_tokens(self, tokens: Sequence[int], context: tuple[int, int] | None) -> None:
        values = [*tokens, *(() if context is None else context)]
        if set(map(type, values)) - {int} or (values and not 0 <= min(values) <= max(values) < self.vocab_size):
            raise ValueError(f"PLE tokens must be exact integers in [0,{self.vocab_size})")

    def _hash_tokens_np(self, tokens: Sequence[int], context: tuple[int, int] | None):
        """:func:`ngram_token_ids_decode_step` over a token stream in numpy: token i's context is the two tokens before it
        (``context`` ahead of the first).  Returns the ids ``[tokens * heads]`` and the len(tokens) + 1 contexts."""

        eos = self.eos_token_id
        stream = [*((eos, eos) if context is None else context), *tokens]
        hashed, _next = self._hash_lanes_np(tokens, np.asarray([stream[:-2], stream[1:-1]], dtype=np.int64).T)
        return hashed, (context, *zip(stream[1:-1], stream[2:]))

    def _flat_rows(self) -> tuple[np.ndarray, np.ndarray]:
        """The table rows as one array over the shard maps' address range: ``(rows, first)`` with row ``r`` of part ``p`` =
        ``rows[first[p] + r * row words]`` (int64 words).  Overlapping strides, so one gather serves every part; the
        addresses between the maps are never indexed (every index is a row of a part)."""

        if self._flat is None:
            tables = self._mmap_tables()
            addresses = np.array([table.ctypes.data for table in tables], dtype=np.int64)
            base, words = int(addresses.min()), self._row_bytes // 8
            if ((addresses - base) % 8).any() or self._row_bytes % 8:
                raise RuntimeError("the PLE table parts are not aligned to 8 bytes of each other")
            count = (int(addresses.max()) - base + tables[0].nbytes) // 8 - words + 1

            class Rows:
                __array_interface__ = dict(
                    version=3, typestr="<i8", shape=(count, words), strides=(8, 8), data=(base, True)
                )

            self._flat = np.asarray(Rows()), (addresses - base) // 8
            self._part_places = self._flat[1].tolist(), [reader.shard for reader in self.readers]
        return self._flat

    def _gather_batch(self, ids: np.ndarray, targets: Sequence[np.ndarray]) -> None:
        """The rows ``ids`` ``[tokens, heads]`` into ``targets``: target t (int64 ``[tokens, heads / len(targets), row words]``)
        takes the t-th run of heads.  The same bytes under the same identity proofs as :meth:`_read_rows`, gathered on a few
        threads (the copies run without the interpreter lock)."""

        self._require_proofs_run()
        parts, rows = np.divmod(ids, self.host_embedding.rows_per_shard)
        touched = np.flatnonzero(np.bincount(parts.reshape(-1), minlength=len(self.readers))).tolist()
        readers = self.readers
        proving = {readers[part].shard: readers[part] for part in touched}
        for shard, reader in proving.items():
            if not self.defer_proofs or shard not in self._proven:
                reader.prove_identity("before")
        table, first = self._flat_rows()
        places = first[parts] + rows * table.shape[1]
        heads = ids.shape[1] // len(targets)

        def gather(start: int, end: int) -> None:
            for index, target in enumerate(targets):
                target[start:end] = table[places[start:end, index * heads : (index + 1) * heads]]

        if len(ids) < GATHER_THREADS:  # a decode pass's rows: the copies cost less than the thread hand-offs
            gather(0, len(ids))
        else:
            read_around = self._maps is not None and ids.size >= PLE_READ_AROUND_MIN_ROWS
            if read_around:
                self._advise_maps("MADV_NORMAL")
            if self._gather_pool is None:
                self._gather_pool = ThreadPoolExecutor(max_workers=GATHER_THREADS, thread_name_prefix="ple-gather")
            cuts = [i * len(ids) // GATHER_THREADS for i in range(GATHER_THREADS + 1)]
            list(self._gather_pool.map(gather, cuts[:-1], cuts[1:]))
            if read_around:
                self._advise_maps("MADV_RANDOM")
        if self.defer_proofs:
            self._proven.update(proving)
            self._outstanding.update(proving)  # the proofs after the reads: run by prove_touched
        else:
            for reader in proving.values():
                reader.prove_identity("after")

    def lookup_tokens_into(
        self, tokens: Sequence[int], context: tuple[int, int] | None, targets: Sequence[np.ndarray]
    ) -> tuple[tuple[int, int] | None, ...]:
        """:meth:`lookup_tokens` with the rows written into ``targets`` (:meth:`_gather_batch`); returns the contexts."""

        self._require_tokens(tokens, context)
        hashed, contexts = self._hash_tokens_np(tokens, context)
        self._gather_batch(hashed.reshape(len(tokens), -1), targets)
        return contexts

    def lookup_tokens_lanes(
        self,
        tokens_by_lane: Sequence[Sequence[int]],
        contexts: Sequence[tuple[int, int] | None],
        proofs: list | None = None,
    ) -> tuple[bytearray, tuple[tuple[tuple[int, int] | None, ...], ...]]:
        """:meth:`lookup_tokens` over B lanes in ONE read: lane u's tokens chained from ``contexts[u]``, every lane's
        rows in one ``_read_rows`` batch (lane-major payload: lane u's rows follow lane u - 1's) and per lane its
        R + 1 contexts (the MTP lanes' per-pass PLE input).  With ``proofs`` (a list) the same rows are hashed and
        gathered in numpy and the identity proofs after the read are appended to it instead of run
        (:meth:`_read_token_rows`'s argument); the caller runs them (:meth:`prove_deferred`) before it trusts the rows.
        """

        if len(tokens_by_lane) != len(contexts) or not tokens_by_lane:
            raise ValueError(
                f"PLE lane rows need one context per lane: got {len(tokens_by_lane)} lanes, {len(contexts)} contexts"
            )
        if proofs is not None:
            return self._lookup_lanes_deferred(tokens_by_lane, contexts, proofs)
        hashed: list[int] = []
        lane_contexts = []
        for lane, (tokens, context) in enumerate(zip(tokens_by_lane, contexts)):
            for value in (*tokens, *(() if context is None else context)):
                if isinstance(value, bool) or type(value) is not int or not 0 <= value < self.vocab_size:
                    raise ValueError(
                        f"PLE lane {lane} tokens must be exact integers in [0,{self.vocab_size}), got {value!r}"
                    )
            chain: list[tuple[int, int] | None] = [context]
            for token in tokens:
                ids, context = ngram_token_ids_decode_step(
                    token,
                    context,
                    eos_token_id=self.eos_token_id,
                    multipliers=self.multipliers,
                    head_vocab_sizes=self.head_vocab_sizes,
                    head_offsets=self.head_offsets,
                )
                hashed += ids
                chain.append(context)
            lane_contexts.append(tuple(chain))
        return self._read_rows(hashed), tuple(lane_contexts)

    def _lookup_lanes_deferred(self, tokens_by_lane, contexts, proofs: list):
        self._require_proofs_run()
        eos = self.eos_token_id
        flat_tokens: list[int] = []
        flat_contexts: list[tuple[int, int]] = []
        lane_contexts = []
        for tokens, context in zip(tokens_by_lane, contexts):
            self._require_tokens(tokens, context)
            stream = [*((eos, eos) if context is None else context), *tokens]
            chain = list(zip(stream, stream[1:]))  # chain[i] = the two tokens before token i; one more after the last
            flat_tokens += tokens
            flat_contexts += chain[:-1]
            lane_contexts.append((context, *chain[1:]))
        ids, _next = self._hash_lanes_np(flat_tokens, np.asarray(flat_contexts, dtype=np.int64))
        parts, rows = np.divmod(ids, self.host_embedding.rows_per_shard)
        table, first = self._flat_rows()
        payload = bytearray(table[first[parts] + rows * table.shape[1]].data.cast("B"))
        touched = np.flatnonzero(np.bincount(parts, minlength=len(self.readers))).tolist()
        proofs.extend({self.readers[part].shard: self.readers[part] for part in touched}.values())
        if not any(known is proofs for known in self._proof_lists):
            self._proof_lists.append(proofs)
        return payload, tuple(lane_contexts)

    def lookup_lanes(
        self,
        tokens: Sequence[int],
        contexts: Sequence[tuple[int, int] | None],
        proofs: list | None = None,
        vectorized: bool = False,
    ) -> tuple[bytearray, tuple[tuple[int, int], ...]]:
        """One batched step: lane u's sixteen rows hashed from ``(tokens[u], contexts[u])``, every lane's rows
        read in one pass (one payload of ``lanes x 5,120`` B, lane-major), and the next contexts."""

        if len(tokens) != len(contexts) or not tokens:
            raise ValueError(
                f"PLE lane lookup needs one context per token: got {len(tokens)} tokens, {len(contexts)} contexts"
            )
        for lane, (token_id, context) in enumerate(zip(tokens, contexts)):
            for value in (token_id, *(() if context is None else context)):
                if isinstance(value, bool) or type(value) is not int or not 0 <= value < self.vocab_size:
                    raise ValueError(
                        f"PLE lane {lane} tokens must be exact integers in [0,{self.vocab_size}), got {value!r}"
                    )
        np_ids, np_next = self._hash_lanes_np(tokens, contexts)
        if proofs is None and not vectorized:
            payload = self._gather_mmap(np_ids)
        else:
            # the proofs are left in ``proofs`` for the caller's ``prove_deferred`` (the payload is not to be trusted before)
            payload = self._gather_mmap(np_ids, proofs, vectorized=vectorized)
        nxt = tuple(map(tuple, np_next.tolist()))
        return payload, nxt

    def close(self) -> None:
        self._closed = True
        if self._gather_pool is not None:
            self._gather_pool.shutdown()
            self._gather_pool = None
        self._maps = self._mm_tables = self._flat = None  # the maps close with the last array over them
        self._mm_maps = {}
        for reader in self.readers:
            reader.close()


class Qwen38TTNNPLE:
    """Synchronous global-B1 PLE decode for zero-based language layer one."""

    _fused_forward_prepared = None  # the ple kernel (a default) binds ttnn/fused/ple per instance
    _fused_forward_prepared_lanes = None  # its lane form (forward_prepared_lanes on the B row-blocks)
    _fused_forward_prepared_rows = None  # its rows form (forward_prepared_rows, the verify rows)
    _fused_rows_admits = None
    decode_activation_memory_config = None  # set when the weights carry the DRAM-sharded decode copies

    _ahead_pool: ThreadPoolExecutor | None = None  # (look_up_ahead)
    _rows_ahead: tuple[Any, Any, Any] | None = None

    def __init__(
        self,
        mesh_device,
        mesh_contract: Qwen38MeshContract,
        host_embedding: Qwen38HostPLEEmbedding,
        weights: Qwen38TTNNPLEWeights,
        *,
        collective_topology=None,
    ) -> None:
        mesh_contract.validate_mesh(mesh_device)
        weights.validate(mesh_contract)
        if host_embedding.config.ple_checkpoint_layer != weights.layer_index:
            raise ValueError("PLE host table and device weights refer to different layers")
        self.mesh_device = mesh_device
        self.mesh_contract = mesh_contract
        self.host_embedding = host_embedding
        self.weights = weights
        self.collective_topology = collective_topology or ttnn.Topology.Linear
        self._poisoned_prepared_inputs: list[Qwen38TTNNPLEPreparedInput] = []
        self._resident_lookup: Qwen38ResidentPLELookup | None = None
        self.compute_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        self.slab_compute_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi3,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        if weights.key_decode is not None:
            self.decode_activation_memory_config, self.key_decode_program_config = dram_sharded_matmul_configs(
                mesh_device,
                EMBEDDING_WIDTH,
                RESIDUAL_WIDTH // TP_SIZE,
                num_cores=DECODE_ACTIVATION_CORES,
                num_workers_per_dram_bank=_key_decode_workers(mesh_device),
            )
            value_activation, self.value_decode_program_config = dram_sharded_matmul_configs(
                mesh_device,
                EMBEDDING_WIDTH,
                LOCAL_HIDDEN_SIZE,
                num_cores=DECODE_ACTIVATION_CORES,
                num_workers_per_dram_bank=_key_decode_workers(mesh_device),
            )
            if value_activation != self.decode_activation_memory_config:
                raise RuntimeError("PLE decode key and value linears must read one activation layout")
        # The ple kernel (a default) binds the fused device body (ttnn/fused/ple) here; forward_prepared's chain stays.
        from models.demos.blackhole.qwen38_flash_next.ttnn import fused as fused_kernels
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import edge_trim

        if edge_trim.on("ple_kv") and weights.key_decode is None:
            edge_trim.build_kv(self)  # the merged key | value weight, before any trace capture
        if fused_kernels.enabled("ple"):
            self._fused_forward_prepared = functools.partial(fused_kernels.kernel("ple").fused, self)
            self._fused_forward_prepared_lanes = functools.partial(fused_kernels.ple.ple_lanes_fused, self)
            self._fused_forward_prepared_rows = functools.partial(fused_kernels.ple.ple_rows_fused, self)
            self._fused_rows_admits = fused_kernels.ple.rows_fused_admits

    def allocate_state(self) -> Qwen38TTNNPLEState:
        return Qwen38TTNNPLEState.allocate(self.mesh_device, self.mesh_contract)

    @property
    def resident_lookup(self) -> Qwen38ResidentPLELookup:
        """Persistent-descriptor host lookup, opened on first use and kept for the model lifetime."""

        if self._resident_lookup is None:
            self._resident_lookup = Qwen38ResidentPLELookup(self.host_embedding)
            self._resident_lookup.populate_mmaps()
        return self._resident_lookup

    def _validate_residual(self, tensor, *, label: str) -> None:
        if _shape(tensor) != RESIDUAL_LOCAL_SHAPE or tensor.dtype != ttnn.bfloat16:
            raise ValueError(f"{label} must be TILE BF16 {RESIDUAL_LOCAL_SHAPE}, got {_shape(tensor)} {tensor.dtype}")
        self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)

    def _distributed_group_norm(self, tensor, weight):
        self._validate_residual(tensor, label="PLE group-norm input")
        self.mesh_contract.validate_tensor(weight, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        stats = ttnn.rms_norm_pre_all_gather(
            tensor,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        stats = ttnn.reshape(stats, (1, 1, RESIDUAL_BRANCHES, 32))
        self.mesh_contract.validate_tensor(stats, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        gathered = ttnn.all_gather(
            stats,
            dim=3,
            cluster_axis=TP_AXIS,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _deallocate(stats)
        self.mesh_contract.validate_tensor(gathered, placement=TensorPlacement.REPLICATED)
        # The op applies one weight row to every row of a tile; ``weight`` has one per branch (tile rows 0..3).
        unit = ttnn.rms_norm_post_all_gather(
            tensor,
            gathered,
            epsilon=RMS_NORM_EPS,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
            dtype=ttnn.bfloat16,
        )
        _deallocate(gathered)
        normalized = ttnn.multiply(unit, weight, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(unit)
        self._validate_residual(normalized, label="PLE group-norm output")
        return normalized

    def _validate_prepared_row(self, tensor, *, label: str) -> None:
        self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        if (
            _shape(tensor) != (1, 1, 1, LOCAL_HIDDEN_SIZE)
            or tensor.dtype != ttnn.bfloat16
            or tensor.layout != ttnn.ROW_MAJOR_LAYOUT
        ):
            raise RuntimeError(
                f"{label} must be ROW_MAJOR BF16 [1,1,1,{LOCAL_HIDDEN_SIZE}], "
                f"got {tensor.layout} {tensor.dtype} {_shape(tensor)}"
            )

    def _upload_embedding(self, embedding: torch.Tensor):
        """The host row as the persistent ROW_MAJOR input: 1,280 B per device, tilized inside the body."""

        if tuple(embedding.shape) != (1, 1, EMBEDDING_WIDTH) or embedding.dtype != torch.bfloat16:
            raise RuntimeError(f"host PLE lookup must return BF16 [1,1,{EMBEDDING_WIDTH}]")
        tensor = ttnn.from_torch(
            embedding.reshape(1, 1, 1, EMBEDDING_WIDTH).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 3)),
        )
        self._validate_prepared_row(tensor, label="PLE upload")
        return tensor

    def _linear_dram_sharded(self, full_embedding, weight, program_config):
        projected_ws = ttnn.linear(
            full_embedding,
            weight,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=program_config,
            compute_kernel_config=self.compute_config,
        )
        projected = ttnn.to_memory_config(projected_ws, ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(projected_ws)
        return projected

    def _project(self, embedding_tile):
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import edge_trim

        sharded = self.decode_activation_memory_config is not None
        if sharded:
            full_embedding = ttnn.all_gather(
                embedding_tile, dim=3, cluster_axis=TP_AXIS, memory_config=self.decode_activation_memory_config
            )
        else:
            full_embedding = edge_trim.hidden_gather(embedding_tile, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(embedding_tile)
        self.mesh_contract.validate_tensor(full_embedding, placement=TensorPlacement.REPLICATED)
        if _shape(full_embedding) != (1, 1, 1, EMBEDDING_WIDTH):
            raise RuntimeError("PLE embedding all-gather did not reconstruct width 2560")
        if sharded:
            key_flat = self._linear_dram_sharded(
                full_embedding, self.weights.key_decode, self.key_decode_program_config
            )
            value = self._linear_dram_sharded(
                full_embedding, self.weights.value_decode, self.value_decode_program_config
            )
        elif edge_trim.on("ple_kv"):  # key | value as one DRAM-sharded matmul
            key_flat, value = edge_trim.ple_kv(self, full_embedding)
        else:
            key_flat = ttnn.linear(
                full_embedding,
                self.weights.key,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                compute_kernel_config=self.compute_config,
            )
            value = ttnn.linear(
                full_embedding,
                self.weights.value,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                compute_kernel_config=self.compute_config,
            )
        _deallocate(full_embedding)
        self.mesh_contract.validate_tensor(key_flat, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        self.mesh_contract.validate_tensor(value, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        if _shape(key_flat) != (1, 1, 1, RESIDUAL_WIDTH // TP_SIZE):
            raise RuntimeError(f"PLE key projection has local shape {_shape(key_flat)}")
        if _shape(value) != (1, 1, 1, LOCAL_HIDDEN_SIZE):
            raise RuntimeError(f"PLE value projection has local shape {_shape(value)}")
        key = ttnn.reshape(key_flat, RESIDUAL_LOCAL_SHAPE)
        _deallocate(key_flat)
        self._validate_residual(key, label="PLE key projection")
        return key, value

    @staticmethod
    def _same_host_context(left: torch.Tensor | None, right: torch.Tensor | None) -> bool:
        if left is None or right is None:
            return left is right
        return (
            left.device.type == "cpu"
            and right.device.type == "cpu"
            and left.dtype == torch.long
            and right.dtype == torch.long
            and tuple(left.shape) == tuple(right.shape)
            and torch.equal(left, right)
        )

    def prepare_decode_input(
        self,
        token_id: torch.Tensor,
        state: Qwen38TTNNPLEState,
        *,
        resident_lookup: bool = False,
    ) -> Qwen38TTNNPLEPreparedInput:
        """Resolve the host n-gram row and upload it before trace capture/replay."""

        state.validate()
        if token_id.device.type != "cpu" or token_id.dtype != torch.long or tuple(token_id.shape) != (1, 1):
            raise ValueError("PLE token_id must be host int64 [1,1]")
        source_context = None if state.token_context is None else state.token_context.clone()
        lookup = self.resident_lookup.lookup if resident_lookup else self.host_embedding.lookup
        embedding, next_context = lookup(token_id, state.token_context)
        embedding_sharded = self._upload_embedding(embedding)
        return Qwen38TTNNPLEPreparedInput(
            embedding_sharded=embedding_sharded,
            source_token_context=source_context,
            next_token_context=next_context.clone(),
        )

    def forward_prepared(
        self,
        residual,
        prepared: Qwen38TTNNPLEPreparedInput,
        state: Qwen38TTNNPLEState,
    ) -> Qwen38TTNNPLEResult:
        """Run only device PLE work while retaining the persistent prepared row."""
        if self._fused_forward_prepared is not None:
            return self._fused_forward_prepared(residual, prepared, state)
        self._validate_residual(residual, label="PLE residual input")
        state.validate()
        if not isinstance(prepared, Qwen38TTNNPLEPreparedInput) or not prepared.active:
            raise TypeError("PLE prepared input must be a live Qwen38TTNNPLEPreparedInput")
        if not self._same_host_context(state.token_context, prepared.source_token_context):
            raise RuntimeError("prepared PLE input does not match the state's host token context")
        self._validate_prepared_row(prepared.embedding_sharded, label="prepared PLE row")
        # The body's one layout op: tilize the 1,280 B row-major shard into the 32x640 tile (zero pad rows). The
        # persistent row stays untouched so the host can rewrite it for the next token.
        embedding_tile = ttnn.to_layout(
            prepared.embedding_sharded, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        # Metadata only, as after every local layout op in this model.
        embedding_tile.update_tensor_topology(prepared.embedding_sharded.tensor_topology())
        self.mesh_contract.validate_tensor(embedding_tile, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        if _shape(embedding_tile) != (1, 1, 1, LOCAL_HIDDEN_SIZE) or embedding_tile.layout != ttnn.TILE_LAYOUT:
            raise RuntimeError(f"PLE row tilize produced {embedding_tile.layout} {_shape(embedding_tile)}")
        key, value = self._project(embedding_tile)
        gated = self._gate(key, residual, value)
        _deallocate(key)
        normalized = self._distributed_group_norm(gated, self.weights.norm_conv)
        convolution = self._convolve(normalized, state)
        _deallocate(normalized)
        output = ttnn.add(gated, convolution, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(gated, convolution)
        self._validate_residual(output, label="PLE residual delta")
        # The host context was cloned while preparing the persistent input.
        # Reuse that immutable owner here so the captured device body performs
        # no host tensor allocation.
        state.token_context = prepared.next_token_context
        state.validate()
        return Qwen38TTNNPLEResult(output, state)

    def _gate(self, key, query, value):
        key_norm = self._distributed_group_norm(key, self.weights.norm_key)
        query_norm = self._distributed_group_norm(query, self.weights.norm_query)
        key_global = ttnn.all_gather(
            key_norm,
            dim=3,
            cluster_axis=TP_AXIS,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        query_global = ttnn.all_gather(
            query_norm,
            dim=3,
            cluster_axis=TP_AXIS,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _deallocate(key_norm, query_norm)
        global_shape = (1, 1, RESIDUAL_BRANCHES, HIDDEN_SIZE)
        for label, tensor in (("key", key_global), ("query", query_global)):
            self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)
            if _shape(tensor) != global_shape:
                raise RuntimeError(f"PLE global {label} norm has shape {_shape(tensor)}, expected {global_shape}")
        key_fp32 = ttnn.typecast(key_global, ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG)
        query_fp32 = ttnn.typecast(query_global, ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG)
        _deallocate(key_global, query_global)
        products = ttnn.multiply(key_fp32, query_fp32, memory_config=ttnn.L1_MEMORY_CONFIG)
        _deallocate(key_fp32, query_fp32)
        unscaled_gate = ttnn.sum(
            products,
            dim=3,
            keepdim=True,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(products)
        gate = ttnn.multiply(unscaled_gate, HIDDEN_SIZE**-0.5, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(unscaled_gate)
        self.mesh_contract.validate_tensor(gate, placement=TensorPlacement.REPLICATED)

        magnitude = ttnn.abs(gate, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        bounded = ttnn.clamp(magnitude, min=1.0e-6, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        root = ttnn.sqrt(bounded, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        direction = ttnn.sign(gate, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(magnitude, bounded, gate)
        transformed = ttnn.multiply(root, direction, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(root, direction)
        coefficient = ttnn.sigmoid(transformed, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(transformed)
        value_branches = ttnn.repeat(value, (1, 1, RESIDUAL_BRANCHES, 1), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(value)
        gated = ttnn.multiply(value_branches, coefficient, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(value_branches, coefficient)
        self._validate_residual(gated, label="PLE gated value")
        return gated

    def _convolve(self, normalized, state: Qwen38TTNNPLEState):
        # PyTorch Conv1d cross-correlation for dilation=3 uses state positions
        # t-9, t-6, t-3 and the current row for taps 0,1,2,3 respectively.
        rows = (state.conv[0], state.conv[3], state.conv[6], normalized)
        convolution = ttnn.multiply(rows[0], self.weights.conv_taps[0], memory_config=ttnn.L1_MEMORY_CONFIG)
        for row, tap in zip(rows[1:], self.weights.conv_taps[1:]):
            previous = convolution
            convolution = ttnn.mac(row, tap, previous)
            if _tensor_key(convolution) != _tensor_key(previous):
                _deallocate(previous)
        convolution = ttnn.silu(convolution, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self._validate_residual(convolution, label="PLE convolution")

        for index in range(CONV_STATE_LENGTH - 1):
            _copy_inplace(state.conv[index + 1], state.conv[index], label=f"PLE conv shift {index}")
        _copy_inplace(normalized, state.conv[-1], label="PLE conv newest row")
        return convolution

    def forward_decode(
        self,
        residual,
        token_id: torch.Tensor,
        state: Qwen38TTNNPLEState,
    ) -> Qwen38TTNNPLEResult:
        """Return the PLE residual delta for exactly one host token."""

        self._validate_residual(residual, label="PLE residual input")
        state.validate()
        if token_id.device.type != "cpu" or token_id.dtype != torch.long or tuple(token_id.shape) != (1, 1):
            raise ValueError("PLE token_id must be host int64 [1,1]")
        prepared = self.prepare_decode_input(token_id, state)
        try:
            result = self.forward_prepared(residual, prepared, state)
        except BaseException:
            # A device enqueue failure makes prepared-input lifetime uncertain.
            # Keep its owner until mesh teardown instead of scheduling a
            # potentially unsafe deallocation onto the failed queue.
            self._poisoned_prepared_inputs.append(prepared)
            raise
        prepared.release()
        return result

    # ------------------------------------------------------------------ rows path (MTP v2 verify)
    # ``forward_prepared_rows`` runs the 1-row device PLE on token-major ``[1,rows,4,640]``. The dilated conv reads the
    # window ``[9 history rows | rows new rows]`` with four slices (taps at offsets 0, 3, 6, 9); ``commit_rows``
    # selects the next history ``window[c : c + 9]``, ``c = accepted + 1``, by an exact one-hot multiply/add. The
    # [1,1,4,640] per-branch norm weight is reused for every token.

    def allocate_rows_state(self, rows: int, *, history=None, slab_rows: int = 0) -> Qwen38TTNNPLERowsState:
        """``slab_rows``: also the buffers of a slab of that many rows (:meth:`inject_slab`) carrying this history."""

        slab = Qwen38TTNNPLESlabBuffers.allocate(self.mesh_device, self.weights, slab_rows) if slab_rows else None
        return Qwen38TTNNPLERowsState.allocate(
            self.mesh_device, self.mesh_contract, rows=rows, history=history, slab=slab
        )

    def _validate_rows_residual(self, tensor, rows: int, *, label: str) -> None:
        expected = _rows_residual_shape(rows)
        if _shape(tensor) != expected or tensor.dtype != ttnn.bfloat16:
            raise ValueError(f"{label} must be TILE BF16 {expected}, got {_shape(tensor)} {tensor.dtype}")
        self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)

    def host_rows(
        self, tokens: Sequence[int], context: tuple[int, int] | None
    ) -> tuple[torch.Tensor, tuple[tuple[int, int] | None, ...]]:
        """The n-gram rows of ``tokens`` looked up sequentially from ``context``, as BF16 ``[1,1,rows,2560]``.

        Row i uses the context after rows 0 .. i-1; ``contexts[c]`` is the context after committing c rows.
        """

        if len(tokens) == 0:
            raise ValueError("PLE rows need at least one token")
        tokens = [int(token) for token in tokens]
        payload, contexts = self.resident_lookup.lookup_tokens(tokens, context)
        host = torch.frombuffer(payload, dtype=torch.bfloat16).reshape(1, 1, len(tokens), EMBEDDING_WIDTH)
        return host, contexts

    def host_words(self, tokens: Sequence[int], context: tuple[int, int] | None):
        """:meth:`host_rows` as the bf16 rows' int64 words, a numpy array ``[rows, 640]``, for a verify pass's few rows."""

        lookup = self.resident_lookup
        lookup._require_tokens(tokens, context)
        if lookup.defer_proofs and 0 < len(tokens) <= FEW_TOKENS:
            words, contexts = lookup.gather_few(tokens, context)
        else:
            payload, contexts = lookup.lookup_tokens(tokens, context)
            words = np.frombuffer(payload, dtype=np.int64)
        return words.reshape(len(tokens), EMBEDDING_WIDTH // 4), contexts

    def host_row_shards(
        self, tokens: Sequence[int], context: tuple[int, int] | None
    ) -> tuple[Any, tuple[tuple[int, int] | None, ...]]:
        """:meth:`host_rows` as the host tensor of a pass's upload (ROW_MAJOR BF16 ``[1, 1, rows, 2560 / devices]`` per device),
        gathered into the devices' own rows.  Its memory is one of ``HOST_ROW_SLOTS`` that take turns: it holds until as
        many later calls with this row count."""

        tokens = list(tokens)
        ahead, self._rows_ahead = self._rows_ahead, None
        if ahead is not None:
            contexts = ahead[1].result()  # one lookup at a time
            if ahead[0] == (tokens, context):
                return ahead[2], contexts
        targets, host = self._host_row_slot(len(tokens))
        return host, self.resident_lookup.lookup_tokens_into(tokens, context, targets)

    def allocate_host_rows(self, rows: int) -> None:
        """The buffers of :meth:`host_row_shards` for a pass's row count, before its first request."""

        for _ in range(HOST_ROW_SLOTS):
            self._host_row_slot(rows)

    def _host_row_slot(self, rows: int) -> tuple[list[np.ndarray], Any]:
        slots = self.__dict__.setdefault("_host_row_slots", {}).setdefault(rows, [])
        if len(slots) < HOST_ROW_SLOTS:
            memory = torch.zeros(TP_SIZE, 1, rows, LOCAL_HIDDEN_SIZE, dtype=torch.bfloat16)
            memory[-1, 0, -1, -1] = 1.0
            host = ttnn.from_torch(
                memory,
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 0)),
            )
            memory[-1, 0, -1, -1] = 2.0
            if float(ttnn.to_torch(ttnn.get_device_tensors(host)[-1])[0, 0, -1, -1]) != 2.0:
                raise RuntimeError("the PLE rows' host tensor does not share its memory")
            # each device's rows were one contiguous block to be shared; what they are is a shard of the hidden width
            topology = host.tensor_topology()
            placements = [ttnn.PlacementReplicate(), ttnn.PlacementShard(3)]
            host.update_tensor_topology(
                ttnn.TensorTopology(topology.distribution_shape(), placements, topology.mesh_coords())
            )
            words = memory.view(torch.int16).numpy().view(np.int64)
            slots.append(([words[device, 0].reshape(rows, -1, HEAD_WORDS) for device in range(TP_SIZE)], host))
        else:
            slots.append(slots.pop(0))
        return slots[-1]

    def look_up_ahead(self, tokens: Sequence[int], context: tuple[int, int] | None) -> None:
        """Start the table reads of the next :meth:`host_row_shards` call on a thread; a call with other arguments ignores
        them."""

        tokens = list(tokens)
        if self._ahead_pool is None:
            self._ahead_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ple-ahead")
        targets, host = self._host_row_slot(len(tokens))
        job = self._ahead_pool.submit(self.resident_lookup.lookup_tokens_into, tokens, context, targets)
        self._rows_ahead = (tokens, context), job, host

    def host_rows_lanes(
        self,
        tokens_by_lane: Sequence[Sequence[int]],
        contexts: Sequence[tuple[int, int] | None],
        proofs: list | None = None,
    ) -> tuple[torch.Tensor, tuple[tuple[tuple[int, int] | None, ...], ...]]:
        """:meth:`host_rows` for B lanes in one table read: the lane-major ``[1,1,B*R,2560]`` rows (lane u's R rows at
        ``u*R``, looked up from lane u's own context) and per lane its R + 1 contexts.  ``proofs``: see
        :meth:`Qwen38ResidentPLELookup.lookup_tokens_lanes`."""

        if not tokens_by_lane or any(len(tokens) == 0 for tokens in tokens_by_lane):
            raise ValueError("PLE lane rows need at least one token per lane")
        payload, lane_contexts = self.resident_lookup.lookup_tokens_lanes(
            [[int(token) for token in tokens] for tokens in tokens_by_lane], contexts, proofs
        )
        rows = sum(len(tokens) for tokens in tokens_by_lane)
        host = torch.frombuffer(payload, dtype=torch.bfloat16).reshape(1, 1, rows, EMBEDDING_WIDTH)
        return host, lane_contexts

    def _validate_prepared_rows(self, tensor, rows: int, *, label: str) -> None:
        self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        expected = (1, 1, rows, LOCAL_HIDDEN_SIZE)
        if _shape(tensor) != expected or tensor.dtype != ttnn.bfloat16 or tensor.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(
                f"{label} must be ROW_MAJOR BF16 {list(expected)}, got {tensor.layout} {tensor.dtype} {_shape(tensor)}"
            )

    def prepare_rows_input(
        self, tokens: Sequence[int], rows_state: Qwen38TTNNPLERowsState, *, rows: int | None = None
    ) -> Qwen38TTNNPLERowsPreparedInput:
        """Look up and upload the ``rows`` tokens of one pass (host work, before capture or between replays).

        ``rows`` (a prefill slab) sizes the upload past the rows state: the slab's PLE runs the rows state's 128-row
        pass per block of the uploaded rows."""

        rows_state.validate()
        rows = rows_state.rows if rows is None else rows
        if rows != rows_state.rows and (not is_slab_rows(rows) or rows_state.rows != LONG_CHUNK_ROWS):
            raise ValueError(f"PLE rows input of {rows} rows needs a slab row count over a 128-row rows state")
        if len(tokens) != rows:
            raise ValueError(f"PLE rows input needs {rows} tokens, got {len(tokens)}")
        host, contexts = self.host_rows(tokens, rows_state.token_context)
        tensor = ttnn.from_torch(
            host.contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 3)),
        )
        self._validate_prepared_rows(tensor, rows, label="PLE rows upload")
        return Qwen38TTNNPLERowsPreparedInput(tensor, tuple(int(token) for token in tokens), contexts)

    def _distributed_group_norm_rows(self, tensor, weight, rows: int):
        self._validate_rows_residual(tensor, rows, label="PLE rows group-norm input")
        self.mesh_contract.validate_tensor(weight, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        stats = ttnn.rms_norm_pre_all_gather(
            tensor,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        stats = ttnn.reshape(stats, (1, rows, RESIDUAL_BRANCHES, 32))
        self.mesh_contract.validate_tensor(stats, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        gathered = ttnn.all_gather(stats, dim=3, cluster_axis=TP_AXIS, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(stats)
        self.mesh_contract.validate_tensor(gathered, placement=TensorPlacement.REPLICATED)
        # The op applies one weight row to every row of a tile; ``weight`` has one per branch (tile rows 0..3).
        unit = ttnn.rms_norm_post_all_gather(
            tensor,
            gathered,
            epsilon=RMS_NORM_EPS,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
            dtype=ttnn.bfloat16,
        )
        _deallocate(gathered)
        normalized = ttnn.multiply(unit, weight, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(unit)
        self._validate_rows_residual(normalized, rows, label="PLE rows group-norm output")
        return normalized

    def _project_rows(self, embedding_tile, rows: int):
        full_embedding = ttnn.all_gather(
            embedding_tile, dim=3, cluster_axis=TP_AXIS, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        _deallocate(embedding_tile)
        self.mesh_contract.validate_tensor(full_embedding, placement=TensorPlacement.REPLICATED)
        if _shape(full_embedding) != (1, 1, rows, EMBEDDING_WIDTH):
            raise RuntimeError(
                f"PLE rows embedding all-gather gave {_shape(full_embedding)}, expected {(1, 1, rows, EMBEDDING_WIDTH)}"
            )
        key_flat = ttnn.linear(
            full_embedding,
            self.weights.key,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        value_flat = ttnn.linear(
            full_embedding,
            self.weights.value,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(full_embedding)
        self.mesh_contract.validate_tensor(key_flat, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        self.mesh_contract.validate_tensor(value_flat, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        if _shape(key_flat) != (1, 1, rows, RESIDUAL_WIDTH // TP_SIZE):
            raise RuntimeError(f"PLE rows key projection has local shape {_shape(key_flat)}")
        if _shape(value_flat) != (1, 1, rows, LOCAL_HIDDEN_SIZE):
            raise RuntimeError(f"PLE rows value projection has local shape {_shape(value_flat)}")
        # Token t's 2560 key columns become its [4,640] branch block; the value row becomes [1,640] per token. At one
        # row a same-shape reshape is a view of its input (releasing the input frees it), so the row is used as is.
        key = ttnn.reshape(key_flat, _rows_residual_shape(rows))
        value_shape = (1, rows, 1, LOCAL_HIDDEN_SIZE)
        value = value_flat if _shape(value_flat) == value_shape else ttnn.reshape(value_flat, value_shape)
        _deallocate(key_flat, None if value is value_flat else value_flat)
        self._validate_rows_residual(key, rows, label="PLE rows key projection")
        if _shape(value) != (1, rows, 1, LOCAL_HIDDEN_SIZE):
            raise RuntimeError(
                f"PLE rows value has local shape {_shape(value)}, expected {(1, rows, 1, LOCAL_HIDDEN_SIZE)}"
            )
        return key, value

    def _gate_dot_sharded(self, key_norm, query_norm, rows: int):
        """The key-query products of the token rows ``[1, rows, 4, 640]`` summed over the hidden width in fp32: each device
        sums its own columns and the four partial sums cross the line, not the operands (consumed)."""

        dram = ttnn.DRAM_MEMORY_CONFIG
        key_fp32 = ttnn.typecast(key_norm, ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG)
        query_fp32 = ttnn.typecast(query_norm, ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG)
        _deallocate(key_norm, query_norm)
        products = ttnn.multiply(key_fp32, query_fp32, memory_config=ttnn.L1_MEMORY_CONFIG)
        _deallocate(key_fp32, query_fp32)
        partial = ttnn.sum(products, dim=3, keepdim=True, memory_config=dram, compute_kernel_config=self.compute_config)
        _deallocate(products)
        gathered = ttnn.all_gather(partial, dim=0, cluster_axis=TP_AXIS, memory_config=dram)
        _deallocate(partial)
        total = ttnn.experimental.fast_reduce_nc(
            gathered, dims=[0], output=None, compute_kernel_config=self.compute_config, memory_config=dram
        )
        _deallocate(gathered)
        if _shape(total) != (1, rows, RESIDUAL_BRANCHES, 1):
            total = ttnn.reshape(total, (1, rows, RESIDUAL_BRANCHES, 1), total.padded_shape)
        return total

    def _gate_dot_gathered(self, key_norm, query_norm, rows: int):
        """The same products over the gathered operands (consumed), summed in one reduce."""

        dram = ttnn.DRAM_MEMORY_CONFIG
        key_global = ttnn.all_gather(key_norm, dim=3, cluster_axis=TP_AXIS, memory_config=dram)
        query_global = ttnn.all_gather(query_norm, dim=3, cluster_axis=TP_AXIS, memory_config=dram)
        _deallocate(key_norm, query_norm)
        global_shape = (1, rows, RESIDUAL_BRANCHES, HIDDEN_SIZE)
        for label, tensor in (("key", key_global), ("query", query_global)):
            self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)
            if _shape(tensor) != global_shape:
                raise RuntimeError(f"PLE rows global {label} norm has shape {_shape(tensor)}, expected {global_shape}")
        key_fp32 = ttnn.typecast(key_global, ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG)
        query_fp32 = ttnn.typecast(query_global, ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG)
        _deallocate(key_global, query_global)
        products = ttnn.multiply(key_fp32, query_fp32, memory_config=dram)
        _deallocate(key_fp32, query_fp32)
        unscaled_gate = ttnn.sum(
            products, dim=3, keepdim=True, memory_config=dram, compute_kernel_config=self.compute_config
        )
        _deallocate(products)
        return unscaled_gate

    def _gate_rows(self, key, query, value, rows: int, *, sharded_dot: bool = False):
        """``sharded_dot`` (the lanes pass): the dot product by :meth:`_gate_dot_sharded`, the same sum in another order."""

        dram = ttnn.DRAM_MEMORY_CONFIG
        key_norm = self._distributed_group_norm_rows(key, self.weights.norm_key, rows)
        query_norm = self._distributed_group_norm_rows(query, self.weights.norm_query, rows)
        if sharded_dot:
            unscaled_gate = self._gate_dot_sharded(key_norm, query_norm, rows)
        else:
            unscaled_gate = self._gate_dot_gathered(key_norm, query_norm, rows)
        gate = ttnn.multiply(unscaled_gate, HIDDEN_SIZE**-0.5, memory_config=dram)
        _deallocate(unscaled_gate)
        self.mesh_contract.validate_tensor(gate, placement=TensorPlacement.REPLICATED)
        if _shape(gate) != (1, rows, RESIDUAL_BRANCHES, 1):
            raise RuntimeError(f"PLE rows gate has shape {_shape(gate)}, expected {(1, rows, RESIDUAL_BRANCHES, 1)}")

        magnitude = ttnn.abs(gate, memory_config=dram)
        bounded = ttnn.clamp(magnitude, min=1.0e-6, memory_config=dram)
        root = ttnn.sqrt(bounded, memory_config=dram)
        direction = ttnn.sign(gate, memory_config=dram)
        _deallocate(magnitude, bounded, gate)
        transformed = ttnn.multiply(root, direction, memory_config=dram)
        _deallocate(root, direction)
        coefficient = ttnn.sigmoid(transformed, memory_config=dram)
        _deallocate(transformed)
        value_branches = ttnn.repeat(value, (1, 1, RESIDUAL_BRANCHES, 1), memory_config=dram)
        _deallocate(value)
        gated = ttnn.multiply(value_branches, coefficient, memory_config=dram)
        _deallocate(value_branches, coefficient)
        self._validate_rows_residual(gated, rows, label="PLE rows gated value")
        return gated

    def _conv_window_rows(self, rows_state: Qwen38TTNNPLERowsState):
        """``[history | normalized]`` on the token dim: output row j reads window rows j, j+3, j+6, j+9."""

        window = ttnn.concat([rows_state.history, rows_state.normalized], dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self._validate_rows_residual(window, CONV_STATE_LENGTH + rows_state.rows, label="PLE rows conv window")
        return window

    def _convolve_rows(self, rows_state: Qwen38TTNNPLERowsState):
        rows = rows_state.rows
        window = self._conv_window_rows(rows_state)
        pieces = [
            ttnn.slice(
                window,
                (0, tap * CONV_DILATION, 0, 0),
                (1, tap * CONV_DILATION + rows, RESIDUAL_BRANCHES, LOCAL_HIDDEN_SIZE),
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            for tap in range(CONV_KERNEL_SIZE)
        ]
        _deallocate(window)
        convolution = ttnn.multiply(pieces[0], self.weights.conv_taps[0], memory_config=ttnn.L1_MEMORY_CONFIG)
        for piece, tap in zip(pieces[1:], self.weights.conv_taps[1:]):
            previous = convolution
            convolution = ttnn.mac(piece, tap, previous)
            if _tensor_key(convolution) != _tensor_key(previous):
                _deallocate(previous)
        _deallocate(*pieces)
        convolution = ttnn.silu(convolution, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self._validate_rows_residual(convolution, rows, label="PLE rows convolution")
        return convolution

    def forward_prepared_rows(
        self, residual_rows, prepared: Qwen38TTNNPLERowsPreparedInput, rows_state: Qwen38TTNNPLERowsState
    ) -> Qwen38TTNNPLERowsResult:
        """The residual delta for ``rows`` tokens ``[1,rows,4,640]``; the history is not advanced (see ``commit_rows``).

        The host context is not checked here (the verify body has no host token): the caller prepared the
        rows from ``rows_state.token_context`` and commits ``prepared.contexts[accepted + 1]`` afterwards.
        """

        if self._fused_forward_prepared_rows is not None and self._fused_rows_admits(rows_state.rows):
            return self._fused_forward_prepared_rows(residual_rows, prepared, rows_state)
        rows_state.validate()
        rows = rows_state.rows
        self._validate_rows_residual(residual_rows, rows, label="PLE rows residual input")
        if not isinstance(prepared, Qwen38TTNNPLERowsPreparedInput) or not prepared.active:
            raise TypeError("PLE rows input must be a live Qwen38TTNNPLERowsPreparedInput")
        self._validate_prepared_rows(prepared.embedding_rows, rows, label="prepared PLE rows")
        embedding_tile = ttnn.to_layout(
            prepared.embedding_rows, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        embedding_tile.update_tensor_topology(prepared.embedding_rows.tensor_topology())
        self.mesh_contract.validate_tensor(embedding_tile, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        if _shape(embedding_tile) != (1, 1, rows, LOCAL_HIDDEN_SIZE) or embedding_tile.layout != ttnn.TILE_LAYOUT:
            raise RuntimeError(f"PLE rows tilize produced {embedding_tile.layout} {_shape(embedding_tile)}")
        key, value = self._project_rows(embedding_tile, rows)
        gated = self._gate_rows(key, residual_rows, value, rows)
        _deallocate(key)
        normalized = self._distributed_group_norm_rows(gated, self.weights.norm_conv, rows)
        # The conv input rows are kept for the commit's history select.
        _copy_inplace(normalized, rows_state.normalized, label="PLE rows normalized")
        _deallocate(normalized)
        convolution = self._convolve_rows(rows_state)
        output = ttnn.add(gated, convolution, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(gated, convolution)
        self._validate_rows_residual(output, rows, label="PLE rows residual delta")
        return Qwen38TTNNPLERowsResult(output, rows_state)

    rows_program: Any = None  # ``fused.ple_rows.Program``: the verify's injection, made by the owner of its state

    def prepare_rows_program(self) -> None:
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import ple_rows

        if self.rows_program is None:
            self.rows_program = ple_rows.Program(self)

    def inject_rows(self, residual_rows, prepared: Qwen38TTNNPLERowsPreparedInput, rows_state: Qwen38TTNNPLERowsState):
        """PLE injection for ``rows`` branch-major residual rows ``[1,4,rows,640]``; the input is consumed.

        The same permute pair as the layer's 1-row injection (``_apply_ple``), with the tokens on the
        branch-row layout's dim 1, around :meth:`forward_prepared_rows`; returns ``residual + delta``.
        """

        rows = rows_state.rows
        expected = (1, RESIDUAL_BRANCHES, rows, LOCAL_HIDDEN_SIZE)
        if _shape(residual_rows) != expected or residual_rows.dtype != ttnn.bfloat16:
            raise ValueError(
                f"rows residual must be BF16 TILE {expected}, got {_shape(residual_rows)} {residual_rows.dtype}"
            )
        self.mesh_contract.validate_tensor(residual_rows, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        token_rows = ttnn.permute(residual_rows, (0, 2, 1, 3), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        result = self.forward_prepared_rows(token_rows, prepared, rows_state)
        delta = ttnn.permute(result.residual_delta, (0, 2, 1, 3), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(token_rows, result.residual_delta)
        if _shape(delta) != expected:
            raise RuntimeError(f"PLE rows delta has shape {_shape(delta)}, expected {expected}")
        injected = ttnn.add(residual_rows, delta, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(residual_rows, delta)
        if _shape(injected) != expected:
            raise RuntimeError(f"PLE-injected rows have shape {_shape(injected)}, expected {expected}")
        self.mesh_contract.validate_tensor(injected, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        return injected

    def commit_rows(self, rows_state: Qwen38TTNNPLERowsState, selectors: Qwen38TTNNRowsSelectors) -> None:
        """``history <- window[c : c + 9]`` with ``c = accepted + 1`` (exact one-hot multiply/add select)."""

        rows_state.validate()
        rows = rows_state.rows
        selectors.validate(rows)
        window = self._conv_window_rows(rows_state)
        terms = []
        for committed in range(1, rows + 1):
            candidate = ttnn.slice(
                window,
                (0, committed, 0, 0),
                (1, committed + CONV_STATE_LENGTH, RESIDUAL_BRANCHES, LOCAL_HIDDEN_SIZE),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            if rows == 1:
                landed = ttnn.multiply(candidate, selectors.onehot_bf16[0], output_tensor=rows_state.history)
                if landed is not None and _tensor_key(landed) != _tensor_key(rows_state.history):
                    raise RuntimeError("PLE rows history select did not land in its persistent buffer")
            else:
                terms.append(
                    ttnn.multiply(
                        candidate, selectors.onehot_bf16[committed - 1], memory_config=ttnn.DRAM_MEMORY_CONFIG
                    )
                )
            _deallocate(candidate)
        _deallocate(window)
        if rows == 1:
            return
        acc = terms[0]
        for term in terms[1:-1]:
            previous = acc
            acc = ttnn.add(previous, term, memory_config=ttnn.DRAM_MEMORY_CONFIG, fast_and_approximate_mode=False)
            _deallocate(previous, term)
        landed = ttnn.add(acc, terms[-1], output_tensor=rows_state.history, fast_and_approximate_mode=False)
        if landed is not None and _tensor_key(landed) != _tensor_key(rows_state.history):
            raise RuntimeError("PLE rows history select did not land in its persistent buffer")
        _deallocate(acc, terms[-1])

    # ------------------------------------------------------------------ lane rows path (MTP lanes verify)
    # B lanes of R rows in one 32-row tile, lane-major (row u*R + j = lane u's row j). Projection, gate and norm run
    # over the B*R rows; the dilated FIR runs per lane window through the batch axis; the commit selects per lane.

    def allocate_lane_rows_state(self, lanes: int, rows: int) -> Qwen38TTNNPLELaneRowsState:
        return Qwen38TTNNPLELaneRowsState.allocate(self.mesh_device, self.mesh_contract, lanes=lanes, rows=rows)

    def lane_rows_state_view(self, state: Qwen38TTNNPLELaneRowsState, lanes: int, alias) -> Qwen38TTNNPLELaneRowsState:
        return state.width_view(lanes, alias)

    def _lane_rows_window(self, lanes_state: Qwen38TTNNPLELaneRowsState):
        """``[history | normalized]`` per lane on the token dim: ``[B, 9 + R, 4, 640]``."""

        window = ttnn.concat(
            [lanes_state.history, lanes_state.normalized], dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        expected = (lanes_state.lanes, CONV_STATE_LENGTH + lanes_state.rows, RESIDUAL_BRANCHES, LOCAL_HIDDEN_SIZE)
        if _shape(window) != expected:
            raise RuntimeError(f"PLE lane rows conv window has shape {_shape(window)}, expected {expected}")
        return window

    def _convolve_rows_lanes(self, lanes_state: Qwen38TTNNPLELaneRowsState):
        """The rows path's dilated FIR on every lane's window: tap t reads window rows ``3t .. 3t + R - 1`` of every
        lane (one slice over the batch), the same tap arithmetic as ``_convolve_rows``; ``[B, R, 4, 640]``."""

        lanes, rows = lanes_state.lanes, lanes_state.rows
        window = self._lane_rows_window(lanes_state)
        pieces = [
            ttnn.slice(
                window,
                (0, tap * CONV_DILATION, 0, 0),
                (lanes, tap * CONV_DILATION + rows, RESIDUAL_BRANCHES, LOCAL_HIDDEN_SIZE),
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            for tap in range(CONV_KERNEL_SIZE)
        ]
        _deallocate(window)
        convolution = ttnn.multiply(pieces[0], self.weights.conv_taps[0], memory_config=ttnn.L1_MEMORY_CONFIG)
        for piece, tap in zip(pieces[1:], self.weights.conv_taps[1:]):
            previous = convolution
            convolution = ttnn.mac(piece, tap, previous)
            if _tensor_key(convolution) != _tensor_key(previous):
                _deallocate(previous)
        _deallocate(*pieces)
        convolution = ttnn.silu(convolution, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        expected = (lanes, rows, RESIDUAL_BRANCHES, LOCAL_HIDDEN_SIZE)
        if _shape(convolution) != expected:
            raise RuntimeError(f"PLE lane rows convolution has shape {_shape(convolution)}, expected {expected}")
        return convolution

    def forward_prepared_rows_lanes(
        self, residual_rows, prepared: Qwen38TTNNPLERowsPreparedInput, lanes_state: Qwen38TTNNPLELaneRowsState
    ):
        """The residual delta for the B*R lane-major token rows ``[1,B*R,4,640]``; the histories are not advanced
        (see :meth:`commit_rows_lanes`).  ``prepared`` holds the B*R rows looked up per lane from the lanes' own
        contexts (the caller's host work); the conv input rows land in ``normalized`` per lane through a view."""

        lanes_state.validate()
        lanes, rows = lanes_state.lanes, lanes_state.rows
        total = lanes * rows
        self._validate_rows_residual(residual_rows, total, label="PLE lane rows residual input")
        if not isinstance(prepared, Qwen38TTNNPLERowsPreparedInput) or not prepared.active:
            raise TypeError("PLE lane rows input must be a live Qwen38TTNNPLERowsPreparedInput")
        if self._fused_forward_prepared_rows is not None and self._fused_rows_admits(total):
            from models.demos.blackhole.qwen38_flash_next.ttnn.fused import ple as fused_ple

            return fused_ple.ple_lane_rows_fused(self, residual_rows, prepared, lanes_state)
        self._validate_prepared_rows(prepared.embedding_rows, total, label="prepared PLE lane rows")
        embedding_tile = ttnn.to_layout(
            prepared.embedding_rows, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        embedding_tile.update_tensor_topology(prepared.embedding_rows.tensor_topology())
        self.mesh_contract.validate_tensor(embedding_tile, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        if _shape(embedding_tile) != (1, 1, total, LOCAL_HIDDEN_SIZE) or embedding_tile.layout != ttnn.TILE_LAYOUT:
            raise RuntimeError(f"PLE lane rows tilize produced {embedding_tile.layout} {_shape(embedding_tile)}")
        key, value = self._project_rows(embedding_tile, total)
        gated = self._gate_rows(key, residual_rows, value, total, sharded_dot=True)
        _deallocate(key)
        normalized = self._distributed_group_norm_rows(gated, self.weights.norm_conv, total)
        # [1, B*R, 4, 640] -> [B, R, 4, 640]: whole token tiles in the same order, the same pages (a view).
        per_lane = ttnn.experimental.view(normalized, (lanes, rows, RESIDUAL_BRANCHES, LOCAL_HIDDEN_SIZE))
        per_lane.update_tensor_topology(normalized.tensor_topology())
        _copy_inplace(per_lane, lanes_state.normalized, label="PLE lane rows normalized")
        _deallocate(normalized)
        convolution = self._convolve_rows_lanes(lanes_state)
        rows_conv = ttnn.experimental.view(convolution, (1, total, RESIDUAL_BRANCHES, LOCAL_HIDDEN_SIZE))
        rows_conv.update_tensor_topology(convolution.tensor_topology())
        output = ttnn.add(gated, rows_conv, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(gated, convolution)
        self._validate_rows_residual(output, total, label="PLE lane rows residual delta")
        return output

    def inject_rows_lanes(
        self, residual_rows, prepared: Qwen38TTNNPLERowsPreparedInput, lanes_state: Qwen38TTNNPLELaneRowsState
    ):
        """PLE injection for the B*R branch-major lane-major residual rows ``[1,4,B*R,640]``; the input is consumed."""

        total = lanes_state.lanes * lanes_state.rows
        expected = (1, RESIDUAL_BRANCHES, total, LOCAL_HIDDEN_SIZE)
        if _shape(residual_rows) != expected or residual_rows.dtype != ttnn.bfloat16:
            raise ValueError(
                f"lane rows residual must be BF16 TILE {expected}, got {_shape(residual_rows)} {residual_rows.dtype}"
            )
        self.mesh_contract.validate_tensor(residual_rows, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        token_rows = ttnn.permute(residual_rows, (0, 2, 1, 3), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        delta_rows = self.forward_prepared_rows_lanes(token_rows, prepared, lanes_state)
        delta = ttnn.permute(delta_rows, (0, 2, 1, 3), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(token_rows, delta_rows)
        if _shape(delta) != expected:
            raise RuntimeError(f"PLE lane rows delta has shape {_shape(delta)}, expected {expected}")
        injected = ttnn.add(residual_rows, delta, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(residual_rows, delta)
        if _shape(injected) != expected:
            raise RuntimeError(f"PLE-injected lane rows have shape {_shape(injected)}, expected {expected}")
        self.mesh_contract.validate_tensor(injected, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        return injected

    def commit_rows_lanes(
        self, lanes_state: Qwen38TTNNPLELaneRowsState, selectors: Qwen38TTNNRowsSelectorsLanes
    ) -> None:
        """``history_u <- window_u[c_u : c_u + 9]`` for every lane (exact one-hot multiply/add select over the R + 1
        candidates; ``c_u = 0`` keeps the history)."""

        lanes_state.validate()
        lanes, rows = lanes_state.lanes, lanes_state.rows
        selectors.validate(lanes, rows)
        window = self._lane_rows_window(lanes_state)
        terms = []
        for committed in range(rows + 1):
            candidate = ttnn.slice(
                window,
                (0, committed, 0, 0),
                (lanes, committed + CONV_STATE_LENGTH, RESIDUAL_BRANCHES, LOCAL_HIDDEN_SIZE),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            terms.append(
                ttnn.multiply(candidate, selectors.onehot_bf16[committed], memory_config=ttnn.DRAM_MEMORY_CONFIG)
            )
            _deallocate(candidate)
        _deallocate(window)
        acc = terms[0]
        for term in terms[1:-1]:
            previous = acc
            acc = ttnn.add(previous, term, memory_config=ttnn.DRAM_MEMORY_CONFIG, fast_and_approximate_mode=False)
            _deallocate(previous, term)
        landed = ttnn.add(acc, terms[-1], output_tensor=lanes_state.history, fast_and_approximate_mode=False)
        if landed is not None and _tensor_key(landed) != _tensor_key(lanes_state.history):
            raise RuntimeError("PLE lane rows history select did not land in its persistent buffer")
        _deallocate(acc, terms[-1])

    def commit_rows_full(self, rows_state: Qwen38TTNNPLERowsState) -> None:
        """``history <- normalized[rows - 9 : rows]``: every row committed (the long chunk), one slice and one copy."""

        rows_state.validate()
        rows = rows_state.rows
        if rows < CONV_STATE_LENGTH:
            raise ValueError(f"a full commit needs at least {CONV_STATE_LENGTH} rows, the state has {rows}")
        history = ttnn.slice(
            rows_state.normalized,
            (0, rows - CONV_STATE_LENGTH, 0, 0),
            (1, rows, RESIDUAL_BRANCHES, LOCAL_HIDDEN_SIZE),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self._validate_rows_residual(history, CONV_STATE_LENGTH, label="PLE rows full-commit history")
        _copy_inplace(history, rows_state.history, label="PLE rows history")
        _deallocate(history)

    def inject_slab(self, residual_rows, prepared: Qwen38TTNNPLERowsPreparedInput, rows_state: Qwen38TTNNPLERowsState):
        """:meth:`inject_rows` and :meth:`commit_rows_full` for a slab's branch-major rows ``[1, 4, T, 640]`` in one pass on
        the programs of ``ttnn/fused/slab_ple``; the input is consumed."""

        slab, dram = rows_state.slab, ttnn.DRAM_MEMORY_CONFIG
        rows = slab.rows
        large, l1 = slab_l1_memory_config(rows), slab_working_memory_config(rows)
        expected = (1, RESIDUAL_BRANCHES, rows, LOCAL_HIDDEN_SIZE)
        if _shape(residual_rows) != expected or residual_rows.dtype != ttnn.bfloat16:
            raise ValueError(
                f"slab residual must be BF16 {expected}, got {_shape(residual_rows)} {residual_rows.dtype}"
            )
        rows_state.validate()
        self._validate_prepared_rows(prepared.embedding_rows, rows, label="prepared PLE slab rows")
        embedding = ttnn.to_layout(prepared.embedding_rows, ttnn.TILE_LAYOUT, memory_config=dram)
        embedding.update_tensor_topology(prepared.embedding_rows.tensor_topology())
        full_embedding = ttnn.all_gather(embedding, dim=3, cluster_axis=TP_AXIS, memory_config=dram)
        _deallocate(embedding)

        def project(weight, width: int):
            projected = ttnn.linear(
                full_embedding,
                weight,
                memory_config=dram,
                program_config=wide_prefill_matmul_program_config(self.mesh_device, rows, EMBEDDING_WIDTH, width),
                compute_kernel_config=self.slab_compute_config,
            )
            self.mesh_contract.validate_tensor(projected, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
            return projected

        key = project(self.weights.key, RESIDUAL_WIDTH // TP_SIZE)
        value = project(self.weights.value, LOCAL_HIDDEN_SIZE)
        _deallocate(full_embedding)
        statistics = slab_ple.statistics(key, residual_rows, value, slab.dot_scale)
        _deallocate(key)
        gathered = ttnn.all_gather(statistics, dim=3, cluster_axis=TP_AXIS, memory_config=l1)
        _deallocate(statistics)
        # In DRAM: with the residual in and out, a short slab would hold four of these in L1, within a KB of all a server with lanes has.
        gated, normalized = slab_ple.gated_rows(
            gathered, value, slab.conv_scale, epsilon=RMS_NORM_EPS, memory_config=dram
        )
        _deallocate(gathered, value)
        # The nine rows before the slab, token-major in ``history``, as rows 23..31 of one branch-major tile row.
        history = ttnn.permute(rows_state.history, (0, 2, 1, 3), memory_config=dram)
        tail = ttnn.matmul(slab.load_history, history, memory_config=dram, compute_kernel_config=self.compute_config)
        _deallocate(history)
        injected = slab_ple.convolved_rows(residual_rows, gated, normalized, tail, slab.taps, memory_config=large)
        _deallocate(residual_rows, gated, tail)
        last = ttnn.slice(
            normalized, (0, 0, rows - 32, 0), (1, RESIDUAL_BRANCHES, rows, LOCAL_HIDDEN_SIZE), memory_config=dram
        )
        kept = ttnn.matmul(slab.store_history, last, memory_config=dram, compute_kernel_config=self.compute_config)
        _deallocate(last)
        self._store_history(kept, rows_state)
        _copy_inplace(normalized, slab.normalized, label="PLE slab normalized rows")
        _deallocate(normalized)
        self.mesh_contract.validate_tensor(injected, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        return injected

    def _store_history(self, kept, rows_state: Qwen38TTNNPLERowsState) -> None:
        """``history`` <- rows 0..8 of the branch-major tile row ``kept`` (consumed)."""

        dram = ttnn.DRAM_MEMORY_CONFIG
        token_major = ttnn.permute(kept, (0, 2, 1, 3), memory_config=dram)  # [1, 32, 4, 640]
        _deallocate(kept)
        history = ttnn.slice(
            token_major,
            (0, 0, 0, 0),
            (1, CONV_STATE_LENGTH, RESIDUAL_BRANCHES, LOCAL_HIDDEN_SIZE),
            memory_config=dram,
        )
        _deallocate(token_major)
        history.update_tensor_topology(rows_state.history.tensor_topology())
        self._validate_rows_residual(history, CONV_STATE_LENGTH, label="PLE rows kept history")
        _copy_inplace(history, rows_state.history, label="PLE rows history")
        _deallocate(history)

    def commit_padded_history(self, rows_state: Qwen38TTNNPLERowsState, real_rows: int) -> None:
        """Eager hand-off after a padded 128-row chunk or slab with ``real_rows >= 9`` real rows: ``history`` <- the nine
        normalized rows before the first pad row (the history the pass's own full commit left holds its last nine rows,
        pad included).

        The rows are picked by one exact 0/1 matmul (a select uploaded for the call: a program whose shapes never change, so
        a closed program-cache guard sees no new program): from the slab's branch-major rows, or from the 128-row
        chunk's token-major ``normalized`` with the tokens permuted last."""

        rows_state.validate()
        if not CONV_STATE_LENGTH <= real_rows:
            raise ValueError(f"a padded PLE history needs at least {CONV_STATE_LENGTH} real rows, got {real_rows}")
        first = real_rows - CONV_STATE_LENGTH
        if rows_state.slab is not None:
            host = torch.zeros(1, RESIDUAL_BRANCHES, 32, rows_state.slab.rows, dtype=torch.bfloat16)
            for index in range(CONV_STATE_LENGTH):
                host[0, :, index, first + index] = 1.0
        else:
            source = rows_state.normalized
            host = torch.zeros(1, 1, _shape(source)[1], 32, dtype=torch.bfloat16)
            for index in range(CONV_STATE_LENGTH):
                host[0, 0, first + index, index] = 1.0
        select = ttnn.from_torch(
            host,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=replicate_tensor_2d_mesh_mapper(self.mesh_device),
        )
        dram = ttnn.DRAM_MEMORY_CONFIG
        try:
            if rows_state.slab is not None:
                kept = ttnn.matmul(
                    select, rows_state.slab.normalized, memory_config=dram, compute_kernel_config=self.compute_config
                )
                self._store_history(kept, rows_state)
                return
            tokens_last = ttnn.permute(source, (0, 2, 3, 1), memory_config=dram)  # [1, 4, 640, W]
            picked = ttnn.matmul(
                tokens_last, select, memory_config=dram, compute_kernel_config=self.compute_config
            )  # [1, 4, 640, 32]: column k is window row first + k
            _deallocate(tokens_last)
            rows = ttnn.permute(picked, (0, 3, 1, 2), memory_config=dram)  # [1, 32, 4, 640]
            _deallocate(picked)
            history = ttnn.slice(
                rows, (0, 0, 0, 0), (1, CONV_STATE_LENGTH, RESIDUAL_BRANCHES, LOCAL_HIDDEN_SIZE), memory_config=dram
            )
            _deallocate(rows)
            history.update_tensor_topology(rows_state.history.tensor_topology())
            self._validate_rows_residual(history, CONV_STATE_LENGTH, label="PLE rows padded history")
            _copy_inplace(history, rows_state.history, label="PLE rows history")
            _deallocate(history)
        finally:
            _deallocate(select)

    @staticmethod
    def commit_rows_host(
        rows_state: Qwen38TTNNPLERowsState,
        prepared: Qwen38TTNNPLERowsPreparedInput,
        accepted: int,
        *,
        validate: bool = True,
    ) -> None:
        """Host bookkeeping after the readback: the committed stream's n-gram context is ``contexts[accepted + 1]``.
        ``validate=False``: a pass loop's form, which the device waits for (the buffers are the captured traces')."""

        if isinstance(accepted, bool) or type(accepted) is not int or not 0 <= accepted < rows_state.rows:
            raise ValueError(f"accepted must be an int in [0,{rows_state.rows}), got {accepted!r}")
        if len(prepared.contexts) != rows_state.rows + 1 or prepared.contexts[0] != rows_state.token_context:
            raise RuntimeError("prepared PLE rows were not looked up from this state's host context")
        rows_state.token_context = prepared.contexts[accepted + 1]
        if validate:
            rows_state.validate()

    # ------------------------------------------------------------------ lanes path (batched decode)
    # ``forward_prepared_lanes`` is the 1-row body on token-major ``[1,lanes,4,640]`` with the nine per-lane slots;
    # lane u is bitwise the 1-row path on user u's stream.

    def allocate_lanes_state(self, lanes: int) -> Qwen38TTNNPLELanesState:
        return Qwen38TTNNPLELanesState.allocate(self.mesh_device, self.mesh_contract, lanes=lanes)

    def host_lanes(
        self,
        tokens: Sequence[int],
        contexts: Sequence[tuple[int, int] | None],
        proofs: list | None = None,
        vectorized: bool = False,
    ) -> tuple[torch.Tensor, tuple[tuple[int, int], ...]]:
        """The n-gram rows of lane u's ``tokens[u]`` under ``contexts[u]`` as BF16 ``[1,1,lanes,2560]`` and the next
        context per lane.  Same hash, bytes and row order as the 1-row decode step, lane by lane."""

        lanes = require_lane_count(len(tokens), label="PLE lanes token count")
        extra = {} if proofs is None and not vectorized else {"proofs": proofs, "vectorized": vectorized}
        payload, next_contexts = self.resident_lookup.lookup_lanes(
            [int(token) for token in tokens],
            _validate_lane_contexts(contexts, lanes, label="PLE lanes contexts"),
            **extra,
        )
        if not isinstance(payload, bytearray):  # the lookup's own bytearray is writable: no second copy
            payload = bytearray(payload)
        host = torch.frombuffer(payload, dtype=torch.bfloat16).reshape(1, 1, lanes, EMBEDDING_WIDTH)
        return host, next_contexts

    def prepare_lanes_input(
        self, tokens: Sequence[int], lanes_state: Qwen38TTNNPLELanesState
    ) -> Qwen38TTNNPLELanesPreparedInput:
        """Look up and upload every lane's token (host work, before capture or between replays)."""

        lanes_state.validate()
        if len(tokens) != lanes_state.lanes:
            raise ValueError(f"PLE lanes input needs {lanes_state.lanes} tokens (one per lane), got {len(tokens)}")
        host, next_contexts = self.host_lanes(tokens, lanes_state.token_contexts)
        tensor = ttnn.from_torch(
            host.contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 3)),
        )
        self._validate_prepared_rows(tensor, lanes_state.lanes, label="PLE lanes upload")
        return Qwen38TTNNPLELanesPreparedInput(
            tensor, tuple(int(token) for token in tokens), tuple(lanes_state.token_contexts), next_contexts
        )

    def _convolve_lanes(self, normalized, lanes_state: Qwen38TTNNPLELanesState):
        """The 1-row ``_convolve`` on the per-lane slots: taps at slots 0, 3, 6 and the new rows, then the shift."""

        rows = (lanes_state.conv[0], lanes_state.conv[3], lanes_state.conv[6], normalized)
        convolution = ttnn.multiply(rows[0], self.weights.conv_taps[0], memory_config=ttnn.L1_MEMORY_CONFIG)
        for row, tap in zip(rows[1:], self.weights.conv_taps[1:]):
            previous = convolution
            convolution = ttnn.mac(row, tap, previous)
            if _tensor_key(convolution) != _tensor_key(previous):
                _deallocate(previous)
        convolution = ttnn.silu(convolution, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self._validate_rows_residual(convolution, lanes_state.lanes, label="PLE lanes convolution")
        for index in range(CONV_STATE_LENGTH - 1):
            _copy_inplace(lanes_state.conv[index + 1], lanes_state.conv[index], label=f"PLE lanes conv shift {index}")
        _copy_inplace(normalized, lanes_state.conv[-1], label="PLE lanes conv newest rows")
        return convolution

    def forward_prepared_lanes(
        self, residual_lanes, prepared: Qwen38TTNNPLELanesPreparedInput, lanes_state: Qwen38TTNNPLELanesState
    ) -> Any:
        """The residual delta ``[1,lanes,4,640]`` for one token per lane; the slots shift and the contexts advance."""

        if self._fused_forward_prepared_lanes is not None:
            return self._fused_forward_prepared_lanes(residual_lanes, prepared, lanes_state)
        if lanes_state.is_view:
            raise ValueError("the composed PLE lanes step does not take a bucket view")
        lanes_state.validate()
        lanes = lanes_state.lanes
        self._validate_rows_residual(residual_lanes, lanes, label="PLE lanes residual input")
        if not isinstance(prepared, Qwen38TTNNPLELanesPreparedInput) or not prepared.active:
            raise TypeError("PLE lanes input must be a live Qwen38TTNNPLELanesPreparedInput")
        if prepared.source_contexts != lanes_state.token_contexts:
            raise RuntimeError(
                f"prepared PLE lanes were looked up from contexts {prepared.source_contexts}, the state holds "
                f"{lanes_state.token_contexts}"
            )
        self._validate_prepared_rows(prepared.embedding_rows, lanes, label="prepared PLE lanes")
        embedding_tile = ttnn.to_layout(
            prepared.embedding_rows, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        embedding_tile.update_tensor_topology(prepared.embedding_rows.tensor_topology())
        self.mesh_contract.validate_tensor(embedding_tile, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        if _shape(embedding_tile) != (1, 1, lanes, LOCAL_HIDDEN_SIZE) or embedding_tile.layout != ttnn.TILE_LAYOUT:
            raise RuntimeError(
                f"PLE lanes tilize produced {embedding_tile.layout} {_shape(embedding_tile)}, expected "
                f"{ttnn.TILE_LAYOUT} {(1, 1, lanes, LOCAL_HIDDEN_SIZE)}"
            )
        key, value = self._project_rows(embedding_tile, lanes)
        gated = self._gate_rows(key, residual_lanes, value, lanes)
        _deallocate(key)
        normalized = self._distributed_group_norm_rows(gated, self.weights.norm_conv, lanes)
        convolution = self._convolve_lanes(normalized, lanes_state)
        _deallocate(normalized)
        output = ttnn.add(gated, convolution, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(gated, convolution)
        self._validate_rows_residual(output, lanes, label="PLE lanes residual delta")
        lanes_state.token_contexts = prepared.next_contexts
        lanes_state.validate()
        return output

    def inject_lanes(
        self, residual_lanes, prepared: Qwen38TTNNPLELanesPreparedInput, lanes_state: Qwen38TTNNPLELanesState
    ):
        """PLE injection for ``lanes`` branch-major residual rows ``[1,4,lanes,640]``; the input is consumed."""

        lanes = lanes_state.lanes
        expected = (1, RESIDUAL_BRANCHES, lanes, LOCAL_HIDDEN_SIZE)
        if _shape(residual_lanes) != expected or residual_lanes.dtype != ttnn.bfloat16:
            raise ValueError(
                f"lanes residual must be BF16 TILE {expected}, got {_shape(residual_lanes)} {residual_lanes.dtype}"
            )
        self.mesh_contract.validate_tensor(residual_lanes, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        lane_rows = ttnn.permute(residual_lanes, (0, 2, 1, 3), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        delta_rows = self.forward_prepared_lanes(lane_rows, prepared, lanes_state)
        delta = ttnn.permute(delta_rows, (0, 2, 1, 3), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(lane_rows, delta_rows)
        if _shape(delta) != expected:
            raise RuntimeError(f"PLE lanes delta has shape {_shape(delta)}, expected {expected}")
        injected = ttnn.add(residual_lanes, delta, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(residual_lanes, delta)
        if _shape(injected) != expected:
            raise RuntimeError(f"PLE-injected lanes have shape {_shape(injected)}, expected {expected}")
        self.mesh_contract.validate_tensor(injected, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        return injected


def validate_ple_static_contract() -> None:
    actual = {
        "tp": TP_SIZE in TP_SIZES,
        "hidden": HIDDEN_SIZE,
        "local_hidden": LOCAL_HIDDEN_SIZE,
        "branches": RESIDUAL_BRANCHES,
        "residual": RESIDUAL_WIDTH,
        "embedding": EMBEDDING_WIDTH,
        "ngram": NGRAM_SIZE,
        "kernel": CONV_KERNEL_SIZE,
        "dilation": CONV_DILATION,
        "state": CONV_STATE_LENGTH,
    }
    expected = {
        "tp": True,
        "hidden": 2560,
        "local_hidden": 2560 // TP_SIZE,
        "branches": 4,
        "residual": 10240,
        "embedding": 2560,
        "ngram": 3,
        "kernel": 4,
        "dilation": 3,
        "state": 9,
    }
    if actual != expected:
        raise RuntimeError(f"Qwen3.8 PLE static contract drifted: {actual} != {expected}")


__all__ = [
    "ngram_token_ids_decode_step",
    "Qwen38ResidentPLELookup",
    "Qwen38TTNNPLE",
    "Qwen38TTNNPLELanesPreparedInput",
    "Qwen38TTNNPLELanesState",
    "Qwen38TTNNPLEPreparedInput",
    "Qwen38TTNNPLEResult",
    "Qwen38TTNNPLERowsPreparedInput",
    "Qwen38TTNNPLERowsResult",
    "Qwen38TTNNPLERowsState",
    "Qwen38TTNNPLEWeights",
    "Qwen38TTNNPLEState",
    "Qwen38TTNNPLESnapshot",
    "validate_ple_static_contract",
]

# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Tensor-parallel Qwen3.8-Flash-Next Gated DeltaNet.

Inputs and outputs are hidden-width shards on the 1x4 mesh; Q/K heads (16) and value heads (48) split 4/12 per device,
and the convolution and FP32 recurrent state are genuinely head sharded in preallocated buffers. The Qwen3.8 output
gate is ``sigmoid(z)`` (Qwen3.6 uses ``silu(z)``); the row-parallel output is reduce-scattered back to H/4.
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.checkpoint import INDEX_SHA256, Qwen38Checkpoint
from models.demos.blackhole.qwen38_flash_next.tt.gdn import Qwen38GDNWeights
from models.demos.blackhole.qwen38_flash_next.ttnn import fused
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import (
    LONG_CHUNK_ROWS,
    MESH_SHAPE,
    TP_SIZE,
    Qwen38MeshContract,
    TensorPlacement,
    is_slab_rows,
    replicate_tensor_2d_mesh_mapper,
    require_lane_count,
    same_buffer,
    slab_l1_memory_config,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import (
    DENSE_DTYPE_TAGS,
    TWO_READER_QUALIFIED_DTYPES,
    dense_dtype_tag,
    dense_math_fidelity_name,
    dram_sharded_matmul_configs,
    dram_sharded_row_tiles,
    dram_sharded_weight_memory_config,
    validate_decode_dram_workers,
    validate_dram_sharded_weight,
    weight_layout_tag,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import mm_stream as fused_mm_stream
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fused_program
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import slab_gdn as fused_slab_gdn
from models.demos.blackhole.qwen38_flash_next.ttnn.prefill_dense import Qwen38TTNNPrefillDense

TP_AXIS = 1
HIDDEN_SIZE = 2560
HIDDEN_SIZE_PER_DEVICE = HIDDEN_SIZE // TP_SIZE
QK_HEADS = 16
QK_HEADS_PER_DEVICE = QK_HEADS // TP_SIZE
VALUE_HEADS = 48
VALUE_HEADS_PER_DEVICE = VALUE_HEADS // TP_SIZE
HEAD_DIM = 128
QK_WIDTH = QK_HEADS * HEAD_DIM
QK_WIDTH_PER_DEVICE = QK_HEADS_PER_DEVICE * HEAD_DIM
VALUE_WIDTH = VALUE_HEADS * HEAD_DIM
VALUE_WIDTH_PER_DEVICE = VALUE_HEADS_PER_DEVICE * HEAD_DIM
QKV_WIDTH = 2 * QK_WIDTH + VALUE_WIDTH
QKV_WIDTH_PER_DEVICE = 2 * QK_WIDTH_PER_DEVICE + VALUE_WIDTH_PER_DEVICE
CONV_KERNEL_SIZE = 4
QK_REPEAT_FACTOR = VALUE_HEADS // QK_HEADS
# Checkpoint order [q|k|v|z|a|b] packs to 4120 columns.  On device the packed
# weight keeps that order but starts ``a`` and ``b`` on tile boundaries, with
# zero weight columns between, so the decode split is four tile-aligned slices.
QKVZAB_WIDTH_PER_DEVICE = QKV_WIDTH_PER_DEVICE + VALUE_WIDTH_PER_DEVICE + 2 * VALUE_HEADS_PER_DEVICE
A_COLUMN = QKV_WIDTH_PER_DEVICE + VALUE_WIDTH_PER_DEVICE
B_COLUMN = A_COLUMN + ttnn.TILE_SIZE
PROJECTION_WIDTH_PER_DEVICE = B_COLUMN + ttnn.TILE_SIZE
RMS_NORM_EPS = 1.0e-6
# FLA l2 normalization of q/k: rms_norm with eps / head_dim, then head_dim ** -0.5.
QK_L2_NORM_EPS = 1.0e-6
# Multi-row (MTP verify) path: the chunk kernel is handed exactly one full chunk of
# CHUNK_SIZE rows; the rows past the real ones are zeroed on device.  The FIR
# history is the CONV_KERNEL_SIZE - 1 rows before the first new row.
CHUNK_SIZE = ttnn.TILE_SIZE
SLAB_CONV_CHUNK = 256  # channels per work item of the slab's FIR op
CONV_HISTORY_ROWS = CONV_KERNEL_SIZE - 1
CONV_WINDOW_ROWS = CONV_HISTORY_ROWS + CHUNK_SIZE
# The rows path keeps the FIR history in a full 32-row tile (rows 0..2 valid) so ``[history | qkv]`` is a tile-aligned
# concat; every row read from that 64-row window is an exact 0/1 selection matmul, never a row-unaligned slice. Logical
# window row m (the three history rows, then the CHUNK_SIZE new rows) sits at buffer row ``_window_buffer_row(m)``.
CONV_WINDOW_TILE_ROWS = 2 * CHUNK_SIZE
CHUNK_QUADRANT_MASK_WIDTH = 3 * ttnn.TILE_SIZE
# The long prefill chunk hands the kernel LONG_CHUNK_ROWS rows (four 32-row chunks in one call, the state
# carried between them inside the scan); its window is [history tile | 128 qkv rows] = 160 rows.
LONG_CONV_WINDOW_TILE_ROWS = CHUNK_SIZE + LONG_CHUNK_ROWS


# gdn_step's slice-order recurrent state (per device), the batch-1 decode state when ``slice_state_enabled``
SLICE_STATE_SHAPE = (1, 1, 192, 1024)


# Whether the process serves MTP drafting (set by the chat session before it allocates states); None = not known.
_MTP_ACTIVE: bool | None = None


def set_mtp_active(active: bool) -> None:
    """Record whether MTP drafting runs: the slice-order state's default follows it (``slice_state_enabled``)."""

    global _MTP_ACTIVE
    _MTP_ACTIVE = bool(active)


def slice_state_enabled() -> bool:
    """The SFPU slice-order GDN state for B = 1 decode: on by default without MTP (faster plain decode), off with MTP
    (its verify / draft path measured slower with it); QWEN38_GDN_SLICE_STATE=1 / 0 forces it either way."""

    forced = os.environ.get("QWEN38_GDN_SLICE_STATE")
    if forced in ("0", "1"):
        return forced == "1"
    return TP_SIZE == 4 and not _MTP_ACTIVE


def rows_tile_count(rows: int) -> int:
    """Kernel rows of the rows path for ``rows`` real rows: one tile up to 32, the long chunk's 128."""

    if 1 <= rows <= CHUNK_SIZE:
        return CHUNK_SIZE
    if rows == LONG_CHUNK_ROWS or is_slab_rows(rows):
        return rows
    raise ValueError(f"GDN rows path admits 1..{CHUNK_SIZE} rows, {LONG_CHUNK_ROWS} or a slab row count, got {rows}")


def _window_buffer_row(logical_row: int) -> int:
    if logical_row < CONV_HISTORY_ROWS:
        return logical_row
    return CHUNK_SIZE + logical_row - CONV_HISTORY_ROWS


def rows_window_select_tiles(rows: int) -> dict[str, torch.Tensor]:
    """Host images of the rows path's exact 0/1 selection matrices (one nonzero per selected element).

    ``conv_taps[t]`` ``[T, 32 + T]`` selects window row t + j for FIR tap t (tap 3 is the new rows); row a of
    ``history_select_stack`` ``[32, 2048]`` is the flattened select of the next history after a + 1 committed rows (the
    long chunk carries ``history_select_full`` instead); ``qk_expand`` ``[512, 1536]`` is the GQA expansion, key head h
    to value heads 3h .. 3h + 2.
    """

    kernel_rows = rows_tile_count(rows)
    window_rows = CHUNK_SIZE + kernel_rows
    taps = torch.zeros(CONV_HISTORY_ROWS, kernel_rows, window_rows)
    for tap in range(CONV_HISTORY_ROWS):
        for row in range(kernel_rows):
            taps[tap, row, _window_buffer_row(tap + row)] = 1.0
    stack = torch.zeros(CHUNK_SIZE, CHUNK_SIZE * CONV_WINDOW_TILE_ROWS)
    for accepted in range(min(rows, CHUNK_SIZE)):
        select = torch.zeros(CHUNK_SIZE, CONV_WINDOW_TILE_ROWS)
        for index in range(CONV_HISTORY_ROWS):
            select[index, _window_buffer_row(accepted + 1 + index)] = 1.0
        stack[accepted] = select.reshape(-1)
    history_select_full = torch.zeros(CHUNK_SIZE, window_rows)
    for index in range(CONV_HISTORY_ROWS):
        history_select_full[index, _window_buffer_row(kernel_rows + index)] = 1.0
    expand = torch.zeros(QK_WIDTH_PER_DEVICE, VALUE_WIDTH_PER_DEVICE)
    for head in range(QK_HEADS_PER_DEVICE):
        for repeat in range(QK_REPEAT_FACTOR):
            value_head = head * QK_REPEAT_FACTOR + repeat
            expand[
                head * HEAD_DIM : (head + 1) * HEAD_DIM, value_head * HEAD_DIM : (value_head + 1) * HEAD_DIM
            ] = torch.eye(HEAD_DIM)
    return {
        "conv_taps": taps,
        "history_select_stack": stack,
        "history_select_full": history_select_full,
        "qk_expand": expand,
    }


def pad_input_images(rows: int, real_rows: int | None = None) -> dict[str, torch.Tensor]:
    """Host images of the padded-pass inputs of a 128-row chunk or a slab (``rows`` kernel rows, the first
    ``real_rows`` real, the rest padding; ``None``: every row real, the full pass).

    ``row_mask`` ``[1, 1, T, 1]`` FP32 (1.0 real, 0.0 pad) multiplies beta and the log decay of the chain forms, which
    makes every pad row an identity update of the recurrent state (beta = 0, g = 0: no delta, decay exp(0) = 1);
    ``history_select`` (the 128-row form) is the exact 0/1 matrix ``[32, 32 + T]`` of the next FIR history, the three real rows
    before the first pad row out of the ``[history tile | qkv]`` window: ``history_select_full`` with ``real_rows`` for
    ``T``.  The slab finds those rows from its row mask (ttnn/fused/slab_gdn)."""

    real = rows if real_rows is None else real_rows
    if not CONV_HISTORY_ROWS <= real <= rows:
        raise ValueError(f"a padded pass needs {CONV_HISTORY_ROWS}..{rows} real rows, got {real_rows!r}")
    keep = (torch.arange(rows) < real).float()
    images = {"row_mask": keep.reshape(1, 1, rows, 1)}
    if not is_slab_rows(rows):
        select = torch.zeros(CHUNK_SIZE, CHUNK_SIZE + rows)
        for index in range(CONV_HISTORY_ROWS):
            select[index, _window_buffer_row(real + index)] = 1.0
        images["history_select"] = select.reshape(1, 1, *select.shape)
    return images


def pack_projection_columns(shards) -> torch.Tensor:
    """Pack the four device-local ``[q|k|v|z|a|b]`` streams into one ``[1,1,K,4*N]`` linear weight.

    Each device block is ``[HIDDEN_SIZE, PROJECTION_WIDTH_PER_DEVICE]``: columns up to
    ``A_COLUMN + 12`` are the checkpoint order, ``b`` moves to ``B_COLUMN`` and the
    two 20-column gaps are zero.  Zero weight columns produce zero outputs that
    the decode split never reads.
    """

    a_end = A_COLUMN + VALUE_HEADS_PER_DEVICE
    blocks = []
    for shard in shards:
        fused = shard.fused_qkvzab.transpose(0, 1)
        expected = (HIDDEN_SIZE, QKVZAB_WIDTH_PER_DEVICE)
        if tuple(fused.shape) != expected:
            raise RuntimeError(f"fused qkvzab shard shape {tuple(fused.shape)} != {expected}")
        block = torch.zeros(HIDDEN_SIZE, PROJECTION_WIDTH_PER_DEVICE, dtype=fused.dtype)
        block[:, :a_end] = fused[:, :a_end]
        block[:, B_COLUMN : B_COLUMN + VALUE_HEADS_PER_DEVICE] = fused[:, a_end:QKVZAB_WIDTH_PER_DEVICE]
        blocks.append(block)
    return torch.cat(blocks, dim=1).reshape(1, 1, HIDDEN_SIZE, len(blocks) * PROJECTION_WIDTH_PER_DEVICE)


def _shape(tensor) -> tuple[int, ...]:
    return tuple(int(value) for value in tensor.shape)


def _tensor_key(tensor) -> tuple[str, int]:
    tensor_id = getattr(tensor, "tensor_id", None)
    if callable(tensor_id):
        tensor_id = tensor_id()
    return ("ttnn", int(tensor_id)) if tensor_id is not None else ("python", id(tensor))


def _deallocate(*tensors) -> None:
    """Deallocate each distinct backing tensor at most once."""

    seen: set[tuple[str, int]] = set()
    for tensor in tensors:
        if tensor is None:
            continue
        key = _tensor_key(tensor)
        if key in seen:
            continue
        seen.add(key)
        if fused_program.is_pinned(tensor):  # the shared zero-padded tensor stays
            continue
        ttnn.deallocate(tensor)


def _copy_inplace(source, target, *, label: str) -> None:
    """Copy into a persistent target and reject an address-changing result."""

    target_id = _tensor_key(target)
    copied = ttnn.copy(source, target)
    if _tensor_key(target) != target_id:
        raise RuntimeError(f"{label} target address changed during ttnn.copy")
    if copied is not None and _tensor_key(copied) != target_id:
        raise RuntimeError(f"{label} ttnn.copy returned a different tensor")


def _lane_slice(tensor, axis: int, lane: int):
    """Lane ``lane`` of ``tensor`` along ``axis`` in DRAM, owned by the caller (a full-extent ``ttnn.slice`` returns its
    input, so the one lane of a one-lane tensor is a clone)."""

    shape = _shape(tensor)
    if shape[axis] == 1:
        return ttnn.clone(tensor, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    start, end = [0] * len(shape), list(shape)
    start[axis], end[axis] = lane, lane + 1
    return ttnn.slice(tensor, tuple(start), tuple(end), memory_config=ttnn.DRAM_MEMORY_CONFIG)


def _require_shape(tensor, expected: tuple[int, ...], *, label: str) -> None:
    actual = _shape(tensor)
    if actual != expected:
        raise RuntimeError(f"{label} local shape must be {expected}, got {actual}")


def softplus_gate(a_fp32, dt_bias, *, memory_config):
    """``softplus(a + dt_bias)`` in FP32 as two programs: the add, then ``ttnn.softplus``.

    Not the fused ``SOFTPLUS`` activation of ``ttnn.add``: it flushes to 0 below about -5 and is less accurate.
    """
    shifted = ttnn.add(a_fp32, dt_bias, memory_config=memory_config)
    softplus = ttnn.softplus(shifted, beta=1.0, threshold=20.0, memory_config=memory_config)
    _deallocate(shifted)
    return softplus


def _exact_lane(lane, lanes: int) -> int:
    if isinstance(lane, bool) or type(lane) is not int or not 0 <= lane < lanes:
        raise ValueError(f"lane must be an int in [0,{lanes}), got {lane!r}")
    return lane


def _retag_head_shard_after_reshape(tensor, *, reference, shard_dim: int) -> None:
    """Record the new logical head axis after a local-only reshape.

    TTNN reshape / repeat keep the input ``PlacementShard`` axis; splitting the fused last-axis shard into
    ``[..., heads, head_dim]`` moves no bytes, so the same physical shard becomes the head axis.
    """

    topology = reference.tensor_topology()
    tensor.update_tensor_topology(
        ttnn.TensorTopology(
            topology.distribution_shape(),
            [ttnn.PlacementReplicate(), ttnn.PlacementShard(shard_dim)],
            topology.mesh_coords(),
        )
    )


def _allocate_head_sharded_zero(
    mesh_device,
    mesh_contract: Qwen38MeshContract,
    *,
    local_shape: tuple[int, ...],
    dtype,
    shard_dim: int,
    label: str,
    row_major: bool = False,
):
    """Allocate one zero-filled local tensor per device and record its TP shard.

    ``moreh_full`` avoids a host-to-device zero upload; relabeling its replicated metadata as the head shard moves no
    bytes.
    """

    layout = ttnn.ROW_MAJOR_LAYOUT if row_major else ttnn.TILE_LAYOUT
    if not row_major:
        tensor = ttnn.moreh_full(
            list(local_shape),
            0.0,
            mesh_device,
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    else:
        # the slice-order state (row major): a replicated zero upload, relabeled as the head shard below
        tensor = ttnn.from_torch(
            torch.zeros(local_shape, dtype=torch.float32),
            dtype=dtype,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
        )
    try:
        topology = tensor.tensor_topology()
        distribution_shape = tuple(int(value) for value in topology.distribution_shape())
        mesh_coords = tuple(tuple(int(value) for value in coord) for coord in topology.mesh_coords())
        placement_names = tuple(type(value).__name__ for value in topology.placements())
        expected_coords = tuple((0, column) for column in range(TP_SIZE))
        if distribution_shape != MESH_SHAPE or mesh_coords != expected_coords:
            raise RuntimeError(
                f"{label} device allocation has unexpected topology: "
                f"distribution={distribution_shape} coordinates={mesh_coords}"
            )
        if placement_names != ("PlacementReplicate", "PlacementReplicate"):
            raise RuntimeError(f"{label} device allocation is not initially replicated: {placement_names}")

        tensor.update_tensor_topology(
            ttnn.TensorTopology(
                topology.distribution_shape(),
                [ttnn.PlacementReplicate(), ttnn.PlacementShard(shard_dim)],
                topology.mesh_coords(),
            )
        )
        mesh_contract.validate_tensor(tensor, placement=TensorPlacement.HEAD_SHARDED, shard_dim=shard_dim)
        local_tensors = tuple(ttnn.get_device_tensors(tensor))
        if len(local_tensors) != TP_SIZE:
            raise RuntimeError(f"{label} device allocation has {len(local_tensors)} locals, expected {TP_SIZE}")
        for index, local in enumerate(local_tensors):
            if _shape(local) != local_shape:
                raise RuntimeError(f"{label} local {index} shape must be {local_shape}, got {_shape(local)}")
            if local.dtype != dtype or local.layout != layout:
                raise RuntimeError(f"{label} local {index} has unexpected dtype/layout")
            if local.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
                raise RuntimeError(f"{label} local {index} must be DRAM resident")
        return tensor
    except BaseException:
        _deallocate(tensor)
        raise


def _require_pinned_config(checkpoint: Qwen38Checkpoint, layer_index: int) -> None:
    config = checkpoint.config
    exact = {
        "hidden_size": HIDDEN_SIZE,
        "gdn_qk_heads": QK_HEADS,
        "gdn_value_heads": VALUE_HEADS,
        "gdn_key_head_dim": HEAD_DIM,
        "gdn_value_head_dim": HEAD_DIM,
        "gdn_conv_kernel": CONV_KERNEL_SIZE,
        "gdn_output_gate": "sigmoid",
        "rms_norm_eps": RMS_NORM_EPS,
    }
    for name, expected in exact.items():
        actual = getattr(config, name)
        if actual != expected:
            raise ValueError(f"pinned GDN field {name} must be {expected!r}, got {actual!r}")
    if not 0 <= layer_index < config.num_hidden_layers:
        raise ValueError(f"GDN layer index is outside [0,{config.num_hidden_layers}): {layer_index}")
    if config.layer_types[layer_index] != "linear_attention":
        raise ValueError(f"layer {layer_index} is {config.layer_types[layer_index]!r}, not linear_attention")


def _cache_directory(
    cache_root: str | Path,
    checkpoint: Qwen38Checkpoint,
    mesh_contract: Qwen38MeshContract,
    layer_index: int,
    tt_metal_sha: str,
) -> Path:
    if len(tt_metal_sha) != 40 or any(character not in "0123456789abcdef" for character in tt_metal_sha):
        raise ValueError(f"tt_metal_sha must be a lowercase 40-hex commit, got {tt_metal_sha!r}")
    physical = "-".join(str(device_id) for device_id in mesh_contract.physical_ids)
    path = (
        Path(cache_root).resolve()
        / "gdn"
        / f"index-{INDEX_SHA256}"
        / checkpoint.config.config_sha256
        / f"tt-metal-{tt_metal_sha}"
        / f"mesh-1x{TP_SIZE}-physical-{physical}"
        / f"layer-{layer_index:02d}"
    )
    path.mkdir(parents=True, exist_ok=True)
    return path


@dataclass(frozen=True)
class Qwen38TTNNGDNWeights:
    """Resident TP4 weights for one Qwen3.8 GDN layer."""

    layer_index: int
    qkvzab: Any
    out: Any
    conv_taps: tuple[Any, Any, Any, Any]
    dt_bias: Any
    neg_exp_A: Any
    norm: Any
    projection_dtype: Any
    # The DRAM readers per bank the projection weights are laid out for (decode_matmul); the module runs them so.
    decode_dram_workers_per_bank: int = 1

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: Qwen38Checkpoint,
        mesh_device,
        mesh_contract: Qwen38MeshContract,
        cache_root: str | Path,
        *,
        layer_index: int,
        tt_metal_sha: str,
        projection_dtype=None,
        decode_dram_workers_per_bank: int = 1,
    ) -> "Qwen38TTNNGDNWeights":
        """Pack and upload one exact checkpoint layer.

        Sharding the ``[device0 local streams | ... | device3]`` packing gives each coordinate exactly its four Q/K
        heads and twelve value heads; no projection tensor is replicated. Cache paths bind the checkpoint config,
        tt-metal commit, physical mesh order, layer and dtype.
        """

        validate_decode_dram_workers(decode_dram_workers_per_bank)
        mesh_contract.validate_mesh(mesh_device)
        _require_pinned_config(checkpoint, layer_index)
        if projection_dtype is None:
            # BF16 unless the caller names a dense weight format.
            projection_dtype = ttnn.bfloat16
        if projection_dtype not in DENSE_DTYPE_TAGS:
            raise ValueError("GDN projection weights must use BFLOAT16, BFLOAT8_B or BFLOAT4_B")

        source = Qwen38GDNWeights.from_checkpoint(checkpoint, layer_index)
        shards = tuple(source.device_shard(device_index) for device_index in range(TP_SIZE))
        cache_dir = _cache_directory(cache_root, checkpoint, mesh_contract, layer_index, tt_metal_sha)
        dtype_tag = dense_dtype_tag(projection_dtype)

        # Each device-local TTNN linear weight is [K,N].  Concatenating the
        # transposed local blocks along N makes Shard(dim=3) select one whole
        # [q|k|v|z|a|b] block, rather than slicing through the stream boundary.
        qkvzab_host = pack_projection_columns(shards)
        expected_qkvzab = (1, 1, HIDDEN_SIZE, TP_SIZE * PROJECTION_WIDTH_PER_DEVICE)
        if tuple(qkvzab_host.shape) != expected_qkvzab:
            raise RuntimeError(f"packed qkvzab shape {tuple(qkvzab_host.shape)} != {expected_qkvzab}")
        # Projection weights are DRAM width-sharded for the decode matmul program, under tensorbin names that no
        # interleaved or unpadded 4120-column cache uses.
        if decode_dram_workers_per_bank != 1 and projection_dtype not in TWO_READER_QUALIFIED_DTYPES:
            raise ValueError(
                "two DRAM readers per bank are qualified for "
                f"{sorted(dense_dtype_tag(d) for d in TWO_READER_QUALIFIED_DTYPES)} GDN projection weights, "
                f"not {dtype_tag}"
            )
        # Two readers per bank pad this weight's bank shard to 18 tiles (576 columns; 17 with one reader): the file
        # name carries the wider layout (weight_layout_tag), the loaded members are checked against it below.
        layout_suffix = weight_layout_tag(
            mesh_device,
            HIDDEN_SIZE,
            PROJECTION_WIDTH_PER_DEVICE,
            num_workers_per_dram_bank=decode_dram_workers_per_bank,
        )
        qkvzab = ttnn.as_tensor(
            qkvzab_host,
            dtype=projection_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=dram_sharded_weight_memory_config(
                mesh_device,
                HIDDEN_SIZE,
                PROJECTION_WIDTH_PER_DEVICE,
                num_workers_per_dram_bank=decode_dram_workers_per_bank,
            ),
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 3)),
            cache_file_name=cache_dir / f"qkvzab_tile_aligned_ab_dram_sharded{layout_suffix}.{dtype_tag}",
        )
        validate_dram_sharded_weight(
            qkvzab,
            mesh_device,
            HIDDEN_SIZE,
            PROJECTION_WIDTH_PER_DEVICE,
            num_workers_per_dram_bank=decode_dram_workers_per_bank,
        )

        # Row-parallel output projection: each coordinate owns the checkpoint
        # columns for its twelve value heads, transposed to local [1536,2560].
        out_host = torch.cat([shard.out.transpose(0, 1).contiguous() for shard in shards], dim=0).reshape(
            1, 1, VALUE_WIDTH, HIDDEN_SIZE
        )
        out = ttnn.as_tensor(
            out_host,
            dtype=projection_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=dram_sharded_weight_memory_config(mesh_device, VALUE_WIDTH_PER_DEVICE, HIDDEN_SIZE),
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 2)),
            cache_file_name=cache_dir / f"out_dram_sharded.{dtype_tag}",
        )

        def upload_head_vector(value: torch.Tensor, name: str, *, dtype):
            value = value.reshape(1, 1, 1, -1).contiguous()
            return ttnn.as_tensor(
                value,
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 3)),
                cache_file_name=cache_dir / name,
            )

        # Reorder every convolution tap with the same per-device stream packing
        # as qkvzab.  The activation remains BF16; parameters driving the decay
        # are uploaded as FP32 to match the pinned SSM arithmetic.
        conv_taps = tuple(
            upload_head_vector(
                torch.cat([shard.conv[:, 0, tap] for shard in shards], dim=0).to(torch.bfloat16),
                f"conv-tap-{tap}.bf16",
                dtype=ttnn.bfloat16,
            )
            for tap in range(CONV_KERNEL_SIZE)
        )
        dt_bias = upload_head_vector(
            torch.cat([shard.dt_bias for shard in shards], dim=0).float(),
            "dt-bias.fp32",
            dtype=ttnn.float32,
        )
        neg_exp_A = upload_head_vector(
            -torch.exp(torch.cat([shard.A_log for shard in shards], dim=0).float()),
            "neg-exp-A.fp32",
            dtype=ttnn.float32,
        )
        norm = ttnn.as_tensor(
            source.norm.reshape(1, 1, 1, HEAD_DIM).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
            cache_file_name=cache_dir / "norm.bf16",
        )

        result = cls(
            layer_index,
            qkvzab,
            out,
            conv_taps,
            dt_bias,
            neg_exp_A,
            norm,
            projection_dtype,
            decode_dram_workers_per_bank=decode_dram_workers_per_bank,
        )
        result.validate(mesh_contract)
        return result

    def validate(self, mesh_contract: Qwen38MeshContract) -> None:
        mesh_contract.validate_tensor(self.qkvzab, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
        mesh_contract.validate_tensor(self.out, placement=TensorPlacement.HEAD_SHARDED, shard_dim=2)
        _require_shape(self.qkvzab, (1, 1, HIDDEN_SIZE, PROJECTION_WIDTH_PER_DEVICE), label="GDN qkvzab")
        _require_shape(self.out, (1, 1, VALUE_WIDTH_PER_DEVICE, HIDDEN_SIZE), label="GDN out")
        for tap_index, tap in enumerate(self.conv_taps):
            mesh_contract.validate_tensor(tap, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
            _require_shape(tap, (1, 1, 1, QKV_WIDTH_PER_DEVICE), label=f"GDN conv tap {tap_index}")
            if tap.dtype != ttnn.bfloat16:
                raise RuntimeError(f"GDN conv tap {tap_index} must be BF16, got {tap.dtype}")
        for name, tensor in (("dt_bias", self.dt_bias), ("neg_exp_A", self.neg_exp_A)):
            mesh_contract.validate_tensor(tensor, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
            _require_shape(tensor, (1, 1, 1, VALUE_HEADS_PER_DEVICE), label=f"GDN {name}")
            if tensor.dtype != ttnn.float32:
                raise RuntimeError(f"GDN {name} must be FP32, got {tensor.dtype}")
        mesh_contract.validate_tensor(self.norm, placement=TensorPlacement.REPLICATED)
        _require_shape(self.norm, (1, 1, 1, HEAD_DIM), label="GDN gated RMSNorm weight")
        if self.norm.dtype != ttnn.bfloat16:
            raise RuntimeError(f"GDN gated RMSNorm weight must be BF16, got {self.norm.dtype}")

    def deallocate(self) -> None:
        _deallocate(self.qkvzab, self.out, *self.conv_taps, self.dt_bias, self.neg_exp_A, self.norm)


@dataclass
class Qwen38TTNNGDNSnapshot:
    """Preallocated rollback image for one layer's mutable state."""

    layer_index: int
    recurrent: Any
    conv: tuple[Any, Any, Any, Any]
    captured: bool = False
    conv_phase: int = 0
    batch_size: int = 1

    def validate(self, mesh_contract: Qwen38MeshContract) -> None:
        batch = require_lane_count(self.batch_size, label="GDN snapshot batch size", error_type=RuntimeError)
        mesh_contract.validate_tensor(self.recurrent, placement=TensorPlacement.HEAD_SHARDED, shard_dim=1)
        if _shape(self.recurrent) != SLICE_STATE_SHAPE:
            _require_shape(
                self.recurrent,
                (batch, VALUE_HEADS_PER_DEVICE, HEAD_DIM, HEAD_DIM),
                label="GDN snapshot recurrent state",
            )
        if self.recurrent.dtype != ttnn.float32:
            raise RuntimeError(f"GDN snapshot recurrent state must be FP32, got {self.recurrent.dtype}")
        for index, tensor in enumerate(self.conv):
            mesh_contract.validate_tensor(tensor, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
            _require_shape(tensor, (1, 1, batch, QKV_WIDTH_PER_DEVICE), label=f"GDN snapshot conv[{index}]")
        if not 0 <= self.conv_phase < CONV_KERNEL_SIZE:
            raise RuntimeError(f"GDN snapshot conv phase must be in [0,{CONV_KERNEL_SIZE}), got {self.conv_phase}")

    def deallocate(self) -> None:
        _deallocate(self.recurrent, *self.conv)


@dataclass
class Qwen38TTNNGDNState:
    """Fixed-address mutable state owned by exactly one GDN layer.

    The four convolution buffers form a ring: the token at step ``n`` is written into slot ``n % 4`` and FIR tap ``i``
    reads slot ``(n + 1 + i) % 4``, so no shift copies run. ``conv_phase`` is the next token's slot; a captured graph
    binds one phase, so a trace is valid at positions congruent mod 4.
    """

    layer_index: int
    recurrent: Any
    conv: tuple[Any, Any, Any, Any]
    zero_recurrent: Any
    zero_conv: Any
    mesh_contract: Qwen38MeshContract
    conv_phase: int = 0
    # Lanes of the batched layout: recurrent [B,12,128,128], conv slots [1,1,B,2560] (lane u = batch index u /
    # row u).  The 1-row decode body (forward_decode) admits batch 1 only; the batched step is a separate path.
    batch_size: int = 1
    # Fixed-phase lanes (the residue-free plain lane body): slot 0 always receives the new token and the window is
    # (1, 2, 3, 0), so one trace serves lanes at any positions; ``shift_conv_window`` then moves the register
    # 1 <- 2, 2 <- 3, 3 <- 0 in place after each step.  Off: the ring phase above (the MTP lanes, the B=1 state).
    fixed_phase: bool = False
    # Lanes of the tensors this state holds.  0 = the state owns ``batch_size`` lanes; > ``batch_size`` = a bucket
    # view over a parent state of ``storage_lanes`` lanes (lanes 0..batch_size-1 used; the tensors belong to the
    # parent, so the view never frees, resets or snapshots them).
    storage_lanes: int = 0
    # True on an MTP lane width view (:meth:`Qwen38TTNNGDN.lane_state_view`): every tensor is a lane-prefix alias
    # (same device buffer as the parent's, ``batch_size`` lanes), so ``stored_lanes == batch_size`` and the shape
    # checks hold exactly as on a state of that width, while no lifecycle op may reach the parent's buffers.
    lane_alias: bool = False
    # Slice-order state (``slice_state_enabled``, batch 1): the canonical recurrent state is the slice order (gdn_step's
    # SFPU form, SLICE_STATE_SHAPE row major) in ``recurrent_slice``; the chunked-rows paths run on the tile copy
    # ``recurrent_tile`` between ``use_tile_order`` and ``use_slice_order`` (``recurrent`` points at whichever is live).
    recurrent_slice: Any = None
    recurrent_tile: Any = None

    @property
    def stored_lanes(self) -> int:
        return self.storage_lanes or self.batch_size

    @property
    def is_view(self) -> bool:
        return self.stored_lanes != self.batch_size

    def _refuse_view(self, what: str) -> None:
        if self.is_view:
            raise RuntimeError(
                f"GDN state {what} ({self.batch_size} of {self.stored_lanes} lanes) "
                "is a bucket view; use the parent state"
            )
        if self.lane_alias:
            raise RuntimeError(
                f"GDN state {what} ({self.batch_size} lanes) is an MTP lane width view whose tensors alias the "
                "parent's buffers (a deallocate frees the parent); use the parent state"
            )

    @classmethod
    def allocate(
        cls,
        mesh_device,
        mesh_contract: Qwen38MeshContract,
        *,
        layer_index: int,
        batch_size: int = 1,
        fixed_phase: bool = False,
        slice_order: bool = False,
    ) -> "Qwen38TTNNGDNState":
        mesh_contract.validate_mesh(mesh_device)
        batch_size = require_lane_count(batch_size, label="GDN state batch size")
        if slice_order and (batch_size != 1 or fixed_phase or TP_SIZE != 4):
            raise ValueError("the slice-order GDN state is the batch-1 ring-phase state of a 4-chip mesh")
        if layer_index < 0:
            raise ValueError("layer_index must be nonnegative")

        allocated: list[Any] = []

        def allocate_recurrent(label: str):
            tensor = _allocate_head_sharded_zero(
                mesh_device,
                mesh_contract,
                local_shape=(batch_size, VALUE_HEADS_PER_DEVICE, HEAD_DIM, HEAD_DIM),
                dtype=ttnn.float32,
                shard_dim=1,
                label=label,
            )
            allocated.append(tensor)
            return tensor

        def allocate_conv(label: str):
            tensor = _allocate_head_sharded_zero(
                mesh_device,
                mesh_contract,
                local_shape=(1, 1, batch_size, QKV_WIDTH_PER_DEVICE),
                dtype=ttnn.bfloat16,
                shard_dim=3,
                label=label,
            )
            allocated.append(tensor)
            return tensor

        def allocate_slice(label: str):
            tensor = _allocate_head_sharded_zero(
                mesh_device,
                mesh_contract,
                local_shape=SLICE_STATE_SHAPE,
                dtype=ttnn.float32,
                shard_dim=1,
                label=label,
                row_major=True,
            )
            allocated.append(tensor)
            return tensor

        try:
            if slice_order:
                recurrent = allocate_slice("GDN recurrent state (slice order)")
                result = cls(
                    layer_index=layer_index,
                    recurrent=recurrent,
                    conv=tuple(allocate_conv(f"GDN conv[{index}]") for index in range(CONV_KERNEL_SIZE)),
                    zero_recurrent=allocate_slice("GDN zero recurrent source (slice order)"),
                    zero_conv=allocate_conv("GDN zero conv source"),
                    mesh_contract=mesh_contract,
                    batch_size=batch_size,
                    recurrent_slice=recurrent,
                    recurrent_tile=allocate_recurrent("GDN recurrent state (tile copy for the rows paths)"),
                )
            else:
                result = cls(
                    layer_index=layer_index,
                    recurrent=allocate_recurrent("GDN recurrent state"),
                    conv=tuple(allocate_conv(f"GDN conv[{index}]") for index in range(CONV_KERNEL_SIZE)),
                    zero_recurrent=allocate_recurrent("GDN zero recurrent source"),
                    zero_conv=allocate_conv("GDN zero conv source"),
                    mesh_contract=mesh_contract,
                    batch_size=batch_size,
                    fixed_phase=fixed_phase,
                )
            result.validate()
            return result
        except BaseException:
            _deallocate(*allocated)
            raise

    def validate(self) -> None:
        require_lane_count(self.batch_size, label="GDN state batch size", error_type=RuntimeError)
        batch = require_lane_count(self.stored_lanes, label="GDN state stored lanes", error_type=RuntimeError)
        if batch < self.batch_size:
            raise RuntimeError(f"GDN state stores {batch} lanes, fewer than its batch size {self.batch_size}")
        if len(self.conv) != CONV_KERNEL_SIZE:
            raise RuntimeError(f"GDN state requires {CONV_KERNEL_SIZE} conv buffers, got {len(self.conv)}")
        if self.recurrent_slice is not None:
            if self.recurrent is not self.recurrent_slice and self.recurrent is not self.recurrent_tile:
                raise RuntimeError("GDN slice-order state: recurrent must be the slice or its tile copy")
            owned = (self.recurrent_slice, self.recurrent_tile, *self.conv, self.zero_recurrent, self.zero_conv)
            if len({_tensor_key(tensor) for tensor in owned}) != CONV_KERNEL_SIZE + 4:
                raise RuntimeError("GDN slice-order state requires eight distinct backing tensors")
        else:
            owned = (self.recurrent, *self.conv, self.zero_recurrent, self.zero_conv)
            if len({_tensor_key(tensor) for tensor in owned}) != CONV_KERNEL_SIZE + 3:
                raise RuntimeError("GDN state requires seven distinct backing tensors")
        self.mesh_contract.validate_tensor(self.recurrent, placement=TensorPlacement.HEAD_SHARDED, shard_dim=1)
        self.mesh_contract.validate_tensor(self.zero_recurrent, placement=TensorPlacement.HEAD_SHARDED, shard_dim=1)
        recurrent_shape = (batch, VALUE_HEADS_PER_DEVICE, HEAD_DIM, HEAD_DIM)
        # the fused units' slice-order state (SFPU recurrence, one 16 KB slice per (head, block)) is the other layout
        if _shape(self.recurrent) != (batch, 1, 192, 1024):
            _require_shape(self.recurrent, recurrent_shape, label=f"GDN recurrent state (batch {batch})")
        _require_shape(
            self.zero_recurrent,
            SLICE_STATE_SHAPE if self.recurrent_slice is not None else recurrent_shape,
            label=f"GDN zero recurrent source (batch {batch})",
        )
        if self.recurrent.dtype != ttnn.float32 or self.zero_recurrent.dtype != ttnn.float32:
            raise RuntimeError("GDN recurrent state and zero source must both be FP32")

        for name, tensor in (("zero_conv", self.zero_conv), *[(f"conv[{i}]", t) for i, t in enumerate(self.conv)]):
            self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
            _require_shape(tensor, (1, 1, batch, QKV_WIDTH_PER_DEVICE), label=f"GDN {name} (batch {batch})")
            if tensor.dtype != ttnn.bfloat16:
                raise RuntimeError(f"GDN {name} must be BF16, got {tensor.dtype}")
        if not 0 <= self.conv_phase < CONV_KERNEL_SIZE:
            raise RuntimeError(f"GDN conv phase must be in [0,{CONV_KERNEL_SIZE}), got {self.conv_phase}")

    def conv_window(self) -> tuple[Any, Any, Any, Any]:
        """FIR operands for the next token, oldest first; the last slot receives that token."""

        if self.fixed_phase:
            return (self.conv[1], self.conv[2], self.conv[3], self.conv[0])
        return tuple(self.conv[(self.conv_phase + 1 + index) % CONV_KERNEL_SIZE] for index in range(CONV_KERNEL_SIZE))

    def advance_conv_window(self) -> None:
        if self.fixed_phase:
            return
        self.conv_phase = (self.conv_phase + 1) % CONV_KERNEL_SIZE

    def shift_conv_window(self) -> None:
        """Fixed-phase mode only: after the step read the window and landed the token in ``conv[0]``, shift the
        register in place (``conv[1] <- conv[2]``, ``conv[2] <- conv[3]``, ``conv[3] <- conv[0]``, in that order so
        no source is overwritten first); every address stays fixed, so the copies are trace safe.  A no-op on the
        ring-phase state."""

        if not self.fixed_phase:
            return
        conv = self.conv
        _copy_inplace(conv[2], conv[1], label="GDN conv shift 1<-2")
        _copy_inplace(conv[3], conv[2], label="GDN conv shift 2<-3")
        _copy_inplace(conv[0], conv[3], label="GDN conv shift 3<-0")

    def reset_inplace(self) -> None:
        """Zero all state without changing any address (trace safe)."""

        self._refuse_view("reset_inplace")
        self.validate()
        if self.recurrent_slice is not None:
            self.recurrent = self.recurrent_slice  # the tile copy is rebuilt at the next use_tile_order
        _copy_inplace(self.zero_recurrent, self.recurrent, label="GDN recurrent reset")
        for index, tensor in enumerate(self.conv):
            _copy_inplace(self.zero_conv, tensor, label=f"GDN conv[{index}] reset")
        self.conv_phase = 0

    def allocate_snapshot(self) -> Qwen38TTNNGDNSnapshot:
        """Allocate one persistent capture target for commit/rollback."""

        self._refuse_view("allocate_snapshot")
        source = self.recurrent_slice if self.recurrent_slice is not None else self.recurrent
        recurrent = ttnn.empty_like(
            source,
            dtype=ttnn.float32,
            layout=source.layout,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        conv = tuple(
            ttnn.empty_like(
                tensor,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for tensor in self.conv
        )
        snapshot = Qwen38TTNNGDNSnapshot(self.layer_index, recurrent, conv, batch_size=self.batch_size)
        snapshot.validate(self.mesh_contract)
        return snapshot

    def reset_lane_inplace(self, lane: int) -> None:
        """Zero lane ``lane`` of the recurrent state and of every ring slot, every other lane unchanged, no address
        change: a keep-mask select (keep 1.0 everywhere but 0.0 at ``lane``; where(keep, x, 0.0) is x or the zero
        source's +0.0) landed by an in-place copy.  Eager host uploads: a lifecycle op between steps, never traced.
        The ring phase is shared, so the lane joins the resident residue class (the caller admits it at a step of
        its position's residue)."""

        self._refuse_view("reset_lane_inplace")
        self.validate()
        lane = _exact_lane(lane, self.batch_size)
        keep = torch.ones(self.batch_size, dtype=torch.float32)
        keep[lane] = 0.0
        device = self.recurrent.device()
        mapper = replicate_tensor_2d_mesh_mapper(device)

        def upload(host: torch.Tensor, dtype):
            return ttnn.from_torch(
                host,
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=mapper,
            )

        recurrent_keep = upload(keep.reshape(self.batch_size, 1, 1, 1), ttnn.float32)
        conv_keep = upload(keep.reshape(1, 1, self.batch_size, 1).to(torch.bfloat16), ttnn.bfloat16)
        try:
            # A select (not slot * keep) keeps NaN/Inf in the admitted lane's old rows out of its new state; bit-identical for finite values.
            kept = ttnn.where(recurrent_keep, self.recurrent, 0.0, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            _copy_inplace(kept, self.recurrent, label=f"GDN lane {lane} recurrent reset")
            _deallocate(kept)
            for index, slot in enumerate(self.conv):
                kept = ttnn.where(conv_keep, slot, 0.0, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                _copy_inplace(kept, slot, label=f"GDN lane {lane} conv[{index}] reset")
                _deallocate(kept)
        finally:
            _deallocate(recurrent_keep, conv_keep)

    def capture_into(self, snapshot: Qwen38TTNNGDNSnapshot) -> None:
        self._refuse_view("capture_into")
        if snapshot.layer_index != self.layer_index:
            raise ValueError(
                f"cannot capture layer {self.layer_index} state into layer {snapshot.layer_index} snapshot"
            )
        snapshot.validate(self.mesh_contract)
        self.use_slice_order()
        _copy_inplace(self.recurrent, snapshot.recurrent, label="GDN recurrent snapshot capture")
        for index, (source, target) in enumerate(zip(self.conv, snapshot.conv)):
            _copy_inplace(source, target, label=f"GDN conv[{index}] snapshot capture")
        snapshot.conv_phase = self.conv_phase
        snapshot.captured = True

    def restore_from(self, snapshot: Qwen38TTNNGDNSnapshot) -> None:
        self._refuse_view("restore_from")
        if snapshot.layer_index != self.layer_index:
            raise ValueError(
                f"cannot restore layer {snapshot.layer_index} snapshot into layer {self.layer_index} state"
            )
        if not snapshot.captured:
            raise RuntimeError("cannot restore an uncaptured GDN snapshot")
        snapshot.validate(self.mesh_contract)
        if self.recurrent_slice is not None:
            self.recurrent = self.recurrent_slice
        _copy_inplace(snapshot.recurrent, self.recurrent, label="GDN recurrent snapshot restore")
        for index, (source, target) in enumerate(zip(snapshot.conv, self.conv)):
            _copy_inplace(source, target, label=f"GDN conv[{index}] snapshot restore")
        self.conv_phase = snapshot.conv_phase

    def use_tile_order(self) -> None:
        """Slice-order state: the tile copy becomes the live state for the chunked-rows paths (a device program; no-op
        without the slice order or when already live). Trace safe: runs at the same point of every replay."""

        if self.recurrent_slice is None or self.recurrent is self.recurrent_tile:
            return
        fused.gdn_state_layout.slice_to_tile(self.recurrent_slice, self.recurrent_tile)
        self.recurrent = self.recurrent_tile

    def use_slice_order(self) -> None:
        """Slice-order state: back to the slice order after a chunked-rows commit (no-op otherwise)."""

        if self.recurrent_slice is None or self.recurrent is self.recurrent_slice:
            return
        fused.gdn_state_layout.tile_to_slice(self.recurrent_tile, self.recurrent_slice)
        self.recurrent = self.recurrent_slice

    def deallocate(self) -> None:
        self._refuse_view("deallocate")
        _deallocate(
            self.recurrent,
            self.recurrent_slice,
            self.recurrent_tile,
            *self.conv,
            self.zero_recurrent,
            self.zero_conv,
        )


@dataclass(frozen=True)
class Qwen38TTNNGDNResult:
    hidden_sharded: Any
    state: Qwen38TTNNGDNState


def _upload_slab_start(mesh_device, uploaded: list):
    """The replicated UINT32 ROW_MAJOR scalar 0 (``Qwen38TTNNGDNRowsConstants.slab_start``)."""

    tensor = ttnn.from_torch(
        torch.zeros(1, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
    )
    uploaded.append(tensor)
    return tensor


def _upload_replicated_constant(
    mesh_device, mesh_contract: Qwen38MeshContract, host: torch.Tensor, dtype, *, label: str
):
    tensor = ttnn.from_torch(
        host.contiguous(),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
    )
    mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)
    _require_shape(tensor, tuple(host.shape), label=label)
    return tensor


def _require_landed(result, target, *, label: str) -> None:
    """An ``output_tensor=`` op must return the persistent target itself."""

    if result is not None and _tensor_key(result) != _tensor_key(target):
        raise RuntimeError(f"{label} did not land in its persistent buffer")


def chunk_constant_tiles() -> dict[str, torch.Tensor]:
    """Host images of the chunk kernel's constant tiles: eye / tril / ones ``[1,1,32,32]`` and the three
    32x32 quadrant masks packed into ``[1,1,32,96]`` (top-left, bottom-right, bottom-left)."""

    rows = torch.arange(CHUNK_SIZE).unsqueeze(1) < CHUNK_SIZE // 2
    columns = torch.arange(CHUNK_SIZE).unsqueeze(0) < CHUNK_SIZE // 2
    masks = torch.cat([(rows & columns).float(), (~rows & ~columns).float(), (~rows & columns).float()], dim=1)
    return {
        "eye": torch.eye(CHUNK_SIZE).reshape(1, 1, CHUNK_SIZE, CHUNK_SIZE),
        "tril": torch.tril(torch.ones(CHUNK_SIZE, CHUNK_SIZE)).reshape(1, 1, CHUNK_SIZE, CHUNK_SIZE),
        "ones": torch.ones(1, 1, CHUNK_SIZE, CHUNK_SIZE),
        "masks": masks.reshape(1, 1, CHUNK_SIZE, CHUNK_QUADRANT_MASK_WIDTH),
    }


@dataclass(frozen=True)
class Qwen38TTNNGDNPadInputs:
    """The host-written inputs that let one trace of the 128-row chunk or a slab serve a padded last pass
    (:func:`pad_input_images`; :meth:`Qwen38TTNNTextModel.write_chunk_pad` writes them between replays, so one
    trace serves every real-row count).  ``row_mask`` zeroes beta and the log decay of the pad rows; ``history_select`` picks
    the 128-row form's next FIR history out of the real rows (the constants' ``history_select_full``; None for a slab).
    """

    row_mask: Any  # [1, 1, T, 1] FP32
    history_select: Any  # [1, 1, 32, 32 + T] BF16


@dataclass(frozen=True)
class Qwen38TTNNGDNRowsConstants:
    """Read-only device tensors shared by every GDN layer's ``rows``-row path (one set per row count).

    ``row_mask_*`` is 1.0 for rows below ``rows`` and 0.0 for the padding; the selection matrices are those of
    :func:`rows_window_select_tiles` (exact in bf16). Everything is uploaded here so nothing is uploaded inside a trace.
    ``select_compute_config`` (HiFi4, fp32 accumulation) makes a 0/1 selection exact.
    """

    rows: int
    tile_rows: int  # the kernel rows T: CHUNK_SIZE (rows <= 32) or LONG_CHUNK_ROWS
    row_mask_bf16: Any  # [1, T, 1, 1] BF16, multiplies the [1, T, heads, 128] q/k
    row_mask_bf16_col: Any  # [1, 1, T, 1] BF16, multiplies the token-major flat [1, 1, T, 1536] v
    row_mask_fp32: Any  # [1, 1, T, 1] FP32, multiplies the [1, 1, T, heads] beta / log decay
    arange: Any  # [1, 1, CHUNK_SIZE, 1] FP32 row index
    arange_row: Any  # [1, 1, 1, CHUNK_SIZE] FP32 row index
    one: Any  # [1, 1, 1, 1] FP32
    conv_taps: tuple[Any, Any, Any]  # 3 x [1, 1, T, 32 + T] BF16
    history_select_stack: Any  # [1, 1, CHUNK_SIZE, CHUNK_SIZE * CONV_WINDOW_TILE_ROWS] BF16 (rows <= 32)
    history_select_full: Any  # [1, 1, CHUNK_SIZE, 32 + T] BF16: the full-commit select (every row committed)
    qk_expand: Any  # [1, 1, QK_WIDTH_PER_DEVICE, VALUE_WIDTH_PER_DEVICE] BF16
    eye: Any
    tril: Any
    ones: Any
    masks: Any
    select_compute_config: Any
    mesh_contract: Qwen38MeshContract
    # ``[12, 1, 32, 1]`` FP32 row index in the wrap's head-major chunk layout, uploaded for the 32-row form when the
    # verify-rows wrap (``fused.gdn_rows_wrap``) runs; None otherwise. Its commit masks ``beta_c`` / ``g_c`` element
    # for element.
    arange_c: Any = None
    # The padded-pass inputs of the 128-row and slab forms (None on the 32-row form, which pads through its accept scalar).
    pad: Qwen38TTNNGDNPadInputs | None = None
    # A slab's UINT32 [0]: the chronology origin the KDA convolution op reads (one sequence on every device).
    slab_start: Any = None

    @property
    def window_rows(self) -> int:
        return CHUNK_SIZE + self.tile_rows

    @classmethod
    def allocate(cls, mesh_device, mesh_contract: Qwen38MeshContract, *, rows: int) -> "Qwen38TTNNGDNRowsConstants":
        mesh_contract.validate_mesh(mesh_device)
        tile_rows = rows_tile_count(rows)
        window_rows = CHUNK_SIZE + tile_rows
        keep = (torch.arange(tile_rows) < rows).float()
        tiles = chunk_constant_tiles()
        # A slab reads its FIR taps and next history by row shifts (a [T, 32 + T] select per tap would be 22 GFLOP
        # at 2048 rows): only the GQA expand of the 32-row selects is uploaded for it.
        slab = is_slab_rows(rows)
        selects = rows_window_select_tiles(CHUNK_SIZE if slab else rows)
        uploaded: list[Any] = []

        def upload(host: torch.Tensor, dtype, label: str):
            tensor = _upload_replicated_constant(mesh_device, mesh_contract, host, dtype, label=label)
            uploaded.append(tensor)
            return tensor

        try:
            pad = None
            history_select_full = (
                None
                if slab
                else upload(
                    selects["history_select_full"].reshape(1, 1, CHUNK_SIZE, window_rows),
                    ttnn.bfloat16,
                    "history select full",
                )
            )
            if tile_rows != CHUNK_SIZE:
                images = pad_input_images(rows)
                pad = Qwen38TTNNGDNPadInputs(
                    row_mask=upload(images["row_mask"], ttnn.float32, "pad row mask"),
                    history_select=history_select_full,
                )
            return cls(
                rows=rows,
                tile_rows=tile_rows,
                row_mask_bf16=upload(keep.reshape(1, tile_rows, 1, 1).to(torch.bfloat16), ttnn.bfloat16, "row mask"),
                row_mask_bf16_col=upload(
                    keep.reshape(1, 1, tile_rows, 1).to(torch.bfloat16), ttnn.bfloat16, "row mask column"
                ),
                row_mask_fp32=upload(keep.reshape(1, 1, tile_rows, 1), ttnn.float32, "row mask fp32"),
                arange=upload(torch.arange(CHUNK_SIZE).float().reshape(1, 1, CHUNK_SIZE, 1), ttnn.float32, "arange"),
                arange_row=upload(
                    torch.arange(CHUNK_SIZE).float().reshape(1, 1, 1, CHUNK_SIZE), ttnn.float32, "arange row"
                ),
                one=upload(torch.ones(1, 1, 1, 1), ttnn.float32, "one"),
                conv_taps=(
                    ()
                    if slab
                    else tuple(
                        upload(
                            selects["conv_taps"][tap].reshape(1, 1, tile_rows, window_rows),
                            ttnn.bfloat16,
                            f"conv tap {tap} select",
                        )
                        for tap in range(CONV_HISTORY_ROWS)
                    )
                ),
                history_select_stack=upload(
                    selects["history_select_stack"].reshape(1, 1, CHUNK_SIZE, CHUNK_SIZE * CONV_WINDOW_TILE_ROWS),
                    ttnn.bfloat16,
                    "history select stack",
                ),
                history_select_full=history_select_full,
                qk_expand=upload(
                    selects["qk_expand"].reshape(1, 1, QK_WIDTH_PER_DEVICE, VALUE_WIDTH_PER_DEVICE),
                    ttnn.bfloat16,
                    "q/k GQA expand",
                ),
                arange_c=(
                    upload(
                        torch.arange(CHUNK_SIZE)
                        .float()
                        .reshape(1, 1, CHUNK_SIZE, 1)
                        .expand(VALUE_HEADS_PER_DEVICE, 1, CHUNK_SIZE, 1)
                        .contiguous(),
                        ttnn.float32,
                        "arange in the chunk prims' layout",
                    )
                    if fused.enabled(fused.gdn_rows_wrap.NAME) and tile_rows == CHUNK_SIZE
                    else None
                ),
                slab_start=_upload_slab_start(mesh_device, uploaded) if slab else None,
                eye=upload(tiles["eye"], ttnn.float32, "chunk eye"),
                tril=upload(tiles["tril"], ttnn.float32, "chunk tril"),
                ones=upload(tiles["ones"], ttnn.float32, "chunk ones"),
                masks=upload(tiles["masks"], ttnn.float32, "chunk quadrant masks"),
                select_compute_config=ttnn.WormholeComputeKernelConfig(
                    math_fidelity=ttnn.MathFidelity.HiFi4,
                    math_approx_mode=False,
                    fp32_dest_acc_en=True,
                    packer_l1_acc=False,
                ),
                mesh_contract=mesh_contract,
                pad=pad,
            )
        except BaseException:
            _deallocate(*uploaded)
            raise

    def deallocate(self) -> None:
        _deallocate(
            self.row_mask_bf16,
            self.row_mask_bf16_col,
            self.row_mask_fp32,
            self.arange,
            self.arange_row,
            self.one,
            *self.conv_taps,
            self.history_select_stack,
            *(() if self.history_select_full is None else (self.history_select_full,)),
            self.qk_expand,
            self.eye,
            self.tril,
            self.ones,
            self.masks,
            *(() if self.arange_c is None else (self.arange_c,)),
            *(() if self.slab_start is None else (self.slab_start,)),
            *(() if self.pad is None else (self.pad.row_mask,)),
        )


@dataclass(frozen=True)
class Qwen38TTNNRowsSelectors:
    """Per-pass device selects derived once from the accept count and shared by every layer's commit.

    ``accepted`` drafts (0 <= accepted < rows) plus the always-committed base row give ``committed_mask`` =
    ``arange <= accepted``; ``history_select`` ``[32, 64]`` reads the next FIR history out of the ``[history | qkv]``
    window with one exact matmul; ``onehot_bf16[j]`` (``accepted == j``) drives the PLE commit's select.
    """

    rows: int
    committed_mask: Any  # [1, 1, CHUNK_SIZE, 1] FP32
    onehot_bf16: tuple[Any, ...]  # rows x [1, 1, 1, 1] BF16
    history_select: Any  # [1, 1, CHUNK_SIZE, CONV_WINDOW_TILE_ROWS] BF16
    # The same mask in the wrap's head-major chunk layout, built only when the constants carry ``arange_c`` (the
    # verify-rows wrap): its commit multiplies ``beta_c`` / ``g_c`` ``[12, 1, 32, 1]`` element for element.
    committed_mask_c: Any = None
    # The pass's device accept count itself (fp32 ``[1, 1, 1, 1]``, the caller's tensor: not deallocated here); the
    # verify-rows fold's commit reads it to pick the committed prefix state.
    accepted: Any = None

    def validate(self, rows: int) -> None:
        if self.rows != rows or len(self.onehot_bf16) != rows:
            raise ValueError(f"rows selectors were built for {self.rows} rows, the path runs {rows}")
        _require_shape(self.committed_mask, (1, 1, CHUNK_SIZE, 1), label="committed rows mask")
        if self.committed_mask_c is not None:
            _require_shape(
                self.committed_mask_c,
                (VALUE_HEADS_PER_DEVICE, 1, CHUNK_SIZE, 1),
                label="committed rows mask (prim layout)",
            )
            if self.committed_mask_c.dtype != ttnn.float32:
                raise RuntimeError(f"prim-layout committed mask dtype is {self.committed_mask_c.dtype}")
        _require_shape(self.history_select, (1, 1, CHUNK_SIZE, CONV_WINDOW_TILE_ROWS), label="rows history select")
        if self.committed_mask.dtype != ttnn.float32 or self.history_select.dtype != ttnn.bfloat16:
            raise RuntimeError(
                f"rows selector dtypes are {self.committed_mask.dtype} (mask) / {self.history_select.dtype} (select)"
            )
        for index, bf16 in enumerate(self.onehot_bf16):
            _require_shape(bf16, (1, 1, 1, 1), label=f"rows selector onehot_bf16[{index}]")
            if bf16.dtype != ttnn.bfloat16:
                raise RuntimeError(f"rows selector onehot_bf16[{index}] dtype is {bf16.dtype}")

    def deallocate(self) -> None:
        _deallocate(self.committed_mask, *self.onehot_bf16, self.history_select, self.committed_mask_c)


def build_rows_selectors(accepted, constants: Qwen38TTNNGDNRowsConstants) -> Qwen38TTNNRowsSelectors:
    """Derive the commit selects from the device accept count (fp32 ``[1,1,1,1]``, replicated).

    A few tiny ops per pass, not per layer: the mask, the one-hot row, the history select as
    ``onehot_row @ history_select_stack`` (exact: one row of the stack) and the PLE's one-hot scalars. Comparisons on
    fp32 integers are exact.
    """

    _require_shape(accepted, (1, 1, 1, 1), label="accept count")
    if accepted.dtype != ttnn.float32:
        raise RuntimeError(f"accept count must be FP32, got {accepted.dtype}")
    dram = ttnn.DRAM_MEMORY_CONFIG
    committed_mask = ttnn.le(constants.arange, accepted, memory_config=dram)
    onehot_row = ttnn.eq(constants.arange_row, accepted, dtype=ttnn.bfloat16, memory_config=dram)
    _require_shape(onehot_row, (1, 1, 1, CHUNK_SIZE), label="rows one-hot row")
    select_flat = ttnn.matmul(
        onehot_row,
        constants.history_select_stack,
        memory_config=dram,
        compute_kernel_config=constants.select_compute_config,
    )
    _deallocate(onehot_row)
    _require_shape(select_flat, (1, 1, 1, CHUNK_SIZE * CONV_WINDOW_TILE_ROWS), label="rows history select row")
    # The last dim changes, so this is a real relayout into a new buffer, not a view of select_flat.
    history_select = ttnn.reshape(select_flat, (1, 1, CHUNK_SIZE, CONV_WINDOW_TILE_ROWS))
    _deallocate(select_flat)
    onehot_bf16 = tuple(
        ttnn.eq(accepted, float(index), dtype=ttnn.bfloat16, memory_config=dram) for index in range(constants.rows)
    )
    # One more tiny op per pass (not per layer) when the wrap runs: the same comparison in the prims' layout.
    committed_mask_c = None if constants.arange_c is None else ttnn.le(constants.arange_c, accepted, memory_config=dram)
    selectors = Qwen38TTNNRowsSelectors(
        constants.rows, committed_mask, onehot_bf16, history_select, committed_mask_c, accepted=accepted
    )
    selectors.validate(constants.rows)
    return selectors


@dataclass
class Qwen38TTNNGDNRowsState:
    """Per-layer persistent buffers of the ``rows``-row path (fixed addresses across passes).

    ``history`` is the FIR history (rows 0..2 of a full tile; a variable-advance trace cannot bind the 1-row path's
    phase-indexed ring). ``qkv`` holds this pass's projected rows and ``q``/``k``/``v``/``beta``/``g`` the chunk
    kernel's inputs, kept so the commit can rerun the kernel over the committed prefix.
    """

    layer_index: int
    constants: Qwen38TTNNGDNRowsConstants
    history: Any  # [1, 1, CHUNK_SIZE, QKV_WIDTH_PER_DEVICE] BF16, rows 0..CONV_HISTORY_ROWS-1 valid
    qkv: Any  # [1, 1, T, QKV_WIDTH_PER_DEVICE] BF16
    # [1, T, VALUE_HEADS_PER_DEVICE, HEAD_DIM] BF16, l2-normalized, GQA-expanded
    q: Any
    k: Any
    v: Any  # [1, 1, T, VALUE_WIDTH_PER_DEVICE] BF16, token-major flat (head h at columns 128h..)
    beta: Any  # [1, 1, T, VALUE_HEADS_PER_DEVICE] FP32
    g: Any  # same, the log decay
    output: Any  # [1, 1, rows, HIDDEN_SIZE_PER_DEVICE] BF16: the pass's output rows (valid until the next pass)
    mesh_contract: Qwen38MeshContract
    owns_history: bool = (
        True  # False: ``history`` is another rows state's buffer (the long chunk shares the 32-row one)
    )
    # False: the pass buffers (qkv, q, k, v, beta, g, output) are another layer's slab rows state's; the slab's
    # layers run one after another, so a slab's 36 GDN layers share one set and keep their own histories.
    owns_body: bool = True
    # True (the MTP verify, whose GR write reads only the valid rows): the full-tile output carries the valid rows
    # only, through the row reduce-scatter; the other rows are not written
    output_rows_only: bool = False
    # The verify-rows wrap's per-layer buffers (``fused.gdn_rows_wrap.attach`` puts them here when that kernel runs
    # and this is the 32-row form), freed with the state.  While they are here the wrap owns the recurrence: the
    # prim layouts live in them and ``q`` / ``k`` / ``beta`` / ``g`` are not written.
    wrap_buffers: Any = None
    # The verify-rows fold's per-layer buffers (``fused.gdn_rows_scan.attach``: the prefix states), freed with the
    # state; while they are here the fold owns the recurrence and the commit, and the wrap is not attached.
    scan_buffers: Any = None

    @classmethod
    def allocate(
        cls,
        mesh_device,
        mesh_contract: Qwen38MeshContract,
        constants: Qwen38TTNNGDNRowsConstants,
        *,
        layer_index: int,
        history=None,
        body: "Qwen38TTNNGDNRowsState | None" = None,
    ) -> "Qwen38TTNNGDNRowsState":
        """``history`` hands over another rows state's history buffer (same layer): the two row forms then carry
        one FIR history and need no sync between them.  ``body`` hands over another layer's slab rows state whose
        pass buffers this layer reuses (slab rows only)."""

        mesh_contract.validate_mesh(mesh_device)
        if constants.mesh_contract != mesh_contract:
            raise ValueError("GDN rows constants belong to a different physical mesh contract")
        if body is not None and (not is_slab_rows(constants.rows) or body.constants is not constants):
            raise ValueError("a shared GDN rows body is a slab option over the same constants")
        allocated: list[Any] = []

        def zero(local_shape: tuple[int, ...], dtype, shard_dim: int, label: str):
            tensor = _allocate_head_sharded_zero(
                mesh_device, mesh_contract, local_shape=local_shape, dtype=dtype, shard_dim=shard_dim, label=label
            )
            allocated.append(tensor)
            return tensor

        tile_rows = constants.tile_rows
        qk_shape = (1, tile_rows, VALUE_HEADS_PER_DEVICE, HEAD_DIM)
        try:
            result = cls(
                layer_index=layer_index,
                constants=constants,
                history=(
                    zero((1, 1, CHUNK_SIZE, QKV_WIDTH_PER_DEVICE), ttnn.bfloat16, 3, "GDN rows history")
                    if history is None
                    else history
                ),
                qkv=(
                    body.qkv
                    if body is not None
                    else zero((1, 1, tile_rows, QKV_WIDTH_PER_DEVICE), ttnn.bfloat16, 3, "GDN rows qkv")
                ),
                q=body.q if body is not None else zero(qk_shape, ttnn.bfloat16, 2, "GDN rows q"),
                k=body.k if body is not None else zero(qk_shape, ttnn.bfloat16, 2, "GDN rows k"),
                v=(
                    body.v
                    if body is not None
                    else zero((1, 1, tile_rows, VALUE_WIDTH_PER_DEVICE), ttnn.bfloat16, 3, "GDN rows v")
                ),
                beta=(
                    body.beta
                    if body is not None
                    else zero((1, 1, tile_rows, VALUE_HEADS_PER_DEVICE), ttnn.float32, 3, "GDN rows beta")
                ),
                g=(
                    body.g
                    if body is not None
                    else zero((1, 1, tile_rows, VALUE_HEADS_PER_DEVICE), ttnn.float32, 3, "GDN rows log decay")
                ),
                output=(
                    body.output
                    if body is not None
                    else zero((1, 1, constants.rows, HIDDEN_SIZE_PER_DEVICE), ttnn.bfloat16, 3, "GDN rows output")
                ),
                mesh_contract=mesh_contract,
                owns_history=history is None,
                owns_body=body is None,
            )
            result.validate()
            return result
        except BaseException:
            _deallocate(*allocated)
            raise

    def validate(self) -> None:
        owned = (self.history, self.qkv, self.q, self.k, self.v, self.beta, self.g, self.output)
        if len({_tensor_key(tensor) for tensor in owned}) != len(owned):
            raise RuntimeError(f"GDN rows state requires {len(owned)} distinct backing tensors")
        tile_rows = self.constants.tile_rows
        qk_shape = (1, tile_rows, VALUE_HEADS_PER_DEVICE, HEAD_DIM)
        expected = {
            "history": ((1, 1, CHUNK_SIZE, QKV_WIDTH_PER_DEVICE), ttnn.bfloat16, 3),
            "qkv": ((1, 1, tile_rows, QKV_WIDTH_PER_DEVICE), ttnn.bfloat16, 3),
            "q": (qk_shape, ttnn.bfloat16, 2),
            "k": (qk_shape, ttnn.bfloat16, 2),
            "v": ((1, 1, tile_rows, VALUE_WIDTH_PER_DEVICE), ttnn.bfloat16, 3),
            "beta": ((1, 1, tile_rows, VALUE_HEADS_PER_DEVICE), ttnn.float32, 3),
            "g": ((1, 1, tile_rows, VALUE_HEADS_PER_DEVICE), ttnn.float32, 3),
            "output": ((1, 1, self.constants.rows, HIDDEN_SIZE_PER_DEVICE), ttnn.bfloat16, 3),
        }
        for name, (shape, dtype, shard_dim) in expected.items():
            tensor = getattr(self, name)
            _require_shape(tensor, shape, label=f"GDN rows {name}")
            if tensor.dtype != dtype:
                raise RuntimeError(f"GDN rows {name} must be {dtype}, got {tensor.dtype}")
            self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.HEAD_SHARDED, shard_dim=shard_dim)

    def deallocate(self) -> None:
        _deallocate(
            *((self.history,) if self.owns_history else ()),
            *((self.qkv, self.q, self.k, self.v, self.beta, self.g, self.output) if self.owns_body else ()),
        )
        if self.wrap_buffers is not None:
            self.wrap_buffers.deallocate()
            self.wrap_buffers = None
        if self.scan_buffers is not None:
            self.scan_buffers.deallocate()
            self.scan_buffers = None


# --------------------------------------------------------------------------- lane rows path (the MTP lanes verify)
# B lanes verify R = k + 1 rows each in one lane-major 32-row tile (row u*R + j = lane u's row j). The dense work runs
# on that tile as the rows path does; the per-lane work (FIR history, chunk kernel from lane u's recurrent state,
# commit) runs on a batch axis through exact 0/1 ``expand_select`` / ``fold_select`` matmuls (one nonzero term each).


def lane_rows_select_tiles(lanes: int, rows: int) -> dict[str, torch.Tensor]:
    """Host images of the lane rows path's exact 0/1 selects.

    ``expand_select`` ``[B*32, 32]`` takes lane-major row ``u*R + j`` into row ``u*32 + j`` (``fold_select`` is its
    transpose); row ``c`` of ``history_select_stack`` ``[32, 2048]`` selects the FIR history after committing ``c``
    rows (row 0 is the KEEP row: the history is copied unchanged).
    """

    lanes = require_lane_count(lanes, label="lane rows lanes")
    if not 1 <= rows <= CHUNK_SIZE or lanes * rows > CHUNK_SIZE:
        raise ValueError(f"lane rows admit B x R <= {CHUNK_SIZE} rows in one tile, got {lanes} x {rows}")
    expand = torch.zeros(lanes * CHUNK_SIZE, CHUNK_SIZE)
    for lane in range(lanes):
        for row in range(rows):
            expand[lane * CHUNK_SIZE + row, lane * rows + row] = 1.0
    stack = torch.zeros(CHUNK_SIZE, CHUNK_SIZE * CONV_WINDOW_TILE_ROWS)
    for committed in range(rows + 1):
        select = torch.zeros(CHUNK_SIZE, CONV_WINDOW_TILE_ROWS)
        for index in range(CONV_HISTORY_ROWS):
            select[index, _window_buffer_row(committed + index)] = 1.0
        stack[committed] = select.reshape(-1)
    return {"expand_select": expand, "fold_select": expand.t().contiguous(), "history_select_stack": stack}


@dataclass(frozen=True)
class Qwen38TTNNGDNLaneRowsConstants:
    """Read-only device tensors of the lane rows path for one ``(lanes, rows)``, beside the ``rows``-row
    :class:`Qwen38TTNNGDNRowsConstants` (whose ``qk_expand`` and chunk tiles the lane path shares).

    The selects of :func:`lane_rows_select_tiles` in BF16, the rows path's tap selects with one copy per lane (the A
    operand of an equal-batch matmul carries the batch), and the per-lane row masks and FP32 row indices.
    """

    lanes: int
    rows: int
    expand_select: Any
    fold_select: Any
    history_select_stack: Any
    conv_taps: tuple[Any, Any, Any]
    row_mask_bf16: Any
    row_mask_bf16_col: Any
    row_mask_fp32: Any
    arange: Any
    arange_row: Any
    select_compute_config: Any
    mesh_contract: Qwen38MeshContract

    @classmethod
    def allocate(
        cls, mesh_device, mesh_contract: Qwen38MeshContract, *, lanes: int, rows: int
    ) -> "Qwen38TTNNGDNLaneRowsConstants":
        mesh_contract.validate_mesh(mesh_device)
        selects = lane_rows_select_tiles(lanes, rows)
        taps = rows_window_select_tiles(rows)["conv_taps"]  # [3, 32, 64]
        keep = (torch.arange(CHUNK_SIZE) < rows).float()
        arange = torch.arange(CHUNK_SIZE).float()
        uploaded: list[Any] = []

        def upload(host: torch.Tensor, dtype, label: str):
            tensor = _upload_replicated_constant(mesh_device, mesh_contract, host, dtype, label=label)
            uploaded.append(tensor)
            return tensor

        try:
            return cls(
                lanes=lanes,
                rows=rows,
                expand_select=upload(
                    selects["expand_select"].reshape(1, 1, lanes * CHUNK_SIZE, CHUNK_SIZE), ttnn.bfloat16, "lane expand"
                ),
                fold_select=upload(
                    selects["fold_select"].reshape(1, 1, CHUNK_SIZE, lanes * CHUNK_SIZE), ttnn.bfloat16, "lane fold"
                ),
                history_select_stack=upload(
                    selects["history_select_stack"].reshape(1, 1, CHUNK_SIZE, CHUNK_SIZE * CONV_WINDOW_TILE_ROWS),
                    ttnn.bfloat16,
                    "lane history select stack",
                ),
                conv_taps=tuple(
                    upload(
                        taps[tap]
                        .reshape(1, 1, CHUNK_SIZE, CONV_WINDOW_TILE_ROWS)
                        .expand(1, lanes, -1, -1)
                        .contiguous(),
                        ttnn.bfloat16,
                        f"lane conv tap {tap} select",
                    )
                    for tap in range(CONV_HISTORY_ROWS)
                ),
                row_mask_bf16=upload(
                    keep.reshape(1, CHUNK_SIZE, 1, 1).expand(lanes, -1, -1, -1).contiguous().to(torch.bfloat16),
                    ttnn.bfloat16,
                    "lane row mask",
                ),
                row_mask_bf16_col=upload(
                    keep.reshape(1, 1, CHUNK_SIZE, 1).expand(1, lanes, -1, -1).contiguous().to(torch.bfloat16),
                    ttnn.bfloat16,
                    "lane row mask column",
                ),
                row_mask_fp32=upload(
                    keep.reshape(1, 1, CHUNK_SIZE, 1).expand(1, lanes, -1, -1).contiguous(),
                    ttnn.float32,
                    "lane row mask fp32",
                ),
                arange=upload(
                    arange.reshape(1, 1, CHUNK_SIZE, 1).expand(1, lanes, -1, -1).contiguous(),
                    ttnn.float32,
                    "lane arange",
                ),
                arange_row=upload(
                    arange.reshape(1, 1, 1, CHUNK_SIZE).expand(1, lanes, -1, -1).contiguous(),
                    ttnn.float32,
                    "lane arange row",
                ),
                select_compute_config=ttnn.WormholeComputeKernelConfig(
                    math_fidelity=ttnn.MathFidelity.HiFi4,
                    math_approx_mode=False,
                    fp32_dest_acc_en=True,
                    packer_l1_acc=False,
                ),
                mesh_contract=mesh_contract,
            )
        except BaseException:
            _deallocate(*uploaded)
            raise

    def deallocate(self) -> None:
        _deallocate(
            self.expand_select,
            self.fold_select,
            self.history_select_stack,
            *self.conv_taps,
            self.row_mask_bf16,
            self.row_mask_bf16_col,
            self.row_mask_fp32,
            self.arange,
            self.arange_row,
        )


@dataclass
class Qwen38TTNNGDNLaneRowsState:
    """Per-layer persistent buffers of the lane rows path (fixed addresses across passes): the rows state of
    :class:`Qwen38TTNNGDNRowsState` with the lane on a batch axis.

    ``qkv`` ``[1,1,32,2560]`` is the lane-major projected tile; ``qkv_lanes`` ``[1,1,B*32,2560]`` its expand (lane
    u's rows at ``u*32 .. u*32 + R - 1``, viewed ``[1,B,32,2560]`` by the batched ops); ``history`` ``[1,B,32,2560]``
    (rows 0..2 of every lane valid); ``q`` / ``k`` ``[B,32,12,128]``, ``v`` ``[1,B,32,1536]``, ``beta`` / ``g``
    ``[1,B,32,12]`` FP32 the chunk kernel's inputs, kept for the commit's masked rerun.
    """

    layer_index: int
    lanes: int
    constants: Qwen38TTNNGDNRowsConstants
    lane_constants: Qwen38TTNNGDNLaneRowsConstants
    history: Any
    qkv: Any
    qkv_lanes: Any
    q: Any
    k: Any
    v: Any
    beta: Any
    g: Any
    mesh_contract: Qwen38MeshContract
    # The verify-rows fold's lanes buffers (``fused.gdn_rows_scan.attach_lanes``: the ``[B * R, 12, 128, 128]`` prefix
    # states), freed with the state; while they are here the fold owns the lane recurrence and the lane commit.
    scan_buffers: Any = None
    # ``fused.gdn_lanes.Buffers`` when the lanes' rows are solved together: what the next pass needs of the last pass's
    # rows, which it commits itself.  At most one of this and ``scan_buffers`` is set.
    lane_buffers: Any = None
    # True on an MTP lane width view (:meth:`width_view`): the tensors alias the parent's buffers, never freed here.
    lane_alias: bool = False

    def width_view(
        self, lanes: int, lane_constants: Qwen38TTNNGDNLaneRowsConstants, alias
    ) -> "Qwen38TTNNGDNLaneRowsState":
        """The first ``lanes`` lanes of this state as lane-prefix aliases of the same buffers.

        ``alias(tensor, *, lane_dim, per_lane=1)`` returns the ``lanes``-lane prefix alias of a tensor of this state
        (``mtp_lanes.lane_prefix_view`` with the widths bound).  ``lane_constants`` are the ``(lanes, rows)`` constants
        of the view (built per width); the rows constants and the projected ``qkv`` tile are the parent's.  Needs the
        verify-rows fold's lanes buffers (the composed commit lands in the same aliases only through the fold): a
        state without them (``QWEN38_FUSED_OFF=gdn_rows_scan``) is refused."""

        if self.lane_alias:
            raise ValueError("a GDN lane rows width view cannot be viewed again")
        if isinstance(lanes, bool) or type(lanes) is not int or not 1 <= lanes < self.lanes:
            raise ValueError(f"a GDN lane rows width view takes 1 <= lanes < {self.lanes}, got {lanes!r}")
        if lane_constants.lanes != lanes or lane_constants.rows != self.constants.rows:
            raise ValueError(
                f"GDN lane rows view constants are {lane_constants.lanes} x {lane_constants.rows}, "
                f"the view is {lanes} x {self.constants.rows}"
            )
        buffers = fused.gdn_rows_scan.lane_buffers_of(self)
        if buffers is None:
            raise RuntimeError(
                "a GDN lane rows width view needs the verify-rows fold's lanes buffers "
                "(QWEN38_FUSED_OFF=gdn_rows_scan runs the composed commit, which has no width view)"
            )
        rows = self.constants.rows
        view = replace(
            self,
            lanes=lanes,
            lane_constants=lane_constants,
            history=alias(self.history, lane_dim=1),
            qkv_lanes=alias(self.qkv_lanes, lane_dim=2, per_lane=CHUNK_SIZE),
            q=alias(self.q, lane_dim=0),
            k=alias(self.k, lane_dim=0),
            v=alias(self.v, lane_dim=1),
            beta=alias(self.beta, lane_dim=1),
            g=alias(self.g, lane_dim=1),
            scan_buffers=buffers.view(lanes, alias(buffers.prefix, lane_dim=0, per_lane=rows)),
            lane_alias=True,
        )
        view.validate()
        return view

    @classmethod
    def allocate(
        cls,
        mesh_device,
        mesh_contract: Qwen38MeshContract,
        constants: Qwen38TTNNGDNRowsConstants,
        lane_constants: Qwen38TTNNGDNLaneRowsConstants,
        *,
        layer_index: int,
    ) -> "Qwen38TTNNGDNLaneRowsState":
        mesh_contract.validate_mesh(mesh_device)
        if constants.mesh_contract != mesh_contract or lane_constants.mesh_contract != mesh_contract:
            raise ValueError("GDN lane rows constants belong to a different physical mesh contract")
        if constants.rows != lane_constants.rows or constants.tile_rows != CHUNK_SIZE:
            raise ValueError(
                f"GDN lane rows need the {lane_constants.rows}-row one-tile constants, got rows {constants.rows} "
                f"on {constants.tile_rows} kernel rows"
            )
        lanes = lane_constants.lanes
        allocated: list[Any] = []

        def zero(local_shape: tuple[int, ...], dtype, shard_dim: int, label: str):
            tensor = _allocate_head_sharded_zero(
                mesh_device, mesh_contract, local_shape=local_shape, dtype=dtype, shard_dim=shard_dim, label=label
            )
            allocated.append(tensor)
            return tensor

        qk_shape = (lanes, CHUNK_SIZE, VALUE_HEADS_PER_DEVICE, HEAD_DIM)
        try:
            result = cls(
                layer_index=layer_index,
                lanes=lanes,
                constants=constants,
                lane_constants=lane_constants,
                history=zero((1, lanes, CHUNK_SIZE, QKV_WIDTH_PER_DEVICE), ttnn.bfloat16, 3, "GDN lane rows history"),
                qkv=zero((1, 1, CHUNK_SIZE, QKV_WIDTH_PER_DEVICE), ttnn.bfloat16, 3, "GDN lane rows qkv"),
                qkv_lanes=zero(
                    (1, 1, lanes * CHUNK_SIZE, QKV_WIDTH_PER_DEVICE), ttnn.bfloat16, 3, "GDN lane rows qkv lanes"
                ),
                q=zero(qk_shape, ttnn.bfloat16, 2, "GDN lane rows q"),
                k=zero(qk_shape, ttnn.bfloat16, 2, "GDN lane rows k"),
                v=zero((1, lanes, CHUNK_SIZE, VALUE_WIDTH_PER_DEVICE), ttnn.bfloat16, 3, "GDN lane rows v"),
                beta=zero((1, lanes, CHUNK_SIZE, VALUE_HEADS_PER_DEVICE), ttnn.float32, 3, "GDN lane rows beta"),
                g=zero((1, lanes, CHUNK_SIZE, VALUE_HEADS_PER_DEVICE), ttnn.float32, 3, "GDN lane rows log decay"),
                mesh_contract=mesh_contract,
            )
            result.validate()
            return result
        except BaseException:
            _deallocate(*allocated)
            raise

    def validate(self) -> None:
        owned = (self.history, self.qkv, self.qkv_lanes, self.q, self.k, self.v, self.beta, self.g)
        if len({_tensor_key(tensor) for tensor in owned}) != len(owned):
            raise RuntimeError("GDN lane rows state requires eight distinct backing tensors")
        lanes = self.lanes
        expected = {
            "history": ((1, lanes, CHUNK_SIZE, QKV_WIDTH_PER_DEVICE), ttnn.bfloat16, 3),
            "qkv": ((1, 1, CHUNK_SIZE, QKV_WIDTH_PER_DEVICE), ttnn.bfloat16, 3),
            "qkv_lanes": ((1, 1, lanes * CHUNK_SIZE, QKV_WIDTH_PER_DEVICE), ttnn.bfloat16, 3),
            "q": ((lanes, CHUNK_SIZE, VALUE_HEADS_PER_DEVICE, HEAD_DIM), ttnn.bfloat16, 2),
            "k": ((lanes, CHUNK_SIZE, VALUE_HEADS_PER_DEVICE, HEAD_DIM), ttnn.bfloat16, 2),
            "v": ((1, lanes, CHUNK_SIZE, VALUE_WIDTH_PER_DEVICE), ttnn.bfloat16, 3),
            "beta": ((1, lanes, CHUNK_SIZE, VALUE_HEADS_PER_DEVICE), ttnn.float32, 3),
            "g": ((1, lanes, CHUNK_SIZE, VALUE_HEADS_PER_DEVICE), ttnn.float32, 3),
        }
        for name, (shape, dtype, shard_dim) in expected.items():
            tensor = getattr(self, name)
            _require_shape(tensor, shape, label=f"GDN lane rows {name}")
            if tensor.dtype != dtype:
                raise RuntimeError(f"GDN lane rows {name} must be {dtype}, got {tensor.dtype}")
            self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.HEAD_SHARDED, shard_dim=shard_dim)

    def deallocate(self) -> None:
        if self.lane_alias:
            raise RuntimeError(
                "a GDN lane rows width view aliases the parent's buffers (a deallocate frees the parent); "
                "release the parent state"
            )
        _deallocate(self.history, self.qkv, self.qkv_lanes, self.q, self.k, self.v, self.beta, self.g)
        if self.scan_buffers is not None:
            self.scan_buffers.deallocate()
            self.scan_buffers = None
        if self.lane_buffers is not None:
            self.lane_buffers.deallocate()
            self.lane_buffers = None


@dataclass(frozen=True)
class Qwen38TTNNRowsSelectorsLanes:
    """Per-pass device selects of the lane commit, derived once from the per-lane accept counts and the active mask
    and shared by every layer's commit.

    ``c_u = (a_u + 1) * active_u`` rows commit per lane (0 = the KEEP row for an inactive or freshly seeded lane, which
    keeps its recurrent state bitwise through ``commit_col`` / ``keep_col``). ``onehot_bf16[c]`` (``c_u == c``) drives
    the PLE lane commit's select.
    """

    lanes: int
    rows: int
    committed_mask: Any
    history_select: Any
    commit_col: Any
    keep_col: Any
    onehot_bf16: tuple[Any, ...]
    # ``c_u`` itself, ``[1,B,1,1]`` FP32 TILE: the verify-rows fold's lane commit reads it on the device (the pick of
    # prefix slot ``u * R + c_u - 1``; ``c_u == 0`` keeps the lane's state).  None on selectors built without it.
    committed_counts: Any = None

    def validate(self, lanes: int, rows: int) -> None:
        if (self.lanes, self.rows) != (lanes, rows) or len(self.onehot_bf16) != rows + 1:
            raise ValueError(
                f"lane selectors were built for {self.lanes} x {self.rows}, the path runs {lanes} x {rows}"
            )
        if self.committed_counts is not None:
            _require_shape(self.committed_counts, (1, lanes, 1, 1), label="lane committed counts")
            if self.committed_counts.dtype != ttnn.float32:
                raise RuntimeError(f"lane committed counts must be FP32, got {self.committed_counts.dtype}")
        _require_shape(self.committed_mask, (1, lanes, CHUNK_SIZE, 1), label="lane committed rows mask")
        _require_shape(self.history_select, (1, lanes, CHUNK_SIZE, CONV_WINDOW_TILE_ROWS), label="lane history select")
        for name, tensor in (("commit_col", self.commit_col), ("keep_col", self.keep_col)):
            _require_shape(tensor, (lanes, 1, 1, 1), label=f"lane selector {name}")
            if tensor.dtype != ttnn.float32:
                raise RuntimeError(f"lane selector {name} must be FP32, got {tensor.dtype}")
        if self.committed_mask.dtype != ttnn.float32 or self.history_select.dtype != ttnn.bfloat16:
            raise RuntimeError(
                f"lane selector dtypes are {self.committed_mask.dtype} (mask) / {self.history_select.dtype} (select)"
            )
        for index, bf16 in enumerate(self.onehot_bf16):
            _require_shape(bf16, (lanes, 1, 1, 1), label=f"lane selector onehot_bf16[{index}]")
            if bf16.dtype != ttnn.bfloat16:
                raise RuntimeError(f"lane selector onehot_bf16[{index}] dtype is {bf16.dtype}")

    def deallocate(self) -> None:
        _deallocate(
            self.committed_mask,
            self.history_select,
            self.commit_col,
            self.keep_col,
            *self.onehot_bf16,
            self.committed_counts,
        )


def build_rows_selectors_lanes(
    accepted_lanes, active_lanes, constants: Qwen38TTNNGDNLaneRowsConstants
) -> Qwen38TTNNRowsSelectorsLanes:
    """Derive the lane commit selects from the per-lane accept counts and the active mask (both FP32 TILE
    ``[1,B,1,1]``, replicated): ``rows + 8`` tiny ops per pass, not per layer.  Comparisons on fp32 integers are
    exact; the history select is one row of the stack per lane (``onehot_row @ stack``, one nonzero term)."""

    lanes, rows = constants.lanes, constants.rows
    for name, tensor in (("accept counts", accepted_lanes), ("active mask", active_lanes)):
        _require_shape(tensor, (1, lanes, 1, 1), label=f"lane {name}")
        if tensor.dtype != ttnn.float32:
            raise RuntimeError(f"lane {name} must be FP32, got {tensor.dtype}")
    dram = ttnn.DRAM_MEMORY_CONFIG
    plus_one = ttnn.add(accepted_lanes, 1.0, memory_config=dram)
    committed = ttnn.multiply(plus_one, active_lanes, memory_config=dram)
    committed_mask = ttnn.lt(constants.arange, committed, memory_config=dram)
    onehot_row = ttnn.eq(constants.arange_row, committed, dtype=ttnn.bfloat16, memory_config=dram)
    _require_shape(onehot_row, (1, lanes, 1, CHUNK_SIZE), label="lane committed one-hot row")
    select_flat = ttnn.matmul(
        onehot_row,
        constants.history_select_stack,
        memory_config=dram,
        compute_kernel_config=constants.select_compute_config,
    )
    _require_shape(select_flat, (1, lanes, 1, CHUNK_SIZE * CONV_WINDOW_TILE_ROWS), label="lane history select row")
    history_select = ttnn.reshape(select_flat, (1, lanes, CHUNK_SIZE, CONV_WINDOW_TILE_ROWS))
    # [1, B, 1, 1] -> [B, 1, 1, 1]: the same B one-element tiles, a metadata view.
    committed_col = ttnn.experimental.view(committed, (lanes, 1, 1, 1))
    commit_col = ttnn.ge(committed_col, 1.0, memory_config=dram)
    keep_col = ttnn.rsub(commit_col, 1.0, memory_config=dram)
    onehot_bf16 = tuple(
        ttnn.eq(committed_col, float(count), dtype=ttnn.bfloat16, memory_config=dram) for count in range(rows + 1)
    )
    # ``committed`` (``committed_col`` is its view) stays: the fold's lane commit reads the counts on the device
    _deallocate(plus_one, onehot_row, select_flat)
    selectors = Qwen38TTNNRowsSelectorsLanes(
        lanes, rows, committed_mask, history_select, commit_col, keep_col, onehot_bf16, committed_counts=committed
    )
    selectors.validate(lanes, rows)
    return selectors


@dataclass(frozen=True)
class Qwen38TTNNGDNRowsResult:
    """``hidden_rows`` is ``rows_state.output`` (``[1,1,rows,640]``, persistent: read it before the next pass,
    never deallocate it) or, for ``forward_rows(full_tile=True)``, the whole ``[1,1,32,640]`` output tile in a new
    buffer the caller deallocates; ``final_state`` is the chunk kernel's state after all ``rows`` rows in a new FP32
    buffer (the committed state is untouched until ``commit_rows``); the caller owns and deallocates it -- or ``None``
    under the verify-rows fold (``gdn_rows_scan``, a default), whose state after all rows is the last of the prefix
    states the rows state owns (``commit_rows_full`` reads it from there)."""

    hidden_rows: Any
    final_state: Any
    state: Qwen38TTNNGDNState
    rows_state: Qwen38TTNNGDNRowsState


class Qwen38TTNNGDN:
    """One exact TP4 Qwen3.8 Gated DeltaNet layer."""

    # The prefill slab's dense linears (ttnn/prefill_dense); the decode linears never read it.
    prefill_dense: Qwen38TTNNPrefillDense | None = None

    def __init__(
        self,
        mesh_device,
        mesh_contract: Qwen38MeshContract,
        weights: Qwen38TTNNGDNWeights,
        *,
        collective_topology=None,
        prefill_dense: Qwen38TTNNPrefillDense | None = None,
    ) -> None:
        mesh_contract.validate_mesh(mesh_device)
        weights.validate(mesh_contract)
        self.prefill_dense = Qwen38TTNNPrefillDense.resolve(prefill_dense, mesh_device)
        workers = validate_decode_dram_workers(weights.decode_dram_workers_per_bank)
        validate_dram_sharded_weight(
            weights.qkvzab,
            mesh_device,
            HIDDEN_SIZE,
            PROJECTION_WIDTH_PER_DEVICE,
            num_workers_per_dram_bank=workers,
        )
        validate_dram_sharded_weight(
            weights.out,
            mesh_device,
            VALUE_WIDTH_PER_DEVICE,
            HIDDEN_SIZE,
            num_workers_per_dram_bank=workers,
        )
        self.mesh_device = mesh_device
        self.mesh_contract = mesh_contract
        self.weights = weights
        self.collective_topology = collective_topology or ttnn.Topology.Linear
        self.compute_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        # rms_norm in the rows chain: bf16 accumulation, the config gdn_pre_rows and gdn_post_rows reproduce bitwise.
        self.norm_compute_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=True,
            fp32_dest_acc_en=False,
            packer_l1_acc=False,
        )
        # The projection linears (qkvzab, out) run the fidelity of their weight format (decode_matmul: HiFi4 for bf16,
        # HiFi2 for bf8, LoFi for bf4); every other program keeps compute_config.
        self.projection_compute_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=getattr(ttnn.MathFidelity, dense_math_fidelity_name(weights.projection_dtype)),
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        self.in_proj_act_memory_config, self.in_proj_program_config = dram_sharded_matmul_configs(
            mesh_device, HIDDEN_SIZE, PROJECTION_WIDTH_PER_DEVICE, num_cores=8, num_workers_per_dram_bank=workers
        )
        self.out_proj_act_memory_config, self.out_proj_program_config = dram_sharded_matmul_configs(
            mesh_device,
            VALUE_WIDTH_PER_DEVICE,
            HIDDEN_SIZE,
            num_cores=64 // TP_SIZE,
            num_workers_per_dram_bank=workers,
        )
        # Recurrent step kernels: the qualified configuration of the shared FLA
        # decode step for K = V = 128 (HiFi2, FP32 accumulation).  Changing any
        # field moves a rounding point.
        head_tiles = HEAD_DIM // ttnn.TILE_SIZE
        self.recurrent_matmul_program_config = ttnn.MatmulMultiCoreReuseProgramConfig(
            compute_with_storage_grid_size=mesh_device.compute_with_storage_grid_size(),
            in0_block_w=head_tiles,
            out_subblock_h=1,
            out_subblock_w=2,
            per_core_M=1,
            per_core_N=head_tiles,
        )
        self.recurrent_read_compute_config = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self.recurrent_write_compute_config = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        # projection -> gated output: the fused kernel (gdn_step, a default), or the composed chain when it is off
        self._step = fused.resolve("gdn_step")
        # the rows body between the projection and the out-projection: the wrap's two programs around the public
        # recurrence where the rows state carries its buffers, the chain elsewhere (and under QWEN38_FUSED_OFF)
        self._rows_body_call = fused.resolve_admitted("gdn_rows_wrap")
        # the verify rows' fold (gdn_rows_scan, a default): one serial-recurrence program where the rows state carries
        # its prefix states, the wrap or the chain (through _rows_body_wrap) elsewhere
        self._rows_scan_call = fused.resolve_admitted("gdn_rows_scan")
        # The lane body runs the same program on its B rows (one item per (lane, value head), one state slot per
        # lane); with the kernel off it stays the lane chain, the class attribute.
        if fused.enabled("gdn_step"):
            self.forward_decode_lanes = functools.partial(type(self)._forward_decode_lanes_fused, self)
        # gather + input projection: one program with an in-kernel exchange (gdn_in, opt-in) or the chain; its per-mesh
        # buffers are allocated here, before any capture
        self._in_call = fused.resolve_admitted("gdn_in")
        if fused.enabled("gdn_in"):
            fused.gdn_in.resources(mesh_device)
        if fused.enabled("gdn_out"):
            fused.gdn_out.resources(mesh_device)
        if fused.enabled("gdn_core"):
            fused.gdn_core.prepare(mesh_device)  # False on a grid gdn_core does not fit: admits refuses too

    def allocate_state(self, *, slice_order: bool | None = None) -> Qwen38TTNNGDNState:
        """The batch-1 state; ``slice_order`` ``None`` follows ``slice_state_enabled``. A state whose recurrent tensor
        leaves the layer (lane import, pool blocks) takes ``False``: those readers expect the tile order."""

        return Qwen38TTNNGDNState.allocate(
            self.mesh_device,
            self.mesh_contract,
            layer_index=self.weights.layer_index,
            batch_size=1,
            slice_order=slice_state_enabled() if slice_order is None else slice_order,
        )

    def _gdn_step(self):
        """The projection -> gated-output step: the fused kernel when it serves (``gdn_step`` is a default;
        QWEN38_FUSED_OFF=gdn_step restores the chain) and the call's tensors meet its input contract, the composed
        chain otherwise; resolved once (fakes that skip ``__init__`` resolve here)."""

        step = self.__dict__.get("_step")
        if step is None:
            step = self._step = fused.resolve_admitted("gdn_step")
        return step

    def _gdn_in(self):
        """The gather + input projection: ``gdn_in``'s one program when it serves (opt-in, ``QWEN38_FUSED=gdn_in``) and
        the call meets its input contract, ``_all_gather_hidden`` + ``_project`` otherwise; resolved once (fakes that
        skip ``__init__`` resolve here)."""

        call = self.__dict__.get("_in_call")
        if call is None:
            call = self._in_call = fused.resolve_admitted("gdn_in")
        return call

    def decode_prefetch(self):
        """The in-proj weight prefetch the GR read in front of the next forward_decode carries (gdn_core), or None."""

        if not self._gdn_core():
            return None
        return fused.gdn_core.decode_prefetch(self, self.mesh_device)

    def verify_prefetch(self, rows_state):
        """The in-proj weight prefetch the GR read in front of the next forward_rows carries (gdn_in_rows on gdn_core's
        strips, QWEN38_GDN_IN_ROWS_PREFETCH=1), or None."""

        on = self.__dict__.get("_rows_in_on")
        if on is None:
            on = self._rows_in_on = fused.enabled(fused.gdn_in.ROWS_NAME)
        if (
            not on
            or fused.gdn_rows_scan.buffers_of(rows_state) is None
            or fused.gdn_rows_scan.is_lane_rows_state(rows_state)
        ):
            return None
        return fused.gdn_in.rows_prefetch(self, rows_state)

    def _gdn_core(self):
        """``gdn_core``'s registry entry when it is switched on (``QWEN38_FUSED=gdn_core``), else False; resolved once."""

        core = self.__dict__.get("_core_entry")
        if core is None:
            core = self._core_entry = fused.kernel("gdn_core") if fused.enabled("gdn_core") else False
        return core

    def _rows_body_wrap(self):
        """The rows body from the projection to the out-projection: ``gdn_pre_rows`` + the public recurrence +
        ``gdn_post_rows`` (ttnn/fused/gdn_rows_wrap) on a rows state that carries the wrap's buffers, the chain
        elsewhere; resolved once (fakes that skip ``__init__`` resolve here)."""

        body = self.__dict__.get("_rows_body_call")
        if body is None:
            body = self._rows_body_call = fused.resolve_admitted("gdn_rows_wrap")
        return body

    def _rows_body(self):
        """The rows body ``forward_rows`` dispatches to: on a rows state that carries the verify-rows fold's buffers
        (gdn_rows_scan, a default) the one-program serial recurrence (ttnn/fused/gdn_rows_scan), else
        ``_rows_body_wrap``; resolved once (fakes that skip ``__init__`` resolve here)."""

        body = self.__dict__.get("_rows_scan_call")
        if body is None:
            body = self._rows_scan_call = fused.resolve_admitted("gdn_rows_scan")
        return body

    def _validate_state(self, state: Qwen38TTNNGDNState) -> None:
        if state.layer_index != self.weights.layer_index:
            raise ValueError(f"GDN layer {self.weights.layer_index} received state owned by layer {state.layer_index}")
        if state.mesh_contract != self.mesh_contract:
            raise ValueError("GDN state belongs to a different physical mesh contract")
        state.validate()
        if state.batch_size != 1:
            raise ValueError(f"the 1-row GDN decode body admits a batch-1 state, got batch {state.batch_size}")

    def _all_gather_hidden(self, hidden_sharded):
        _require_shape(hidden_sharded, (1, 1, 1, HIDDEN_SIZE_PER_DEVICE), label="GDN decode input")
        self.mesh_contract.validate_tensor(hidden_sharded, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        # The gather writes the in-projection's eight-core activation layout;
        # the tensor stays allocated through the layer (20 KB per core).
        full_hidden = fused.resolve_admitted("row_gather")(
            hidden_sharded,
            cluster_axis=TP_AXIS,
            memory_config=self.in_proj_act_memory_config,
        )
        self.mesh_contract.validate_tensor(full_hidden, placement=TensorPlacement.REPLICATED)
        _require_shape(full_hidden, (1, 1, 1, HIDDEN_SIZE), label="GDN gathered hidden")
        return full_hidden

    def _project(self, full_hidden):
        """Project the gathered hidden row into one L1 row tile ``[1,1,1,4160]`` = q|k|v|z|a|b, a and b tile-aligned."""

        with fused_program.pinned_scope():  # the streamed matmul writes row 0 only: dead rows stay the pinned zeros
            projected_ws = fused_mm_stream.linear(
                full_hidden,
                self.weights.qkvzab,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.in_proj_program_config,
                compute_kernel_config=self.projection_compute_config,
            )
        if fused.registry.enabled("gdn_step"):  # x55 -0.10 ms
            projected = projected_ws  # gdn_step reads the matmul's L1 width shards by page id: no ShardedToInterleaved
        else:
            projected = ttnn.to_memory_config(projected_ws, ttnn.L1_MEMORY_CONFIG)
            _deallocate(projected_ws)
        self.mesh_contract.validate_tensor(projected, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
        _require_shape(projected, (1, 1, 1, PROJECTION_WIDTH_PER_DEVICE), label="GDN fused projection")
        return projected

    def _split_projection(self, projected, newest):
        """The q/k/v columns land in ``newest``, the ring slot for this token; z, a, b are returned."""

        # Every slice starts on a tile boundary, so each is one device op; the
        # newest-token slice writes the persistent slot (no staging copy).
        ttnn.slice(projected, (0, 0, 0, 0), (1, 1, 1, QKV_WIDTH_PER_DEVICE), output_tensor=newest)
        z = ttnn.slice(
            projected,
            (0, 0, 0, QKV_WIDTH_PER_DEVICE),
            (1, 1, 1, A_COLUMN),
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        a = ttnn.slice(
            projected,
            (0, 0, 0, A_COLUMN),
            (1, 1, 1, A_COLUMN + VALUE_HEADS_PER_DEVICE),
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        b = ttnn.slice(
            projected,
            (0, 0, 0, B_COLUMN),
            (1, 1, 1, B_COLUMN + VALUE_HEADS_PER_DEVICE),
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        _deallocate(projected)
        for name, tensor, expected in (
            ("z", z, (1, 1, 1, VALUE_WIDTH_PER_DEVICE)),
            ("a", a, (1, 1, 1, VALUE_HEADS_PER_DEVICE)),
            ("b", b, (1, 1, 1, VALUE_HEADS_PER_DEVICE)),
        ):
            self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
            _require_shape(tensor, expected, label=f"GDN projected {name}")
        return z, a, b

    def _causal_conv_decode(self, window):
        # ``window`` is oldest -> newest; tap i pairs with window[i].
        conv = ttnn.multiply(window[0], self.weights.conv_taps[0], memory_config=ttnn.L1_MEMORY_CONFIG)
        for index in range(1, CONV_KERNEL_SIZE):
            previous = conv
            conv = ttnn.mac(window[index], self.weights.conv_taps[index], previous)
            if _tensor_key(conv) != _tensor_key(previous):
                _deallocate(previous)
        conv = ttnn.silu(conv, memory_config=ttnn.L1_MEMORY_CONFIG)
        self.mesh_contract.validate_tensor(conv, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
        _require_shape(conv, (1, 1, 1, QKV_WIDTH_PER_DEVICE), label="GDN causal convolution")
        return conv

    def _make_recurrent_inputs(self, conv, a, b):
        q_slice = ttnn.slice(
            conv,
            (0, 0, 0, 0),
            (1, 1, 1, QK_WIDTH_PER_DEVICE),
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        k_slice = ttnn.slice(
            conv,
            (0, 0, 0, QK_WIDTH_PER_DEVICE),
            (1, 1, 1, 2 * QK_WIDTH_PER_DEVICE),
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        v_slice = ttnn.slice(
            conv,
            (0, 0, 0, 2 * QK_WIDTH_PER_DEVICE),
            (1, 1, 1, QKV_WIDTH_PER_DEVICE),
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        _deallocate(conv)

        # Heads go on dim 1 so every recurrent operand is already in matmul form [1,H,1,128]. k's tile padding is
        # zeroed because k^T's padding lanes enter the outer-product contraction (0 * finite = 0); q's and v's never do.
        q_heads = ttnn.reshape(q_slice, (1, QK_HEADS_PER_DEVICE, 1, HEAD_DIM))
        k_heads = ttnn.reshape(k_slice, (1, QK_HEADS_PER_DEVICE, 1, HEAD_DIM), pad_value=0.0)
        q = ttnn.repeat_interleave(q_heads, QK_REPEAT_FACTOR, dim=1, memory_config=ttnn.L1_MEMORY_CONFIG)
        k = ttnn.repeat_interleave(k_heads, QK_REPEAT_FACTOR, dim=1, memory_config=ttnn.L1_MEMORY_CONFIG)
        v = ttnn.reshape(v_slice, (1, VALUE_HEADS_PER_DEVICE, 1, HEAD_DIM))
        for tensor, reference in ((q, q_slice), (k, k_slice), (v, v_slice)):
            _retag_head_shard_after_reshape(tensor, reference=reference, shard_dim=1)
        _deallocate(q_slice, k_slice, v_slice, q_heads, k_heads)
        for name, tensor in (("query", q), ("key", k), ("value", v)):
            self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.HEAD_SHARDED, shard_dim=1)
            _require_shape(
                tensor,
                (1, VALUE_HEADS_PER_DEVICE, 1, HEAD_DIM),
                label=f"GDN recurrent {name}",
            )

        # beta takes the explicit FP32 sigmoid path straight into the FP32 recurrent step. Retain every producer until
        # the recurrent consumer is enqueued: reshape / topology metadata does not carry the buffer's lifetime.
        # [1,H,1,1] is the broadcast form the step consumes.
        b_fp32 = ttnn.typecast(b, ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG)
        beta_fp32 = ttnn.sigmoid(b_fp32, memory_config=ttnn.L1_MEMORY_CONFIG)
        beta = ttnn.reshape(beta_fp32, (1, VALUE_HEADS_PER_DEVICE, 1, 1), memory_config=ttnn.L1_MEMORY_CONFIG)
        _retag_head_shard_after_reshape(beta, reference=beta_fp32, shard_dim=1)
        beta_producers = (b, b_fp32, beta_fp32)

        a_fp32 = ttnn.typecast(a, ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG)
        _deallocate(a)
        softplus = softplus_gate(a_fp32, self.weights.dt_bias, memory_config=ttnn.L1_MEMORY_CONFIG)
        _deallocate(a_fp32)
        log_decay_raw = ttnn.multiply(
            self.weights.neg_exp_A,
            softplus,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        _deallocate(softplus)
        log_decay = ttnn.reshape(log_decay_raw, (1, VALUE_HEADS_PER_DEVICE, 1, 1), memory_config=ttnn.L1_MEMORY_CONFIG)
        _retag_head_shard_after_reshape(log_decay, reference=log_decay_raw, shard_dim=1)
        beta_producers = (*beta_producers, log_decay_raw)
        for name, tensor in (("beta", beta), ("log_decay", log_decay)):
            self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.HEAD_SHARDED, shard_dim=1)
            _require_shape(tensor, (1, VALUE_HEADS_PER_DEVICE, 1, 1), label=f"GDN recurrent {name}")
        if log_decay.dtype != ttnn.float32:
            raise RuntimeError(f"GDN log decay must be FP32, got {log_decay.dtype}")
        return q, k, v, beta, log_decay, beta_producers

    def _recurrent_decode(self, q, k, v, beta, log_decay, beta_producers, state: Qwen38TTNNGDNState):
        """One FP32 gated delta-rule step on [1,H,1,128] operands, written into ``state.recurrent``.

        q and k are l2-normalized in BF16 before the FP32 promotion (the pinned
        Qwen4Exp order); beta and the log decay arrive FP32 and are used as is.
        v is promoted by the subtract: BF16 -> FP32 widening is exact wherever
        it happens.
        """

        l1 = ttnn.L1_MEMORY_CONFIG
        q_normed = ttnn.rms_norm(q, epsilon=QK_L2_NORM_EPS / HEAD_DIM)
        q_unit = ttnn.multiply(q_normed, HEAD_DIM**-0.5, memory_config=l1)
        k_normed = ttnn.rms_norm(k, epsilon=QK_L2_NORM_EPS / HEAD_DIM)
        k_unit = ttnn.multiply(k_normed, HEAD_DIM**-0.5, memory_config=l1)
        _deallocate(q, k, q_normed, k_normed)
        q_fp32 = ttnn.typecast(q_unit, ttnn.float32, memory_config=l1)
        k_row = ttnn.typecast(k_unit, ttnn.float32, memory_config=l1)
        _deallocate(q_unit, k_unit)
        q_row = ttnn.multiply(q_fp32, HEAD_DIM**-0.5, memory_config=l1)
        _deallocate(q_fp32)

        # Decay the state straight from its DRAM home; exp(log_decay) is fused
        # into the multiply.
        decayed = ttnn.multiply(
            state.recurrent,
            log_decay,
            input_tensor_b_activations=[ttnn.UnaryOpType.EXP],
            memory_config=l1,
        )
        v_read = ttnn.matmul(
            k_row,
            decayed,
            memory_config=l1,
            program_config=self.recurrent_matmul_program_config,
            compute_kernel_config=self.recurrent_read_compute_config,
        )
        delta = ttnn.subtract(v, v_read, dtype=ttnn.float32, memory_config=l1)
        _deallocate(v, v_read)
        k_col = ttnn.transpose(k_row, 2, 3, memory_config=l1)
        _deallocate(k_row)
        outer = ttnn.matmul(
            k_col,
            delta,
            memory_config=l1,
            compute_kernel_config=self.recurrent_write_compute_config,
        )
        _deallocate(k_col, delta)
        update = ttnn.multiply(outer, beta, memory_config=l1)
        _deallocate(outer)
        # The state add lands in the persistent buffer: fixed address, no copy.
        new_recurrent = ttnn.add(decayed, update, output_tensor=state.recurrent)
        _deallocate(decayed, update, beta, log_decay, *beta_producers)
        if new_recurrent is not None and _tensor_key(new_recurrent) != _tensor_key(state.recurrent):
            raise RuntimeError("GDN recurrent update did not land in the persistent state")
        _require_shape(
            state.recurrent,
            (1, VALUE_HEADS_PER_DEVICE, HEAD_DIM, HEAD_DIM),
            label="GDN next recurrent state",
        )
        if state.recurrent.dtype != ttnn.float32:
            raise RuntimeError(f"GDN next recurrent state must be FP32, got {state.recurrent.dtype}")

        output = ttnn.matmul(
            q_row,
            state.recurrent,
            memory_config=l1,
            program_config=self.recurrent_matmul_program_config,
            compute_kernel_config=self.recurrent_read_compute_config,
        )
        _deallocate(q_row)
        _require_shape(output, (1, VALUE_HEADS_PER_DEVICE, 1, HEAD_DIM), label="GDN recurrent output")
        return output

    def _gate(self, recurrent_output, z):
        # The serial reference returns a BF16 per-token recurrent output while
        # retaining the carried state in FP32.  Match that boundary explicitly.
        # The per-head RMSNorm runs on the [1,H,1,128] step output directly.
        output_bf16 = (
            recurrent_output
            if recurrent_output.dtype == ttnn.bfloat16
            else ttnn.typecast(recurrent_output, ttnn.bfloat16, memory_config=ttnn.L1_MEMORY_CONFIG)
        )
        if output_bf16 is not recurrent_output:
            _deallocate(recurrent_output)
        normalized_heads = ttnn.rms_norm(
            output_bf16,
            weight=self.weights.norm,
            epsilon=RMS_NORM_EPS,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        _deallocate(output_bf16)
        normalized = ttnn.reshape(normalized_heads, (1, 1, 1, VALUE_WIDTH_PER_DEVICE))
        _retag_head_shard_after_reshape(normalized, reference=normalized_heads, shard_dim=3)
        _deallocate(normalized_heads)
        self.mesh_contract.validate_tensor(normalized, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
        _require_shape(normalized, (1, 1, 1, VALUE_WIDTH_PER_DEVICE), label="GDN normalized output")

        # Qwen3.8's sigmoid(z) output gate (Qwen3.6 uses silu).
        z_fp32 = ttnn.typecast(z, ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG)
        _deallocate(z)
        sigmoid_fp32 = ttnn.sigmoid(z_fp32, memory_config=ttnn.L1_MEMORY_CONFIG)
        _deallocate(z_fp32)
        sigmoid_bf16 = ttnn.typecast(sigmoid_fp32, ttnn.bfloat16, memory_config=ttnn.L1_MEMORY_CONFIG)
        _deallocate(sigmoid_fp32)
        # The gate product is written straight into the out-projection's
        # sixteen-core activation layout.
        gated = ttnn.multiply(normalized, sigmoid_bf16, memory_config=self.out_proj_act_memory_config)
        _deallocate(normalized, sigmoid_bf16)
        self.mesh_contract.validate_tensor(gated, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
        _require_shape(gated, (1, 1, 1, VALUE_WIDTH_PER_DEVICE), label="GDN sigmoid-gated output")
        return gated

    def _out_project(self, gated, full_hidden, *, release_reference: bool = True):
        fused_out = self.__dict__.get("_out_call")
        if fused_out is None:
            fused_out = self._out_call = fused.kernel("gdn_out") if fused.enabled("gdn_out") else False
        if fused_out and fused_out.admits(self, gated):
            # out-projection + in-kernel reduce-scatter as one program (gdn_out, opt-in)
            output = fused_out.fused(self, gated)
            _deallocate(gated)
        else:
            partial_ws = fused_mm_stream.linear(
                gated,
                self.weights.out,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.out_proj_program_config,
                compute_kernel_config=self.projection_compute_config,
            )
            _deallocate(gated)
            # The line reduce-scatter reads the sixteen-core partial in place.
            self.mesh_contract.mark_local_partial(
                partial_ws,
                replicated_reference=full_hidden,
                expected_shape=(1, 1, 1, HIDDEN_SIZE),
            )
            output = fused.row_reduce.row_reduce_or_reduce_scatter(
                partial_ws,
                cluster_axis=TP_AXIS,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            _deallocate(partial_ws)
        self.mesh_contract.mark_collective_shard(
            output,
            replicated_reference=full_hidden,
            shard_dim=3,
            expected_local_shape=(1, 1, 1, HIDDEN_SIZE_PER_DEVICE),
        )
        if release_reference:
            _deallocate(full_hidden)
        return output

    def forward_decode(self, hidden_sharded, state: Qwen38TTNNGDNState) -> Qwen38TTNNGDNResult:
        """Advance one true-global-B1 token and mutate ``state`` in place."""

        self._validate_state(state)
        state.use_slice_order()  # slice-order state: decode runs on the slice order
        _require_shape(hidden_sharded, (1, 1, 1, HIDDEN_SIZE_PER_DEVICE), label="GDN decode input")
        self.mesh_contract.validate_tensor(hidden_sharded, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        window = state.conv_window()
        core = self._gdn_core()
        fused_core = bool(core) and core.admits(self, hidden_sharded, window, state)
        if fused_core:
            # gather, projection, step, out-projection and reduce-scatter as one program (gdn_core, opt-in)
            output = core.fused(self, hidden_sharded, window, state)
        else:
            in_call = self._gdn_in()
            projected, reference, release_reference = in_call(self, hidden_sharded)
            step = self._gdn_step()
            gated = step(self, projected, window, state)
        state.advance_conv_window()
        if not fused_core:
            output = self._out_project(gated, reference, release_reference=release_reference)
        return Qwen38TTNNGDNResult(output, state)

    def forward_prefill(self, hidden_sharded, state: Qwen38TTNNGDNState) -> Qwen38TTNNGDNResult:
        """Exact device-only serial prefill over the ordinary decode transition.

        ``hidden_sharded`` is local ``[1,1,T,640]`` with the decode's hidden-sharded topology; no host inference and no
        dense or CPU fallback.
        """

        self._validate_state(state)
        shape = _shape(hidden_sharded)
        if len(shape) != 4 or shape[:2] != (1, 1) or shape[3] != HIDDEN_SIZE_PER_DEVICE or shape[2] <= 0:
            raise ValueError(f"GDN prefill input must have local shape [1,1,T,640], got {shape}")
        self.mesh_contract.validate_tensor(hidden_sharded, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)

        outputs = []
        for position in range(shape[2]):
            token = ttnn.slice(
                hidden_sharded,
                (0, 0, position, 0),
                (1, 1, position + 1, HIDDEN_SIZE_PER_DEVICE),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            result = self.forward_decode(token, state)
            _deallocate(token)
            outputs.append(result.hidden_sharded)
        if len(outputs) == 1:
            output = outputs[0]
        else:
            output = ttnn.concat(outputs, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(*outputs)
        self.mesh_contract.validate_tensor(output, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        _require_shape(output, (1, 1, shape[2], HIDDEN_SIZE_PER_DEVICE), label="GDN prefill output")
        return Qwen38TTNNGDNResult(output, state)

    # ------------------------------------------------------------------ lanes path (batched decode)
    # ``forward_decode_lanes`` is ``forward_decode`` on B lanes (row u = lane u): the recurrent operands are
    # ``[B,12,1,128]`` against the ``[B,12,128,128]`` state and the ring slots share one phase (the residue rule).
    # Every op is per row, per (lane, head) tile or batched with the 1-row program config, so lane u is the 1-row
    # path on user u's stream.

    def allocate_lane_state(self, lanes: int) -> Qwen38TTNNGDNState:
        return Qwen38TTNNGDNState.allocate(
            self.mesh_device, self.mesh_contract, layer_index=self.weights.layer_index, batch_size=lanes
        )

    def lane_state_view(self, state: Qwen38TTNNGDNState, lanes: int, alias) -> Qwen38TTNNGDNState:
        """The first ``lanes`` lanes of an MTP lane state as lane-prefix aliases of the same buffers (the recurrent
        state, the four ring slots and the two zero sources; the MTP lane rows path reads and writes only the
        recurrent state).  ``alias(tensor, *, lane_dim, per_lane=1)`` is ``mtp_lanes.lane_prefix_view`` with the widths
        bound.  The view refuses every lifecycle op (:meth:`Qwen38TTNNGDNState._refuse_view`)."""

        self._validate_lane_state(state)
        if state.is_view or state.lane_alias or state.fixed_phase:
            raise ValueError(
                "an MTP lane width view takes the ring-phase parent state, not a view or a fixed-phase one"
            )
        if isinstance(lanes, bool) or type(lanes) is not int or not 1 <= lanes < state.batch_size:
            raise ValueError(f"an MTP lane width view takes 1 <= lanes < {state.batch_size}, got {lanes!r}")
        view = replace(
            state,
            batch_size=lanes,
            recurrent=alias(state.recurrent, lane_dim=0),
            conv=tuple(alias(slot, lane_dim=2) for slot in state.conv),
            zero_recurrent=alias(state.zero_recurrent, lane_dim=0),
            zero_conv=alias(state.zero_conv, lane_dim=2),
            lane_alias=True,
        )
        view.validate()
        return view

    def _validate_lane_state(self, state: Qwen38TTNNGDNState) -> int:
        if state.layer_index != self.weights.layer_index:
            raise ValueError(f"GDN layer {self.weights.layer_index} received state owned by layer {state.layer_index}")
        if state.mesh_contract != self.mesh_contract:
            raise ValueError("GDN state belongs to a different physical mesh contract")
        state.validate()
        return state.batch_size

    def _all_gather_hidden_lanes(self, hidden_lanes, lanes: int):
        _require_shape(hidden_lanes, (1, 1, lanes, HIDDEN_SIZE_PER_DEVICE), label="GDN lanes input")
        self.mesh_contract.validate_tensor(hidden_lanes, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        full_hidden = fused.resolve_admitted("row_gather")(
            hidden_lanes,
            cluster_axis=TP_AXIS,
            memory_config=self.in_proj_act_memory_config,
        )
        self.mesh_contract.validate_tensor(full_hidden, placement=TensorPlacement.REPLICATED)
        _require_shape(full_hidden, (1, 1, lanes, HIDDEN_SIZE), label="GDN lanes gathered hidden")
        return full_hidden

    def _project_lanes_unsplit(self, full_hidden, lanes: int):
        """``_project`` on B rows: the ``[1,1,B,4160]`` L1 row tile, row u = lane u's q|k|v|z|a|b, before the ring-slot
        write and the z/a/b split (the fused ``gdn_step`` program takes this tile whole and does both itself)."""

        projected_ws = ttnn.linear(
            full_hidden,
            self.weights.qkvzab,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=self.in_proj_program_config,
            compute_kernel_config=self.projection_compute_config,
        )
        projected = ttnn.to_memory_config(projected_ws, ttnn.L1_MEMORY_CONFIG)
        _deallocate(projected_ws)
        self.mesh_contract.validate_tensor(projected, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
        _require_shape(projected, (1, 1, lanes, PROJECTION_WIDTH_PER_DEVICE), label="GDN lanes fused projection")
        return projected

    def _project_lanes(self, full_hidden, newest, lanes: int):
        """``_project`` on B rows; row u's q/k/v columns land in row u of ``newest``, the ring slot of this step."""

        projected = self._project_lanes_unsplit(full_hidden, lanes)
        landed = ttnn.slice(projected, (0, 0, 0, 0), (1, 1, lanes, QKV_WIDTH_PER_DEVICE), output_tensor=newest)
        _require_landed(landed, newest, label="GDN lanes ring slot write")
        pieces = {}
        for name, (start, end) in (
            ("z", (QKV_WIDTH_PER_DEVICE, A_COLUMN)),
            ("a", (A_COLUMN, A_COLUMN + VALUE_HEADS_PER_DEVICE)),
            ("b", (B_COLUMN, B_COLUMN + VALUE_HEADS_PER_DEVICE)),
        ):
            piece = ttnn.slice(projected, (0, 0, 0, start), (1, 1, lanes, end), memory_config=ttnn.L1_MEMORY_CONFIG)
            self.mesh_contract.validate_tensor(piece, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
            _require_shape(piece, (1, 1, lanes, end - start), label=f"GDN lanes projected {name}")
            pieces[name] = piece
        _deallocate(projected)
        return pieces["z"], pieces["a"], pieces["b"]

    def _causal_conv_lanes(self, window, lanes: int):
        # ``_causal_conv_decode`` row for row: the [1,1,1,2560] taps broadcast over the lane rows.
        conv = ttnn.multiply(window[0], self.weights.conv_taps[0], memory_config=ttnn.L1_MEMORY_CONFIG)
        for index in range(1, CONV_KERNEL_SIZE):
            previous = conv
            conv = ttnn.mac(window[index], self.weights.conv_taps[index], previous)
            if _tensor_key(conv) != _tensor_key(previous):
                _deallocate(previous)
        conv = ttnn.silu(conv, memory_config=ttnn.L1_MEMORY_CONFIG)
        self.mesh_contract.validate_tensor(conv, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
        _require_shape(conv, (1, 1, lanes, QKV_WIDTH_PER_DEVICE), label="GDN lanes causal convolution")
        return conv

    def _make_recurrent_inputs_lanes(self, conv, a, b, lanes: int):
        """``_make_recurrent_inputs`` on B rows: row u's heads become batch index u of the ``[B,H,1,128]`` operands
        (the same head split per row, so lane u's tiles hold what the 1-row path's would)."""

        l1 = ttnn.L1_MEMORY_CONFIG
        q_slice = ttnn.slice(conv, (0, 0, 0, 0), (1, 1, lanes, QK_WIDTH_PER_DEVICE), memory_config=l1)
        k_slice = ttnn.slice(
            conv, (0, 0, 0, QK_WIDTH_PER_DEVICE), (1, 1, lanes, 2 * QK_WIDTH_PER_DEVICE), memory_config=l1
        )
        v_slice = ttnn.slice(
            conv, (0, 0, 0, 2 * QK_WIDTH_PER_DEVICE), (1, 1, lanes, QKV_WIDTH_PER_DEVICE), memory_config=l1
        )
        _deallocate(conv)
        q_heads = ttnn.reshape(q_slice, (lanes, QK_HEADS_PER_DEVICE, 1, HEAD_DIM))
        k_heads = ttnn.reshape(k_slice, (lanes, QK_HEADS_PER_DEVICE, 1, HEAD_DIM), pad_value=0.0)
        q = ttnn.repeat_interleave(q_heads, QK_REPEAT_FACTOR, dim=1, memory_config=l1)
        k = ttnn.repeat_interleave(k_heads, QK_REPEAT_FACTOR, dim=1, memory_config=l1)
        v = ttnn.reshape(v_slice, (lanes, VALUE_HEADS_PER_DEVICE, 1, HEAD_DIM))
        for tensor, reference in ((q, q_slice), (k, k_slice), (v, v_slice)):
            _retag_head_shard_after_reshape(tensor, reference=reference, shard_dim=1)
        _deallocate(q_slice, k_slice, v_slice, q_heads, k_heads)
        for name, tensor in (("query", q), ("key", k), ("value", v)):
            self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.HEAD_SHARDED, shard_dim=1)
            _require_shape(tensor, (lanes, VALUE_HEADS_PER_DEVICE, 1, HEAD_DIM), label=f"GDN lanes recurrent {name}")

        b_fp32 = ttnn.typecast(b, ttnn.float32, memory_config=l1)
        beta_fp32 = ttnn.sigmoid(b_fp32, memory_config=l1)
        beta = ttnn.reshape(beta_fp32, (lanes, VALUE_HEADS_PER_DEVICE, 1, 1), memory_config=l1)
        _retag_head_shard_after_reshape(beta, reference=beta_fp32, shard_dim=1)
        beta_producers = (b, b_fp32, beta_fp32)

        a_fp32 = ttnn.typecast(a, ttnn.float32, memory_config=l1)
        _deallocate(a)
        softplus = softplus_gate(a_fp32, self.weights.dt_bias, memory_config=l1)
        _deallocate(a_fp32)
        log_decay_raw = ttnn.multiply(self.weights.neg_exp_A, softplus, memory_config=l1)
        _deallocate(softplus)
        log_decay = ttnn.reshape(log_decay_raw, (lanes, VALUE_HEADS_PER_DEVICE, 1, 1), memory_config=l1)
        _retag_head_shard_after_reshape(log_decay, reference=log_decay_raw, shard_dim=1)
        beta_producers = (*beta_producers, log_decay_raw)
        for name, tensor in (("beta", beta), ("log_decay", log_decay)):
            self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.HEAD_SHARDED, shard_dim=1)
            _require_shape(tensor, (lanes, VALUE_HEADS_PER_DEVICE, 1, 1), label=f"GDN lanes recurrent {name}")
        if log_decay.dtype != ttnn.float32:
            raise RuntimeError(f"GDN lanes log decay must be FP32, got {log_decay.dtype}")
        return q, k, v, beta, log_decay, beta_producers

    def _recurrent_decode_lanes(self, q, k, v, beta, log_decay, beta_producers, state: Qwen38TTNNGDNState, lanes: int):
        """``_recurrent_decode`` with (lane, head) as the batch: the same FP32 step per (u, h) tile into
        ``state.recurrent[u]``; the matmuls keep the 1-row program config (one output tile per core)."""

        if state.is_view:
            raise ValueError("the composed GDN lane step does not take a bucket view")
        l1 = ttnn.L1_MEMORY_CONFIG
        q_normed = ttnn.rms_norm(q, epsilon=QK_L2_NORM_EPS / HEAD_DIM)
        q_unit = ttnn.multiply(q_normed, HEAD_DIM**-0.5, memory_config=l1)
        k_normed = ttnn.rms_norm(k, epsilon=QK_L2_NORM_EPS / HEAD_DIM)
        k_unit = ttnn.multiply(k_normed, HEAD_DIM**-0.5, memory_config=l1)
        _deallocate(q, k, q_normed, k_normed)
        q_fp32 = ttnn.typecast(q_unit, ttnn.float32, memory_config=l1)
        k_row = ttnn.typecast(k_unit, ttnn.float32, memory_config=l1)
        _deallocate(q_unit, k_unit)
        q_row = ttnn.multiply(q_fp32, HEAD_DIM**-0.5, memory_config=l1)
        _deallocate(q_fp32)

        decayed = ttnn.multiply(
            state.recurrent,
            log_decay,
            input_tensor_b_activations=[ttnn.UnaryOpType.EXP],
            memory_config=l1,
        )
        v_read = ttnn.matmul(
            k_row,
            decayed,
            memory_config=l1,
            program_config=self.recurrent_matmul_program_config,
            compute_kernel_config=self.recurrent_read_compute_config,
        )
        delta = ttnn.subtract(v, v_read, dtype=ttnn.float32, memory_config=l1)
        _deallocate(v, v_read)
        k_col = ttnn.transpose(k_row, 2, 3, memory_config=l1)
        _deallocate(k_row)
        outer = ttnn.matmul(
            k_col,
            delta,
            memory_config=l1,
            compute_kernel_config=self.recurrent_write_compute_config,
        )
        _deallocate(k_col, delta)
        update = ttnn.multiply(outer, beta, memory_config=l1)
        _deallocate(outer)
        new_recurrent = ttnn.add(decayed, update, output_tensor=state.recurrent)
        _deallocate(decayed, update, beta, log_decay, *beta_producers)
        _require_landed(new_recurrent, state.recurrent, label="GDN lanes recurrent update")
        _require_shape(
            state.recurrent, (lanes, VALUE_HEADS_PER_DEVICE, HEAD_DIM, HEAD_DIM), label="GDN lanes next recurrent state"
        )
        if state.recurrent.dtype != ttnn.float32:
            raise RuntimeError(f"GDN lanes next recurrent state must be FP32, got {state.recurrent.dtype}")

        output = ttnn.matmul(
            q_row,
            state.recurrent,
            memory_config=l1,
            program_config=self.recurrent_matmul_program_config,
            compute_kernel_config=self.recurrent_read_compute_config,
        )
        _deallocate(q_row)
        _require_shape(output, (lanes, VALUE_HEADS_PER_DEVICE, 1, HEAD_DIM), label="GDN lanes recurrent output")
        return output

    def _gate_and_project_lanes(self, recurrent_output, z, full_hidden, lanes: int):
        """``_gate_and_project`` on B rows: lane u's heads fold back to row u of the ``[1,1,B,1536]`` gate input."""

        l1 = ttnn.L1_MEMORY_CONFIG
        output_bf16 = (
            recurrent_output
            if recurrent_output.dtype == ttnn.bfloat16
            else ttnn.typecast(recurrent_output, ttnn.bfloat16, memory_config=l1)
        )
        if output_bf16 is not recurrent_output:
            _deallocate(recurrent_output)
        normalized_heads = ttnn.rms_norm(output_bf16, weight=self.weights.norm, epsilon=RMS_NORM_EPS, memory_config=l1)
        _deallocate(output_bf16)
        normalized = ttnn.reshape(normalized_heads, (1, 1, lanes, VALUE_WIDTH_PER_DEVICE))
        _retag_head_shard_after_reshape(normalized, reference=normalized_heads, shard_dim=3)
        _deallocate(normalized_heads)
        self.mesh_contract.validate_tensor(normalized, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
        _require_shape(normalized, (1, 1, lanes, VALUE_WIDTH_PER_DEVICE), label="GDN lanes normalized output")

        z_fp32 = ttnn.typecast(z, ttnn.float32, memory_config=l1)
        _deallocate(z)
        sigmoid_fp32 = ttnn.sigmoid(z_fp32, memory_config=l1)
        _deallocate(z_fp32)
        sigmoid_bf16 = ttnn.typecast(sigmoid_fp32, ttnn.bfloat16, memory_config=l1)
        _deallocate(sigmoid_fp32)
        gated = ttnn.multiply(normalized, sigmoid_bf16, memory_config=self.out_proj_act_memory_config)
        _deallocate(normalized, sigmoid_bf16)
        self.mesh_contract.validate_tensor(gated, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
        _require_shape(gated, (1, 1, lanes, VALUE_WIDTH_PER_DEVICE), label="GDN lanes sigmoid-gated output")
        return self._out_project_lanes(gated, full_hidden, lanes)

    def _out_project_lanes(self, gated, full_hidden, lanes: int):
        """``_out_project`` on B rows: the out linear on the gated ``[1,1,B,1536]`` rows and the line reduce-scatter
        into the ``[1,1,B,640]`` hidden-sharded rows; frees ``gated``, the partial and ``full_hidden``."""

        partial_ws = ttnn.linear(
            gated,
            self.weights.out,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=self.out_proj_program_config,
            compute_kernel_config=self.projection_compute_config,
        )
        _deallocate(gated)
        self.mesh_contract.mark_local_partial(
            partial_ws, replicated_reference=full_hidden, expected_shape=(1, 1, lanes, HIDDEN_SIZE)
        )
        output = fused.row_reduce.row_reduce_or_reduce_scatter(
            partial_ws,
            cluster_axis=TP_AXIS,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _deallocate(partial_ws)
        self.mesh_contract.mark_collective_shard(
            output,
            replicated_reference=full_hidden,
            shard_dim=3,
            expected_local_shape=(1, 1, lanes, HIDDEN_SIZE_PER_DEVICE),
        )
        _deallocate(full_hidden)
        return output

    def forward_decode_lanes(self, hidden_lanes, state: Qwen38TTNNGDNState) -> Qwen38TTNNGDNResult:
        """Advance one token per lane (``hidden_lanes`` ``[1,1,B,640]``, row u = lane u) and mutate ``state`` in
        place; the ring phase advances once for every lane.  Returns the ``[1,1,B,640]`` hidden-sharded rows."""

        lanes = self._validate_lane_state(state)
        if state.is_view:
            raise ValueError("the composed GDN lane step does not take a bucket view")
        full_hidden = self._all_gather_hidden_lanes(hidden_lanes, lanes)
        window = state.conv_window()
        z, a, b = self._project_lanes(full_hidden, window[-1], lanes)
        state.advance_conv_window()
        conv = self._causal_conv_lanes(window, lanes)
        state.shift_conv_window()
        q, k, v, beta, log_decay, beta_producers = self._make_recurrent_inputs_lanes(conv, a, b, lanes)
        recurrent_output = self._recurrent_decode_lanes(q, k, v, beta, log_decay, beta_producers, state, lanes)
        output = self._gate_and_project_lanes(recurrent_output, z, full_hidden, lanes)
        return Qwen38TTNNGDNResult(output, state)

    def _forward_decode_lanes_fused(self, hidden_lanes, state: Qwen38TTNNGDNState) -> Qwen38TTNNGDNResult:
        """:meth:`forward_decode_lanes` with the fused ``gdn_step`` program on the B rows in place of the lane chain
        (one core per (lane, value head) item); bound at construction when ``QWEN38_FUSED`` names gdn_step. The ring
        order is the chain's: the window is read before the step and the phase advances once after."""

        lanes = self._validate_lane_state(state)
        full_hidden = self._all_gather_hidden_lanes(hidden_lanes, lanes)
        window = state.conv_window()
        projected = self._project_lanes_unsplit(full_hidden, lanes)
        gated = fused.gdn_step.gdn_step(self, projected, window, state)
        state.advance_conv_window()
        state.shift_conv_window()
        output = self._out_project_lanes(gated, full_hidden, lanes)
        return Qwen38TTNNGDNResult(output, state)

    # ------------------------------------------------------------------ rows path (MTP v2 verify)
    # ``forward_rows`` runs R consecutive positions in one pass: ``forward_decode``'s ops on CHUNK_SIZE-row tiles and
    # the recurrence over one full chunk, rows past R zeroed (an identity update). It never writes the committed state;
    # ``commit_rows`` takes the state after the committed prefix (the verify-rows fold's prefix state by default, else a
    # masked rerun) and advances the FIR history by accepted + 1 rows. One program set per R, no per-pass host ints.

    def allocate_rows_constants(self, rows: int) -> Qwen38TTNNGDNRowsConstants:
        return Qwen38TTNNGDNRowsConstants.allocate(self.mesh_device, self.mesh_contract, rows=rows)

    def allocate_rows_state(
        self, constants: Qwen38TTNNGDNRowsConstants, *, history=None, body: Qwen38TTNNGDNRowsState | None = None
    ) -> Qwen38TTNNGDNRowsState:
        rows_state = Qwen38TTNNGDNRowsState.allocate(
            self.mesh_device,
            self.mesh_contract,
            constants,
            layer_index=self.weights.layer_index,
            history=history,
            body=body,
        )
        # Whether this state runs the verify-rows wrap is decided here, before the warm pass: its buffers are the
        # admission, so the warm rounds, the capture and the commit that reads them cannot disagree.
        # The fold first (its prefix states are the admission); the wrap only where the fold did not attach.
        if fused.gdn_rows_scan.attach(self, rows_state) is None:
            fused.gdn_rows_wrap.attach(self, rows_state)
        elif not fused.gdn_rows_scan.is_lane_rows_state(rows_state):
            fused.gdn_in.attach_rows(self, rows_state)  # the gather + projection program in front of the fold
        return rows_state

    def _validate_rows_state(self, rows_state: Qwen38TTNNGDNRowsState) -> int:
        if rows_state.layer_index != self.weights.layer_index:
            raise ValueError(
                f"GDN layer {self.weights.layer_index} received rows state owned by layer {rows_state.layer_index}"
            )
        if rows_state.mesh_contract != self.mesh_contract:
            raise ValueError("GDN rows state belongs to a different physical mesh contract")
        rows_state.validate()
        return rows_state.constants.rows

    def sync_rows_history_from_state(self, state: Qwen38TTNNGDNState, rows_state: Qwen38TTNNGDNRowsState) -> None:
        """Eager mode switch (1-row -> rows): copy the ring's three history slots into ``history``."""

        self._validate_state(state)
        self._validate_rows_state(rows_state)
        window = state.conv_window()
        combined = ttnn.concat(list(window[:CONV_HISTORY_ROWS]), dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        # Zero rows 3..31 of the tile: ``ttnn.pad`` inside the input's own tile returns a view of
        # ``combined`` on this runtime, so only ``combined`` is deallocated.
        padded = ttnn.pad(
            combined,
            [(0, 0), (0, 0), (0, CHUNK_SIZE - CONV_HISTORY_ROWS), (0, 0)],
            0.0,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _require_shape(padded, (1, 1, CHUNK_SIZE, QKV_WIDTH_PER_DEVICE), label="GDN rows history tile")
        _copy_inplace(padded, rows_state.history, label="GDN rows history load")
        _deallocate(combined)

    def sync_state_from_rows_history(self, rows_state: Qwen38TTNNGDNRowsState, state: Qwen38TTNNGDNState) -> None:
        """Eager mode switch (rows -> 1-row): the ring's three history slots take ``history``; the phase is kept."""

        self._validate_state(state)
        self._validate_rows_state(rows_state)
        window = state.conv_window()
        for index in range(CONV_HISTORY_ROWS):
            row = ttnn.slice(
                rows_state.history,
                (0, 0, index, 0),
                (1, 1, index + 1, QKV_WIDTH_PER_DEVICE),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            _copy_inplace(row, window[index], label=f"GDN rows history store {index}")
            _deallocate(row)

    def _all_gather_rows(self, hidden_rows, rows: int):
        """The caller hands either the ``rows`` rows ``[1,1,rows,640]`` or a full 32-row tile ``[1,1,32,640]``
        whose rows past ``rows`` are already zero (a persistent input tile written in place): the second form
        skips the pad."""

        tile_rows = rows_tile_count(rows)
        if _shape(hidden_rows) != (1, 1, tile_rows, HIDDEN_SIZE_PER_DEVICE):
            _require_shape(hidden_rows, (1, 1, rows, HIDDEN_SIZE_PER_DEVICE), label="GDN rows input")
        self.mesh_contract.validate_tensor(hidden_rows, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        # Zero rows up to one tile on device (the projection of a zero row is exactly zero). ``ttnn.pad`` inside the
        # input's own tile returns a view of the input, so it is never deallocated here.
        if _shape(hidden_rows)[2] < tile_rows:
            padded = ttnn.pad(
                hidden_rows,
                [(0, 0), (0, 0), (0, CHUNK_SIZE - rows), (0, 0)],
                0.0,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            _retag_head_shard_after_reshape(padded, reference=hidden_rows, shard_dim=3)
        else:
            padded = hidden_rows
        _require_shape(padded, (1, 1, tile_rows, HIDDEN_SIZE_PER_DEVICE), label="GDN rows padded input")
        # One tile lands in the in-proj activation shard; the long chunk's four tiles are gathered
        # interleaved and moved into that shard one tile at a time by the projection.
        gather_memory = (
            self.in_proj_act_memory_config
            if tile_rows == CHUNK_SIZE
            else slab_l1_memory_config(tile_rows)
            if is_slab_rows(tile_rows)
            else ttnn.DRAM_MEMORY_CONFIG
        )
        if tile_rows == CHUNK_SIZE and 2 < rows < CHUNK_SIZE:
            # the verify rows (3..8 live rows of the zero-padded tile): the fused row gather moves only the live rows and
            # writes zeros into the rest of every gathered tile page; the stock gather otherwise (outside its contract)
            full_hidden = fused.resolve_admitted("row_gather")(
                padded, cluster_axis=TP_AXIS, memory_config=gather_memory, live_rows=rows
            )
        else:
            full_hidden = ttnn.all_gather(padded, dim=3, cluster_axis=TP_AXIS, memory_config=gather_memory)
        self.mesh_contract.validate_tensor(full_hidden, placement=TensorPlacement.REPLICATED)
        _require_shape(full_hidden, (1, 1, tile_rows, HIDDEN_SIZE), label="GDN rows gathered hidden")
        return full_hidden

    def _project_rows_linear(self, full_hidden, rows_state: Qwen38TTNNGDNRowsState):
        """The rows projection itself, with the mesh tags and the shape the rows path checks.

        The DRAM-sharded matmul admits one row tile per call: at 128 rows each row tile runs the same program and the
        four projections are concatenated, so row j is bitwise. Returns the ``[1, 1, T, 4160]`` projection; the caller
        owns it.
        """

        tile_rows = rows_state.constants.tile_rows
        if tile_rows == CHUNK_SIZE:
            projected_ws = ttnn.linear(
                full_hidden,
                self.weights.qkvzab,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.in_proj_program_config,
                compute_kernel_config=self.projection_compute_config,
            )
            projected = ttnn.to_memory_config(projected_ws, ttnn.L1_MEMORY_CONFIG)
            _deallocate(projected_ws)
        elif is_slab_rows(tile_rows):
            # one 2D-multicast matmul over every row on an interleaved copy of the weight
            projected = self.prefill_dense.linear(
                full_hidden,
                self.weights.qkvzab,
                self.prefill_dense.program_config(tile_rows, HIDDEN_SIZE, PROJECTION_WIDTH_PER_DEVICE),
                compute_kernel_config=self.projection_compute_config,
            )
        else:
            projected_tiles = []
            for tile in dram_sharded_row_tiles(full_hidden, self.in_proj_act_memory_config):
                projected_ws = ttnn.linear(
                    tile,
                    self.weights.qkvzab,
                    memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                    program_config=self.in_proj_program_config,
                    compute_kernel_config=self.projection_compute_config,
                )
                projected_tiles.append(ttnn.to_memory_config(projected_ws, ttnn.DRAM_MEMORY_CONFIG))
                _deallocate(tile, projected_ws)
            projected = ttnn.concat(projected_tiles, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(*projected_tiles)
        _retag_head_shard_after_reshape(projected, reference=rows_state.qkv, shard_dim=3)
        self.mesh_contract.validate_tensor(projected, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
        _require_shape(projected, (1, 1, tile_rows, PROJECTION_WIDTH_PER_DEVICE), label="GDN rows projection")
        return projected

    def _land_rows_qkv(self, projected, rows_state: Qwen38TTNNGDNRowsState) -> None:
        """The projection's q|k|v columns into the persistent ``qkv`` tile: the FIR window and the commit's history
        advance read it, so both rows bodies land it."""

        tile_rows = rows_state.constants.tile_rows
        landed = ttnn.slice(
            projected, (0, 0, 0, 0), (1, 1, tile_rows, QKV_WIDTH_PER_DEVICE), output_tensor=rows_state.qkv
        )
        _require_landed(landed, rows_state.qkv, label="GDN rows qkv slice")

    def _project_rows(self, full_hidden, rows_state: Qwen38TTNNGDNRowsState):
        """The chain's rows projection: the linear, the q|k|v landing into the persistent ``qkv``, and the z / a / b
        column slices the conv, the gates and the epilogue take."""

        tile_rows = rows_state.constants.tile_rows
        projected = self._project_rows_linear(full_hidden, rows_state)
        self._land_rows_qkv(projected, rows_state)
        columns = {
            "z": (QKV_WIDTH_PER_DEVICE, A_COLUMN),
            "a": (A_COLUMN, A_COLUMN + VALUE_HEADS_PER_DEVICE),
            "b": (B_COLUMN, B_COLUMN + VALUE_HEADS_PER_DEVICE),
        }
        pieces = {}
        for name, (start, end) in columns.items():
            piece = ttnn.slice(projected, (0, 0, 0, start), (1, 1, tile_rows, end), memory_config=ttnn.L1_MEMORY_CONFIG)
            self.mesh_contract.validate_tensor(piece, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
            _require_shape(piece, (1, 1, tile_rows, end - start), label=f"GDN rows projected {name}")
            pieces[name] = piece
        _deallocate(projected)
        return pieces["z"], pieces["a"], pieces["b"]

    def _conv_window_rows(self, rows_state: Qwen38TTNNGDNRowsState):
        """``[history tile | qkv tiles]``: whole tiles on dim 2 (no row padding, so a plain tile concat).

        Logical window row m (history rows 0..2, then the new rows) is buffer row ``_window_buffer_row(m)``;
        the FIR taps and the next history are read out of it with the constant 0/1 selection matmuls.
        """

        window = ttnn.concat([rows_state.history, rows_state.qkv], dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _retag_head_shard_after_reshape(window, reference=rows_state.qkv, shard_dim=3)
        _require_shape(
            window, (1, 1, rows_state.constants.window_rows, QKV_WIDTH_PER_DEVICE), label="GDN rows conv window"
        )
        return window

    def _select_rows(self, select, window, *, memory_config, label: str, output_tensor=None):
        """``select @ window``: an exact 0/1 row selection (HiFi4, fp32 accumulation, one nonzero term per
        output element: x * 1.0 plus exact zeros is x, and the bf16 result is the selected bf16 row).  With
        ``output_tensor`` the matmul writes the persistent buffer itself."""

        selected = ttnn.matmul(
            select,
            window,
            memory_config=memory_config,
            compute_kernel_config=self.compute_config,
            optional_output_tensor=output_tensor,
        )
        if output_tensor is not None:
            _require_landed(selected, output_tensor, label=label)
            selected = output_tensor
        _retag_head_shard_after_reshape(selected, reference=window, shard_dim=3)
        _require_shape(selected, (1, 1, _shape(select)[2], QKV_WIDTH_PER_DEVICE), label=label)
        return selected

    def _shifted_rows_slab(self, rows_state: Qwen38TTNNGDNRowsState):
        """The slab's FIR taps 0..2 by row shifts: tap t is ``[history rows t..2 | new rows 0..T-4+t]``, built in
        ROW_MAJOR (a row slice at any offset) and tilized; the same rows the 0/1 selects pick at 32 / 128 rows."""

        dram = ttnn.DRAM_MEMORY_CONFIG
        tile_rows = rows_state.constants.tile_rows
        history_rm = ttnn.to_layout(rows_state.history, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
        qkv_rm = ttnn.to_layout(rows_state.qkv, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
        pieces = []
        for tap in range(CONV_HISTORY_ROWS):
            kept = ttnn.slice(
                history_rm, (0, 0, tap, 0), (1, 1, CONV_HISTORY_ROWS, QKV_WIDTH_PER_DEVICE), memory_config=dram
            )
            new = ttnn.slice(
                qkv_rm,
                (0, 0, 0, 0),
                (1, 1, tile_rows - CONV_HISTORY_ROWS + tap, QKV_WIDTH_PER_DEVICE),
                memory_config=dram,
            )
            shifted_rm = ttnn.concat([kept, new], dim=2, memory_config=dram)
            _deallocate(kept, new)
            shifted = ttnn.to_layout(shifted_rm, ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
            _deallocate(shifted_rm)
            _retag_head_shard_after_reshape(shifted, reference=rows_state.qkv, shard_dim=3)
            _require_shape(shifted, (1, 1, tile_rows, QKV_WIDTH_PER_DEVICE), label=f"GDN slab FIR tap {tap}")
            pieces.append(shifted)
        _deallocate(history_rm, qkv_rm)
        return pieces

    def _rows_body_slab(
        self,
        full_hidden,
        rows_state: Qwen38TTNNGDNRowsState,
        state: Qwen38TTNNGDNState,
        *,
        partial_output: bool = False,
    ):
        """The slab's rows body on whole-slab ops, reading every column group in place from the one projection
        ``[q | k | v | z | a | b]``: the FIR with its SiLU and the q / k / v split, the recurrence on the flat q / k / v
        (its prep l2-normalizes the four q / k heads and maps them to the twelve value heads), the gated per-head norm
        and the out-projection with its reduce-scatter.  Returns the output rows and the state after all rows."""

        # q / k / v (380 KB a core for 8192 rows) and the gated output (230 KB) stay in L1 for the one program that reads each;
        # the recurrent output (fp32, 460 KB) does not fit beside either.
        l1 = ttnn.L1_MEMORY_CONFIG
        constants = rows_state.constants
        rows = constants.tile_rows
        projected = self._project_rows_linear(full_hidden, rows_state)
        flat = ttnn.reshape(projected, (1, rows, PROJECTION_WIDTH_PER_DEVICE))  # a view: the tile grid is unchanged

        history = fused_slab_gdn.history_rows(rows_state.history)
        q, k, v = ttnn.experimental.kda.qkv_causal_conv1d_silu(
            flat,
            history,
            *self.weights.conv_taps,
            QK_WIDTH_PER_DEVICE,
            QK_WIDTH_PER_DEVICE,
            VALUE_WIDTH_PER_DEVICE,
            program_config=ttnn.QkvCausalConv1dSiluProgramConfig(channel_chunk_size=SLAB_CONV_CHUNK),
            actual_start=constants.slab_start,
            predecessor_carry=history,
            memory_config=l1,
        )
        _deallocate(history)
        # beta and the log decay, zero on a padded pass's pad rows (identity updates), and the next FIR history in place: the
        # last three real rows of the projection's q | k | v columns (this pass's convolution has its copy of the old one).
        beta, g = fused_slab_gdn.gates_and_history(
            projected,
            rows_state.history,
            constants.pad.row_mask,
            self.weights.dt_bias,
            self.weights.neg_exp_A,
            a_column=A_COLUMN,
            b_column=B_COLUMN,
            heads=VALUE_HEADS_PER_DEVICE,
        )

        recurrent_output, final_state = ttnn.transformer.chunk_gated_delta_rule(
            q,
            k,
            v,
            ttnn.reshape(g, (1, rows, VALUE_HEADS_PER_DEVICE)),
            ttnn.reshape(beta, (1, rows, VALUE_HEADS_PER_DEVICE)),
            scale=HEAD_DIM**-0.5,
            initial_state=state.recurrent,
            output_final_state=True,
            chunk_size=CHUNK_SIZE,
            output_head_major=True,
            eye=constants.eye,
            tril=constants.tril,
            ones=constants.ones,
            masks=constants.masks,
            num_key_heads=QK_HEADS_PER_DEVICE,
        )
        _deallocate(q, k, g, beta)
        self._validate_chunk_rows(recurrent_output, final_state, rows_state, state.recurrent, rows)
        _deallocate(v)
        gated = ttnn.experimental.kda.sigmoid_gated_rms_norm(
            recurrent_output,
            flat,
            ttnn.reshape(self.weights.norm, (HEAD_DIM,)),  # a view
            VALUE_HEADS_PER_DEVICE,
            epsilon=RMS_NORM_EPS,
            memory_config=l1,
            output_dtype=ttnn.bfloat16,
            gate_column_offset=QKV_WIDTH_PER_DEVICE,
        )
        _deallocate(recurrent_output, projected)
        gated_rows = ttnn.reshape(gated, (1, 1, rows, VALUE_WIDTH_PER_DEVICE))
        if partial_output:
            partial = self.prefill_dense.partial(
                gated_rows, self.weights.out, compute_kernel_config=self.projection_compute_config
            )
            _deallocate(gated, full_hidden)
            return partial, final_state
        # The rows land in the persistent output every slab layer shares.
        landed = self.prefill_dense.linear_reduce_scatter(
            gated_rows,
            self.weights.out,
            cluster_axis=TP_AXIS,
            topology=self.collective_topology,
            math_fidelity=self.projection_compute_config.math_fidelity,
            output_tensor=rows_state.output,
        )
        _deallocate(gated)
        if landed.buffer_address() != rows_state.output.buffer_address():
            raise RuntimeError("the GDN slab's reduce-scatter did not land in the persistent output")
        _deallocate(full_hidden)
        return rows_state.output, final_state

    def _causal_conv_rows(self, rows_state: Qwen38TTNNGDNRowsState):
        # Tap t reads logical window rows t .. t + T - 1; tap 3 is the new rows themselves (the persistent qkv).
        if is_slab_rows(rows_state.constants.tile_rows):
            pieces = self._shifted_rows_slab(rows_state)
        else:
            window = self._conv_window_rows(rows_state)
            pieces = [
                self._select_rows(select, window, memory_config=ttnn.L1_MEMORY_CONFIG, label=f"GDN rows FIR tap {tap}")
                for tap, select in enumerate(rows_state.constants.conv_taps)
            ]
            _deallocate(window)
        pieces.append(rows_state.qkv)
        # Same tap arithmetic as _causal_conv_decode; the [1,1,1,2560] taps broadcast over the rows.
        conv = ttnn.multiply(pieces[0], self.weights.conv_taps[0], memory_config=ttnn.L1_MEMORY_CONFIG)
        for index in range(1, CONV_KERNEL_SIZE):
            previous = conv
            conv = ttnn.mac(pieces[index], self.weights.conv_taps[index], previous)
            if _tensor_key(conv) != _tensor_key(previous):
                _deallocate(previous)
        _deallocate(*pieces[:CONV_HISTORY_ROWS])
        conv = ttnn.silu(conv, memory_config=ttnn.L1_MEMORY_CONFIG)
        _retag_head_shard_after_reshape(conv, reference=rows_state.qkv, shard_dim=3)
        _require_shape(
            conv, (1, 1, rows_state.constants.tile_rows, QKV_WIDTH_PER_DEVICE), label="GDN rows causal convolution"
        )
        return conv

    def _make_chunk_inputs(self, conv, a, b, rows_state: Qwen38TTNNGDNRowsState) -> None:
        """Write the chunk kernel's inputs into the persistent rows buffers.

        q and k are GQA-expanded first (``qk_expand``, exact) and then l2-normalized per row in BF16 exactly as
        ``_recurrent_decode`` does, so the kernel reads what the 1-row path's repeat_interleave would give it. The row
        masks zero rows >= R (x * 1.0 and x * 0.0 are exact) and land in the persistent buffers; the long chunk has no
        padding rows, so its producing ops land in the buffers themselves.
        """

        l1 = ttnn.L1_MEMORY_CONFIG
        constants = rows_state.constants
        tile_rows = constants.tile_rows
        full_rows = constants.rows == tile_rows and tile_rows != CHUNK_SIZE  # the long chunk and the slab
        q_slice = ttnn.slice(conv, (0, 0, 0, 0), (1, 1, tile_rows, QK_WIDTH_PER_DEVICE), memory_config=l1)
        k_slice = ttnn.slice(
            conv, (0, 0, 0, QK_WIDTH_PER_DEVICE), (1, 1, tile_rows, 2 * QK_WIDTH_PER_DEVICE), memory_config=l1
        )
        v_slice = ttnn.slice(
            conv, (0, 0, 0, 2 * QK_WIDTH_PER_DEVICE), (1, 1, tile_rows, QKV_WIDTH_PER_DEVICE), memory_config=l1
        )
        _deallocate(conv)
        # Heads on dim 2 ([B, T, H, K], the kernel's token-major form); the tile padding of the head
        # axis is zeroed so no padding value reaches the kernel's head split.
        for name, source, target in (("query", q_slice, rows_state.q), ("key", k_slice, rows_state.k)):
            expanded = ttnn.matmul(
                source, constants.qk_expand, memory_config=l1, compute_kernel_config=self.compute_config
            )
            _retag_head_shard_after_reshape(expanded, reference=source, shard_dim=3)
            _require_shape(expanded, (1, 1, tile_rows, VALUE_WIDTH_PER_DEVICE), label=f"GDN rows expanded {name}")
            _deallocate(source)
            heads_tensor = ttnn.reshape(expanded, (1, tile_rows, VALUE_HEADS_PER_DEVICE, HEAD_DIM), pad_value=0.0)
            _retag_head_shard_after_reshape(heads_tensor, reference=expanded, shard_dim=2)
            _deallocate(expanded)
            normed = ttnn.rms_norm(
                heads_tensor, epsilon=QK_L2_NORM_EPS / HEAD_DIM, compute_kernel_config=self.norm_compute_config
            )
            _deallocate(heads_tensor)
            if full_rows:
                landed = ttnn.multiply(normed, HEAD_DIM**-0.5, output_tensor=target)
                _require_landed(landed, target, label=f"GDN rows {name}")
            else:
                unit = ttnn.multiply(normed, HEAD_DIM**-0.5, memory_config=l1)
                landed = ttnn.multiply(unit, constants.row_mask_bf16, output_tensor=target)
                _require_landed(landed, target, label=f"GDN rows {name}")
                _deallocate(unit)
            _deallocate(normed)
        # v stays token-major flat [1, 1, T, 1536]: the composite's flat-v form (no head split, no fill, no
        # transpose; the prep reader addresses head h's tiles at columns 128h.. of the same tile row).
        landed = ttnn.multiply(v_slice, constants.row_mask_bf16_col, output_tensor=rows_state.v)
        _require_landed(landed, rows_state.v, label="GDN rows value")
        _deallocate(v_slice)

        b_fp32 = ttnn.typecast(b, ttnn.float32, memory_config=l1)
        _deallocate(b)
        if full_rows:
            landed = ttnn.sigmoid(b_fp32, output_tensor=rows_state.beta)
        else:
            beta_fp32 = ttnn.sigmoid(b_fp32, memory_config=l1)
            landed = ttnn.multiply(beta_fp32, constants.row_mask_fp32, output_tensor=rows_state.beta)
            _deallocate(beta_fp32)
        _require_landed(landed, rows_state.beta, label="GDN rows beta")
        _deallocate(b_fp32)

        a_fp32 = ttnn.typecast(a, ttnn.float32, memory_config=l1)
        _deallocate(a)
        softplus = softplus_gate(a_fp32, self.weights.dt_bias, memory_config=l1)
        _deallocate(a_fp32)
        if full_rows:
            landed = ttnn.multiply(self.weights.neg_exp_A, softplus, output_tensor=rows_state.g)
        else:
            log_decay = ttnn.multiply(self.weights.neg_exp_A, softplus, memory_config=l1)
            landed = ttnn.multiply(log_decay, constants.row_mask_fp32, output_tensor=rows_state.g)
            _deallocate(log_decay)
        _require_landed(landed, rows_state.g, label="GDN rows log decay")
        _deallocate(softplus)
        rows_state.validate()

    def _chunk_rows(
        self, rows_state: Qwen38TTNNGDNRowsState, initial_state, committed_mask=None, committed_mask_c=None
    ):
        """One run of the recurrence over the ``tile_rows`` rows from ``initial_state`` (read only).

        Returns the head-major output ``[VALUE_HEADS_PER_DEVICE, tile_rows, HEAD_DIM]`` (TILE, BF16 or FP32) and the
        FP32 final state ``[1, VALUE_HEADS_PER_DEVICE, HEAD_DIM, HEAD_DIM]`` in a new buffer. With ``committed_mask``
        beta and g past the committed prefix are zeroed first (an identity update).
        """

        constants = rows_state.constants
        tile_rows = constants.tile_rows
        wrap = fused.gdn_rows_wrap.buffers_of(rows_state)
        if wrap is not None:
            # The verify-rows wrap owns the prims' layouts: the recurrence reads its buffers, and a commit masks
            # ``beta_c`` / ``g_c`` with the same 0/1 mask in that layout (one multiply each, no broadcast).
            if committed_mask is not None and committed_mask_c is None:
                raise RuntimeError(
                    "the verify-rows wrap's commit needs the prim-layout committed mask, but this pass's selectors "
                    "carry none (the rows constants were built without arange_c)"
                )
            output, final_state = fused.gdn_rows_wrap.chunk(
                self, rows_state, wrap, initial_state, None if committed_mask is None else committed_mask_c
            )
            return self._validate_chunk_rows(output, final_state, rows_state, initial_state, tile_rows)
        if committed_mask is None and constants.pad is not None:
            # The 128-row chunk and the slab chain: the host-written row mask zeroes beta and g of a padded pass's pad
            # rows (all ones on a full pass: x * 1.0 is exact, so a full pass is bitwise what it was without it).
            committed_mask = constants.pad.row_mask
        if committed_mask is None:
            beta, g, masked = rows_state.beta, rows_state.g, ()
        else:
            beta = ttnn.multiply(rows_state.beta, committed_mask, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            g = ttnn.multiply(rows_state.g, committed_mask, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            masked = (beta, g)
        # [1, 1, T, HV] -> [1, T, HV] and [1, 1, T, HV * V] -> [1, T, HV * V]: the tile grid is unchanged, so
        # these are views of the buffers.  The rank-3 v is the composite's token-major flat form.  All T rows (up to
        # a 2048-row slab) run in one call.
        beta_rows = ttnn.reshape(beta, (1, tile_rows, VALUE_HEADS_PER_DEVICE))
        g_rows = ttnn.reshape(g, (1, tile_rows, VALUE_HEADS_PER_DEVICE))
        v_rows = ttnn.reshape(rows_state.v, (1, tile_rows, VALUE_WIDTH_PER_DEVICE))
        # Main's chunk_gated_delta_rule on the normalized rank-four rows; q still takes the HEAD_DIM**-0.5 fold.
        output, final_state = ttnn.transformer.chunk_gated_delta_rule(
            rows_state.q,
            rows_state.k,
            v_rows,
            g_rows,
            beta_rows,
            scale=HEAD_DIM**-0.5,
            initial_state=initial_state,
            output_final_state=True,
            chunk_size=CHUNK_SIZE,
            output_head_major=True,
            eye=constants.eye,
            tril=constants.tril,
            ones=constants.ones,
            masks=constants.masks,
        )
        _deallocate(*masked)
        return self._validate_chunk_rows(output, final_state, rows_state, initial_state, tile_rows)

    def _validate_chunk_rows(self, output, final_state, rows_state, initial_state, tile_rows: int):
        """The head-shard tags, shapes and dtypes every rows recurrence returns, whichever form produced them."""

        if final_state is None:
            raise RuntimeError("the GDN rows recurrence returned no final state")
        _retag_head_shard_after_reshape(final_state, reference=initial_state, shard_dim=1)
        _require_shape(final_state, (1, VALUE_HEADS_PER_DEVICE, HEAD_DIM, HEAD_DIM), label="GDN rows final state")
        if final_state.dtype != ttnn.float32:
            raise RuntimeError(f"GDN rows final state must be FP32, got {final_state.dtype}")
        _retag_head_shard_after_reshape(output, reference=rows_state.v, shard_dim=0)
        _require_shape(output, (VALUE_HEADS_PER_DEVICE, tile_rows, HEAD_DIM), label="GDN rows recurrent output")
        if output.dtype not in (ttnn.bfloat16, ttnn.float32) or output.layout != ttnn.TILE_LAYOUT:
            raise RuntimeError(
                f"GDN rows recurrent output must be BF16 or FP32 TILE, got {output.dtype} {output.layout}"
            )
        return output, final_state

    def _gate_and_project_rows(
        self, recurrent_output, z, full_hidden, rows_state: Qwen38TTNNGDNRowsState, *, full_tile: bool = False
    ):
        """``_gate_and_project`` on CHUNK_SIZE rows; the first ``rows`` rows of the reduce-scatter land in
        ``rows_state.output``, or with ``full_tile`` the whole 32-row reduce-scatter output is returned (a new buffer
        the caller owns; its rows past ``rows`` are exact zeros: the zero q rows give a zero recurrent output, whose
        norm, gate and projection stay zero)."""

        rows = rows_state.constants.rows
        tile_rows = rows_state.constants.tile_rows

        l1 = ttnn.L1_MEMORY_CONFIG
        # Head-major [HV, T, V] TILE -> [1, HV, T, V] is a view (last two dims unchanged): one (head, token)
        # row per tile row, so the per-head RMSNorm is the same [.., 128] row op as the 1-row path's, on the
        # same values.  The view shares the kernel output's buffer; only the original is deallocated.
        head_rows = ttnn.reshape(recurrent_output, (1, VALUE_HEADS_PER_DEVICE, tile_rows, HEAD_DIM))
        _retag_head_shard_after_reshape(head_rows, reference=z, shard_dim=1)
        # The 1-row path's boundary: the FP32 recurrent output becomes BF16 before the per-head RMSNorm.
        head_rows_bf16 = ttnn.typecast(head_rows, ttnn.bfloat16, memory_config=l1)
        _deallocate(recurrent_output)
        _retag_head_shard_after_reshape(head_rows_bf16, reference=z, shard_dim=1)
        normalized_heads = ttnn.rms_norm(
            head_rows_bf16,
            weight=self.weights.norm,
            epsilon=RMS_NORM_EPS,
            memory_config=l1,
            compute_kernel_config=self.norm_compute_config,
        )
        _deallocate(head_rows_bf16)
        _require_shape(
            normalized_heads, (1, VALUE_HEADS_PER_DEVICE, tile_rows, HEAD_DIM), label="GDN rows normalized heads"
        )
        z_fp32 = ttnn.typecast(z, ttnn.float32, memory_config=l1)
        _deallocate(z)
        sigmoid_fp32 = ttnn.sigmoid(z_fp32, memory_config=l1)
        _deallocate(z_fp32)
        sigmoid_bf16 = ttnn.typecast(sigmoid_fp32, ttnn.bfloat16, memory_config=l1)
        _deallocate(sigmoid_fp32)
        if tile_rows == CHUNK_SIZE:
            # Head-major [1, HV, 32, 128] and token-major [1, 1, 32, HV * 128] TILE tensors store their tiles in
            # the same order (tile (h, c) at 4h + c), so the fold to the gate's row form is a metadata view of
            # the same buffer: no permute, no relayout.  The view owns the buffer from here on.  The tile is
            # gated straight into the out-proj activation shard.
            normalized = ttnn.experimental.view(normalized_heads, (1, 1, CHUNK_SIZE, VALUE_WIDTH_PER_DEVICE))
            _retag_head_shard_after_reshape(normalized, reference=z, shard_dim=3)
            self.mesh_contract.validate_tensor(normalized, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
            _require_shape(normalized, (1, 1, tile_rows, VALUE_WIDTH_PER_DEVICE), label="GDN rows normalized output")
            gated = ttnn.multiply(normalized, sigmoid_bf16, memory_config=self.out_proj_act_memory_config)
            _deallocate(normalized, sigmoid_bf16)
            self.mesh_contract.validate_tensor(gated, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
            _require_shape(gated, (1, 1, tile_rows, VALUE_WIDTH_PER_DEVICE), label="GDN rows sigmoid-gated output")
            output = self._out_proj_tile(gated, full_hidden, live_rows=rows)
        elif is_slab_rows(tile_rows):
            # The slab: the head-major output folded to token-major rows as twelve whole-tile head slices
            # concatenated on the width (no padded token-major intermediate), gated interleaved, one 2D-multicast
            # out-proj over every row, one reduce-scatter, the rows copied into the persistent output.
            heads = [
                ttnn.slice(normalized_heads, (0, head, 0, 0), (1, head + 1, tile_rows, HEAD_DIM), memory_config=l1)
                for head in range(VALUE_HEADS_PER_DEVICE)
            ]
            _deallocate(normalized_heads)
            normalized = ttnn.concat(heads, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(*heads)
            _retag_head_shard_after_reshape(normalized, reference=z, shard_dim=3)
            _require_shape(normalized, (1, 1, tile_rows, VALUE_WIDTH_PER_DEVICE), label="GDN slab normalized output")
            gated = ttnn.multiply(normalized, sigmoid_bf16, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(normalized, sigmoid_bf16)
            partial = self.prefill_dense.linear(
                gated,
                self.weights.out,
                self.prefill_dense.program_config(tile_rows, VALUE_WIDTH_PER_DEVICE, HIDDEN_SIZE),
                compute_kernel_config=self.projection_compute_config,
            )
            _deallocate(gated)
            self.mesh_contract.mark_local_partial(
                partial, replicated_reference=full_hidden, expected_shape=(1, 1, tile_rows, HIDDEN_SIZE)
            )
            output = ttnn.reduce_scatter(
                partial,
                dim=3,
                cluster_axis=TP_AXIS,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                topology=self.collective_topology,
            )
            _deallocate(partial)
            self.mesh_contract.mark_collective_shard(
                output,
                replicated_reference=full_hidden,
                shard_dim=3,
                expected_local_shape=(1, 1, tile_rows, HIDDEN_SIZE_PER_DEVICE),
            )
            _copy_inplace(output, rows_state.output, label="GDN slab output")
            _deallocate(output)
            output = rows_state.output
        else:
            # The long chunk folds one 32-row tile at a time (the same metadata view, gated straight into the out-proj
            # activation shard); the out-proj and reduce-scatter run per tile with the 32-row programs, and the tiles
            # are copied into the persistent output (concat admits no output tensor here).
            output_tiles = []
            for start in range(0, tile_rows, CHUNK_SIZE):
                heads_tile = ttnn.slice(
                    normalized_heads,
                    (0, 0, start, 0),
                    (1, VALUE_HEADS_PER_DEVICE, start + CHUNK_SIZE, HEAD_DIM),
                    memory_config=l1,
                )
                normalized = ttnn.experimental.view(heads_tile, (1, 1, CHUNK_SIZE, VALUE_WIDTH_PER_DEVICE))
                _retag_head_shard_after_reshape(normalized, reference=z, shard_dim=3)
                _require_shape(normalized, (1, 1, CHUNK_SIZE, VALUE_WIDTH_PER_DEVICE), label="GDN rows folded tile")
                gate_tile = ttnn.slice(
                    sigmoid_bf16, (0, 0, start, 0), (1, 1, start + CHUNK_SIZE, VALUE_WIDTH_PER_DEVICE), memory_config=l1
                )
                gated = ttnn.multiply(normalized, gate_tile, memory_config=self.out_proj_act_memory_config)
                _deallocate(normalized, gate_tile)
                self.mesh_contract.validate_tensor(gated, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
                _require_shape(gated, (1, 1, CHUNK_SIZE, VALUE_WIDTH_PER_DEVICE), label="GDN rows gated tile")
                output_tiles.append(self._out_proj_tile(gated, full_hidden))
            _deallocate(normalized_heads, sigmoid_bf16)
            output = ttnn.concat(output_tiles, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(*output_tiles)
            _copy_inplace(output, rows_state.output, label="GDN rows output")
            _deallocate(output)
            output = rows_state.output
        _deallocate(full_hidden)
        return self._rows_output_tile(output, rows_state, full_tile=full_tile)

    def _rows_output_tile(self, output, rows_state: Qwen38TTNNGDNRowsState, *, full_tile: bool):
        """The rows body's tail, shared by the chain and the fused wrap: the whole 32-row reduce-scatter tile
        (``full_tile``) or its ``rows``-row slice written into the persistent ``rows_state.output``."""

        rows = rows_state.constants.rows
        tile_rows = rows_state.constants.tile_rows
        if full_tile:
            if tile_rows != CHUNK_SIZE:
                raise ValueError(f"full_tile is the 32-row form's option, got tile rows {tile_rows}")
            _require_shape(output, (1, 1, CHUNK_SIZE, HIDDEN_SIZE_PER_DEVICE), label="GDN rows output tile")
            self.mesh_contract.validate_tensor(output, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
            return output
        if tile_rows == CHUNK_SIZE:
            # The row slice of the first tile may alias its input on this runtime; writing it into the persistent
            # output buffer (the 1-row path's slice form) keeps a fixed address and lets the 32-row tensor go.
            landed = ttnn.slice(
                output, (0, 0, 0, 0), (1, 1, rows, HIDDEN_SIZE_PER_DEVICE), output_tensor=rows_state.output
            )
            _require_landed(landed, rows_state.output, label="GDN rows output slice")
            _deallocate(output)
        self.mesh_contract.validate_tensor(rows_state.output, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        _require_shape(rows_state.output, (1, 1, rows, HIDDEN_SIZE_PER_DEVICE), label="GDN rows output")
        return rows_state.output

    def _out_proj_tile(self, gated_tile, full_hidden, live_rows: int | None = None, valid_rows: int | None = None):
        """The out-proj on one gated 32-row tile in the out-proj activation shard, reduce-scattered.

        ``live_rows`` (the verify rows body: R = k + 1 real rows of the tile): when the fused ``row_reduce`` admits the
        first R rows of the partial, it reduces a slice ``[1,1,R,2560]`` of the sixteen-core partial (only the live
        rows cross the fabric) and the output comes back as the ``[1,1,32,320]`` tile with rows R..31 zeroed in place (an
        in-place pad whose result is a view of the reduce output: never deallocate the reduce output, only the result).
        Otherwise the 32-row reduce-scatter (rows past R: exact zeros of the zero q rows).
        ``valid_rows`` takes precedence: the row reduce-scatter of those rows (the other rows are not written);
        ``fused.lane_ccl``'s for the row counts it serves."""

        partial_ws = ttnn.linear(
            gated_tile,
            self.weights.out,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=self.out_proj_program_config,
            compute_kernel_config=self.projection_compute_config,
        )
        _deallocate(gated_tile)
        return self._reduce_scatter_tile(partial_ws, full_hidden, live_rows=live_rows, valid_rows=valid_rows)

    def _reduce_scatter_tile(
        self, partial_ws, full_hidden, *, live_rows: int | None = None, valid_rows: int | None = None, packed=None
    ):
        """The out-projection's local partial tile ``[1,1,32,2560]`` (consumed) reduce-scattered to this device's
        ``[1,1,32,640]`` block; with ``valid_rows`` only those rows, by the row reduce-scatter (from ``packed``, the
        row_ccl packed partial the producing program also wrote, when given)."""

        self.mesh_contract.mark_local_partial(
            partial_ws,
            replicated_reference=full_hidden,
            expected_shape=(1, 1, CHUNK_SIZE, HIDDEN_SIZE),
        )
        if (
            valid_rows is not None
            and valid_rows > fused.row_ccl.ROWS_MAX
            and fused.lane_ccl.admits_reduce_scatter(partial_ws, valid_rows)
        ):
            output = fused.lane_ccl.reduce_scatter(partial_ws, valid_rows)
            _deallocate(partial_ws)
        elif valid_rows is not None:
            from models.demos.blackhole.qwen38_flash_next.ttnn.fused import row_ccl

            output = row_ccl.row_reduce_scatter(partial_ws, rows=valid_rows, out_rows=CHUNK_SIZE, packed=packed)
            _deallocate(partial_ws)
        elif live_rows is not None and live_rows < CHUNK_SIZE and fused.row_reduce.admits_rows(partial_ws, live_rows):
            # a metadata view cannot drop rows (reshape keeps the volume): the first R rows are one slice copy
            live = ttnn.slice(
                partial_ws, (0, 0, 0, 0), (1, 1, live_rows, HIDDEN_SIZE), memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            reduced = fused.row_reduce.row_reduce(live, cluster_axis=TP_AXIS, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            aliased = same_buffer(live, partial_ws)
            _deallocate(partial_ws)
            if not aliased:
                _deallocate(live)
            self.mesh_contract.mark_collective_shard(
                reduced,
                replicated_reference=full_hidden,
                shard_dim=3,
                expected_local_shape=(1, 1, live_rows, HIDDEN_SIZE_PER_DEVICE),
            )
            output = ttnn.pad(
                reduced,
                [(0, 0), (0, 0), (0, CHUNK_SIZE - live_rows), (0, 0)],
                0.0,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            output.update_tensor_topology(reduced.tensor_topology())
        else:
            output = ttnn.reduce_scatter(
                partial_ws,
                dim=3,
                cluster_axis=TP_AXIS,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                topology=self.collective_topology,
            )
            _deallocate(partial_ws)
        self.mesh_contract.mark_collective_shard(
            output,
            replicated_reference=full_hidden,
            shard_dim=3,
            expected_local_shape=(1, 1, CHUNK_SIZE, HIDDEN_SIZE_PER_DEVICE),
        )
        return output

    def forward_rows(
        self, hidden_rows, state: Qwen38TTNNGDNState, rows_state: Qwen38TTNNGDNRowsState, *, full_tile: bool = False,
        partial_output: bool = False,
    ) -> Qwen38TTNNGDNRowsResult:  # fmt: skip
        """Run ``rows`` consecutive positions from the committed state without committing anything.
        ``partial_output`` (a slab): the result's rows are this device's part of the output's sum, ``[1, 1, rows, 2560]``
        in a new buffer, for ``GR.write_partial``.

        ``hidden_rows`` is local ``[1,1,rows,640]``; ``state.recurrent`` is read only and the ring is not touched. The
        result's ``final_state`` is the state after all rows in a new buffer. With ``full_tile`` the result's
        ``hidden_rows`` is the whole 32-row output tile in a new buffer the caller frees (rows past ``rows`` zero).
        """

        self._validate_state(state)
        state.use_tile_order()  # slice-order state: the rows paths run on its tile copy
        rows = self._validate_rows_state(rows_state)
        if self._rows_in_admits(hidden_rows, rows_state, state):
            # gdn_in_rows: the gather, the projection and the qkv landing as one program, then the fold
            projected, reference, _ = fused.gdn_in.gdn_in_rows(self, hidden_rows, rows_state)
            output, final_state = fused.gdn_rows_scan.scan_and_project(
                self, projected, reference, rows_state, state, full_tile=full_tile, release_reference=False
            )
            return Qwen38TTNNGDNRowsResult(output, final_state, state, rows_state)
        full_hidden = self._all_gather_rows(hidden_rows, rows)
        if is_slab_rows(rows_state.constants.tile_rows):
            output, final_state = self._rows_body_slab(full_hidden, rows_state, state, partial_output=partial_output)
            return Qwen38TTNNGDNRowsResult(output, final_state, state, rows_state)
        # The body between the gather and the result: the chain (``rows_body_composed``) or, on a rows state the
        # verify-rows wrap owns, its two programs around the public recurrence.
        body = self._rows_body()
        output, final_state = body(self, full_hidden, rows_state, state, full_tile=full_tile)
        return Qwen38TTNNGDNRowsResult(output, final_state, state, rows_state)

    def forward_rows_partial(
        self,
        state: Qwen38TTNNGDNState,
        rows_state: Qwen38TTNNGDNRowsState,
        *,
        hidden_rows=None,
        projected=None,
        prediction=None,
        held=None,
        packed=None,
    ):
        """:meth:`forward_rows` up to the out-projection's local partial, whose valid rows are left in
        ``row_ccl.packed_partial`` for the caller's next program. Takes ``projected``, the landed projection of the input
        rows (consumed; ``ttnn/fused/gr_span`` with ``gdn_in.rows_consumer``), or ``hidden_rows``. ``prediction``,
        ``held``: ``fused.gdn_rows_solve.run``'s; ``packed``: where the rows go instead."""

        self._validate_state(state)
        state.use_tile_order()
        self._validate_rows_state(rows_state)
        if projected is None:
            if not self._rows_in_admits(hidden_rows, rows_state, state):
                raise RuntimeError("the GDN rows partial needs the fused rows input (gdn_in_rows)")
            projected, _, _ = fused.gdn_in.gdn_in_rows(self, hidden_rows, rows_state)
        fused.gdn_rows_scan.scan_and_project(
            self,
            projected,
            None,
            rows_state,
            state,
            full_tile=True,
            release_reference=False,
            defer=True,
            prediction=prediction,
            held=held,
            packed=packed,
        )

    def _rows_in_admits(self, hidden_rows, rows_state: Qwen38TTNNGDNRowsState, state: Qwen38TTNNGDNState) -> bool:
        """Whether ``gdn_in_rows`` serves this call: it is on, the fold serves the rows state and the rows form
        admits the input (shapes only; the state's attachment decided it before the warm pass)."""

        on = self.__dict__.get("_rows_in_on")
        if on is None:
            on = self._rows_in_on = fused.enabled(fused.gdn_in.ROWS_NAME)
        return (
            on
            and fused.gdn_rows_scan.buffers_of(rows_state) is not None
            and not fused.gdn_rows_scan.is_lane_rows_state(rows_state)
            and fused.gdn_rows_scan.admits(self, None, rows_state, state)
            and fused.gdn_in.admits_rows(self, hidden_rows, rows_state)
        )

    def _advance_history_rows(self, rows_state: Qwen38TTNNGDNRowsState, selectors: Qwen38TTNNRowsSelectors) -> None:
        """``history <- window[c : c + 3]`` with ``c = accepted + 1``: one exact 0/1 selection matmul against
        the per-pass ``history_select`` (rows 0..2 of the result are the three rows, rows 3..31 exact zeros),
        written by the matmul into the persistent history tile (the window is a separate buffer)."""

        window = self._conv_window_rows(rows_state)
        self._select_rows(
            selectors.history_select,
            window,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            label="GDN rows history select",
            output_tensor=rows_state.history,
        )
        _deallocate(window)

    def _step_row_state(self, rows_state: Qwen38TTNNGDNRowsState, initial_state, row: int):
        """Row ``row`` of the pass through the 1-row FP32 step arithmetic of ``_recurrent_decode``, into a new buffer.

        The rows buffers already hold the l2-normalized, GQA-expanded BF16 q/k (the 12 head rows the 1-row
        path's repeat_interleave produces), so this starts at the step's FP32 promotion: the same ops,
        program and compute configs from there on (bitwise the 1-row path's state update).
        """

        l1 = ttnn.L1_MEMORY_CONFIG
        # Only the state update is needed (no q read): k, v, beta and the log decay of the row.
        k_row_tile = ttnn.slice(
            rows_state.k, (0, row, 0, 0), (1, row + 1, VALUE_HEADS_PER_DEVICE, HEAD_DIM), memory_config=l1
        )
        k_unit = ttnn.reshape(k_row_tile, (1, VALUE_HEADS_PER_DEVICE, 1, HEAD_DIM))
        _deallocate(k_row_tile)
        v_row = ttnn.slice(rows_state.v, (0, 0, row, 0), (1, 1, row + 1, VALUE_WIDTH_PER_DEVICE), memory_config=l1)
        v = ttnn.reshape(v_row, (1, VALUE_HEADS_PER_DEVICE, 1, HEAD_DIM))
        _deallocate(v_row)
        scalars = []
        for source in (rows_state.beta, rows_state.g):
            scalar_row = ttnn.slice(source, (0, 0, row, 0), (1, 1, row + 1, VALUE_HEADS_PER_DEVICE), memory_config=l1)
            scalars.append(ttnn.reshape(scalar_row, (1, VALUE_HEADS_PER_DEVICE, 1, 1), memory_config=l1))
            _deallocate(scalar_row)
        beta, log_decay = scalars
        for name, tensor, expected in (
            ("key", k_unit, (1, VALUE_HEADS_PER_DEVICE, 1, HEAD_DIM)),
            ("value", v, (1, VALUE_HEADS_PER_DEVICE, 1, HEAD_DIM)),
            ("beta", beta, (1, VALUE_HEADS_PER_DEVICE, 1, 1)),
            ("log_decay", log_decay, (1, VALUE_HEADS_PER_DEVICE, 1, 1)),
        ):
            _require_shape(tensor, expected, label=f"GDN rows row-{row} step {name}")

        k_row = ttnn.typecast(k_unit, ttnn.float32, memory_config=l1)
        _deallocate(k_unit)
        decayed = ttnn.multiply(
            initial_state,
            log_decay,
            input_tensor_b_activations=[ttnn.UnaryOpType.EXP],
            memory_config=l1,
        )
        v_read = ttnn.matmul(
            k_row,
            decayed,
            memory_config=l1,
            program_config=self.recurrent_matmul_program_config,
            compute_kernel_config=self.recurrent_read_compute_config,
        )
        delta = ttnn.subtract(v, v_read, dtype=ttnn.float32, memory_config=l1)
        _deallocate(v, v_read)
        k_col = ttnn.transpose(k_row, 2, 3, memory_config=l1)
        _deallocate(k_row)
        outer = ttnn.matmul(
            k_col,
            delta,
            memory_config=l1,
            compute_kernel_config=self.recurrent_write_compute_config,
        )
        _deallocate(k_col, delta)
        update = ttnn.multiply(outer, beta, memory_config=l1)
        _deallocate(outer)
        stepped = ttnn.add(decayed, update, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(decayed, update, beta, log_decay)
        _retag_head_shard_after_reshape(stepped, reference=initial_state, shard_dim=1)
        _require_shape(stepped, (1, VALUE_HEADS_PER_DEVICE, HEAD_DIM, HEAD_DIM), label=f"GDN rows row-{row} step state")
        return stepped

    def _step_committed_rows_state(
        self, rows_state: Qwen38TTNNGDNRowsState, initial_state, selectors: Qwen38TTNNRowsSelectors
    ):
        """The state after the committed rows through the 1-row FP32 step arithmetic, into a new buffer.

        All ``rows`` rows are stepped in sequence from ``initial_state`` (a trace cannot bind the accept count)
        and the state after row ``accepted`` is selected with the exact one-hot multiply/add (``x * 1.0``,
        ``x * 0.0`` and ``+ 0.0`` are exact in FP32).  ``rows`` x (the step's ops) + 3 ``rows`` select ops.
        """

        dram = ttnn.DRAM_MEMORY_CONFIG
        state = initial_state
        selected = None
        for row in range(rows_state.constants.rows):
            stepped = self._step_row_state(rows_state, state, row)
            if state is not initial_state:
                _deallocate(state)
            state = stepped
            weight = ttnn.typecast(selectors.onehot_bf16[row], ttnn.float32, memory_config=dram)
            weighted = ttnn.multiply(stepped, weight, memory_config=dram)
            _deallocate(weight)
            if selected is None:
                selected = weighted
            else:
                summed = ttnn.add(selected, weighted, memory_config=dram)
                _deallocate(selected, weighted)
                selected = summed
        _deallocate(state)
        _retag_head_shard_after_reshape(selected, reference=initial_state, shard_dim=1)
        _require_shape(
            selected, (1, VALUE_HEADS_PER_DEVICE, HEAD_DIM, HEAD_DIM), label="GDN rows committed rows step state"
        )
        if selected.dtype != ttnn.float32:
            raise RuntimeError(f"GDN rows committed rows step state must be FP32, got {selected.dtype}")
        return selected

    def commit_rows(
        self,
        state: Qwen38TTNNGDNState,
        rows_state: Qwen38TTNNGDNRowsState,
        selectors: Qwen38TTNNRowsSelectors,
        *,
        step_on_full_rejection: bool = False,
        step_committed_rows: bool = False,
    ) -> None:
        """Commit ``accepted + 1`` rows of the last ``forward_rows`` pass into ``state`` in place.

        Under the verify-rows fold (the default) the state is the forward pass's prefix state after ``accepted + 1``
        rows; otherwise the recurrence reruns from the committed state with beta and g past the committed prefix
        zeroed. The state lands in ``state.recurrent`` and the FIR history moves forward by ``accepted + 1`` rows.
        ``step_on_full_rejection`` (tests) commits a full rejection through the 1-row FP32 step arithmetic
        instead; ``step_committed_rows`` (the state re-anchor) steps every committed row through it. Both need the
        chain's rows buffers.
        """

        self._validate_state(state)
        state.use_tile_order()
        rows = self._validate_rows_state(rows_state)
        selectors.validate(rows)
        if (step_committed_rows or step_on_full_rejection) and fused.gdn_rows_wrap.buffers_of(rows_state) is not None:
            # Both anchor forms read the chain's q / k / beta / g layouts, which the wrap does not write.
            raise ValueError(
                "the 1-row step anchors of commit_rows need the chain's rows buffers; this layer runs the "
                "verify-rows wrap (a default), which keeps the chunk prims' layouts instead: set "
                "QWEN38_FUSED_OFF=gdn_rows_wrap to use the anchors"
            )
        scan = fused.gdn_rows_scan.buffers_of(rows_state)
        if scan is not None:
            if step_committed_rows or step_on_full_rejection:
                raise ValueError(
                    "the 1-row step anchors of commit_rows need the chain's rows buffers; this layer runs the "
                    "verify-rows fold (QWEN38_FUSED=gdn_rows_scan), whose committed state is the forward pass's own "
                    "prefix state"
                )
            if getattr(scan, "cand", None) is not None:
                # the commit-free form: the next forward pass reads slot `accepted` itself
                fused.gdn_rows_scan.commit(self, rows_state, scan, state, selectors)
                state.use_slice_order()
                state.validate()
                return
            # The state after accepted + 1 rows is the forward pass's prefix slot `accepted`: one pick, no re-run;
            # on the 32-row tile the pick also moves the FIR history (the window select's rows, copied).
            history = (
                fused.gdn_rows_scan.pick_history_on() and rows_state.constants.tile_rows == CHUNK_SIZE and rows <= 8
            )
            fused.gdn_rows_scan.commit(self, rows_state, scan, state, selectors, history=history)
            if not history:
                self._advance_history_rows(rows_state, selectors)
            state.use_slice_order()
            state.validate()
            return
        if step_committed_rows:
            stepped = self._step_committed_rows_state(rows_state, state.recurrent, selectors)
            _copy_inplace(stepped, state.recurrent, label="GDN rows committed rows step state")
            _deallocate(stepped)
            self._advance_history_rows(rows_state, selectors)
            state.use_slice_order()
            state.validate()
            return
        output, final_state = self._chunk_rows(
            rows_state,
            initial_state=state.recurrent,
            committed_mask=selectors.committed_mask,
            committed_mask_c=selectors.committed_mask_c,
        )
        _deallocate(output)
        if step_on_full_rejection:
            dram = ttnn.DRAM_MEMORY_CONFIG
            stepped = self._step_row_state(rows_state, state.recurrent, 0)
            # ``accepted == 0`` and its complement as fp32 scalars (exact 0/1 selects of the state source).
            full_rejection = ttnn.typecast(selectors.onehot_bf16[0], ttnn.float32, memory_config=dram)
            partial_acceptance = ttnn.subtract(rows_state.constants.one, full_rejection, memory_config=dram)
            from_step = ttnn.multiply(stepped, full_rejection, memory_config=dram)
            from_chunk = ttnn.multiply(final_state, partial_acceptance, memory_config=dram)
            landed = ttnn.add(from_step, from_chunk, output_tensor=state.recurrent)
            _require_landed(landed, state.recurrent, label="GDN rows committed state select")
            _deallocate(stepped, from_step, from_chunk, final_state, full_rejection, partial_acceptance)
        else:
            _copy_inplace(final_state, state.recurrent, label="GDN rows committed state")
            _deallocate(final_state)
        self._advance_history_rows(rows_state, selectors)
        state.use_slice_order()
        state.validate()

    def bind_rows_accept(self, rows_state: Qwen38TTNNGDNRowsState, accepted) -> None:
        """The commit-free form's accept count (the verify's device scalar), bound before any capture (no-op
        otherwise)."""

        scan = fused.gdn_rows_scan.buffers_of(rows_state)
        if scan is not None and getattr(scan, "cand", None) is not None:
            scan.accepted = accepted

    def seed_rows_commit_free(self, state: Qwen38TTNNGDNState, rows_state: Qwen38TTNNGDNRowsState, accepted) -> None:
        """Verify mode's start under the commit-free form (no-op otherwise): the committed state and the FIR history
        (synced from the state first) into slot ``accepted`` of the rows state, which the next forward pass reads."""

        scan = fused.gdn_rows_scan.buffers_of(rows_state)
        if scan is None or getattr(scan, "cand", None) is None:
            return
        self._validate_state(state)
        state.use_tile_order()
        fused.gdn_rows_scan.seed(rows_state, scan, state, accepted)

    def materialize_rows_commit_free(self, state: Qwen38TTNNGDNState, rows_state: Qwen38TTNNGDNRowsState) -> None:
        """Verify mode's end under the commit-free form (no-op otherwise): slot ``accepted`` into ``state.recurrent``
        and the FIR history, after the last commit wrote the accept count."""

        scan = fused.gdn_rows_scan.buffers_of(rows_state)
        if scan is None or getattr(scan, "cand", None) is None:
            return
        self._validate_state(state)
        state.use_tile_order()
        fused.gdn_rows_scan.materialize(rows_state, scan, state)
        state.use_slice_order()
        state.validate()

    def commit_rows_full(self, state: Qwen38TTNNGDNState, rows_state: Qwen38TTNNGDNRowsState, final_state) -> None:
        """Commit every row of the last ``forward_rows`` pass (the long chunk: no accept scalar, no re-run).

        The forward pass's own ``final_state`` (consumed here) lands in ``state.recurrent`` and the FIR history
        becomes the last three new rows through the constant ``history_select_full`` (three ops per layer).
        """

        self._validate_state(state)
        state.use_tile_order()
        self._validate_rows_state(rows_state)
        scan = fused.gdn_rows_scan.buffers_of(rows_state)
        if final_state is None and scan is not None:
            # the fold keeps the state after all rows in its last prefix slot
            fused.gdn_rows_scan.commit_all_rows(scan, state)
        else:
            _require_shape(final_state, (1, VALUE_HEADS_PER_DEVICE, HEAD_DIM, HEAD_DIM), label="GDN rows final state")
            _copy_inplace(final_state, state.recurrent, label="GDN rows committed state")
            _deallocate(final_state)
        if not is_slab_rows(rows_state.constants.tile_rows):  # the slab body wrote the slab's history
            window = self._conv_window_rows(rows_state)
            self._select_rows(
                rows_state.constants.history_select_full,
                window,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                label="GDN rows history select",
                output_tensor=rows_state.history,
            )
            _deallocate(window)
        state.use_slice_order()
        state.validate()

    # ------------------------------------------------------------------ lane rows path (MTP lanes verify)

    def allocate_lane_rows_constants(self, lanes: int, rows: int) -> Qwen38TTNNGDNLaneRowsConstants:
        return Qwen38TTNNGDNLaneRowsConstants.allocate(self.mesh_device, self.mesh_contract, lanes=lanes, rows=rows)

    def allocate_lane_rows_state(
        self,
        constants: Qwen38TTNNGDNRowsConstants,
        lane_constants: Qwen38TTNNGDNLaneRowsConstants,
        *,
        spanned: bool = False,
    ) -> Qwen38TTNNGDNLaneRowsState:
        """``spanned``: the state of a pass whose GDN layers run :meth:`forward_rows_lanes_partial` only."""

        rows_state = Qwen38TTNNGDNLaneRowsState.allocate(
            self.mesh_device, self.mesh_contract, constants, lane_constants, layer_index=self.weights.layer_index
        )
        # Whether this state runs the verify-rows fold's lanes form is decided here, before the warm pass: its prefix
        # states are the admission, so the warm rounds, the capture and the commit that picks them cannot disagree.
        if spanned:
            rows_state.lane_buffers = fused.gdn_rows_solve.LaneBuffers(self, rows_state.lanes, constants.rows)
        elif fused.gdn_lanes.admits(self, rows_state.lanes, constants.rows):
            rows_state.lane_buffers = fused.gdn_lanes.Buffers(self, rows_state.lanes, constants.rows)
        else:
            fused.gdn_rows_scan.attach_lanes(self, rows_state)
        return rows_state

    def _validate_lane_rows_state(self, rows_state: Qwen38TTNNGDNLaneRowsState, state: Qwen38TTNNGDNState) -> int:
        if rows_state.layer_index != self.weights.layer_index:
            raise ValueError(
                f"GDN layer {self.weights.layer_index} received lane rows state owned by layer {rows_state.layer_index}"
            )
        if rows_state.mesh_contract != self.mesh_contract:
            raise ValueError("GDN lane rows state belongs to a different physical mesh contract")
        rows_state.validate()
        if self._validate_lane_state(state) != rows_state.lanes:
            raise ValueError(f"GDN lane state has {state.batch_size} lanes, the lane rows state {rows_state.lanes}")
        return rows_state.constants.rows

    def _qkv_lanes_view(self, rows_state: Qwen38TTNNGDNLaneRowsState):
        """``qkv_lanes`` ``[1,1,B*32,2560]`` as the batched ops read it, ``[1,B,32,2560]``: whole tiles, the same
        pages (never released on its own: the state owns the buffer)."""

        view = ttnn.experimental.view(rows_state.qkv_lanes, (1, rows_state.lanes, CHUNK_SIZE, QKV_WIDTH_PER_DEVICE))
        _retag_head_shard_after_reshape(view, reference=rows_state.qkv, shard_dim=3)
        return view

    def _expand_lane_rows(self, piece, rows_state: Qwen38TTNNGDNLaneRowsState):
        """``expand_select @ piece``: the lane-major ``[1,1,32,W]`` rows as ``[1,B,32,W]`` per-lane tiles (rows
        ``R .. 31`` of every lane exact zeros); ``piece`` is consumed."""

        width = _shape(piece)[3]
        expanded = ttnn.matmul(
            rows_state.lane_constants.expand_select,
            piece,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(piece)
        _require_shape(expanded, (1, 1, rows_state.lanes * CHUNK_SIZE, width), label="GDN lane rows expand")
        lanes = ttnn.experimental.view(expanded, (1, rows_state.lanes, CHUNK_SIZE, width))
        _retag_head_shard_after_reshape(lanes, reference=rows_state.qkv, shard_dim=3)
        return lanes

    def _lane_conv_window(self, rows_state: Qwen38TTNNGDNLaneRowsState):
        """``[history | qkv_lanes]`` per lane: ``[1,B,64,2560]``, whole tiles on dim 2."""

        window = ttnn.concat(
            [rows_state.history, self._qkv_lanes_view(rows_state)], dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        _retag_head_shard_after_reshape(window, reference=rows_state.qkv, shard_dim=3)
        _require_shape(
            window,
            (1, rows_state.lanes, CONV_WINDOW_TILE_ROWS, QKV_WIDTH_PER_DEVICE),
            label="GDN lane rows conv window",
        )
        return window

    def _causal_conv_rows_lanes(self, rows_state: Qwen38TTNNGDNLaneRowsState):
        """The rows path's FIR on every lane's own tile: the three tap selects as equal-batch matmuls over the
        per-lane windows, tap 3 the lane's new rows; the same tap arithmetic as ``_causal_conv_rows``."""

        l1 = ttnn.L1_MEMORY_CONFIG
        window = self._lane_conv_window(rows_state)
        pieces = [
            ttnn.matmul(select, window, memory_config=l1, compute_kernel_config=self.compute_config)
            for select in rows_state.lane_constants.conv_taps
        ]
        _deallocate(window)
        pieces.append(self._qkv_lanes_view(rows_state))
        conv = ttnn.multiply(pieces[0], self.weights.conv_taps[0], memory_config=l1)
        for index in range(1, CONV_KERNEL_SIZE):
            previous = conv
            conv = ttnn.mac(pieces[index], self.weights.conv_taps[index], previous)
            if _tensor_key(conv) != _tensor_key(previous):
                _deallocate(previous)
        _deallocate(*pieces[:CONV_HISTORY_ROWS])
        conv = ttnn.silu(conv, memory_config=l1)
        _retag_head_shard_after_reshape(conv, reference=rows_state.qkv, shard_dim=3)
        _require_shape(
            conv, (1, rows_state.lanes, CHUNK_SIZE, QKV_WIDTH_PER_DEVICE), label="GDN lane rows causal convolution"
        )
        return conv

    def _make_chunk_inputs_lanes(self, conv, a_lanes, b_lanes, rows_state: Qwen38TTNNGDNLaneRowsState) -> None:
        """``_make_chunk_inputs`` on the per-lane tiles: the kernel's q / k ``[B,32,12,128]``, flat v, beta and log
        decay land in the persistent lane buffers with every lane's rows past ``R`` zeroed by the lane row masks."""

        l1 = ttnn.L1_MEMORY_CONFIG
        constants, lane_constants, lanes = rows_state.constants, rows_state.lane_constants, rows_state.lanes
        q_slice = ttnn.slice(conv, (0, 0, 0, 0), (1, lanes, CHUNK_SIZE, QK_WIDTH_PER_DEVICE), memory_config=l1)
        k_slice = ttnn.slice(
            conv, (0, 0, 0, QK_WIDTH_PER_DEVICE), (1, lanes, CHUNK_SIZE, 2 * QK_WIDTH_PER_DEVICE), memory_config=l1
        )
        v_slice = ttnn.slice(
            conv, (0, 0, 0, 2 * QK_WIDTH_PER_DEVICE), (1, lanes, CHUNK_SIZE, QKV_WIDTH_PER_DEVICE), memory_config=l1
        )
        _deallocate(conv)
        for name, source, target in (("query", q_slice, rows_state.q), ("key", k_slice, rows_state.k)):
            expanded = ttnn.matmul(
                source, constants.qk_expand, memory_config=l1, compute_kernel_config=self.compute_config
            )
            _retag_head_shard_after_reshape(expanded, reference=source, shard_dim=3)
            _require_shape(expanded, (1, lanes, CHUNK_SIZE, VALUE_WIDTH_PER_DEVICE), label=f"GDN lane rows {name}")
            _deallocate(source)
            heads_tensor = ttnn.reshape(expanded, (lanes, CHUNK_SIZE, VALUE_HEADS_PER_DEVICE, HEAD_DIM), pad_value=0.0)
            _retag_head_shard_after_reshape(heads_tensor, reference=expanded, shard_dim=2)
            _deallocate(expanded)
            # The lanes' q/k l2-norm runs the single stream's norm config so a lane is bitwise the single stream.
            normed = ttnn.rms_norm(
                heads_tensor,
                epsilon=QK_L2_NORM_EPS / HEAD_DIM,
                compute_kernel_config=self.norm_compute_config,
            )
            _deallocate(heads_tensor)
            unit = ttnn.multiply(normed, HEAD_DIM**-0.5, memory_config=l1)
            landed = ttnn.multiply(unit, lane_constants.row_mask_bf16, output_tensor=target)
            _require_landed(landed, target, label=f"GDN lane rows {name}")
            _deallocate(unit, normed)
        landed = ttnn.multiply(v_slice, lane_constants.row_mask_bf16_col, output_tensor=rows_state.v)
        _require_landed(landed, rows_state.v, label="GDN lane rows value")
        _deallocate(v_slice)

        b_fp32 = ttnn.typecast(b_lanes, ttnn.float32, memory_config=l1)
        _deallocate(b_lanes)
        beta_fp32 = ttnn.sigmoid(b_fp32, memory_config=l1)
        landed = ttnn.multiply(beta_fp32, lane_constants.row_mask_fp32, output_tensor=rows_state.beta)
        _require_landed(landed, rows_state.beta, label="GDN lane rows beta")
        _deallocate(b_fp32, beta_fp32)

        a_fp32 = ttnn.typecast(a_lanes, ttnn.float32, memory_config=l1)
        _deallocate(a_lanes)
        softplus = softplus_gate(a_fp32, self.weights.dt_bias, memory_config=l1)
        _deallocate(a_fp32)
        log_decay = ttnn.multiply(self.weights.neg_exp_A, softplus, memory_config=l1)
        landed = ttnn.multiply(log_decay, lane_constants.row_mask_fp32, output_tensor=rows_state.g)
        _require_landed(landed, rows_state.g, label="GDN lane rows log decay")
        _deallocate(softplus, log_decay)
        rows_state.validate()

    def _chunk_rows_lanes(self, rows_state: Qwen38TTNNGDNLaneRowsState, initial_state, committed_mask=None):
        """The B lanes' recurrence from ``initial_state`` ``[B,12,128,128]`` (read only): per lane, on that lane's
        slices, ``ttnn.transformer.chunk_gated_delta_rule`` with ``_chunk_rows``' arguments (the single stream's
        recurrence); head-major output ``[B*12,32,128]`` and the FP32 final states ``[B,12,128,128]`` in new buffers;
        with ``committed_mask`` ``[1,B,32,1]`` beta and g of the rows past each lane's committed prefix are zeroed
        first."""

        lanes, constants = rows_state.lanes, rows_state.constants
        dram = ttnn.DRAM_MEMORY_CONFIG
        if committed_mask is None:
            beta, g, masked = rows_state.beta, rows_state.g, ()
        else:
            beta = ttnn.multiply(rows_state.beta, committed_mask, memory_config=dram)
            g = ttnn.multiply(rows_state.g, committed_mask, memory_config=dram)
            masked = (beta, g)
        outputs, final_states = [], []
        for lane in range(lanes):
            q, k, state = (_lane_slice(tensor, 0, lane) for tensor in (rows_state.q, rows_state.k, initial_state))
            v, beta_lane, g_lane = (_lane_slice(tensor, 1, lane) for tensor in (rows_state.v, beta, g))
            output, final_state = ttnn.transformer.chunk_gated_delta_rule(
                q,
                k,
                ttnn.reshape(v, (1, CHUNK_SIZE, VALUE_WIDTH_PER_DEVICE)),
                ttnn.reshape(g_lane, (1, CHUNK_SIZE, VALUE_HEADS_PER_DEVICE)),
                ttnn.reshape(beta_lane, (1, CHUNK_SIZE, VALUE_HEADS_PER_DEVICE)),
                scale=HEAD_DIM**-0.5,
                initial_state=state,
                output_final_state=True,
                chunk_size=CHUNK_SIZE,
                output_head_major=True,
                eye=constants.eye,
                tril=constants.tril,
                ones=constants.ones,
                masks=constants.masks,
            )
            _deallocate(q, k, v, beta_lane, g_lane, state)
            outputs.append(output)
            final_states.append(final_state)
        _deallocate(*masked)
        output = ttnn.concat(outputs, dim=0, memory_config=dram) if lanes > 1 else outputs[0]
        final_state = ttnn.concat(final_states, dim=0, memory_config=dram) if lanes > 1 else final_states[0]
        if lanes > 1:
            _deallocate(*outputs, *final_states)
        _retag_head_shard_after_reshape(final_state, reference=initial_state, shard_dim=1)
        _require_shape(
            final_state, (lanes, VALUE_HEADS_PER_DEVICE, HEAD_DIM, HEAD_DIM), label="GDN lane rows final state"
        )
        if final_state.dtype != ttnn.float32:
            raise RuntimeError(f"GDN lane rows final state must be FP32, got {final_state.dtype}")
        _retag_head_shard_after_reshape(output, reference=rows_state.v, shard_dim=0)
        _require_shape(
            output, (lanes * VALUE_HEADS_PER_DEVICE, CHUNK_SIZE, HEAD_DIM), label="GDN lane rows recurrent output"
        )
        if output.dtype not in (ttnn.bfloat16, ttnn.float32) or output.layout != ttnn.TILE_LAYOUT:
            raise RuntimeError(
                f"GDN lane rows recurrent output must be BF16 or FP32 TILE, got {output.dtype} {output.layout}"
            )
        return output, final_state

    def _gate_and_project_rows_lanes(self, recurrent_output, z, full_hidden, rows_state: Qwen38TTNNGDNLaneRowsState):
        """``_gate_and_project_rows`` on the per-lane head-major output: the per-head RMS norm on ``[B,12,32,128]``,
        the fold view ``[1,1,B*32,1536]`` (tile ``(b, h, c)`` sits at ``b*48 + 4h + c`` in both layouts), the
        ``fold_select`` back to the lane-major tile, the gate and the one-tile output projection.  Returns the
        ``[1,1,32,640]`` reduce-scatter output (rows past ``B*R`` exact zeros) in a new buffer."""

        lanes = rows_state.lanes
        l1 = ttnn.L1_MEMORY_CONFIG
        head_rows = ttnn.reshape(recurrent_output, (lanes, VALUE_HEADS_PER_DEVICE, CHUNK_SIZE, HEAD_DIM))
        _retag_head_shard_after_reshape(head_rows, reference=z, shard_dim=1)
        head_rows_bf16 = ttnn.typecast(head_rows, ttnn.bfloat16, memory_config=l1)
        _deallocate(recurrent_output)
        _retag_head_shard_after_reshape(head_rows_bf16, reference=z, shard_dim=1)
        # the single stream's norm config, so a lane is bitwise the single stream
        normalized_heads = ttnn.rms_norm(
            head_rows_bf16,
            weight=self.weights.norm,
            epsilon=RMS_NORM_EPS,
            memory_config=l1,
            compute_kernel_config=self.norm_compute_config,
        )
        _deallocate(head_rows_bf16)
        _require_shape(
            normalized_heads,
            (lanes, VALUE_HEADS_PER_DEVICE, CHUNK_SIZE, HEAD_DIM),
            label="GDN lane rows normalized heads",
        )
        z_fp32 = ttnn.typecast(z, ttnn.float32, memory_config=l1)
        _deallocate(z)
        sigmoid_fp32 = ttnn.sigmoid(z_fp32, memory_config=l1)
        _deallocate(z_fp32)
        sigmoid_bf16 = ttnn.typecast(sigmoid_fp32, ttnn.bfloat16, memory_config=l1)
        _deallocate(sigmoid_fp32)
        flat = ttnn.experimental.view(normalized_heads, (1, 1, lanes * CHUNK_SIZE, VALUE_WIDTH_PER_DEVICE))
        _retag_head_shard_after_reshape(flat, reference=z, shard_dim=3)
        normalized = ttnn.matmul(
            rows_state.lane_constants.fold_select, flat, memory_config=l1, compute_kernel_config=self.compute_config
        )
        _deallocate(normalized_heads)  # the fold view shares its buffer
        _retag_head_shard_after_reshape(normalized, reference=z, shard_dim=3)
        self.mesh_contract.validate_tensor(normalized, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
        _require_shape(normalized, (1, 1, CHUNK_SIZE, VALUE_WIDTH_PER_DEVICE), label="GDN lane rows folded output")
        gated = ttnn.multiply(normalized, sigmoid_bf16, memory_config=self.out_proj_act_memory_config)
        _deallocate(normalized, sigmoid_bf16)
        self.mesh_contract.validate_tensor(gated, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
        _require_shape(gated, (1, 1, CHUNK_SIZE, VALUE_WIDTH_PER_DEVICE), label="GDN lane rows gated output")
        output = self._out_proj_tile(gated, full_hidden)
        _deallocate(full_hidden)
        _require_shape(output, (1, 1, CHUNK_SIZE, HIDDEN_SIZE_PER_DEVICE), label="GDN lane rows output tile")
        self.mesh_contract.validate_tensor(output, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        return output

    def forward_rows_lanes(
        self, hidden_rows, state: Qwen38TTNNGDNState, rows_state: Qwen38TTNNGDNLaneRowsState
    ) -> Qwen38TTNNGDNRowsResult:
        """Run R consecutive positions of every lane from the lanes' committed states without committing anything.

        ``hidden_rows`` is the lane-major ``[1,1,32,640]`` tile (row ``u*R + j`` = lane u's row j, rows past ``B*R``
        zero); ``state.recurrent`` ``[B,12,128,128]`` is read only.  The result's ``hidden_rows`` is the whole
        ``[1,1,32,640]`` output tile in a new buffer (rows past ``B*R`` exact zeros) and ``final_state`` the lanes'
        states after all rows, a new buffer the caller deallocates.
        """

        rows = self._validate_lane_rows_state(rows_state, state)
        # The lanes' real rows are B * R of the tile (every lane's block), not the per-lane R: with R the live-row
        # gather of the verify rows body would move lane 0's rows only and zero the other lanes' rows.
        total = rows_state.lanes * rows
        if rows_state.lane_buffers is not None and fused.lane_ccl.admits_gather(hidden_rows, total):
            # interleaved: the fused rows body then streams both projections (fused.row_linear)
            full_hidden = fused.lane_ccl.gather(hidden_rows, total, ttnn.L1_MEMORY_CONFIG)
            self.mesh_contract.validate_tensor(full_hidden, placement=TensorPlacement.REPLICATED)
        else:
            full_hidden = self._all_gather_rows(hidden_rows, total)
        # The body between the gather and the result, dispatched as ``forward_rows`` dispatches it: the verify-rows
        # fold's lanes form on a lane rows state that carries its buffers, else the lanes chain
        # (``_rows_body_lanes_chain``); QWEN38_FUSED_OFF=gdn_rows_scan restores the chain for both streams.
        body = self._rows_body() if rows_state.lane_buffers is None else fused.gdn_lanes.rows_body
        output, final_state = body(self, full_hidden, rows_state, state)
        _require_shape(output, (1, 1, CHUNK_SIZE, HIDDEN_SIZE_PER_DEVICE), label="GDN lane rows output tile")
        self.mesh_contract.validate_tensor(output, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        return Qwen38TTNNGDNRowsResult(output, final_state, state, rows_state)

    def forward_rows_lanes_partial(
        self,
        state: Qwen38TTNNGDNState,
        rows_state,
        packed,
        *,
        hidden_rows=None,
        projected=None,
        prediction=None,
        held=None,
    ):
        """:meth:`forward_rows_lanes` up to the out-projection's local partial, whose rows are left in ``packed``
        (``fused.gr_span``'s pages for the lanes' rows). Takes ``projected``, the landed projection of the input rows, or
        ``hidden_rows`` (``projected`` is consumed). ``prediction``, ``held``: ``fused.gdn_rows_solve.run_lanes``'."""

        rows = self._validate_lane_rows_state(rows_state, state)
        if projected is None:
            total = rows_state.lanes * rows
            full_hidden = fused.lane_ccl.gather(hidden_rows, total, ttnn.L1_MEMORY_CONFIG)
            fidelity = self.projection_compute_config.math_fidelity
            projected = fused.row_linear.linear(full_hidden, self.weights.qkvzab, total, fidelity=fidelity)
            _deallocate(full_hidden)
        fused.gdn_rows_solve.run_lanes(
            projected,
            rows_state.lane_buffers,
            state.recurrent,
            rows_state.history,
            self.weights.out,
            packed,
            prediction,
            held,
        )
        _deallocate(projected)

    def _rows_body_lanes_chain(self, full_hidden, rows_state: Qwen38TTNNGDNLaneRowsState, state: Qwen38TTNNGDNState):
        """The lanes chain between the gather and the result: the projection, the per-lane expands, the FIR, the
        chunk inputs, the recurrence from the lanes' states (``_chunk_rows_lanes``) and the gate + out-projection.
        Returns ``(output, final_state)`` with the lanes' states after all rows in a new buffer the caller
        deallocates."""

        z, a, b = self._project_rows(full_hidden, rows_state)
        self._select_rows(
            rows_state.lane_constants.expand_select,
            rows_state.qkv,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            label="GDN lane rows expand",
            output_tensor=rows_state.qkv_lanes,
        )
        a_lanes = self._expand_lane_rows(a, rows_state)
        b_lanes = self._expand_lane_rows(b, rows_state)
        conv = self._causal_conv_rows_lanes(rows_state)
        self._make_chunk_inputs_lanes(conv, a_lanes, b_lanes, rows_state)
        recurrent_output, final_state = self._chunk_rows_lanes(rows_state, initial_state=state.recurrent)
        output = self._gate_and_project_rows_lanes(recurrent_output, z, full_hidden, rows_state)
        return output, final_state

    def commit_rows_lanes(
        self,
        state: Qwen38TTNNGDNState,
        rows_state: Qwen38TTNNGDNLaneRowsState,
        selectors: Qwen38TTNNRowsSelectorsLanes,
    ) -> None:
        """Commit ``c_u`` rows of the last ``forward_rows_lanes`` pass into lane u's state in place.

        Under the verify-rows fold (the default) lane u's state is the forward pass's prefix state after ``c_u`` rows.
        Otherwise the recurrence reruns from the committed states with every lane's beta and g masked past its prefix
        and the final states land through the exact select ``recurrent * [c_u == 0] + final * [c_u >= 1]`` (a lane
        committing nothing keeps its state bitwise; the masked rerun is an identity only to TF32 precision). Each
        lane's FIR history moves forward by ``c_u`` rows.
        """

        rows = self._validate_lane_rows_state(rows_state, state)
        if rows_state.lane_buffers is not None:
            return  # the next forward pass applies the counted rows itself (fused.gdn_lanes)
        selectors.validate(rows_state.lanes, rows)
        dram = ttnn.DRAM_MEMORY_CONFIG
        scan = fused.gdn_rows_scan.lane_buffers_of(rows_state)
        if scan is not None:
            # Lane u's state after c_u rows is the forward pass's prefix slot u * R + c_u - 1: one pick per lane, no
            # re-run; a lane committing nothing keeps its state (the pick writes nothing for it).
            fused.gdn_rows_scan.commit_lanes(self, rows_state, scan, state, selectors)
        else:
            output, final_state = self._chunk_rows_lanes(
                rows_state, initial_state=state.recurrent, committed_mask=selectors.committed_mask
            )
            _deallocate(output)
            kept = ttnn.multiply(state.recurrent, selectors.keep_col, memory_config=dram)
            taken = ttnn.multiply(final_state, selectors.commit_col, memory_config=dram)
            landed = ttnn.add(kept, taken, output_tensor=state.recurrent)
            _require_landed(landed, state.recurrent, label="GDN lane rows committed states")
            _deallocate(kept, taken, final_state)
        window = self._lane_conv_window(rows_state)
        landed = ttnn.matmul(
            selectors.history_select,
            window,
            memory_config=dram,
            compute_kernel_config=self.compute_config,
            optional_output_tensor=rows_state.history,
        )
        _require_landed(landed, rows_state.history, label="GDN lane rows history select")
        _deallocate(window)
        state.validate()


def validate_gdn_static_contract() -> None:
    """No-device invariant gate used by the static tests."""

    exact = {
        "TP_SIZE": TP_SIZE,
        "HIDDEN_SIZE": HIDDEN_SIZE,
        "HIDDEN_SIZE_PER_DEVICE": HIDDEN_SIZE_PER_DEVICE,
        "QK_HEADS": QK_HEADS,
        "QK_HEADS_PER_DEVICE": QK_HEADS_PER_DEVICE,
        "VALUE_HEADS": VALUE_HEADS,
        "VALUE_HEADS_PER_DEVICE": VALUE_HEADS_PER_DEVICE,
        "HEAD_DIM": HEAD_DIM,
        "QKV_WIDTH": QKV_WIDTH,
        "QKV_WIDTH_PER_DEVICE": QKV_WIDTH_PER_DEVICE,
        "VALUE_WIDTH_PER_DEVICE": VALUE_WIDTH_PER_DEVICE,
        "QKVZAB_WIDTH_PER_DEVICE": QKVZAB_WIDTH_PER_DEVICE,
        "A_COLUMN": A_COLUMN,
        "B_COLUMN": B_COLUMN,
        "PROJECTION_WIDTH_PER_DEVICE": PROJECTION_WIDTH_PER_DEVICE,
        "CONV_KERNEL_SIZE": CONV_KERNEL_SIZE,
        "QK_REPEAT_FACTOR": QK_REPEAT_FACTOR,
    }
    qk_heads = 16 // TP_SIZE
    value_heads = 48 // TP_SIZE
    qkv_width = 2 * qk_heads * 128 + value_heads * 128
    a_column = qkv_width + value_heads * 128
    expected = {
        "TP_SIZE": TP_SIZE,
        "HIDDEN_SIZE": 2560,
        "HIDDEN_SIZE_PER_DEVICE": 2560 // TP_SIZE,
        "QK_HEADS": 16,
        "QK_HEADS_PER_DEVICE": qk_heads,
        "VALUE_HEADS": 48,
        "VALUE_HEADS_PER_DEVICE": value_heads,
        "HEAD_DIM": 128,
        "QKV_WIDTH": 10240,
        "QKV_WIDTH_PER_DEVICE": qkv_width,
        "VALUE_WIDTH_PER_DEVICE": value_heads * 128,
        "QKVZAB_WIDTH_PER_DEVICE": a_column + 2 * value_heads,
        "A_COLUMN": a_column,
        "B_COLUMN": a_column + 32,
        "PROJECTION_WIDTH_PER_DEVICE": a_column + 64,
        "CONV_KERNEL_SIZE": 4,
        "QK_REPEAT_FACTOR": 3,
    }
    if exact != expected:
        raise RuntimeError(f"Qwen3.8 GDN static contract drifted: {exact} != {expected}")


__all__ = [
    "Qwen38TTNNGDN",
    "Qwen38TTNNGDNResult",
    "Qwen38TTNNGDNRowsConstants",
    "Qwen38TTNNGDNRowsResult",
    "Qwen38TTNNGDNRowsState",
    "Qwen38TTNNGDNWeights",
    "Qwen38TTNNGDNState",
    "Qwen38TTNNGDNSnapshot",
    "Qwen38TTNNRowsSelectors",
    "build_rows_selectors",
    "chunk_constant_tiles",
    "rows_window_select_tiles",
    "validate_gdn_static_contract",
]

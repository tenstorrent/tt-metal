# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Export DRAM-interleaved model weight staging pads as a ``KvChunkAddressTable``.

Each weight tensor has rank >= 2 (e.g. ``(1, 1, H, W)``), ``bfloat16`` dtype,
``TILE_LAYOUT`` (32x32), and ``DRAM_MEMORY_CONFIG``, replicated across every
chip in the mesh.

In tt-metal's DRAM-interleaved allocator, tile page ``p`` lives on DRAM bank
``b = p % num_banks`` at bank offset ``base_addr + (p // num_banks) * 2048``.
Each bank holds one contiguous 2048-byte-aligned run ``[base_addr, base_addr + bank_bytes)``.

Because each ``KvChunkAddressTableConfig`` requires a uniform ``chunk_size_bytes``,
each bank run is decomposed greedily across descending tile-aligned size tiers
(default: ``256 KiB``, ``32 KiB``, ``4 KiB``, ``2 KiB``), storing each non-empty tier
as a ``KvChunkTensorType.Snapshot`` config in one multi-config ``KvChunkAddressTable``
with zero padding past any tensor's allocated DRAM buffer.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import ttnn

from .weight_bridge import _manifest_entries, _validate_source_tensor

TILE_HEIGHT = 32
TILE_WIDTH = 32
BF16_TILE_BYTES = TILE_HEIGHT * TILE_WIDTH * 2
DRAM_ALIGNMENT_BYTES = 64
DEFAULT_MAX_CHUNK_BYTES = 256 * 1024
DEFAULT_CHUNK_TIERS: Tuple[int, ...] = (256 * 1024, 32 * 1024, 4 * 1024, BF16_TILE_BYTES)
ROW_MAJOR_CHUNK_TIERS: Tuple[int, ...] = (256 * 1024, 32 * 1024, 4 * 1024, BF16_TILE_BYTES, 512, DRAM_ALIGNMENT_BYTES)


@dataclass(frozen=True)
class WeightTableSummary:
    """Metadata describing an exported weight chunk address table."""

    num_tensors: int
    num_slots: int
    num_chunks: int
    total_bytes: int
    max_chunk_bytes: int
    num_dram_banks: int
    keys: Tuple[str, ...]
    pb_path: Optional[str] = None
    tier_chunk_counts: Tuple[Tuple[int, int], ...] = ()
    layout_digest: str = ""


def _relative_bank_chunks_for_padded_shape(
    padded: Sequence[int],
    *,
    num_banks: int,
    tier_sizes: Sequence[int],
    layout: str = "TILE",
) -> Dict[int, List[Tuple[int, int]]]:
    """Return base-address-independent ``{tier_bytes: [(bank, relative_offset), ...]}`` for ``padded``."""
    if layout == "TILE":
        if len(padded) < 2 or padded[-2] % TILE_HEIGHT != 0 or padded[-1] % TILE_WIDTH != 0:
            raise ValueError(f"unexpected tile padded_shape={list(padded)}")
        num_pages = math.prod(padded) // (TILE_HEIGHT * TILE_WIDTH)
        page_bytes = BF16_TILE_BYTES
    elif layout == "ROW_MAJOR":
        if not padded:
            raise ValueError(f"unexpected row-major padded_shape={list(padded)}")
        page_bytes = int(padded[-1]) * 2
        if page_bytes % DRAM_ALIGNMENT_BYTES != 0:
            raise ValueError(f"ROW_MAJOR row bytes {page_bytes} not {DRAM_ALIGNMENT_BYTES}B-aligned")
        num_pages = math.prod(padded[:-1]) if len(padded) > 1 else 1
    else:
        raise ValueError(f"unsupported tensor layout {layout!r}")

    by_tier: Dict[int, List[Tuple[int, int]]] = {tb: [] for tb in tier_sizes}
    for bank in range(num_banks):
        if bank >= num_pages:
            break
        pages_on_bank = (num_pages - bank + num_banks - 1) // num_banks
        remaining = pages_on_bank * page_bytes
        rel_offset = 0
        for tb in tier_sizes:
            while remaining >= tb:
                by_tier[tb].append((bank, rel_offset))
                rel_offset += tb
                remaining -= tb
        if remaining != 0:
            raise RuntimeError(f"non-zero bank remainder {remaining} bytes after tier decomposition {tier_sizes}")
    return by_tier


def compute_weight_table_layout_digest(
    tensor_specs: Sequence[Tuple[Any, ...]],
    *,
    num_dram_banks: int,
    max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
    dtype: str = "BFLOAT16",
    layout: str = "TILE",
    allow_row_major: bool = False,
) -> str:
    """Compute a canonical SHA-256 layout digest independent of local DRAM base addresses.

    Covers ordered tensor keys, logical and padded shapes, dtype/layout, DRAM bank
    count, chunk tier sizes, and the exact per-tier ``(tensor_idx, bank, rel_offset)``
    (plus optional shard group index) chunk order so sender and receiver tables can
    reject any layout mismatch before transferring bytes.

    Each element of ``tensor_specs`` is either ``(key, logical_shape, padded_shape)``
    or ``(key, logical_shape, padded_shape, tensor_layout, shard_group_idx)``.
    """
    tier_sizes = _resolve_chunk_tiers(max_chunk_bytes, include_row_major_tiers=allow_row_major)
    per_tier_chunks: Dict[int, List[List[int]]] = {tb: [] for tb in tier_sizes}
    normalized_specs: List[Dict[str, Any]] = []
    has_shard_groups = False
    for tensor_idx, spec in enumerate(tensor_specs):
        if len(spec) == 3:
            key, logical_shape, padded_shape = spec
            t_layout = str(layout)
            sg_idx: Optional[int] = None
        elif len(spec) == 5:
            key, logical_shape, padded_shape, t_layout, sg_idx = spec
            t_layout = str(t_layout)
            if sg_idx is not None:
                has_shard_groups = True
        else:
            raise ValueError(f"tensor_specs[{tensor_idx}] must have 3 or 5 elements, got {len(spec)}")
        logical_list = [int(d) for d in logical_shape]
        padded_list = [int(d) for d in padded_shape]
        entry_dict: Dict[str, Any] = {
            "key": str(key),
            "shape": logical_list,
            "padded_shape": padded_list,
            "dtype": str(dtype),
            "layout": t_layout,
        }
        if sg_idx is not None:
            entry_dict["shard_group"] = int(sg_idx)
        normalized_specs.append(entry_dict)
        rel_by_tier = _relative_bank_chunks_for_padded_shape(
            padded_list,
            num_banks=int(num_dram_banks),
            tier_sizes=tier_sizes,
            layout=t_layout,
        )
        for tb in tier_sizes:
            for bank, rel_offset in rel_by_tier[tb]:
                if sg_idx is not None:
                    per_tier_chunks[tb].append([tensor_idx, int(sg_idx), bank, rel_offset])
                else:
                    per_tier_chunks[tb].append([tensor_idx, bank, rel_offset])

    active_tiers = [tb for tb in tier_sizes if per_tier_chunks[tb]]
    canonical: Dict[str, Any] = {
        "v": 2 if (has_shard_groups or allow_row_major) else 1,
        "dtype": str(dtype),
        "layout": str(layout),
        "num_dram_banks": int(num_dram_banks),
        "max_chunk_bytes": int(max_chunk_bytes),
        "tensors": normalized_specs,
        "tiers": [
            {
                "chunk_size_bytes": int(tb),
                "chunks": per_tier_chunks[tb],
            }
            for tb in active_tiers
        ],
    }
    encoded = json.dumps(canonical, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verify_matching_weight_table_layout(
    sender_layout_digest: str,
    receiver_layout_digest: str,
    *,
    context: str = "weight transfer",
) -> None:
    """Raise ``RuntimeError`` unless sender and receiver weight table layout digests match."""
    if not sender_layout_digest or not receiver_layout_digest:
        raise RuntimeError(
            f"{context}: missing canonical weight table layout digest "
            f"(sender={sender_layout_digest!r}, receiver={receiver_layout_digest!r})"
        )
    if sender_layout_digest != receiver_layout_digest:
        raise RuntimeError(
            f"{context}: weight table layout digest mismatch "
            f"(sender={sender_layout_digest}, receiver={receiver_layout_digest}); "
            "sender and receiver must match on ordered tensor keys, shapes, dtype, "
            "DRAM bank count, and chunk tiers"
        )


def validate_weight_tensor(
    key: str,
    tensor: "ttnn.Tensor",
    *,
    allow_sharded: bool = False,
    allow_row_major: bool = False,
) -> None:
    """Validate that ``tensor`` matches the bf16/DRAM-interleaved contract.

    When ``allow_sharded=False`` (default), requires full replication across the
    mesh. When ``allow_row_major=False`` (default), requires 32x32 ``TILE_LAYOUT``;
    when ``allow_row_major=True``, also accepts ``ROW_MAJOR_LAYOUT`` tensors whose
    row byte width is 64B-aligned.
    """
    if not allow_sharded and not allow_row_major:
        _validate_source_tensor(key, tensor)
        expected_tile = ttnn.Tile((TILE_HEIGHT, TILE_WIDTH))
        if tensor.get_tile() != expected_tile:
            raise ValueError(f"weight {key!r} must use {TILE_HEIGHT}x{TILE_WIDTH} tiles, got {tensor.get_tile()}")
        page_size = int(tensor.buffer_aligned_page_size())
        if page_size != BF16_TILE_BYTES:
            raise ValueError(f"weight {key!r} must have buffer_aligned_page_size == {BF16_TILE_BYTES}, got {page_size}")
        return

    if tensor.dtype != ttnn.bfloat16:
        raise ValueError(f"WeightBridge: tensor {key!r} has dtype={tensor.dtype}, expected ttnn.bfloat16.")
    if tensor.layout == ttnn.TILE_LAYOUT:
        expected_tile = ttnn.Tile((TILE_HEIGHT, TILE_WIDTH))
        if tensor.get_tile() != expected_tile:
            raise ValueError(f"weight {key!r} must use {TILE_HEIGHT}x{TILE_WIDTH} tiles, got {tensor.get_tile()}")
        page_size = int(tensor.buffer_aligned_page_size())
        if page_size != BF16_TILE_BYTES:
            raise ValueError(f"weight {key!r} must have buffer_aligned_page_size == {BF16_TILE_BYTES}, got {page_size}")
    elif allow_row_major and tensor.layout == ttnn.ROW_MAJOR_LAYOUT:
        padded = [int(d) for d in tensor.padded_shape]
        if not padded or (padded[-1] * 2) % DRAM_ALIGNMENT_BYTES != 0:
            raise ValueError(
                f"WeightBridge: ROW_MAJOR tensor {key!r} padded_shape={padded} row bytes "
                f"not {DRAM_ALIGNMENT_BYTES}B-aligned."
            )
    else:
        raise ValueError(f"WeightBridge: tensor {key!r} has layout={tensor.layout}, expected ttnn.TILE_LAYOUT.")
    if tensor.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
        raise ValueError(
            f"WeightBridge: tensor {key!r} is not in DRAM_MEMORY_CONFIG (memory_config={tensor.memory_config()})."
        )
    if not allow_sharded:
        from .weight_bridge import _is_fully_replicated

        if not _is_fully_replicated(tensor):
            raise ValueError(
                f"WeightBridge: tensor {key!r} is not fully replicated across the mesh "
                f"(placements={tensor.tensor_topology().placements()})."
            )


def _per_axis_placements(placements: Sequence[Any], mesh_shape: Sequence[int], what: str) -> List[Any]:
    """Uncollapse 1-D mesh placements onto ``mesh_shape`` (matching ``ttml.fsdp._per_axis_placements``).

    A 1-D ``ttnn.ShardTensorToMesh(mesh, dim)`` on a 2-D mesh such as ``(1, 8)``
    yields a length-1 placements sequence ``[PlacementShard(dim)]``. Expanding it
    across axes with ``size > 1`` ensures axis 0 is marked replicated and axis 1
    is marked sharded rather than collapsing all 8 shards into one group.
    """
    if not placements:
        return [ttnn.PlacementReplicate()] * len(mesh_shape)
    if len(placements) == len(mesh_shape):
        return list(placements)
    if len(placements) == 1:
        return [placements[0] if int(size) > 1 else ttnn.PlacementReplicate() for size in mesh_shape]
    raise ValueError(
        f"{what}: tensor has {len(placements)} placements for a {len(mesh_shape)}-axis mesh "
        f"(mesh_shape={tuple(int(x) for x in mesh_shape)}, placements={list(placements)})"
    )


def _normalize_shard_dims_for_mesh(
    shard_dims: Sequence[Optional[int]],
    mesh_shape: Sequence[int],
    what: str,
) -> List[Optional[int]]:
    """Expand/validate ``shard_dims`` to one entry per mesh axis."""
    if len(shard_dims) == len(mesh_shape):
        return [None if d is None else int(d) for d in shard_dims]
    if len(shard_dims) == 1:
        d0 = None if shard_dims[0] is None else int(shard_dims[0])
        return [d0 if int(size) > 1 else None for size in mesh_shape]
    raise ValueError(
        f"{what}: shard_dims={list(shard_dims)} has length {len(shard_dims)} "
        f"which does not match mesh_shape={tuple(int(x) for x in mesh_shape)}"
    )


def _mesh_mapper_for_shard_dims(dev: Any, shard_dims: Sequence[Optional[int]]) -> Any:
    """Create a mesh mapper supporting arbitrary 1-D/2-D/N-D mesh shapes via ``MeshMapperConfig``."""
    mesh_shape = tuple(int(x) for x in dev.shape)
    norm_dims = _normalize_shard_dims_for_mesh(shard_dims, mesh_shape, "mesh_mapper")
    if all(d is None for d in norm_dims):
        return ttnn.ReplicateTensorToMesh(dev)
    non_singleton_axes = [sz for sz in mesh_shape if sz > 1]
    non_singleton_sharded = [d for d, sz in zip(norm_dims, mesh_shape) if d is not None and sz > 1]
    if len(non_singleton_sharded) > 1 and len(set(non_singleton_sharded)) < len(non_singleton_sharded):
        if len(set(non_singleton_sharded)) == 1 and len(non_singleton_sharded) == len(non_singleton_axes):
            # 1-D ShardTensorToMesh over a multi-axis non-singleton mesh (e.g. 2x2):
            # shard along the single tensor dim across the flattened mesh.
            return ttnn.ShardTensorToMesh(dev, dim=non_singleton_sharded[0])
        raise ValueError(
            f"mesh_mapper: duplicate shard dim across a subset of non-singleton axes "
            f"(shard_dims={norm_dims}, mesh_shape={mesh_shape})"
        )
    placements = [
        ttnn.PlacementShard(d) if (d is not None and sz > 1) else ttnn.PlacementReplicate()
        for d, sz in zip(norm_dims, mesh_shape)
    ]
    return ttnn.create_mesh_mapper(dev, ttnn.MeshMapperConfig(placements))


def _tensor_shard_dims(tensor: "ttnn.Tensor") -> Optional[List[Optional[int]]]:
    """Return per-mesh-axis shard dimensions (``None`` for replicated axes), or ``None`` if fully replicated."""
    raw_placements = tensor.tensor_topology().placements()
    dev = tensor.device()
    if dev is not None and hasattr(dev, "shape"):
        mesh_shape = tuple(int(x) for x in dev.shape)
        placements = _per_axis_placements(raw_placements, mesh_shape, "extract_weight_manifest")
    else:
        placements = list(raw_placements)
    rank = len(tensor.shape)
    dims: List[Optional[int]] = [
        (int(p.dim) if int(p.dim) >= 0 else rank + int(p.dim)) if isinstance(p, ttnn.PlacementShard) else None
        for p in placements
    ]
    if all(d is None for d in dims):
        return None
    return dims


def _global_shape_from_local(
    local_shape: Sequence[int],
    mesh_shape: Sequence[int],
    shard_dims: Sequence[Optional[int]],
) -> List[int]:
    global_shape = [int(d) for d in local_shape]
    rank = len(global_shape)
    for axis, dim in enumerate(shard_dims):
        if dim is not None:
            norm_dim = dim if dim >= 0 else rank + dim
            global_shape[norm_dim] *= int(mesh_shape[axis])
    return global_shape


def extract_weight_manifest(
    weights: Mapping[str, "ttnn.Tensor"],
    *,
    allow_sharded: bool = False,
    allow_row_major: bool = False,
) -> List[Dict[str, Any]]:
    """Return a deterministic, JSON-serializable manifest of weight entries."""
    keys = sorted(weights.keys())
    for key in keys:
        validate_weight_tensor(key, weights[key], allow_sharded=allow_sharded, allow_row_major=allow_row_major)
    entries = _manifest_entries(dict(weights), keys)
    if allow_sharded:
        for entry in entries:
            tensor = weights[entry["key"]]
            chip_tensors = ttnn.get_device_tensors(tensor)
            if chip_tensors:
                entry["shape"] = [int(d) for d in chip_tensors[0].shape]
            shard_dims = _tensor_shard_dims(tensor)
            if shard_dims is not None:
                entry["shard_dims"] = shard_dims
                dev = tensor.device()
                if dev is not None and hasattr(dev, "shape"):
                    entry["global_shape"] = _global_shape_from_local(
                        entry["shape"], tuple(int(x) for x in dev.shape), shard_dims
                    )
    return entries


def _validate_manifest(
    manifest: Sequence[Mapping[str, Any]],
    *,
    allow_row_major: bool = False,
) -> List[Tuple[str, List[int], Any, Any, Optional[List[Optional[int]]], Optional[List[int]]]]:
    """Validate all manifest entries up front before any DRAM allocations happen."""
    if not manifest:
        raise ValueError("manifest must be non-empty")

    seen_keys: set[str] = set()
    parsed: List[Tuple[str, List[int], Any, Any, Optional[List[Optional[int]]], Optional[List[int]]]] = []
    for idx, entry in enumerate(manifest):
        if "key" not in entry or not isinstance(entry["key"], str) or not entry["key"]:
            raise ValueError(f"manifest[{idx}] must have a non-empty string 'key'")
        key = entry["key"]
        if key in seen_keys:
            raise ValueError(f"manifest contains duplicate key {key!r}")
        seen_keys.add(key)

        raw_shape = entry.get("shape")
        if not isinstance(raw_shape, (list, tuple)) or len(raw_shape) < 2:
            raise ValueError(f"manifest entry {key!r} must have a shape with at least 2 dims, got {raw_shape!r}")
        shape: List[int] = []
        for d in raw_shape:
            if isinstance(d, bool) or not isinstance(d, int) or d <= 0:
                raise ValueError(f"manifest entry {key!r} shape dims must be positive ints, got {raw_shape!r}")
            shape.append(d)

        if "dtype" in entry:
            dtype_name = entry["dtype"]
            if not isinstance(dtype_name, str) or not hasattr(ttnn.DataType, dtype_name):
                raise ValueError(f"manifest entry {key!r} has unknown dtype {dtype_name!r}")
            dtype = getattr(ttnn.DataType, dtype_name)
        else:
            dtype = ttnn.bfloat16
        if dtype != ttnn.bfloat16:
            raise ValueError(f"manifest entry {key!r} must use bfloat16 dtype, got {dtype}")

        if "layout" in entry:
            layout_name = entry["layout"]
            if not isinstance(layout_name, str) or not hasattr(ttnn.Layout, layout_name):
                raise ValueError(f"manifest entry {key!r} has unknown layout {layout_name!r}")
            layout = getattr(ttnn.Layout, layout_name)
        else:
            layout = ttnn.TILE_LAYOUT
        if layout != ttnn.TILE_LAYOUT and not (allow_row_major and layout == ttnn.ROW_MAJOR_LAYOUT):
            raise ValueError(f"manifest entry {key!r} must use TILE_LAYOUT, got {layout}")

        raw_shard_dims = entry.get("shard_dims")
        parsed_shard_dims: Optional[List[Optional[int]]] = None
        if raw_shard_dims is not None:
            if not isinstance(raw_shard_dims, (list, tuple)) or not raw_shard_dims:
                raise ValueError(
                    f"manifest entry {key!r} shard_dims must be a non-empty list/tuple, got {raw_shard_dims!r}"
                )
            rank = len(shape)
            parsed_shard_dims = []
            for d in raw_shard_dims:
                if d is None:
                    parsed_shard_dims.append(None)
                elif isinstance(d, bool) or not isinstance(d, int):
                    raise ValueError(
                        f"manifest entry {key!r} shard_dims elements must be int or None, got {raw_shard_dims!r}"
                    )
                else:
                    norm_d = d if d >= 0 else rank + d
                    if not (0 <= norm_d < rank):
                        raise ValueError(
                            f"manifest entry {key!r} shard_dim {d} out of range for rank-{rank} shape {shape}"
                        )
                    parsed_shard_dims.append(norm_d)

        raw_global_shape = entry.get("global_shape")
        parsed_global_shape: Optional[List[int]] = None
        if raw_global_shape is not None:
            if not isinstance(raw_global_shape, (list, tuple)) or len(raw_global_shape) != len(shape):
                raise ValueError(
                    f"manifest entry {key!r} global_shape must match rank {len(shape)}, got {raw_global_shape!r}"
                )
            parsed_global_shape = []
            for d in raw_global_shape:
                if isinstance(d, bool) or not isinstance(d, int) or d <= 0:
                    raise ValueError(
                        f"manifest entry {key!r} global_shape dims must be positive ints, got {raw_global_shape!r}"
                    )
                parsed_global_shape.append(d)

        parsed.append(
            (
                key,
                shape,
                dtype,
                layout,
                parsed_shard_dims,
                parsed_global_shape,
            )
        )
    return parsed


def allocate_weight_pads(
    manifest: Sequence[Mapping[str, Any]],
    devices: Any,
    *,
    num_slots: int = 1,
    allow_row_major: bool = False,
) -> List[Dict[str, Any]]:
    """Allocate ``num_slots`` fixed-address DRAM weight staging pads.

    ``devices`` may be a single ``ttnn.MeshDevice`` (returning ``slots[slot][key] = ttnn.Tensor``)
    or a sequence of submesh ``ttnn.MeshDevice``s (returning ``slots[slot][key] = [ttnn.Tensor, ...]``).
    Entries containing a non-empty ``shard_dims`` list are allocated via
    ``ttnn.create_mesh_mapper(dev, ttnn.MeshMapperConfig(placements))`` so multi-device
    pads preserve per-shard placements for in-place ``ttnn.copy``.
    """
    if isinstance(num_slots, bool) or not isinstance(num_slots, int) or num_slots < 1:
        raise ValueError(f"num_slots must be an integer >= 1, got {num_slots!r}")
    multi = isinstance(devices, (list, tuple))
    dev_list = list(devices) if multi else [devices]
    if not dev_list:
        raise ValueError("devices must be non-empty")

    parsed_manifest = _validate_manifest(manifest, allow_row_major=allow_row_major)

    # Pre-validate sharded manifest entries against every target device mesh before allocating any DRAM.
    # Maps (key, dev_idx) -> (gshape, mapper) for multi-device sharded allocations.
    sharded_plan: Dict[Tuple[str, int], Tuple[List[int], Any]] = {}
    for key, shape, _dtype, _layout, shard_dims, global_shape in parsed_manifest:
        has_sharding = shard_dims is not None and any(d is not None for d in shard_dims)
        for dev_idx, dev in enumerate(dev_list):
            if has_sharding:
                assert shard_dims is not None
                if hasattr(dev, "shape"):
                    mesh_shape = tuple(int(x) for x in dev.shape)
                    norm_shard_dims = _normalize_shard_dims_for_mesh(shard_dims, mesh_shape, f"manifest entry {key!r}")
                    expected_gshape = _global_shape_from_local(shape, mesh_shape, norm_shard_dims)
                    if global_shape is not None and list(global_shape) != expected_gshape:
                        raise ValueError(
                            f"manifest entry {key!r}: global_shape={list(global_shape)} does not match "
                            f"local shape={list(shape)} sharded with shard_dims={norm_shard_dims} "
                            f"on mesh_shape={mesh_shape} (expected global_shape={expected_gshape})"
                        )
                    if int(dev.get_num_devices()) > 1:
                        sharded_plan[(key, dev_idx)] = (
                            expected_gshape,
                            _mesh_mapper_for_shard_dims(dev, norm_shard_dims),
                        )
                elif global_shape is not None and list(global_shape) != list(shape):
                    raise ValueError(
                        f"manifest entry {key!r}: sharded manifest global_shape={list(global_shape)} "
                        f"!= local shape={list(shape)} on single-device mesh"
                    )
            elif global_shape is not None and list(global_shape) != list(shape):
                raise ValueError(
                    f"manifest entry {key!r}: non-sharded manifest global_shape={list(global_shape)} "
                    f"!= shape={list(shape)}"
                )

    import torch

    allocated_tensors: List["ttnn.Tensor"] = []
    slots: List[Dict[str, Any]] = []
    try:
        for _ in range(num_slots):
            pad_dict: Dict[str, Any] = {}
            for key, shape, dtype, layout, _shard_dims, _global_shape in parsed_manifest:
                tensors = []
                for dev_idx, dev in enumerate(dev_list):
                    plan = sharded_plan.get((key, dev_idx))
                    if plan is not None:
                        gshape, mapper = plan
                        torch_dtype = torch.float32 if dtype == ttnn.DataType.FLOAT32 else torch.bfloat16
                        t = ttnn.from_torch(
                            torch.zeros(gshape, dtype=torch_dtype),
                            dtype=dtype,
                            layout=layout,
                            device=dev,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                            mesh_mapper=mapper,
                        )
                    else:
                        t = ttnn.allocate_tensor_on_device(
                            ttnn.Shape(shape),
                            dtype,
                            layout,
                            dev,
                            ttnn.DRAM_MEMORY_CONFIG,
                        )
                    allocated_tensors.append(t)
                    tensors.append(t)
                pad_dict[key] = tensors if multi else tensors[0]
            slots.append(pad_dict)
        for dev in dev_list:
            ttnn.synchronize_device(dev)
    except BaseException:
        for t in allocated_tensors:
            ttnn.deallocate(t)
        raise
    return slots


def _num_dram_banks(device: Any) -> int:
    grid = device.dram_grid_size()
    return int(grid.x) * int(grid.y)


def _resolve_chunk_tiers(max_chunk_bytes: int, *, include_row_major_tiers: bool = False) -> Tuple[int, ...]:
    """Return descending aligned chunk-size tiers capped at ``max_chunk_bytes``."""
    base_tiers = ROW_MAJOR_CHUNK_TIERS if include_row_major_tiers else DEFAULT_CHUNK_TIERS
    tiers = [t for t in base_tiers if t <= max_chunk_bytes]
    if max_chunk_bytes not in tiers:
        tiers.insert(0, max_chunk_bytes)
    min_tier = DRAM_ALIGNMENT_BYTES if include_row_major_tiers else BF16_TILE_BYTES
    if min_tier not in tiers:
        tiers.append(min_tier)
    return tuple(sorted(set(tiers), reverse=True))


def _tensor_bank_chunks(
    device_tensor: "ttnn.Tensor",
    *,
    num_banks: int,
    tier_sizes: Sequence[int],
) -> Dict[int, List[Tuple[int, int]]]:
    """Decompose ``device_tensor``'s DRAM bank runs into fixed-size tiers: ``{tier_bytes: [(bank, offset), ...]}``."""
    padded = [int(d) for d in device_tensor.padded_shape]
    if device_tensor.layout == ttnn.TILE_LAYOUT:
        expected_tile = ttnn.Tile((TILE_HEIGHT, TILE_WIDTH))
        if device_tensor.get_tile() != expected_tile:
            raise ValueError(f"expected {TILE_HEIGHT}x{TILE_WIDTH} tiles, got {device_tensor.get_tile()}")
        page_size = int(device_tensor.buffer_aligned_page_size())
        if page_size != BF16_TILE_BYTES:
            raise ValueError(f"expected buffer_aligned_page_size == {BF16_TILE_BYTES}, got {page_size}")
        if len(padded) < 2 or padded[-2] % TILE_HEIGHT != 0 or padded[-1] % TILE_WIDTH != 0:
            raise ValueError(f"unexpected tile padded_shape={padded}")
        num_pages = math.prod(padded) // (TILE_HEIGHT * TILE_WIDTH)
        page_bytes = BF16_TILE_BYTES
    elif device_tensor.layout == ttnn.ROW_MAJOR_LAYOUT:
        if not padded:
            raise ValueError(f"unexpected row-major padded_shape={padded}")
        page_bytes = padded[-1] * 2
        if page_bytes % DRAM_ALIGNMENT_BYTES != 0:
            raise ValueError(f"ROW_MAJOR row bytes {page_bytes} not {DRAM_ALIGNMENT_BYTES}B-aligned")
        num_pages = math.prod(padded[:-1]) if len(padded) > 1 else 1
    else:
        raise ValueError(f"unsupported tensor layout {device_tensor.layout}")

    base_addr = int(device_tensor.buffer_address())
    if base_addr < 0 or base_addr % DRAM_ALIGNMENT_BYTES != 0:
        raise ValueError(f"DRAM buffer_address 0x{base_addr:x} is not {DRAM_ALIGNMENT_BYTES}B-aligned")

    by_tier: Dict[int, List[Tuple[int, int]]] = {tb: [] for tb in tier_sizes}
    for bank in range(num_banks):
        if bank >= num_pages:
            break
        pages_on_bank = (num_pages - bank + num_banks - 1) // num_banks
        remaining = pages_on_bank * page_bytes
        if base_addr + remaining > (1 << 32):
            raise ValueError(
                f"DRAM bank {bank} range [0x{base_addr:x}, 0x{base_addr + remaining:x}) exceeds 32-bit offset space"
            )
        offset = base_addr
        for tb in tier_sizes:
            while remaining >= tb:
                by_tier[tb].append((bank, offset))
                offset += tb
                remaining -= tb
        if remaining != 0:
            raise RuntimeError(f"non-zero bank remainder {remaining} bytes after tier decomposition {tier_sizes}")
    return by_tier


def _fabric_node_ids_for_device(device: Any, mesh_id_override: Optional[int]) -> List[Any]:
    """Return FabricNodeIds for every chip in ``device``, optionally rewriting ``mesh_id``."""
    shape = device.shape
    nodes: List[Any] = []
    for coord in itertools.product(*(range(int(d)) for d in shape)):
        node = device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))
        if mesh_id_override is not None:
            node = ttnn.FabricNodeId(ttnn.MeshId(int(mesh_id_override)), int(node.chip_id))
        nodes.append(node)
    return nodes


def _mesh_tensors(pad_value: Any) -> List["ttnn.Tensor"]:
    if isinstance(pad_value, (list, tuple)):
        return list(pad_value)
    return [pad_value]


def _single_device_tensors(pad_value: Any) -> List["ttnn.Tensor"]:
    """Flatten a pad entry (single MeshDevice tensor or list of submesh tensors) to per-chip tensors."""
    out: List["ttnn.Tensor"] = []
    for t in _mesh_tensors(pad_value):
        out.extend(ttnn.get_device_tensors(t))
    return out


def _shard_groups_for_pad_value(
    pad_value: Any,
    dev_list: Sequence[Any],
    *,
    allow_sharded: bool,
) -> List[Tuple[int, ...]]:
    """Return ordered shard groups as tuples of global chip indices across ``dev_list``."""
    mesh_tensors = _mesh_tensors(pad_value)
    if len(mesh_tensors) != len(dev_list):
        raise RuntimeError(f"pad has {len(mesh_tensors)} mesh tensors for {len(dev_list)} devices")

    grouped: Dict[Tuple[int, ...], List[int]] = {}
    offset = 0
    for mt, dev in zip(mesh_tensors, dev_list):
        dims = tuple(int(d) for d in dev.shape)
        if allow_sharded:
            raw_placements = mt.tensor_topology().placements()
            placements = _per_axis_placements(raw_placements, dims, "build_weight_chunk_table")
        else:
            placements = [ttnn.PlacementReplicate()] * len(dims)
        sharded_axes = [allow_sharded and isinstance(placements[ax], ttnn.PlacementShard) for ax in range(len(dims))]
        for flat_i, coord in enumerate(itertools.product(*(range(d) for d in dims))):
            key = tuple(coord[ax] if sharded_axes[ax] else 0 for ax in range(len(dims)))
            grouped.setdefault(key, []).append(offset + flat_i)
        offset += math.prod(dims)
    return [tuple(grouped[k]) for k in sorted(grouped.keys())]


def build_weight_chunk_table(
    slot_pads: Sequence[Mapping[str, Any]],
    *,
    devices: Any,
    host_name: str,
    mesh_id_override: Optional[int] = None,
    max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
    pb_path: Optional[str] = None,
    allow_sharded: bool = False,
    allow_row_major: bool = False,
) -> Tuple[Any, WeightTableSummary]:
    """Build (and optionally export to protobuf) a weight ``KvChunkAddressTable``.

    Parameters
    ----------
    slot_pads:
        Sequence of ``num_slots`` pad dicts (``slots[slot_idx][key]``). All slots must
        hold the exact same keys and tensor shapes (logical and padded) across every
        replica. DRAM buffer addresses may differ across slots, but must match across
        all chips in the same shard/replica device group for a given slot and key.
    devices:
        Single ``ttnn.MeshDevice`` or sequence of ``ttnn.MeshDevice``s matching ``slot_pads``.
    host_name:
        Host identifier registered for every ``FabricNodeId`` in the table.
    mesh_id_override:
        Optional mesh ID override applied to each ``FabricNodeId`` when distinct
        ``(mesh_id, chip_id)`` identities are needed for sender and receiver meshes.
    max_chunk_bytes:
        Maximum byte length of a single chunk entry (must be a multiple of 2048).
    pb_path:
        If given, serialize the table to this path via ``export_to_protobuf_file``.
    allow_sharded:
        When ``True``, tensors with ``PlacementShard`` mesh placements emit one
        device group per unique shard instead of requiring full mesh replication.
    allow_row_major:
        When ``True``, also accepts 64B-row-aligned ``ROW_MAJOR_LAYOUT`` tensors.
    """
    if (
        isinstance(max_chunk_bytes, bool)
        or not isinstance(max_chunk_bytes, int)
        or max_chunk_bytes <= 0
        or max_chunk_bytes % BF16_TILE_BYTES != 0
    ):
        raise ValueError(f"max_chunk_bytes must be a positive multiple of {BF16_TILE_BYTES}, got {max_chunk_bytes}")
    if not slot_pads:
        raise ValueError("slot_pads must be non-empty")

    disagg = ttnn.experimental.disaggregation
    dev_list = list(devices) if isinstance(devices, (list, tuple)) else [devices]
    if not dev_list:
        raise ValueError("devices must be non-empty")
    num_banks = _num_dram_banks(dev_list[0])
    for dev_idx, dev in enumerate(dev_list[1:], start=1):
        dev_banks = _num_dram_banks(dev)
        if dev_banks != num_banks:
            raise ValueError(
                f"devices[{dev_idx}] has {dev_banks} DRAM banks, expected {num_banks} (matching devices[0])"
            )
    keys = tuple(sorted(slot_pads[0].keys()))
    if not keys:
        raise ValueError("slot_pads[0] has no weight keys")

    fabric_nodes: List[Any] = []
    seen_nodes: set[Tuple[int, int]] = set()
    for dev in dev_list:
        for node in _fabric_node_ids_for_device(dev, mesh_id_override):
            node_key = (int(node.mesh_id), int(node.chip_id))
            if node_key in seen_nodes:
                raise ValueError(f"duplicate FabricNodeId (mesh_id={node_key[0]}, chip_id={node_key[1]}) in devices")
            seen_nodes.add(node_key)
            fabric_nodes.append(node)

    tier_sizes = _resolve_chunk_tiers(max_chunk_bytes, include_row_major_tiers=allow_row_major)
    expected_shapes: Dict[Tuple[str, int], Tuple[Tuple[int, ...], Tuple[int, ...]]] = {}
    expected_shard_groups: Dict[str, List[Tuple[int, ...]]] = {}
    digest_specs: List[Tuple[Any, ...]] = []
    group_key_to_id: Dict[Tuple[int, ...], int] = {}
    ordered_group_keys: List[Tuple[int, ...]] = []

    def _intern_group(group_key: Tuple[int, ...]) -> int:
        gid = group_key_to_id.get(group_key)
        if gid is None:
            gid = len(ordered_group_keys)
            group_key_to_id[group_key] = gid
            ordered_group_keys.append(group_key)
        return gid

    per_slot_tiers: List[Dict[int, List[Tuple[int, int, int]]]] = []
    for slot_idx, pad_dict in enumerate(slot_pads):
        if tuple(sorted(pad_dict.keys())) != keys:
            raise ValueError(f"slot {slot_idx} keys differ from slot 0")
        slot_tiers: Dict[int, List[Tuple[int, int, int]]] = {tb: [] for tb in tier_sizes}
        for key in keys:
            m_tensors = _mesh_tensors(pad_dict[key])
            if len(m_tensors) != len(dev_list):
                raise RuntimeError(
                    f"slot {slot_idx} key {key!r}: got {len(m_tensors)} mesh tensors for {len(dev_list)} devices"
                )
            for dev_idx, (dev, mesh_tensor) in enumerate(zip(dev_list, m_tensors)):
                validate_weight_tensor(key, mesh_tensor, allow_sharded=allow_sharded, allow_row_major=allow_row_major)
                t_dev = mesh_tensor.device()
                if t_dev is None or t_dev.id() != dev.id():
                    raise ValueError(
                        f"slot {slot_idx} key {key!r} device[{dev_idx}]: tensor resides on device "
                        f"{None if t_dev is None else t_dev.id()}, expected {dev.id()}"
                    )
            chip_tensors = _single_device_tensors(pad_dict[key])
            if len(chip_tensors) != len(fabric_nodes):
                raise RuntimeError(
                    f"slot {slot_idx} key {key!r}: got {len(chip_tensors)} chip tensors for {len(fabric_nodes)} nodes"
                )
            shard_groups = _shard_groups_for_pad_value(pad_dict[key], dev_list, allow_sharded=allow_sharded)
            if key not in expected_shard_groups:
                expected_shard_groups[key] = shard_groups
            elif shard_groups != expected_shard_groups[key]:
                raise ValueError(
                    f"slot {slot_idx} key {key!r}: shard groups {shard_groups} != slot 0 {expected_shard_groups[key]}"
                )
            for sg_idx, group_chip_indices in enumerate(shard_groups):
                gid = _intern_group(group_chip_indices)
                rep_ci = group_chip_indices[0]
                ref_addr = int(chip_tensors[rep_ci].buffer_address())
                for local_i, ci in enumerate(group_chip_indices):
                    ct = chip_tensors[ci]
                    validate_weight_tensor(key, ct, allow_sharded=True, allow_row_major=allow_row_major)
                    ct_shapes = (tuple(int(d) for d in ct.shape), tuple(int(d) for d in ct.padded_shape))
                    shape_key = (key, sg_idx)
                    if shape_key not in expected_shapes:
                        expected_shapes[shape_key] = ct_shapes
                    elif ct_shapes != expected_shapes[shape_key]:
                        raise ValueError(
                            f"slot {slot_idx} key {key!r} shard {sg_idx} chip {ci}: "
                            f"shape/padded_shape {ct_shapes} != slot 0 {expected_shapes[shape_key]}"
                        )
                    if local_i > 0 and int(ct.buffer_address()) != ref_addr:
                        raise RuntimeError(
                            f"slot {slot_idx} key {key!r} shard {sg_idx}: chip {ci} buffer_address "
                            f"0x{int(ct.buffer_address()):x} != chip {rep_ci} 0x{ref_addr:x} "
                            "(replicated DRAM pads must align across chips in one group)"
                        )
                tensor_tiers = _tensor_bank_chunks(chip_tensors[rep_ci], num_banks=num_banks, tier_sizes=tier_sizes)
                if slot_idx == 0:
                    rep_ct = chip_tensors[rep_ci]
                    t_layout_str = "ROW_MAJOR" if rep_ct.layout == ttnn.ROW_MAJOR_LAYOUT else "TILE"
                    if allow_sharded or allow_row_major:
                        digest_specs.append(
                            (
                                key,
                                tuple(int(d) for d in rep_ct.shape),
                                tuple(int(d) for d in rep_ct.padded_shape),
                                t_layout_str,
                                gid,
                            )
                        )
                    else:
                        digest_specs.append(
                            (
                                key,
                                tuple(int(d) for d in rep_ct.shape),
                                tuple(int(d) for d in rep_ct.padded_shape),
                            )
                        )
                for tb in tier_sizes:
                    slot_tiers[tb].extend((bank, offset, gid) for bank, offset in tensor_tiers[tb])
        per_slot_tiers.append(slot_tiers)

    active_tiers = tuple(tb for tb in tier_sizes if per_slot_tiers[0][tb])
    if not active_tiers:
        raise RuntimeError("weight table produced 0 chunks")

    tier_chunk_counts = tuple((tb, len(per_slot_tiers[0][tb])) for tb in active_tiers)
    num_chunks = sum(cnt for _, cnt in tier_chunk_counts)
    total_bytes = sum(tb * cnt for tb, cnt in tier_chunk_counts)

    configs = []
    for tb, cnt in tier_chunk_counts:
        cfg = disagg.KvChunkAddressTableConfig()
        cfg.num_layers = 1
        cfg.max_sequence_length = cnt
        cfg.num_slots = len(slot_pads)
        cfg.chunk_n_tokens = 1
        cfg.chunk_size_bytes = tb
        cfg.tensor_type = disagg.KvChunkTensorType.Snapshot
        configs.append(cfg)

    table = disagg.KvChunkAddressTable(configs)
    for node in fabric_nodes:
        table.set_fabric_node_host(node, host_name)
    table_group_ids: List[int] = [
        table.add_device_group([fabric_nodes[ci] for ci in group_key]) for group_key in ordered_group_keys
    ]

    for cfg_idx, tb in enumerate(active_tiers):
        for slot_idx, slot_tiers in enumerate(per_slot_tiers):
            for pos, (bank, offset, gid) in enumerate(slot_tiers[tb]):
                if offset < 0 or offset + tb > (1 << 32):
                    raise ValueError(
                        f"chunk offset range [0x{offset:x}, 0x{offset + tb:x}) exceeds 32-bit DRAM address space"
                    )
                loc = disagg.KvCacheLocation()
                loc.noc_addr = (int(bank) << 32) | int(offset)
                loc.size_bytes = int(tb)
                loc.device_group_index = table_group_ids[gid]
                table.set(layer=0, position=pos, slot=slot_idx, location=loc, config_id=cfg_idx)

    if pb_path is not None:
        pb_dest = Path(pb_path)
        pb_dest.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(dir=pb_dest.parent, prefix=f".{pb_dest.name}.", suffix=".tmp")
        os.close(fd)
        try:
            disagg.export_to_protobuf_file(table, tmp_path)
            os.replace(tmp_path, pb_dest)
        except BaseException:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise

    layout_digest = compute_weight_table_layout_digest(
        digest_specs,
        num_dram_banks=num_banks,
        max_chunk_bytes=max_chunk_bytes,
        allow_row_major=allow_row_major,
    )

    summary = WeightTableSummary(
        num_tensors=len(keys),
        num_slots=len(slot_pads),
        num_chunks=num_chunks,
        total_bytes=total_bytes,
        max_chunk_bytes=max_chunk_bytes,
        num_dram_banks=num_banks,
        keys=keys,
        pb_path=pb_path,
        tier_chunk_counts=tier_chunk_counts,
        layout_digest=layout_digest,
    )
    return table, summary

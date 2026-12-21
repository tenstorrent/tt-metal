# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Export DRAM-interleaved model weight staging pads as a ``KvChunkAddressTable``.

Each weight tensor is a 4D ``(1, 1, H, W)`` ``bfloat16`` ``TILE_LAYOUT``
``DRAM_MEMORY_CONFIG`` tensor, replicated across every chip in the mesh.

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

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import ttnn

from ..remote_rollout.weight_bridge import _manifest_entries, _validate_source_tensor

TILE_HEIGHT = 32
TILE_WIDTH = 32
BF16_TILE_BYTES = TILE_HEIGHT * TILE_WIDTH * 2
DEFAULT_MAX_CHUNK_BYTES = 256 * 1024
DEFAULT_CHUNK_TIERS: Tuple[int, ...] = (256 * 1024, 32 * 1024, 4 * 1024, BF16_TILE_BYTES)


@dataclass(frozen=True)
class WeightTableSummary:
    """Metadata describing an exported weight ``KvChunkAddressTable``."""

    num_tensors: int
    num_slots: int
    num_chunks: int
    total_bytes: int
    max_chunk_bytes: int
    num_dram_banks: int
    keys: Tuple[str, ...]
    pb_path: Optional[str] = None
    tier_chunk_counts: Tuple[Tuple[int, int], ...] = ()


def validate_weight_tensor(key: str, tensor: "ttnn.Tensor") -> None:
    """Validate that ``tensor`` matches the replicated bf16/TILE/DRAM-interleaved contract."""
    _validate_source_tensor(key, tensor)


def extract_weight_manifest(weights: Mapping[str, "ttnn.Tensor"]) -> List[Dict[str, Any]]:
    """Return a deterministic, JSON-serializable manifest of weight entries."""
    keys = sorted(weights.keys())
    for key in keys:
        validate_weight_tensor(key, weights[key])
    return _manifest_entries(dict(weights), keys)


def allocate_weight_pads(
    manifest: Sequence[Mapping[str, Any]],
    devices: Any,
    *,
    num_slots: int = 1,
) -> List[Dict[str, Any]]:
    """Allocate ``num_slots`` fixed-address DRAM weight staging pads.

    ``devices`` may be a single ``ttnn.MeshDevice`` (returning ``slots[slot][key] = ttnn.Tensor``)
    or a sequence of submesh ``ttnn.MeshDevice``s (returning ``slots[slot][key] = [ttnn.Tensor, ...]``).
    """
    if num_slots < 1:
        raise ValueError(f"num_slots must be >= 1, got {num_slots}")
    multi = isinstance(devices, (list, tuple))
    dev_list = list(devices) if multi else [devices]
    if not dev_list:
        raise ValueError("devices must be non-empty")

    slots: List[Dict[str, Any]] = []
    for _ in range(num_slots):
        pad_dict: Dict[str, Any] = {}
        for entry in manifest:
            key = str(entry["key"])
            shape = [int(d) for d in entry["shape"]]
            dtype = getattr(ttnn.DataType, entry["dtype"]) if "dtype" in entry else ttnn.bfloat16
            layout = getattr(ttnn.Layout, entry["layout"]) if "layout" in entry else ttnn.TILE_LAYOUT
            tensors = [
                ttnn.allocate_tensor_on_device(
                    ttnn.Shape(shape),
                    dtype,
                    layout,
                    dev,
                    ttnn.DRAM_MEMORY_CONFIG,
                )
                for dev in dev_list
            ]
            pad_dict[key] = tensors if multi else tensors[0]
        slots.append(pad_dict)
    for dev in dev_list:
        ttnn.synchronize_device(dev)
    return slots


def _num_dram_banks(device: Any) -> int:
    grid = device.dram_grid_size()
    return int(grid.x) * int(grid.y)


def _resolve_chunk_tiers(max_chunk_bytes: int) -> Tuple[int, ...]:
    """Return descending tile-aligned chunk-size tiers capped at ``max_chunk_bytes``."""
    tiers = [t for t in DEFAULT_CHUNK_TIERS if t <= max_chunk_bytes]
    if max_chunk_bytes not in tiers:
        tiers.insert(0, max_chunk_bytes)
    if BF16_TILE_BYTES not in tiers:
        tiers.append(BF16_TILE_BYTES)
    return tuple(sorted(set(tiers), reverse=True))


def _tensor_bank_chunks(
    device_tensor: "ttnn.Tensor",
    *,
    num_banks: int,
    tier_sizes: Sequence[int],
) -> Dict[int, List[Tuple[int, int]]]:
    """Decompose ``device_tensor``'s DRAM bank runs into fixed-size tiers: ``{tier_bytes: [(bank, offset), ...]}``."""
    padded = [int(d) for d in device_tensor.padded_shape]
    if len(padded) < 2 or padded[-2] % TILE_HEIGHT != 0 or padded[-1] % TILE_WIDTH != 0:
        raise ValueError(f"unexpected tile padded_shape={padded}")
    num_tiles = math.prod(padded) // (TILE_HEIGHT * TILE_WIDTH)
    base_addr = int(device_tensor.buffer_address())
    if base_addr % 64 != 0:
        raise ValueError(f"DRAM buffer_address 0x{base_addr:x} is not 64B-aligned")

    by_tier: Dict[int, List[Tuple[int, int]]] = {tb: [] for tb in tier_sizes}
    for bank in range(num_banks):
        if bank >= num_tiles:
            break
        tiles_on_bank = (num_tiles - bank + num_banks - 1) // num_banks
        remaining = tiles_on_bank * BF16_TILE_BYTES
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
    rows, cols = int(shape[0]), int(shape[1])
    nodes: List[Any] = []
    for r in range(rows):
        for c in range(cols):
            node = device.get_fabric_node_id(ttnn.MeshCoordinate(r, c))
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


def build_weight_kv_chunk_table(
    slot_pads: Sequence[Mapping[str, Any]],
    *,
    devices: Any,
    host_name: str,
    mesh_id_override: Optional[int] = None,
    max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
    pb_path: Optional[str] = None,
) -> Tuple[Any, WeightTableSummary]:
    """Build (and optionally export to protobuf) a weight ``KvChunkAddressTable``.

    Parameters
    ----------
    slot_pads:
        Sequence of ``num_slots`` pad dicts (``slots[slot_idx][key]``). All slots must
        hold the exact same keys and tensor shapes (logical and padded) across every
        replica. DRAM buffer addresses may differ across slots, but must match across
        all chips in the replicated device group for a given slot and key.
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
    """
    if max_chunk_bytes <= 0 or max_chunk_bytes % BF16_TILE_BYTES != 0:
        raise ValueError(f"max_chunk_bytes must be a positive multiple of {BF16_TILE_BYTES}, got {max_chunk_bytes}")
    if not slot_pads:
        raise ValueError("slot_pads must be non-empty")

    disagg = ttnn.experimental.disaggregation
    dev_list = list(devices) if isinstance(devices, (list, tuple)) else [devices]
    if not dev_list:
        raise ValueError("devices must be non-empty")
    num_banks = _num_dram_banks(dev_list[0])
    keys = tuple(sorted(slot_pads[0].keys()))
    if not keys:
        raise ValueError("slot_pads[0] has no weight keys")

    fabric_nodes: List[Any] = []
    for dev in dev_list:
        fabric_nodes.extend(_fabric_node_ids_for_device(dev, mesh_id_override))

    tier_sizes = _resolve_chunk_tiers(max_chunk_bytes)
    expected_shapes: Dict[str, Tuple[Tuple[int, ...], Tuple[int, ...]]] = {}
    per_slot_tiers: List[Dict[int, List[Tuple[int, int]]]] = []
    for slot_idx, pad_dict in enumerate(slot_pads):
        if tuple(sorted(pad_dict.keys())) != keys:
            raise ValueError(f"slot {slot_idx} keys differ from slot 0")
        slot_tiers: Dict[int, List[Tuple[int, int]]] = {tb: [] for tb in tier_sizes}
        for key in keys:
            for mesh_tensor in _mesh_tensors(pad_dict[key]):
                validate_weight_tensor(key, mesh_tensor)
            chip_tensors = _single_device_tensors(pad_dict[key])
            if len(chip_tensors) != len(fabric_nodes):
                raise RuntimeError(
                    f"slot {slot_idx} key {key!r}: got {len(chip_tensors)} chip tensors for {len(fabric_nodes)} nodes"
                )
            ref_addr = int(chip_tensors[0].buffer_address())
            for ci, ct in enumerate(chip_tensors):
                validate_weight_tensor(key, ct)
                ct_shapes = (tuple(int(d) for d in ct.shape), tuple(int(d) for d in ct.padded_shape))
                if key not in expected_shapes:
                    expected_shapes[key] = ct_shapes
                elif ct_shapes != expected_shapes[key]:
                    raise ValueError(
                        f"slot {slot_idx} key {key!r} chip {ci}: shape/padded_shape {ct_shapes} "
                        f"!= slot 0 {expected_shapes[key]}"
                    )
                if ci > 0 and int(ct.buffer_address()) != ref_addr:
                    raise RuntimeError(
                        f"slot {slot_idx} key {key!r}: chip {ci} buffer_address 0x{int(ct.buffer_address()):x} "
                        f"!= chip 0 0x{ref_addr:x} (replicated DRAM pads must align across chips in one group)"
                    )
            tensor_tiers = _tensor_bank_chunks(chip_tensors[0], num_banks=num_banks, tier_sizes=tier_sizes)
            for tb in tier_sizes:
                slot_tiers[tb].extend(tensor_tiers[tb])
        per_slot_tiers.append(slot_tiers)

    active_tiers = tuple(tb for tb in tier_sizes if per_slot_tiers[0][tb])
    if not active_tiers:
        raise RuntimeError("weight table produced 0 chunks")

    for slot_idx, st in enumerate(per_slot_tiers[1:], start=1):
        for tb in tier_sizes:
            if len(st[tb]) != len(per_slot_tiers[0][tb]):
                raise RuntimeError(
                    f"slot {slot_idx} tier {tb}B chunk count {len(st[tb])} != slot 0 count {len(per_slot_tiers[0][tb])}"
                )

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
    group_idx = table.add_device_group(fabric_nodes)

    for cfg_idx, tb in enumerate(active_tiers):
        for slot_idx, slot_tiers in enumerate(per_slot_tiers):
            for pos, (bank, offset) in enumerate(slot_tiers[tb]):
                loc = disagg.KvCacheLocation()
                loc.noc_addr = (int(bank) << 32) | (int(offset) & 0xFFFFFFFF)
                loc.size_bytes = int(tb)
                loc.device_group_index = group_idx
                table.set(layer=0, position=pos, slot=slot_idx, location=loc, config_id=cfg_idx)

    if pb_path is not None:
        disagg.export_to_protobuf_file(table, pb_path)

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
    )
    return table, summary

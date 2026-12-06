# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""The weight-sync wire format of ``HostWeightBridge`` and ``ThreadedWeightBridge``.

One manifest per push, then the messages of each entry (tt-train/docs/WEIGHT_TRANSFER.md §4). The bridges
move the bytes and write to the device; this module builds and checks the manifest, reads the messages of an
entry from the sender's tensors and builds the receiver's host tensors from them.
"""

from __future__ import annotations

import io
import json
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import torch
import ttnn

REPLICATED = "replicated"
SHARDED = "sharded"

_ENTRY_FIELDS = {
    REPLICATED: {"key", "placement", "shape", "dtype", "layout"},
    SHARDED: {"key", "placement", "shard_dim", "shard_shape", "shards", "dtype", "layout"},
}


def torch_save_bytes(t: torch.Tensor) -> bytes:
    buf = io.BytesIO()
    torch.save(t, buf)
    return buf.getvalue()


def torch_load_bytes(blob: bytes) -> torch.Tensor:
    return torch.load(io.BytesIO(blob), weights_only=True)


def shard_dim(key: str, tensor: "ttnn.Tensor") -> Optional[int]:
    """The tensor dim that the mesh shards, or None for a fully replicated tensor."""
    dims = [p.dim for p in tensor.tensor_topology().placements() if isinstance(p, ttnn.PlacementShard)]
    if len(dims) > 1:
        raise ValueError(f"WeightBridge: tensor {key!r} is sharded on more than one mesh axis (dims {dims}).")
    return dims[0] if dims else None


def validate_source_tensor(key: str, tensor: "ttnn.Tensor") -> None:
    """Enforce the ``Transformer.update_weights`` input contract before the wire."""
    if tensor.dtype != ttnn.bfloat16:
        raise ValueError(
            f"WeightBridge: tensor {key!r} has dtype={tensor.dtype}, expected ttnn.bfloat16 "
            "(Transformer.update_weights requires bfloat16)."
        )
    if tensor.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"WeightBridge: tensor {key!r} has layout={tensor.layout}, expected ttnn.TILE_LAYOUT.")
    if tensor.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
        raise ValueError(
            f"WeightBridge: tensor {key!r} is not in DRAM_MEMORY_CONFIG "
            f"(memory_config={tensor.memory_config()}). Move the parameter to DRAM-interleaved before "
            "sending; sharded L1 is not supported."
        )
    shard_dim(key, tensor)


def coords_of(shape: List[int]) -> List[List[int]]:
    rows, cols = shape
    return [[r, c] for r in range(rows) for c in range(cols)]


def local_shape(entry: dict) -> List[int]:
    """The shape of each message of ``entry``, which is the shape on each device."""
    return entry["shape"] if entry["placement"] == REPLICATED else entry["shard_shape"]


def build_manifest(weights: Dict[str, "ttnn.Tensor"], mesh_shape: Any, **fields: Any) -> dict:
    """The manifest of ``weights`` on a mesh of ``mesh_shape``, keys sorted; each entry's placement is its tensor's."""
    mesh_shape = list(mesh_shape)
    coords = coords_of(mesh_shape)
    entries = []
    for key in sorted(weights):
        tensor = weights[key]
        dim = shard_dim(key, tensor)
        entry: Dict[str, Any] = {"key": key}
        if dim is None:
            entry.update(placement=REPLICATED, shape=[int(d) for d in tensor.shape])
        else:
            entry.update(
                placement=SHARDED,
                shard_dim=dim,
                shard_shape=[int(d) for d in tensor.shape],
                shards=[{"coord": c} for c in coords],
            )
        entry.update(dtype=tensor.dtype.name, layout=tensor.layout.name)
        entries.append(entry)
    return {**fields, "mesh_shape": mesh_shape, "entries": entries}


def check_manifest(manifest: dict, submesh_shape: List[int]) -> None:
    """Refuse a malformed manifest, or one whose shards do not cover ``submesh_shape``, before anything is written."""
    want = sorted(map(tuple, coords_of(submesh_shape)))
    for e in manifest["entries"]:
        key, placement = e.get("key"), e.get("placement")
        fields = _ENTRY_FIELDS.get(placement)
        if fields is None:
            raise RuntimeError(
                f"WeightBridge: {key!r} has placement {placement!r}, expected {REPLICATED!r} or {SHARDED!r}"
            )
        if set(e) != fields:
            raise RuntimeError(
                f"WeightBridge: {key!r} is {placement} with fields {sorted(e)}, expected {sorted(fields)}"
            )
        if placement == REPLICATED:
            continue
        dim = e["shard_dim"]
        if type(dim) is not int or not 0 <= dim < len(e["shard_shape"]):
            raise RuntimeError(f"WeightBridge: {key!r} has shard_dim {dim!r}")
        coords = sorted(tuple(s["coord"]) for s in e["shards"])
        if manifest.get("mesh_shape") != submesh_shape or coords != want:
            raise RuntimeError(
                f"WeightBridge: {key!r} lists shards {e['shards']} of mesh {manifest.get('mesh_shape')}, "
                f"but the rollout submesh is {submesh_shape}"
            )


def read_manifest(body: bytes, submeshes: List[Any]) -> dict:
    """Parse a manifest message and check it against every receiving submesh."""
    manifest = json.loads(body.decode("utf-8"))
    for submesh in submeshes:
        check_manifest(manifest, list(submesh.shape))
    return manifest


def _entry_coords(entry: dict) -> List[List[int]]:
    return [s["coord"] for s in entry["shards"]] if entry["placement"] == SHARDED else [[0, 0]]


def entry_messages(tensor: "ttnn.Tensor", entry: dict, cq_id: Optional[int] = None) -> Iterator[bytes]:
    """The messages of ``entry`` read from ``tensor``: its chunks in ``shards`` order, or device (0, 0)'s copy.

    With ``cq_id``, the read is issued on that command queue and waited for with an event on it.
    """
    coords = [ttnn.MeshCoordinate(*c) for c in _entry_coords(entry)]
    chunks = tensor.cpu_shards(coords, blocking=cq_id is None, cq_id=cq_id)
    if cq_id is not None:
        ttnn.event_synchronize(ttnn.record_event(tensor.device(), cq_id))
    for chunk in chunks:
        yield torch_save_bytes(ttnn.to_torch(chunk))


def _host_tensor(entry: dict, chunks: List["ttnn.Tensor"], submesh: Any) -> "ttnn.Tensor":
    """The multi-device host tensor of ``entry`` for ``submesh``, labelled with the entry's placement."""
    coords = coords_of(list(submesh.shape))
    if entry["placement"] == REPLICATED:
        by_coord = {ttnn.MeshCoordinate(*c): chunks[0] for c in coords}
        placements = [ttnn.PlacementReplicate(), ttnn.PlacementReplicate()]
    else:
        by_coord = {ttnn.MeshCoordinate(*c): chunk for c, chunk in zip(_entry_coords(entry), chunks)}
        placements = [ttnn.PlacementReplicate(), ttnn.PlacementShard(entry["shard_dim"])]
    topology = ttnn.TensorTopology(submesh.shape, placements, [ttnn.MeshCoordinate(*c) for c in coords])
    return ttnn.from_local_host_shards(by_coord, submesh, topology)


def receive_entries(
    manifest: dict, recv_blob: Callable[[], bytes], submeshes: List[Any]
) -> Iterator[Tuple[dict, List["ttnn.Tensor"]]]:
    """For each entry, read its messages with ``recv_blob`` and yield it with one host tensor per submesh."""
    for entry in manifest["entries"]:
        dtype, layout = getattr(ttnn.DataType, entry["dtype"]), getattr(ttnn.Layout, entry["layout"])
        chunks = [
            ttnn.from_torch(torch_load_bytes(recv_blob()), dtype=dtype, layout=layout) for _ in _entry_coords(entry)
        ]
        yield entry, [_host_tensor(entry, chunks, submesh) for submesh in submeshes]

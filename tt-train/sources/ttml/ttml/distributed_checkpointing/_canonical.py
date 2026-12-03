# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Canonical arrays on the host, from a live model or from a checkpoint directory.

The canonical array of a parameter is what a single-device, TP=1 instance of the same model holds (see ``_layouts``):
a fused projection's segments in segment order, a padded vocab weight without its padding rows. Exporters to other
formats (HuggingFace, PEFT) read parameters through these functions, so they never deal with how a run was
parallelised.

``canonical_parameters`` reads each parameter of a live model to the host as ``save`` reads it, one device of each
replica group, and maps it through its declared layout. ``iter_canonical`` reads the same arrays from a saved
checkpoint without a device: every chunk of a key is read from its data file into the global device-layout array, and
the transform the index recorded for the key maps that to the canonical array. Both hold one tensor at a time.

Arrays keep the rank and dtype the tensor has in ttml (a linear weight is ``[1, 1, out, in]``; bfloat16 comes back as
``ml_dtypes.bfloat16``).
"""

from __future__ import annotations

import os
import zlib
from math import prod
from typing import Iterable, Iterator

import ml_dtypes
import numpy as np
import ttnn

from ._boxes import Box
from ._errors import CheckpointError, LayoutError, MissingKeyError
from ._index import Entry, Index, read_index
from ._layouts import Identity
from ._planner import _checked_groups
from ._safetensors import pread_all, read_file_header
from ._save import _logical_bytes
from ._state_dict import NATIVE, NUMPY_CARRIERS, LiveTensor, collect_model

MODEL_PREFIX = "model/"

# The dtype a reader hands back for a stored carrier: bfloat16 is stored as its raw uint16 bits.
_RESULT_DTYPES = {"BF16": np.dtype(ml_dtypes.bfloat16)}


def to_canonical(device: np.ndarray, transform, canonical_shape) -> np.ndarray:
    """The canonical array that the global device-layout array ``device`` holds under ``transform``: ``device`` itself
    under the identity, which most tensors have, and a new array otherwise.

    Every element of the canonical array must be written by exactly the pieces the transform returns; a transform
    that leaves a gap is a ``LayoutError`` rather than an array with garbage in it."""
    canonical_shape = tuple(int(n) for n in canonical_shape)
    if isinstance(transform, Identity):
        if tuple(device.shape) != canonical_shape:
            raise LayoutError(
                f"Identity holds a {list(device.shape)} array, not a canonical {list(canonical_shape)} array"
            )
        return device
    out = np.empty(canonical_shape, dtype=device.dtype)
    written = 0
    for dev, can in transform.to_canonical(Box.whole(device.shape)):
        out[can.slices()] = device[dev.slices()]
        written += can.volume
    if written != prod(canonical_shape):
        raise LayoutError(
            f"{type(transform).__name__} maps {written} elements of a {list(device.shape)} array onto a canonical "
            f"{list(canonical_shape)} array of {prod(canonical_shape)}"
        )
    return out


def _carrier(key: str, dtype: str):
    try:
        return NUMPY_CARRIERS[dtype]
    except KeyError:
        raise CheckpointError(f"{key}: unsupported dtype {dtype}") from None


def _as_result(array: np.ndarray, dtype: str) -> np.ndarray:
    result_dtype = _RESULT_DTYPES.get(dtype)
    return array.view(result_dtype) if result_dtype is not None else array


def _read_shards(value, mesh_coords: list[tuple[int, ...]]) -> list:
    """The shards of the device tensor ``value`` at ``mesh_coords``, read to the host in one batch as single-device
    host tensors (``save`` reads them the same way)."""
    return value.cpu_shards([ttnn.MeshCoordinate(list(coord)) for coord in mesh_coords])


def _read_live(live: LiveTensor) -> np.ndarray:
    """The global device-layout array of a live tensor, assembled on the host from one device of each replica group.

    The label says which devices hold the same box of the global array: a replicated weight is read from one device,
    a TP-sharded one from one device per shard. The devices must belong to this process (one host)."""
    info = live.info
    carrier = _carrier(info.key, info.dtype)
    chunks = [group[0] for group in _checked_groups(info).values()]
    shards = _read_shards(live.tensor.get_value(NATIVE), [chunk.mesh_coord for chunk in chunks])
    out = np.empty(info.global_shape, dtype=carrier)
    for chunk, shard in zip(chunks, shards):
        # Row-major on the host holds exactly the logical bytes: the tile padding is gone.
        row_major = shard.to(ttnn.ROW_MAJOR_LAYOUT)
        data = row_major.host_buffer().get_shard(ttnn.MeshCoordinate(0, 0))  # its one shard
        view = _logical_bytes(np.from_dlpack(data), chunk.box.sizes, info.itemsize)
        out[chunk.box.slices()] = view.reshape(-1).view(np.uint8).view(carrier).reshape(chunk.box.sizes)
    return _as_result(out, info.dtype)


def canonical_parameters(model, names: Iterable[str] | None = None) -> Iterator[tuple[str, np.ndarray]]:
    """``(name, canonical array)`` for every parameter of the live ``model``, in ``model.parameters()`` order.

    ``name`` is the parameter's name as ``model.parameters()`` gives it; ``names`` keeps only those. Each parameter is
    read to the host as ``save`` reads it, one device of each replica group, so DP, FSDP and TP models on this host
    all work and a replicated weight is read once; then its declared layout puts it in canonical order. One parameter
    is held on the host at a time. Buffers are not parameters and are skipped."""
    params = [live for live in collect_model(model) if live.info.role == "param"]
    if names is not None:
        wanted = set(names)
        missing = wanted - {live.key[len(MODEL_PREFIX) :] for live in params}
        if missing:
            raise MissingKeyError(f"the model has no parameters named {sorted(missing)}")
        params = [live for live in params if live.key[len(MODEL_PREFIX) :] in wanted]
    for live in params:
        yield live.key[len(MODEL_PREFIX) :], to_canonical(
            _read_live(live), live.info.transform, live.info.canonical_shape
        )


def _read_chunks(ckpt_dir: str, index: Index, entry: Entry) -> np.ndarray:
    """The global device-layout array of ``entry``, assembled on the host from its chunks."""
    carrier = _carrier(entry.key, entry.dtype)
    out = np.empty(entry.global_shape, dtype=carrier)
    covered = 0
    data_starts: dict[int, int] = {}
    for chunk in entry.chunks:
        path = os.path.join(ckpt_dir, index.files[chunk.file].path)
        if chunk.file not in data_starts:
            data_starts[chunk.file] = read_file_header(path)[1]
        fd = os.open(path, os.O_RDONLY)
        try:
            raw = pread_all(fd, chunk.nbytes, data_starts[chunk.file] + chunk.data_offset)
        finally:
            os.close(fd)
        if zlib.crc32(raw) != chunk.crc32:
            raise CheckpointError(f"{entry.key}: chunk at {list(chunk.box.offsets)} in {path} fails its checksum")
        out[chunk.box.slices()] = np.frombuffer(raw, dtype=carrier).reshape(chunk.box.sizes)
        covered += chunk.box.volume
    if covered != prod(entry.global_shape):
        raise CheckpointError(
            f"{entry.key}: its chunks cover {covered} of the {prod(entry.global_shape)} elements of "
            f"{list(entry.global_shape)}"
        )
    return _as_result(out, entry.dtype)


def iter_canonical(
    ckpt_dir: str, prefix: str = MODEL_PREFIX, role: str | None = "param"
) -> Iterator[tuple[str, np.ndarray]]:
    """``(key without prefix, canonical array)`` for every entry whose key starts with ``prefix`` and, unless ``role``
    is None, whose role is ``role`` ("param", "buffer" or "optimizer_state"), in sorted key order, read on the host
    with no device. The index is read once; each entry's bytes are read only when it is reached, and entries left out
    (the optimizer state, by default) are never read. One array is held at a time."""
    index = read_index(ckpt_dir)
    for key in sorted(index.entries):
        entry = index.entries[key]
        if not key.startswith(prefix) or (role is not None and entry.role != role):
            continue
        yield key[len(prefix) :], to_canonical(
            _read_chunks(ckpt_dir, index, entry), entry.transform, entry.canonical_shape
        )

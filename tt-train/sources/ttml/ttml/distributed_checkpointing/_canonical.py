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
``assign_canonical`` goes the other way: it writes canonical arrays (an adapter read from a PEFT file, say) into a live
model of any parallelism, through ``from_canonical``, the inverse of ``to_canonical``.

Arrays keep the rank and dtype the tensor has in ttml (a linear weight is ``[1, 1, out, in]``; bfloat16 comes back as
``ml_dtypes.bfloat16``).
"""

from __future__ import annotations

import os
import struct
import zlib
from collections.abc import Iterable, Iterator, Mapping
from math import prod

import ml_dtypes
import numpy as np
import ttnn

import ttml

from ._boxes import Box, boxes_tile
from ._errors import CheckpointError, CoverageError, IncompleteCheckpointError, LayoutError, MissingKeyError
from ._index import Entry, Index, read_index
from ._layouts import Identity
from ._planner import _checked_groups
from ._safetensors import ITEMSIZE, pread_all
from ._save import _logical_bytes
from ._state_dict import NATIVE, NUMPY_CARRIERS, LiveTensor, collect_model, local_coords, reshard_fsdp_modules

MODEL_PREFIX = "model/"

# The dtype a reader hands back for a stored carrier: bfloat16 is stored as its raw uint16 bits.
_RESULT_DTYPES = {"BF16": np.dtype(ml_dtypes.bfloat16)}
_ASSIGN_DTYPES = {ttnn.DataType.FLOAT32: np.float32, ttnn.DataType.BFLOAT16: ml_dtypes.bfloat16}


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


def _read_live(live: LiveTensor, local: set[tuple[int, ...]]) -> np.ndarray:
    """The global device-layout array of a live tensor, assembled on the host from one local device of each replica
    group.

    The label says which devices hold the same box of the global array: a replicated weight is read from one device,
    a TP-sharded one from one device per shard. Every replica group must have a device on this host."""
    info = live.info
    carrier = _carrier(info.key, info.dtype)
    chunks = []
    for group_key, group in _checked_groups(info).items():
        owned = next((chunk for chunk in group if chunk.mesh_coord in local), None)
        if owned is None:
            raise CheckpointError(
                f"{info.key}: replica group {group_key} is not held on this host; canonical_parameters requires "
                f"every shard to be local (use iter_canonical on a saved checkpoint for multi-host models)"
            )
        chunks.append(owned)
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
    reshard_fsdp_modules(model)
    params = [live for live in collect_model(model) if live.info.role == "param"]
    if names is not None:
        wanted = set(names)
        missing = wanted - {live.key[len(MODEL_PREFIX) :] for live in params}
        if missing:
            raise MissingKeyError(f"the model has no parameters named {sorted(missing)}")
        params = [live for live in params if live.key[len(MODEL_PREFIX) :] in wanted]
    local = set(local_coords())
    for live in params:
        yield live.key[len(MODEL_PREFIX) :], to_canonical(
            _read_live(live, local), live.info.transform, live.info.canonical_shape
        )


def from_canonical(canonical: np.ndarray, transform, global_shape) -> np.ndarray:
    """The global device-layout array that holds ``canonical`` under ``transform``: the inverse of ``to_canonical``.
    Returns ``canonical`` itself under the identity. Rows the transform pads with (a vocab rounded up for TP) are
    zeros. A shape mismatch or a transform that does not place every element of ``canonical`` is a ``LayoutError``."""
    global_shape = tuple(int(n) for n in global_shape)
    expected = transform.canonical_shape(global_shape)
    if tuple(canonical.shape) != expected:
        raise LayoutError(
            f"{type(transform).__name__}: canonical array has shape {list(canonical.shape)}, expected "
            f"{list(expected)} for global shape {list(global_shape)}"
        )
    if isinstance(transform, Identity):
        return canonical
    out = np.zeros(global_shape, dtype=canonical.dtype)
    written = 0
    for can, dev in transform.from_canonical(Box.whole(canonical.shape)):
        out[dev.slices()] = canonical[can.slices()]
        written += can.volume
    if written != canonical.size:
        raise LayoutError(
            f"{type(transform).__name__} places {written} of the {canonical.size} elements of a canonical "
            f"{list(canonical.shape)} array"
        )
    return out


def assign_canonical(model, arrays: Mapping[str, np.ndarray]) -> None:
    """Write canonical ``arrays`` (``{name: array}``, names as ``model.parameters()`` gives them) into the live
    ``model``: the inverse of ``canonical_parameters``. Each array is laid out for its parameter's parallelism (a fused
    weight's segments interleaved per TP shard, a padded vocab with zero padding rows) and distributed as the
    parameter is, every device getting its own piece. Every array is checked before any parameter is written."""
    fsdp_states = reshard_fsdp_modules(model)
    live = {lt.key[len(MODEL_PREFIX) :]: lt for lt in collect_model(model) if lt.info.role == "param"}
    if missing := sorted(set(arrays) - set(live)):
        raise MissingKeyError(f"the model has no parameters named {missing}")
    canonical = {}
    for name, array in arrays.items():
        lt = live[name]
        info = lt.info
        dtype = lt.tensor.dtype()
        if dtype not in _ASSIGN_DTYPES:
            raise CheckpointError(
                f"{name}: assign_canonical supports FLOAT32 and BFLOAT16 parameters, not {dtype}"
            )
        arr = np.asarray(array)
        if arr.ndim > len(info.canonical_shape):
            raise LayoutError(f"{name}: a {list(arr.shape)} array for a canonical {list(info.canonical_shape)}")
        padded = (1,) * (len(info.canonical_shape) - arr.ndim) + arr.shape
        if padded != info.canonical_shape:
            raise LayoutError(f"{name}: a {list(arr.shape)} array for a canonical {list(info.canonical_shape)}")
        if arr.dtype != np.dtype(ml_dtypes.bfloat16) and not (
            np.issubdtype(arr.dtype, np.number) or arr.dtype == np.bool_
        ):
            raise CheckpointError(f"{name}: cannot convert array of dtype {arr.dtype} to {dtype}")
        canonical[name] = arr.reshape(info.canonical_shape)
    for state in fsdp_states:
        state._cached_shards.clear()
    for name, array in canonical.items():
        tensor, info = live[name].tensor, live[name].info
        value = tensor.get_value(NATIVE)
        device = from_canonical(array, info.transform, info.global_shape)
        ttml.autograd.assign_numpy(
            tensor, device, layout=value.layout, mapper=ttml.Sharding.from_tensor(tensor).derive_mapper()
        )


def _open_data_file(ckpt_dir: str, index: Index, file_index: int) -> tuple[int, int, str]:
    """Open one safetensors data file, verify its size and header length, and return ``(fd, data_start, path)``."""
    record = index.files[file_index]
    path = os.path.join(ckpt_dir, record.path)
    if not os.path.isfile(path):
        raise CheckpointError(f"data file {path} listed in the index is missing")
    fd = os.open(path, os.O_RDONLY)
    try:
        size = os.fstat(fd).st_size
        if size != record.nbytes:
            raise IncompleteCheckpointError(
                f"data file {path} is {size} bytes but the index records {record.nbytes}; the checkpoint is "
                "truncated or corrupt"
            )
        if size < 8:
            raise IncompleteCheckpointError(f"data file {path} is {size} bytes; too short for a safetensors header")
        (length,) = struct.unpack("<Q", pread_all(fd, 8, 0))
        if 8 + length > size:
            raise IncompleteCheckpointError(
                f"data file {path} declares a {length}-byte header but is {size} bytes; the checkpoint is corrupt"
            )
        return fd, 8 + length, path
    except BaseException:
        os.close(fd)
        raise


def _read_chunks(
    ckpt_dir: str, index: Index, entry: Entry, files: dict[int, tuple[int, int, str]]
) -> np.ndarray:
    """The global device-layout array of ``entry``, assembled on the host from its chunks."""
    carrier = _carrier(entry.key, entry.dtype)
    itemsize = ITEMSIZE[entry.dtype]
    if not boxes_tile([chunk.box for chunk in entry.chunks], Box.whole(entry.global_shape)):
        raise CoverageError(
            f"{entry.key}: the checkpoint's {len(entry.chunks)} chunks do not tile its global shape "
            f"{list(entry.global_shape)}; the index is inconsistent"
        )
    out = np.empty(entry.global_shape, dtype=carrier)
    for chunk in entry.chunks:
        expected_nbytes = chunk.box.volume * itemsize
        if chunk.nbytes != expected_nbytes:
            raise CheckpointError(
                f"{entry.key}: chunk at {list(chunk.box.offsets)} records {chunk.nbytes} bytes, expected "
                f"{expected_nbytes} for shape {list(chunk.box.sizes)} of {entry.dtype}"
            )
        if chunk.data_offset < 0:
            raise IncompleteCheckpointError(
                f"{entry.key}: chunk at {list(chunk.box.offsets)} has negative data_offset {chunk.data_offset}"
            )
        if chunk.file not in files:
            files[chunk.file] = _open_data_file(ckpt_dir, index, chunk.file)
        fd, data_start, path = files[chunk.file]
        try:
            raw = pread_all(fd, chunk.nbytes, data_start + chunk.data_offset)
        except EOFError as err:
            raise IncompleteCheckpointError(
                f"{entry.key}: chunk at {list(chunk.box.offsets)} in {path} reaches past end of file"
            ) from err
        if zlib.crc32(raw) != chunk.crc32:
            raise CheckpointError(f"{entry.key}: chunk at {list(chunk.box.offsets)} in {path} fails its checksum")
        out[chunk.box.slices()] = np.frombuffer(raw, dtype=carrier).reshape(chunk.box.sizes)
    return _as_result(out, entry.dtype)


def iter_canonical(
    ckpt_dir: str, prefix: str = MODEL_PREFIX, role: str | None = "param", names: Iterable[str] | None = None
) -> Iterator[tuple[str, np.ndarray]]:
    """``(key without prefix, canonical array)`` for every entry whose key starts with ``prefix`` and, unless ``role``
    is None, whose role is ``role`` ("param", "buffer" or "optimizer_state"), in sorted key order, read on the host
    with no device. ``names`` (keys without the prefix) keeps only those; naming one the checkpoint lacks raises
    ``MissingKeyError`` before anything is read. The index is read once; each entry's bytes are read only when it is
    reached, and entries left out (the optimizer state, by default) are never read. One array is held at a time."""
    index = read_index(ckpt_dir)
    keys = [
        key
        for key in sorted(index.entries)
        if key.startswith(prefix) and (role is None or index.entries[key].role == role)
    ]
    if names is not None:
        wanted = set(names)
        if missing := sorted(wanted - {key[len(prefix) :] for key in keys}):
            raise MissingKeyError(f"the checkpoint has no {prefix!r} entries named {missing}")
        keys = [key for key in keys if key[len(prefix) :] in wanted]
    files: dict[int, tuple[int, int, str]] = {}
    try:
        for key in keys:
            entry = index.entries[key]
            yield key[len(prefix) :], to_canonical(
                _read_chunks(ckpt_dir, index, entry, files), entry.transform, entry.canonical_shape
            )
    finally:
        for fd, _, _ in files.values():
            os.close(fd)

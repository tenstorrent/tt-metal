# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Canonical arrays on the host, from a live model or from a checkpoint directory.

The canonical array of a parameter is what a single-device, TP=1 instance of the same model holds (see ``_layouts``):
a fused projection's segments in segment order, a padded vocab weight that declares its logical extent, without its
padding rows. Exporters to other formats (HuggingFace, PEFT) read parameters through these functions, so they never
deal with how a run was parallelised.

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

import json
import os
import zlib
from collections.abc import Iterable, Iterator, Mapping
from math import prod

import ml_dtypes
import numpy as np
import ttnn

from ._boxes import Box
from ._coordinator import current_group
from ._errors import (
    CheckpointError,
    DtypeMismatchError,
    IncompleteCheckpointError,
    LayoutError,
    MissingKeyError,
    ShapeMismatchError,
    UnexpectedKeyError,
)
from ._index import Entry, Index, open_data_file, read_index
from ._layouts import Identity
from ._load import _place, check_chunk_crc
from ._planner import _checked_groups, check_chunk_coverage
from ._safetensors import pread_all
from ._state_dict import (
    DTYPE_NAMES,
    LOGICAL_DTYPES,
    MODEL_PREFIX,
    NATIVE,
    NUMPY_CARRIERS,
    LiveTensor,
    check_canonical_fusion,
    check_fsdp_resharded,
    check_label_unchanged,
    collect_model,
    is_fused_name,
    local_coords,
    logical_bytes,
    mesh_device,
    reshard_fsdp_modules,
)
from ._topology import Chunk, chunk_boxes, crc31

_ASSIGN_DTYPES = frozenset({"BF16", "F32"})
_VALID_ROLES = frozenset({"param", "buffer", "optimizer_state"})


def _validate_names(names: Iterable[str] | None) -> set[str] | None:
    if names is None:
        return None
    if isinstance(names, (str, bytes)):
        raise TypeError(f"names must be an iterable of parameter names, not {type(names).__name__}")
    return set(names)


def to_canonical(device: np.ndarray, transform, canonical_shape) -> np.ndarray:
    """The canonical array that the global device-layout array ``device`` holds under ``transform``: ``device`` itself
    under the identity, which most tensors have, and a new array otherwise.

    Every element of the canonical array must be written by exactly the pieces the transform returns; a transform
    that leaves a gap is a ``LayoutError`` rather than an array with garbage in it."""
    canonical_shape = tuple(int(n) for n in canonical_shape)
    expected = transform.canonical_shape(device.shape)
    if expected != canonical_shape:
        raise LayoutError(
            f"{type(transform).__name__} maps a {list(device.shape)} array to canonical {list(expected)}, not "
            f"{list(canonical_shape)}"
        )
    if isinstance(transform, Identity):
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
    target = LOGICAL_DTYPES[dtype]
    return array.view(target) if array.dtype != target else array


def _read_shards(value, mesh_coords: list[tuple[int, ...]]) -> list:
    """The shards of the device tensor ``value`` at ``mesh_coords``, read to the host in one batch as single-device
    host tensors (``save`` reads them the same way)."""
    return value.cpu_shards([ttnn.MeshCoordinate(list(coord)) for coord in mesh_coords])


def _local_chunks(live: LiveTensor, local: set[tuple[int, ...]]) -> list[Chunk]:
    """One local chunk per replica group of ``live``, or ``CheckpointError`` when a replica group lives on another
    host."""
    info = live.info
    chunks: list[Chunk] = []
    for group_key, group in _checked_groups(info).items():
        owned = next((chunk for chunk in group if chunk.mesh_coord in local), None)
        if owned is None:
            raise CheckpointError(
                f"{info.key}: replica group {group_key} is not held on this host; canonical_parameters requires "
                f"every shard to be local (use iter_canonical on a saved checkpoint for multi-host models)"
            )
        chunks.append(owned)
    return chunks


def _read_live(live: LiveTensor, chunks: list[Chunk]) -> np.ndarray:
    """The global device-layout array of a live tensor, assembled on the host from ``chunks`` (one local device of
    each replica group)."""
    info = live.info
    carrier = _carrier(info.key, info.dtype)
    shards = _read_shards(live.tensor.get_value(NATIVE), [chunk.mesh_coord for chunk in chunks])
    out = np.empty(info.global_shape, dtype=carrier)
    for chunk, shard in zip(chunks, shards):
        # Row-major on the host holds exactly the logical bytes: the tile padding is gone.
        row_major = shard.to(ttnn.ROW_MAJOR_LAYOUT)
        data = row_major.host_buffer().get_shard(ttnn.MeshCoordinate(0, 0))  # its one shard
        view = logical_bytes(np.from_dlpack(data), chunk.box.sizes, info.itemsize)
        out[chunk.box.slices()] = view.reshape(-1).view(np.uint8).view(carrier).reshape(chunk.box.sizes)
    return _as_result(out, info.dtype)


def canonical_parameters(model, names: Iterable[str] | None = None) -> Iterator[tuple[str, np.ndarray]]:
    """``(name, canonical array)`` for every parameter of the live ``model``, in ``model.parameters()`` order.

    ``name`` is the parameter's name as ``model.parameters()`` gives it; ``names`` keeps only those. Each parameter is
    read to the host as ``save`` reads it, one device of each replica group, so DP, FSDP and TP models on this host
    all work and a replicated weight is read once; then its declared layout puts it in canonical order. One parameter
    is held on the host at a time. Buffers are not parameters and are skipped. This is a pure read (any subset of ranks
    may call it); FSDP modules left gathered must be resharded on every rank first."""
    wanted = _validate_names(names)
    check_fsdp_resharded(model)
    params = [live for live in collect_model(model) if live.info.role == "param"]
    if wanted is not None:
        missing = wanted - {live.key[len(MODEL_PREFIX) :] for live in params}
        if missing:
            raise MissingKeyError(f"the model has no parameters named {sorted(missing)}")
        params = [live for live in params if live.key[len(MODEL_PREFIX) :] in wanted]
    for live in params:
        check_canonical_fusion(live.key, live.info.transform, live.info.tp_split, fused_name=live.fused_name)
    local = set(local_coords())
    planned = [(live, _local_chunks(live, local)) for live in params]
    for live, chunks in planned:
        yield (
            live.key[len(MODEL_PREFIX) :],
            to_canonical(_read_live(live, chunks), live.info.transform, live.info.canonical_shape),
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
    parameter is, every device getting its own piece. Every array is checked before any parameter is written.

    Collective under ``tt-run``: every rank must call ``assign_canonical`` with the same ``(name, shape, dtype)``
    arrays in the same order; ranks agree on a hash of that list before any FSDP reshard or device write."""
    group = current_group()

    def check_arrays() -> tuple[dict[str, np.ndarray], list[tuple[str, tuple[int, ...], str]]]:
        converted: dict[str, np.ndarray] = {}
        signature: list[tuple[str, tuple[int, ...], str]] = []
        for name, array in arrays.items():
            arr = np.asarray(array)
            converted[name] = arr
            signature.append((name, arr.shape, str(arr.dtype)))
        return converted, signature

    converted, signature = group.phase("checking the arrays", check_arrays)
    group.agree(
        "the arrays to assign (names, shapes and dtypes, in order)",
        crc31(json.dumps(signature, separators=(",", ":"))),
        shown=signature,
    )

    def collect_and_validate():
        fsdp_states = reshard_fsdp_modules(model)
        live = {lt.key[len(MODEL_PREFIX) :]: lt for lt in collect_model(model) if lt.info.role == "param"}
        if unknown := sorted(set(converted) - set(live)):
            raise UnexpectedKeyError(f"the model has no parameters named {unknown}")
        canonical = {}
        for name, arr in converted.items():
            lt = live[name]
            info = lt.info
            check_canonical_fusion(lt.key, info.transform, info.tp_split, fused_name=lt.fused_name)
            dtype = lt.tensor.dtype()
            if DTYPE_NAMES.get(dtype) not in _ASSIGN_DTYPES:
                supported = ", ".join(sorted(_ASSIGN_DTYPES))
                raise DtypeMismatchError(f"{name}: assign_canonical supports {supported} parameters, not {dtype}")
            if (
                arr.ndim > len(info.canonical_shape)
                or (1,) * (len(info.canonical_shape) - arr.ndim) + arr.shape != info.canonical_shape
            ):
                raise ShapeMismatchError(
                    f"{name}: a {list(arr.shape)} array for a canonical {list(info.canonical_shape)}"
                )
            if arr.dtype != ml_dtypes.bfloat16 and not (
                np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.bool_
            ):
                raise DtypeMismatchError(f"{name}: cannot convert array of dtype {arr.dtype} to {dtype}")
            canonical[name] = arr.reshape(info.canonical_shape)
        return fsdp_states, live, canonical

    fsdp_states, live, canonical = group.phase("validating the arrays against the model", collect_and_validate)

    def place() -> None:
        for state in fsdp_states:
            state._cached_shards.clear()
        device = mesh_device()
        local = set(local_coords())
        for name, array in canonical.items():
            lt = live[name]
            info = lt.info
            typed = array.astype(LOGICAL_DTYPES[info.dtype], copy=False)
            global_array = from_canonical(typed, info.transform, info.global_shape)
            carrier = _carrier(info.key, info.dtype)
            shards: dict[tuple[int, ...], np.ndarray] = {}
            for chunk in chunk_boxes(info.label, info.local_shape):
                if chunk.mesh_coord in local and chunk.group not in shards:
                    shards[chunk.group] = np.ascontiguousarray(global_array[chunk.box.slices()]).view(carrier)
            _place(lt, shards, device, local)
            check_label_unchanged(lt, "after set_value")

    group.phase("placing the parameters", place)


def _read_chunks(ckpt_dir: str, index: Index, entry: Entry, files: dict[int, tuple[int, int, str]]) -> np.ndarray:
    """The global device-layout array of ``entry``, assembled on the host from its chunks."""
    carrier = _carrier(entry.key, entry.dtype)
    check_chunk_coverage(entry)
    out = np.empty(entry.global_shape, dtype=carrier)
    for chunk_index, chunk in enumerate(entry.chunks):
        if chunk.file not in files:
            files[chunk.file] = open_data_file(ckpt_dir, index.files[chunk.file])
        fd, data_start, path = files[chunk.file]
        try:
            raw = pread_all(fd, chunk.nbytes, data_start + chunk.data_offset)
        except EOFError as err:
            raise IncompleteCheckpointError(
                f"{entry.key}: chunk at {list(chunk.box.offsets)} in {path} reaches past end of file"
            ) from err
        check_chunk_crc(entry, chunk_index, zlib.crc32(raw), path)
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
    if role is not None and role not in _VALID_ROLES:
        raise ValueError(f"role must be None or one of {sorted(_VALID_ROLES)}, got {role!r}")
    wanted = _validate_names(names)
    index = read_index(ckpt_dir)
    keys = [
        key
        for key in sorted(index.entries)
        if key.startswith(prefix) and (role is None or index.entries[key].role == role)
    ]
    if wanted is not None:
        if missing := sorted(wanted - {key[len(prefix) :] for key in keys}):
            raise MissingKeyError(f"the checkpoint has no {prefix!r} entries named {missing}")
        keys = [key for key in keys if key[len(prefix) :] in wanted]
    for key in keys:
        entry = index.entries[key]
        check_canonical_fusion(
            key, entry.transform, entry.tp_split, fused_name=entry.role != "buffer" and is_fused_name(key)
        )
    files: dict[int, tuple[int, int, str]] = {}
    try:
        for key in keys:
            entry = index.entries[key]
            yield (
                key[len(prefix) :],
                to_canonical(_read_chunks(ckpt_dir, index, entry, files), entry.transform, entry.canonical_shape),
            )
    finally:
        for fd, _, _ in files.values():
            os.close(fd)

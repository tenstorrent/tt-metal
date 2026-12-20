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
from collections.abc import Iterable, Iterator, KeysView, Mapping, Set as AbstractSet
from math import prod

import ml_dtypes
import numpy as np
import ttnn

from ._boxes import Box
from ._coordinator import checked_payload, current_group, state_hash
from ._errors import (
    CheckpointError,
    DtypeMismatchError,
    IncompleteCheckpointError,
    LayoutError,
    MissingKeyError,
    ShapeMismatchError,
    UnexpectedKeyError,
)
from ._index import Entry, Index, alias_map, open_data_file, read_index
from ._layouts import Identity
from ._load import (
    _PartialFailureWording,
    _partly_restored_advice,
    _place,
    _raise_partly_restored,
    _shares_mesh,
    check_chunk_crc,
)
from ._planner import TensorInfo, _checked_groups, check_chunk_coverage
from ._safetensors import pread_all
from ._state_dict import (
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
from ._topology import Chunk, chunk_boxes

_BF16_DTYPE = np.dtype(ml_dtypes.bfloat16)
_BF16_RANGE_BLOCK = 2 * 1024 * 1024  # 2M elements (8 MiB float32 temporary)
_FLOAT_DTYPES = frozenset({"BF16", "F32"})
_FLOAT_INPUT_DTYPES = frozenset({_BF16_DTYPE, np.dtype(np.float16), np.dtype(np.float32)})
_VALID_ROLES = frozenset({"param", "buffer", "optimizer_state"})
_ASSIGN_WORDING = _PartialFailureWording(
    op="assign_canonical",
    placed_items="parameters were updated",
    partly="the model is partly updated",
    retry="assign again or discard it",
    verb="assigning",
)


class _DefaultRole:
    def __repr__(self) -> str:
        return "<default>"


_DEFAULT_ROLE = _DefaultRole()


_LIVE_ROLES = frozenset({"param", "buffer"})


def _validate_roles(
    roles: Iterable[str] | None, *, valid_roles: frozenset[str] = _VALID_ROLES
) -> frozenset[str] | None:
    if roles is None:
        return None
    if isinstance(roles, (str, bytes, bytearray, Mapping)) or not isinstance(roles, Iterable):
        raise TypeError(f"roles must be an iterable of role names or None, got {type(roles).__name__}")
    validated: set[str] = set()
    for role in roles:
        if not isinstance(role, str) or role not in valid_roles:
            raise ValueError(f"roles elements must be in {sorted(valid_roles)}, got {role!r}")
        validated.add(role)
    if not validated:
        raise ValueError("roles must be non-empty or None")
    return frozenset(validated)


def _validate_names(names: Iterable[str] | None, *, preserve_order: bool = False) -> list[str] | None:
    if names is None:
        return None
    if isinstance(names, (str, bytes, bytearray)):
        raise TypeError(f"names must be an iterable of parameter names, not {type(names).__name__}")
    if preserve_order and isinstance(names, AbstractSet) and not isinstance(names, KeysView):
        raise TypeError("preserve_order=True requires an ordered iterable of names, not an unordered set")
    ordered: list[str] = []
    seen: set[str] = set()
    for name in names:
        if not isinstance(name, str):
            raise TypeError(f"names must contain only str parameter names, not {type(name).__name__}")
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered


def inspect_model(model, *, roles: Iterable[str] | None = ("param",)) -> dict[str, TensorInfo]:
    """Return ``{fqn: TensorInfo}`` for every tensor of the live ``model`` matching ``roles`` (``"param"`` and/or
    ``"buffer"``), without reading any tensor bytes.

    The live counterpart of :func:`read_index`'s ``entries``, except returned keys omit the leading ``"model/"`` prefix
    that ``entries`` keeps (each value's ``TensorInfo.key`` retains it). Pure read (any subset of ranks may call it);
    refuses still-gathered FSDP modules (``CheckpointError``) so callers can validate shapes, dtypes, and layouts before
    streaming parameters."""
    allowed = _validate_roles(roles, valid_roles=_LIVE_ROLES)
    check_fsdp_resharded(model)
    return {
        live.key[len(MODEL_PREFIX) :]: live.info
        for live in collect_model(model)
        if allowed is None or live.info.role in allowed
    }


def _select(
    items: list[tuple[str, tuple[str, ...]]],
    prefix: str,
    wanted: list[str] | None,
    *,
    preserve_order: bool = False,
) -> tuple[list[tuple[str, list[str]]], list[str]]:
    """Resolve ``wanted`` names (without ``prefix``, including tied aliases from ``live_keys``) against ``items``
    (``[(primary_key, live_keys), ...]``). Returns ``(selected, missing)`` where ``selected`` pairs each matched primary
    key with the requested names that map to it. By default ``selected`` preserves ``items`` order with requested names
    sorted per key (deterministic across ranks even when the caller passed a ``set``); pass ``preserve_order=True`` to
    preserve ``wanted``'s order instead."""
    if wanted is None:
        return [(key, [key[len(prefix) :]]) for key, _ in items], []
    name_to_key = alias_map(((key, live_keys, key) for key, live_keys in items), prefix)
    missing = sorted(set(wanted) - set(name_to_key))
    if missing:
        return [], missing
    requested_for: dict[str, list[str]] = {}
    if preserve_order:
        for name in wanted:
            requested_for.setdefault(name_to_key[name], []).append(name)
        return list(requested_for.items()), []
    for name in sorted(wanted):
        requested_for.setdefault(name_to_key[name], []).append(name)
    return [(key, requested_for[key]) for key, _ in items if key in requested_for], []


def _yield_aliases(names: list[str], canonical: np.ndarray) -> Iterator[tuple[str, np.ndarray]]:
    """Yield ``(name, array)`` for each requested name, copying every entry before the last so callers can edit
    yielded arrays in place without allocating an extra copy when only one name is requested. Drops this frame's
    reference to the last array before yielding so the caller can release it before the next parameter is read."""
    box = [canonical]
    del canonical
    last = len(names) - 1
    for index, name in enumerate(names):
        yield (name, box.pop() if index == last else box[0].copy())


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
    rank."""
    info = live.info
    chunks: list[Chunk] = []
    for group_key, group in _checked_groups(info).items():
        owned = next((chunk for chunk in group if chunk.mesh_coord in local), None)
        if owned is None:
            raise CheckpointError(
                f"{info.key}: replica group {group_key} is not held by this rank; canonical_parameters requires "
                f"every shard to be local to the calling rank (use iter_canonical on a saved checkpoint instead)"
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


def _canonical_parameters_from_live(
    params: list[LiveTensor], wanted: list[str] | None = None, *, preserve_order: bool = False
) -> Iterator[tuple[str, np.ndarray]]:
    by_key = {live.key: live for live in params}
    selected_keys, missing = _select(
        [(live.key, live.info.live_keys) for live in params], MODEL_PREFIX, wanted, preserve_order=preserve_order
    )
    if missing:
        raise MissingKeyError(f"the model has no parameters named {missing}")
    selected = [(by_key[key], req_names) for key, req_names in selected_keys]
    for live, _ in selected:
        check_canonical_fusion(live.key, live.info.transform, live.info.tp_split, fused_name=live.fused_name)
    local = set(local_coords())
    planned = [(live, req_names, _local_chunks(live, local)) for live, req_names in selected]
    for live, req_names, chunks in planned:
        yield from _yield_aliases(
            req_names, to_canonical(_read_live(live, chunks), live.info.transform, live.info.canonical_shape)
        )


def canonical_parameters(
    model,
    names: Iterable[str] | None = None,
    *,
    roles: Iterable[str] | None = ("param",),
    preserve_order: bool = False,
) -> Iterator[tuple[str, np.ndarray]]:
    """``(name, canonical array)`` for every parameter of the live ``model``, in ``model.parameters()`` order (or
    ``names`` order when ``preserve_order=True``; when multiple aliases of the same tied parameter are requested, they
    are yielded together at the first requested alias's position so the weight is read once).

    ``name`` is the parameter's name as ``model.parameters()`` gives it; ``names`` keeps only those (any tied alias
    recorded in ``live_keys`` is accepted and yielded under the requested name, reading the weight once and yielding
    independent copies when multiple aliases are requested so callers can edit yielded arrays in place). Each parameter
    is read to the host as ``save`` reads it, one device of each replica group, so DP, FSDP and TP models where this
    rank holds every parameter whole all work and a replicated weight is read once; then its declared layout puts it in
    canonical order. One parameter is held on the host at a time. By default ``roles=("param",)`` skips buffers; pass
    ``roles=("param", "buffer")`` to include mapped buffers. This is a pure read (any subset of ranks may call it);
    FSDP modules left gathered must be resharded on every rank first."""
    allowed = _validate_roles(roles, valid_roles=_LIVE_ROLES)
    wanted = _validate_names(names, preserve_order=preserve_order)
    check_fsdp_resharded(model)
    live = [lt for lt in collect_model(model) if allowed is None or lt.info.role in allowed]
    return _canonical_parameters_from_live(live, wanted, preserve_order=preserve_order)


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


def _bf16_range(arr: np.ndarray) -> tuple[np.float32, np.float32]:
    """Min and max of a non-empty bfloat16 array via float32 blocks, short-circuiting on NaN/Inf.

    NumPy's min/max on ``ml_dtypes.bfloat16`` is unvectorised; widening to float32 is exact and keeps the temporary
    bounded to ``_BF16_RANGE_BLOCK`` elements.
    """
    flat = arr.ravel(order="K") if (arr.flags.c_contiguous or arr.flags.f_contiguous) else arr.flat
    lo = hi = None
    for s in range(0, arr.size, _BF16_RANGE_BLOCK):
        blk = flat[s : s + _BF16_RANGE_BLOCK].astype(np.float32)
        blo, bhi = blk.min(), blk.max()
        if not (np.isfinite(blo) and np.isfinite(bhi)):
            return blo, bhi
        if lo is None or blo < lo:
            lo = blo
        if hi is None or bhi > hi:
            hi = bhi
    assert lo is not None and hi is not None
    return lo, hi


def _check_assign_dtype(name: str, arr: np.ndarray, target_dtype: str) -> None:
    """Validate that ``arr`` can convert to the logical numpy dtype of ``target_dtype`` without silent overflow,
    non-finite values, or lossy cross-kind / float64 downcasts, without allocating a converted copy."""
    if target_dtype not in LOGICAL_DTYPES:
        supported = ", ".join(sorted(LOGICAL_DTYPES))
        raise DtypeMismatchError(f"{name}: assign_canonical supports {supported} parameters, not {target_dtype}")
    target = np.dtype(LOGICAL_DTYPES[target_dtype])
    native = arr.dtype if arr.dtype.byteorder in ("=", "|") else arr.dtype.newbyteorder("=")
    if target_dtype in _FLOAT_DTYPES:
        if native not in _FLOAT_INPUT_DTYPES:
            if np.issubdtype(native, np.floating):
                raise DtypeMismatchError(
                    f"{name}: refusing silent downcast from {arr.dtype} to {target_dtype}; cast the array explicitly "
                    f"first"
                )
            raise DtypeMismatchError(f"{name}: cannot convert array of dtype {arr.dtype} to {target_dtype}")
        if arr.size > 0:
            with np.errstate(over="ignore", invalid="ignore"):
                lo, hi = _bf16_range(arr) if native == _BF16_DTYPE else (arr.min(), arr.max())
                if not (np.isfinite(lo) and np.isfinite(hi)):
                    raise CheckpointError(f"{name}: array contains non-finite values (NaN or Inf)")
                if native != target and not (
                    np.isfinite(np.asarray(lo).astype(target)) and np.isfinite(np.asarray(hi).astype(target))
                ):
                    raise DtypeMismatchError(
                        f"{name}: converting {arr.dtype} array to {target_dtype} overflows to non-finite values"
                    )
        return
    if native.kind not in ("i", "u"):
        raise DtypeMismatchError(f"{name}: cannot convert array of dtype {arr.dtype} to {target_dtype}")
    if native != target and arr.size > 0:
        bounds = np.iinfo(target)
        lo, hi = int(arr.min()), int(arr.max())
        if lo < bounds.min or hi > bounds.max:
            raise DtypeMismatchError(
                f"{name}: values in [{lo}, {hi}] are out of range for {target_dtype} ([{bounds.min}, {bounds.max}])"
            )


def assign_canonical(model, arrays: Mapping[str, np.ndarray]) -> None:
    """Write canonical ``arrays`` (``{name: array}``, names as ``model.parameters()`` gives them, or any tied alias
    recorded in ``live_keys``) into the live ``model``: the inverse of ``canonical_parameters``. Each array is laid out
    for its parameter's parallelism (a fused weight's segments interleaved per TP shard, a padded vocab with zero
    padding rows) and distributed as the parameter is, every device getting its own piece. Lower-rank arrays with
    omitted leading size-1 dimensions (e.g. ``(out, in)`` for a ``[1, 1, out, in]`` weight) are reshaped to the
    parameter's canonical shape. Supports every checkpointable parameter dtype (``NUMPY_CARRIERS``): floating
    parameters (``BF16``, ``F32``) accept ``bfloat16``, ``float16`` and ``float32`` arrays and refuse ``float64``
    downcasts, integer/bool arrays, non-finite inputs, and conversions that overflow to non-finite values; integer
    parameters accept integer arrays whose values fit in the target range. Every array is checked before any parameter
    is written, so each rank holds every array, whole, in host memory until the call returns; to bound that for a full
    model, assign the parameters in batches (each call is a collective).

    Collective under ``tt-run``: every rank must call ``assign_canonical`` with the same ``(name, shape, dtype)``
    arrays and equal values in the same order; ranks agree on a hash of that list (including a CRC32 of each array's
    bytes when running with more than one rank) before any FSDP reshard or device write. Unknown names are judged over
    the union of ranks (supporting multi-mesh and pipeline worlds where ranks hold different parameters), and each rank
    places only the parameters it holds."""
    group = current_group()

    def check_arrays() -> tuple[dict[str, np.ndarray], list[tuple], int]:
        converted: dict[str, np.ndarray] = {}
        signature: list[tuple] = []
        for name, array in arrays.items():
            if not isinstance(name, str):
                raise TypeError(f"parameter names must be str, not {type(name).__name__}")
            arr = np.asarray(array)
            converted[name] = arr
            # Bytes through a uint8 view: ml_dtypes' bfloat16 has no buffer protocol.
            crc = (
                zlib.crc32(np.ascontiguousarray(arr).reshape(-1).view(np.uint8))
                if group.size > 1 and not arr.dtype.hasobject
                else 0
            )
            signature.append((name, arr.shape, str(arr.dtype), crc))
        return converted, signature, state_hash(signature)

    converted, signature, sig_hash = group.phase("checking the arrays", check_arrays)
    group.agree(
        "the arrays to assign (names, shapes, dtypes and values, in order)",
        sig_hash,
        shown=signature,
    )

    def collect_and_validate():
        fsdp_states = reshard_fsdp_modules(model)
        by_name = alias_map(
            ((lt.key, lt.info.live_keys, lt) for lt in collect_model(model) if lt.info.role == "param"),
            MODEL_PREFIX,
        )
        live: dict[str, LiveTensor] = {}
        canonical: dict[str, np.ndarray] = {}
        seen_keys: dict[str, str] = {}
        for name, arr in converted.items():
            lt = by_name.get(name)
            if lt is None:
                continue
            if lt.key in seen_keys:
                raise CheckpointError(
                    f"{name} and {seen_keys[lt.key]} name the same tied parameter ({lt.key}); pass only one of them"
                )
            seen_keys[lt.key] = name
            info = lt.info
            check_canonical_fusion(lt.key, info.transform, info.tp_split, fused_name=lt.fused_name)
            if (
                arr.ndim > len(info.canonical_shape)
                or (1,) * (len(info.canonical_shape) - arr.ndim) + arr.shape != info.canonical_shape
            ):
                raise ShapeMismatchError(
                    f"{name}: a {list(arr.shape)} array for a canonical {list(info.canonical_shape)}"
                )
            _check_assign_dtype(name, arr, info.dtype)
            live[name] = lt
            canonical[name] = arr.reshape(info.canonical_shape)
        matched = checked_payload(json.dumps(sorted(canonical)).encode(), "this rank's matched keys")
        return fsdp_states, live, canonical, matched

    fsdp_states, live, canonical, matched_bytes = group.phase(
        "validating the arrays against the model", collect_and_validate
    )
    gathered = group.gather(matched_bytes)

    def judge() -> bytes | None:
        if not group.is_coordinator:
            return None
        union_held = {name for part in gathered for name in json.loads(part.decode("utf-8"))}
        unknown = sorted(set(converted) - union_held)
        return checked_payload(json.dumps(unknown).encode(), "the unexpected keys")

    unknown = json.loads(group.broadcast(group.phase("judging the unexpected keys", judge)))
    if unknown:
        raise UnexpectedKeyError(f"the model has no parameters named {unknown}")

    placed: list[str] = []
    local: set[tuple[int, ...]] = set()
    total = len(canonical)

    def placed_note() -> str | None:
        if not placed:
            return None
        return (
            f"rank {group.rank} had updated {len(placed)} of {total} parameters, so "
            f"{_partly_restored_advice(_shares_mesh(local, mesh_device()), wording=_ASSIGN_WORDING)}"
        )

    def place() -> None:
        if not canonical:
            return
        for state in fsdp_states:
            state._cached_shards.clear()
        device = mesh_device()
        local.update(local_coords())
        shared_mesh = _shares_mesh(local, device)
        for name, array in canonical.items():
            lt = live[name]
            info = lt.info
            placing = False
            try:
                typed = array.astype(LOGICAL_DTYPES[info.dtype], copy=False)
                global_array = from_canonical(typed, info.transform, info.global_shape)
                carrier = _carrier(info.key, info.dtype)
                shards: dict[tuple[int, ...], np.ndarray] = {}
                for chunk in chunk_boxes(info.label, info.local_shape):
                    if chunk.mesh_coord in local and chunk.group not in shards:
                        shards[chunk.group] = np.require(
                            global_array[chunk.box.slices()], requirements=["C", "A"]
                        ).view(carrier)
                placing = True
                _place(lt, shards, device, local)
                placed.append(name)
                check_label_unchanged(lt, "after set_value")
            except Exception as err:
                _raise_partly_restored(
                    err,
                    name,
                    placed,
                    total,
                    shared_mesh,
                    placing,
                    wording=_ASSIGN_WORDING,
                )

    group.phase("placing the parameters", place, note=placed_note)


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


def _iter_canonical_from_index(
    ckpt_dir: str,
    index: Index,
    *,
    prefix: str = MODEL_PREFIX,
    role: str | None | _DefaultRole = _DEFAULT_ROLE,
    wanted: list[str] | None = None,
    preserve_order: bool = False,
) -> Iterator[tuple[str, np.ndarray]]:
    if role is _DEFAULT_ROLE:
        # Named keys are looked up in every role; the default role only trims a full listing.
        default_role = "param" if prefix.startswith(MODEL_PREFIX) else None
        effective_role: str | None = None if wanted is not None else default_role
    else:
        effective_role = role
    keys = [
        key
        for key in sorted(index.entries)
        if (effective_role is None or index.entries[key].role == effective_role)
        and (
            key.startswith(prefix)
            or (wanted is not None and any(alias.startswith(prefix) for alias in index.entries[key].live_keys))
        )
    ]
    selected, missing = _select(
        [(key, index.entries[key].live_keys) for key in keys], prefix, wanted, preserve_order=preserve_order
    )
    if missing:
        of_role = f" of role {effective_role!r}" if effective_role is not None else ""
        raise MissingKeyError(f"the checkpoint has no {prefix!r} entries{of_role} named {missing}")
    for key, _ in selected:
        entry = index.entries[key]
        check_canonical_fusion(
            key, entry.transform, entry.tp_split, fused_name=entry.role != "buffer" and is_fused_name(key)
        )
    files: dict[int, tuple[int, int, str]] = {}
    try:
        for key, req_names in selected:
            entry = index.entries[key]
            yield from _yield_aliases(
                req_names,
                to_canonical(_read_chunks(ckpt_dir, index, entry, files), entry.transform, entry.canonical_shape),
            )
    finally:
        for fd, _, _ in files.values():
            os.close(fd)


def iter_canonical(
    ckpt_dir: str,
    prefix: str = MODEL_PREFIX,
    role: str | None | _DefaultRole = _DEFAULT_ROLE,
    names: Iterable[str] | None = None,
    *,
    preserve_order: bool = False,
    index: Index | None = None,
) -> Iterator[tuple[str, np.ndarray]]:
    """``(key without prefix, canonical array)`` for every entry whose key starts with ``prefix`` and matches ``role``,
    in sorted key order (or ``names`` order when ``preserve_order=True``; when multiple aliases of the same tied
    parameter are requested, they are yielded together at the first requested alias's position so the entry is read
    once), read on the host with no device. When
    ``role`` is omitted, it defaults to ``"param"`` for ``model/`` prefixes (skipping buffers and optimizer state) and
    ``None`` for other prefixes (such as ``"optimizer/"``), except when ``names`` is given, in which case named keys
    are looked up across every role. Passing ``role=None`` yields every role under ``prefix``; passing ``"param"``,
    ``"buffer"`` or ``"optimizer_state"`` filters to that role (including when ``names`` is given). ``names`` (keys
    without the prefix, including tied aliases recorded in ``live_keys``, reading the entry once and yielding
    independent copies when multiple aliases are requested) keeps only those; naming one the checkpoint lacks raises
    ``MissingKeyError`` before anything is read. Pass a pre-read *index* to avoid reading ``index.json`` twice. Each
    entry's bytes are read only when it is reached, and entries left out are never read. One array is held at a time."""
    if role is not _DEFAULT_ROLE and role is not None and (not isinstance(role, str) or role not in _VALID_ROLES):
        raise ValueError(f"role must be None or one of {sorted(_VALID_ROLES)}, got {role!r}")
    if index is not None and not isinstance(index, Index):
        raise TypeError(f"index must be an Index or None, got {type(index).__name__}")
    wanted = _validate_names(names, preserve_order=preserve_order)
    resolved_index = read_index(ckpt_dir) if index is None else index
    return _iter_canonical_from_index(
        ckpt_dir, resolved_index, prefix=prefix, role=role, wanted=wanted, preserve_order=preserve_order
    )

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
import operator
import os
import zlib
from collections.abc import Callable, Iterable, Iterator, KeysView, Mapping, Sequence, Set as AbstractSet
from contextlib import ExitStack
from dataclasses import dataclass
from math import prod
from typing import Any

import ml_dtypes
import numpy as np
import ttnn

from ._boxes import Box
from ._coordinator import Group, LoopbackTransport, checked_payload, current_group, state_hash
from ._errors import (
    CheckpointError,
    CheckpointFatalError,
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
    collect_model_names,
    is_fused_name,
    local_coords,
    logical_bytes,
    mesh_device,
    reshard_fsdp_modules,
)
from ._topology import Chunk, chunk_boxes

_BF16_DTYPE = np.dtype(ml_dtypes.bfloat16)
_BF16_RANGE_BLOCK = 2 * 1024 * 1024  # 2M elements (8 MiB float32 temporary)
_F16_FINITE_BLOCK = 1024 * 1024  # 1M elements (2 MiB uint16 mask temporary)
_FLOAT_DTYPES = frozenset({"BF16", "F32"})
_FLOAT_INPUT_DTYPES = frozenset({_BF16_DTYPE, np.dtype(np.float16), np.dtype(np.float32)})
_VALID_ROLES = frozenset({"param", "buffer", "optimizer_state"})
_MODEL_ROLES = frozenset({"param", "buffer"})
_NON_SEQ_ITERABLES = (str, bytes, bytearray, memoryview, Mapping)


def _require_non_empty_str(value: Any, *, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{what} must be a non-empty string")
    return value


@dataclass(frozen=True)
class AssignWording:
    """Validated user-facing wording for :func:`assign_canonical_stream` phase names and partial-failure advice."""

    op: str = "assign_canonical"
    item_noun: str = "parameters"
    past_verb: str = "updated"
    partly: str = "the model is partly updated"
    retry: str = "assign again or discard it"
    verb: str = "assigning"

    def __post_init__(self) -> None:
        _require_non_empty_str(self.op, what="AssignWording.op")
        _require_non_empty_str(self.item_noun, what="AssignWording.item_noun")
        _require_non_empty_str(self.past_verb, what="AssignWording.past_verb")
        _require_non_empty_str(self.partly, what="AssignWording.partly")
        _require_non_empty_str(self.retry, what="AssignWording.retry")
        _require_non_empty_str(self.verb, what="AssignWording.verb")

    def to_partial_failure_wording(self) -> _PartialFailureWording:
        return _PartialFailureWording(
            op=self.op,
            placed_items=f"{self.item_noun} were {self.past_verb}",
            partly=self.partly,
            retry=self.retry,
            verb=self.verb,
        )


_DEFAULT_ASSIGN_WORDING = AssignWording()


def _validate_model_roles(roles: Iterable[str] | None) -> frozenset[str]:
    allowed = _validate_roles(roles, valid=_MODEL_ROLES, default=_MODEL_ROLES, label="model role names")
    assert allowed is not None
    return allowed


def _validate_ranks(ranks: Sequence[int], rank: int, size: int) -> tuple[int, ...]:
    """Validate an explicit ``ranks`` subset against this process's ``(rank, size)``."""
    if isinstance(ranks, _NON_SEQ_ITERABLES) or not isinstance(ranks, Sequence):
        raise TypeError(f"ranks must be a sequence of rank ints or None, got {type(ranks).__name__}")
    members: list[int] = []
    for item in ranks:
        if isinstance(item, (bool, np.bool_)):
            raise TypeError("ranks elements must be int, not bool")
        try:
            idx = operator.index(item)
        except TypeError:
            raise TypeError(f"ranks elements must be int, got {type(item).__name__}") from None
        if idx < 0 or idx >= size:
            raise ValueError(f"rank {idx} is out of range for world size {size}")
        if members and idx <= members[-1]:
            raise ValueError(f"ranks must be strictly ascending without duplicates, got {list(ranks)}")
        members.append(idx)
    if not members:
        raise ValueError("ranks must be non-empty")
    if rank not in members:
        raise ValueError(f"calling rank {rank} is not in ranks={members}")
    return tuple(members)


def _group_for_ranks(ranks: Sequence[int] | None, *, wrap_errors: bool = True) -> tuple[Group, tuple[int, ...] | None]:
    """Resolve ``(group, subset_members)`` for *ranks*.

    ``subset_members`` is non-``None`` when *ranks* narrowed a multi-rank context into a single-rank loopback group,
    so callers can enforce whole-mesh ownership before any FSDP reshard or device write.
    """
    base = current_group()
    if ranks is None:
        return base, None
    if getattr(base.transport, "broken", None):
        raise CheckpointFatalError(base.transport.broken)
    try:
        members = _validate_ranks(ranks, base.rank, base.size)
        if len(members) == 1:
            return Group(LoopbackTransport(base.world_rank)), (members if base.size > 1 else None)
        if len(members) == base.size:
            return base, None
        raise ValueError(
            f"ranks={list(members)} selects {len(members)} of {base.size} ranks; only None, all ranks "
            f"(0..{base.size - 1}), or a single rank ([{base.rank}]) are supported"
        )
    except (TypeError, ValueError) as err:
        if wrap_errors or base.size > 1:
            raise CheckpointError(f"checking the arguments failed: {type(err).__name__}: {err}") from err
        raise


class _DefaultRole:
    def __repr__(self) -> str:
        return "<default>"


_DEFAULT_ROLE = _DefaultRole()


def _validate_roles(
    roles: Iterable[str] | None,
    *,
    valid: frozenset[str] = _VALID_ROLES,
    default: frozenset[str] | None = None,
    label: str = "role names",
) -> frozenset[str] | None:
    if roles is None:
        return default
    if isinstance(roles, _NON_SEQ_ITERABLES) or not isinstance(roles, Iterable):
        raise TypeError(f"roles must be an iterable of {label} or None, got {type(roles).__name__}")
    validated: set[str] = set()
    for role in roles:
        if not isinstance(role, str) or role not in valid:
            raise ValueError(f"roles elements must be in {sorted(valid)}, got {role!r}")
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
    allowed = _validate_roles(roles, valid=_MODEL_ROLES)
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
    allowed = _validate_roles(roles, valid=_MODEL_ROLES)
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


def _iter_bounded_chunks(arr: np.ndarray, block_elems: int) -> Iterator[np.ndarray]:
    """Yield C-order slices of *arr* each bounded to ~*block_elems* elements.

    Slices along the first axis with extent > 1 (recursing inward if one slice still exceeds *block_elems*) so
    non-contiguous 4-D ``(1, 1, R, C)`` tensors and 1-D strided views stay within the block memory budget.
    """
    if arr.size <= block_elems:
        yield arr
        return
    for axis, dim in enumerate(arr.shape):
        if dim <= 1:
            continue
        stride_elems = arr.size // dim
        prefix = (slice(None),) * axis
        if stride_elems <= block_elems:
            step = max(1, block_elems // stride_elems)
            for s in range(0, dim, step):
                yield arr[prefix + (slice(s, s + step),)]
            return
        for idx in range(dim):
            yield from _iter_bounded_chunks(arr[prefix + (slice(idx, idx + 1),)], block_elems)
        return
    yield arr


def _has_nonfinite_f16(arr: np.ndarray) -> bool:
    """Fast NaN/Inf check for float16 via uint16 exponent-all-ones test in bounded blocks.

    NumPy reduces float16 ``min()``/``max()`` via a slow scalar loop (~80 Melem/s); checking the IEEE 754 binary16
    exponent mask (``0x7C00``) directly is ~80x faster and handles big-endian ``>f2`` and strided views cleanly.
    """
    u16 = np.dtype(np.uint16).newbyteorder(arr.dtype.byteorder)
    raw = arr.view(u16)
    mask = np.uint16(0x7C00)
    if raw.flags.c_contiguous or raw.flags.f_contiguous:
        flat = raw.ravel(order="K")
        for s in range(0, raw.size, _F16_FINITE_BLOCK):
            if np.any((flat[s : s + _F16_FINITE_BLOCK] & mask) == mask):
                return True
        return False
    for chunk in _iter_bounded_chunks(raw, _F16_FINITE_BLOCK):
        if np.any((chunk & mask) == mask):
            return True
    return False


def _check_assign_dtype(name: str, arr: np.ndarray, target_dtype: str, *, op_name: str = "assign_canonical") -> None:
    """Validate that ``arr`` can convert to the logical numpy dtype of ``target_dtype`` without silent overflow,
    non-finite values, or lossy cross-kind / float64 downcasts, without allocating a converted copy."""
    if target_dtype not in LOGICAL_DTYPES:
        supported = ", ".join(sorted(LOGICAL_DTYPES))
        raise DtypeMismatchError(f"{name}: {op_name} supports {supported} parameters, not {target_dtype}")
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
            # Finite float16 (max 65504) cannot overflow BF16 or F32, so only non-finites need checking.
            if native == np.dtype(np.float16):
                if _has_nonfinite_f16(arr):
                    raise CheckpointError(f"{name}: array contains non-finite values (NaN or Inf)")
                return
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


def _extract_local_shards(
    lt: LiveTensor, array: np.ndarray, local: set[tuple[int, ...]]
) -> dict[tuple[int, ...], np.ndarray]:
    """Cast canonical *array* to *lt*'s logical dtype, map to global device layout, and slice this rank's shards."""
    info = lt.info
    typed = array.astype(LOGICAL_DTYPES[info.dtype], copy=False)
    global_array = from_canonical(typed, info.transform, info.global_shape)
    del typed
    carrier = _carrier(info.key, info.dtype)
    local_chunks: list[Chunk] = []
    seen_groups: set[tuple[int, ...]] = set()
    for chunk in chunk_boxes(info.label, info.local_shape):
        if chunk.mesh_coord in local and chunk.group not in seen_groups:
            seen_groups.add(chunk.group)
            local_chunks.append(chunk)
    # Detach slices only when this rank holds a strict subset of shards so global_array can be freed before _place;
    # when every shard is local, copying all shards would peak at 2x host RAM for zero benefit.
    local_elems = sum(chunk.box.volume for chunk in local_chunks)
    detach_slices = local_elems < global_array.size
    shards: dict[tuple[int, ...], np.ndarray] = {}
    for chunk in local_chunks:
        part = global_array[chunk.box.slices()]
        if detach_slices and part.size < global_array.size:
            part = np.require(np.array(part, order="C", copy=True), requirements=["C", "A"])
        else:
            part = np.require(part, requirements=["C", "A"])
        shards[chunk.group] = part.view(carrier)
    return shards


def _check_canonical_shape_compat(
    name: str,
    shape: tuple[int, ...],
    canonical_shape: tuple[int, ...],
    *,
    allow_row_padding: bool = False,
) -> None:
    """Validate *shape* against *canonical_shape* without inspecting or copying array data."""
    ndim = len(shape)
    if ndim <= len(canonical_shape) and (1,) * (len(canonical_shape) - ndim) + shape == canonical_shape:
        return
    if (
        ndim == 3
        and len(canonical_shape) >= 3
        and shape[0] == canonical_shape[0]
        and all(d == 1 for d in canonical_shape[1:-2])
        and shape[1:] == canonical_shape[-2:]
    ):
        return
    if allow_row_padding and len(canonical_shape) >= 2 and all(d == 1 for d in canonical_shape[:-2]):
        if 2 <= ndim <= len(canonical_shape) and all(d == 1 for d in shape[:-2]):
            if shape[-2] < canonical_shape[-2] and shape[-1] == canonical_shape[-1]:
                return
    raise ShapeMismatchError(f"{name}: a {list(shape)} array for a canonical {list(canonical_shape)}")


def _reshape_canonical_array(
    name: str,
    arr: np.ndarray,
    canonical_shape: tuple[int, ...],
    *,
    allow_row_padding: bool = False,
    dtype: Any = None,
) -> np.ndarray:
    """Validate *arr* against *canonical_shape* (supporting omitted leading unit dims, 3-D stacked interior unit dims,
    and optional zero row-padding) and return an array of exact shape *canonical_shape* (and *dtype* when given)."""
    _check_canonical_shape_compat(name, arr.shape, canonical_shape, allow_row_padding=allow_row_padding)
    if arr.ndim <= len(canonical_shape) and (1,) * (len(canonical_shape) - arr.ndim) + arr.shape == canonical_shape:
        typed = arr.astype(dtype, copy=False) if dtype is not None else arr
        return typed.reshape(canonical_shape)
    if (
        arr.ndim == 3
        and len(canonical_shape) >= 3
        and arr.shape[0] == canonical_shape[0]
        and all(d == 1 for d in canonical_shape[1:-2])
        and arr.shape[1:] == canonical_shape[-2:]
    ):
        typed = arr.astype(dtype, copy=False) if dtype is not None else arr
        return typed.reshape(canonical_shape)
    # Preallocate the padded target directly so dtype conversion + zero-padding allocate one target-sized buffer.
    out_dtype = arr.dtype if dtype is None else dtype
    out = np.zeros(canonical_shape, dtype=out_dtype)
    squeezed = arr.reshape(arr.shape[-2:])
    out.reshape(canonical_shape[-2:])[: squeezed.shape[0], :] = squeezed
    return out


def _array_bytes_crc(arr: np.ndarray, crc: int = 0) -> int:
    """CRC32 of *arr*'s C-order bytes in bounded blocks (handles ``ml_dtypes.bfloat16`` and non-contiguous views)."""
    if arr.size == 0 or arr.dtype.hasobject:
        return crc
    if arr.flags.c_contiguous:
        return zlib.crc32(arr.reshape(-1).view(np.uint8), crc)
    for chunk in _iter_bounded_chunks(arr, _F16_FINITE_BLOCK):
        crc = zlib.crc32(np.ascontiguousarray(chunk).reshape(-1).view(np.uint8), crc)
    return crc


def _update_array_crc(crc: int, name: str, arr: np.ndarray) -> int:
    """Fold ``(name, shape, dtype, raw bytes)`` into running *crc* without duplicating large arrays."""
    crc = zlib.crc32(name.encode("utf-8"), crc)
    crc = zlib.crc32(f":{arr.shape}:{arr.dtype}:".encode("utf-8"), crc)
    return _array_bytes_crc(arr, crc)


def _run_phase(group, name: str, fn: Callable[[], Any], note: Callable[[], str | None] | None = None) -> Any:
    """Coordinate *fn* across ranks under ``tt-run`` while preserving single-process exception types."""
    return fn() if group.size == 1 else group.phase(name, fn, note=note)


def _place_canonical_entries(
    fsdp_states: list[Any],
    entries: Iterable[tuple[str, LiveTensor, np.ndarray]],
    *,
    total: int,
    group: Any,
    wording: AssignWording,
    phase_name: str,
    preserve_single_errors: bool = False,
    validate_and_reshape: Callable[[str, LiveTensor, np.ndarray], np.ndarray] | None = None,
    on_complete: Callable[[list[str]], None] | None = None,
    drain_when_empty: bool = False,
) -> list[str]:
    """Clear FSDP cached shards and place each ``(name, live_tensor, canonical_array)`` onto this rank's devices."""
    placed: list[str] = []
    local: set[tuple[int, ...]] = set()
    partial_wording = wording.to_partial_failure_wording()

    def placed_note() -> str | None:
        if not placed:
            return None
        return (
            f"rank {group.rank} had {wording.past_verb} {len(placed)} of {total} {wording.item_noun}, so "
            f"{_partly_restored_advice(_shares_mesh(local, mesh_device()), wording=partial_wording)}"
        )

    def place() -> None:
        if not total:
            if drain_when_empty:
                for _ in entries:
                    pass
            return
        for state in fsdp_states:
            state._cached_shards.clear()
        device = mesh_device()
        local.update(local_coords())
        shared_mesh = _shares_mesh(local, device)
        current_name = "<stream>"
        placing = False
        try:
            for name, lt, array in entries:
                current_name = name
                placing = False
                if validate_and_reshape is not None:
                    array = validate_and_reshape(name, lt, array)
                shards = _extract_local_shards(lt, array, local)
                del array
                placing = True
                _place(lt, shards, device, local)
                del shards
                placed.append(name)
                check_label_unchanged(lt, "after set_value")
                placing = False
                current_name = f"the entry after {name}"
            if on_complete is not None:
                placing = False
                current_name = "the end of the stream"
                on_complete(placed)
        except Exception as err:
            _raise_partly_restored(
                err,
                current_name,
                placed,
                total,
                shared_mesh,
                placing,
                wording=partial_wording,
            )

    if preserve_single_errors:
        _run_phase(group, phase_name, place, note=placed_note)
    else:
        group.phase(phase_name, place, note=placed_note)
    return placed


def model_parameter_aliases(model, *, include_buffers: bool = False) -> tuple[tuple[str, ...], dict[str, str]]:
    """Return ``(param_names, name_to_primary)`` for *model* without resharding FSDP or reading device buffers.

    ``param_names`` lists ``role == "param"`` FQNs in ``model.parameters()`` order; ``name_to_primary`` resolves every
    primary name and tied alias (plus buffers when ``include_buffers=True``) to its primary FQN. Raises
    ``LazyParameterError`` if any parameter is unmaterialized.
    """
    return collect_model_names(model, include_buffers=include_buffers)


@dataclass(frozen=True)
class RankAgreement:
    """Multi-rank agreement payload checked via ``group.agree`` before FSDP resharding.

    *what* describes what the ranks agree on in error messages, *state* is a JSON-serializable structure hashed across
    ranks (validated even on single-process runs), and *shown* is the human-readable summary printed on disagreement.
    """

    what: str
    state: Any
    shown: Any = None

    def __post_init__(self) -> None:
        _require_non_empty_str(self.what, what="RankAgreement.what")


def _validate_plan_names(
    values: Any,
    *,
    field_name: str,
    reject_duplicates: bool,
    reject_unordered_set: bool = False,
) -> tuple[str, ...]:
    if isinstance(values, _NON_SEQ_ITERABLES) or not isinstance(values, Iterable):
        raise TypeError(
            f"CanonicalAssignPlan.{field_name} must be an iterable of parameter names, not {type(values).__name__}"
        )
    if reject_unordered_set and isinstance(values, AbstractSet) and not isinstance(values, KeysView):
        raise TypeError(f"CanonicalAssignPlan.{field_name} requires an ordered iterable, not an unordered set")
    out: list[str] = []
    seen: set[str] = set()
    for item in values:
        if not isinstance(item, str):
            raise TypeError(f"CanonicalAssignPlan.{field_name} elements must be str, not {type(item).__name__}")
        if not item:
            raise ValueError(f"CanonicalAssignPlan.{field_name} elements must be non-empty strings")
        if item in seen:
            if reject_duplicates:
                raise ValueError(f"CanonicalAssignPlan.{field_name} contains duplicate name {item!r}")
            continue
        seen.add(item)
        out.append(item)
    return tuple(out)


@dataclass(frozen=True)
class CanonicalAssignPlan:
    """Validated plan returned by a streaming loader's ``prepare`` callback for :func:`assign_canonical_stream`.

    * ``target_names``: ordered, unique parameter/buffer names (primary FQNs or tied aliases) that ``stream`` will yield.
    * ``stream``: zero-argument callable yielding ``(name, canonical_array)`` pairs one at a time.
    * ``validate_model``: optional callback invoked with ``{primary_fqn: TensorInfo}`` after FSDP resharding and
      unknown-name checks, and before clearing ``_cached_shards`` or writing any parameter.
    * ``allow_row_padding``: parameter names permitted to be zero-padded along rows up to their canonical shape.
    * ``agreement``: optional :class:`RankAgreement` verified across ranks before any FSDP reshard.
    """

    target_names: Iterable[str]
    stream: Callable[[], Iterable[tuple[str, np.ndarray]]]
    validate_model: Callable[[Mapping[str, TensorInfo]], None] | None = None
    allow_row_padding: Iterable[str] = ()
    agreement: RankAgreement | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "target_names",
            _validate_plan_names(
                self.target_names, field_name="target_names", reject_duplicates=True, reject_unordered_set=True
            ),
        )
        if not callable(self.stream):
            raise TypeError(f"CanonicalAssignPlan.stream must be callable, got {type(self.stream).__name__}")
        if self.validate_model is not None and not callable(self.validate_model):
            raise TypeError(
                f"CanonicalAssignPlan.validate_model must be callable or None, got {type(self.validate_model).__name__}"
            )
        object.__setattr__(
            self,
            "allow_row_padding",
            _validate_plan_names(self.allow_row_padding, field_name="allow_row_padding", reject_duplicates=False),
        )
        if self.agreement is not None and not isinstance(self.agreement, RankAgreement):
            raise TypeError(
                f"CanonicalAssignPlan.agreement must be a RankAgreement or None, got {type(self.agreement).__name__}"
            )


def _assign_canonical_stream(
    model,
    prepare: Callable[[ExitStack], CanonicalAssignPlan],
    *,
    roles: Iterable[str] | None,
    wording: AssignWording | None,
    op_name: str | None,
    ranks: Sequence[int] | None,
    preserve_single_errors: bool,
    prevalidated: bool,
    verify_stream_crc: bool,
    prepare_phase_name: str | None = None,
    validate_phase_name: str | None = None,
    place_phase_name: str | None = None,
    group: Group | None = None,
    subset_members: tuple[int, ...] | None = None,
) -> tuple[str, ...]:
    if group is None:
        resolved_group, resolved_subset = _group_for_ranks(ranks, wrap_errors=not preserve_single_errors)
    else:
        resolved_group, resolved_subset = group, subset_members
    run_phase = _run_phase if preserve_single_errors else lambda g, name, fn, note=None: g.phase(name, fn, note=note)
    initial_op = (
        wording.op
        if isinstance(wording, AssignWording)
        else (op_name if isinstance(op_name, str) and op_name.strip() else "assign_canonical")
    )

    with ExitStack() as stack:

        def prepare_and_check():
            if wording is not None and op_name is not None:
                raise ValueError("pass either op_name or wording, not both")
            if wording is not None:
                if not isinstance(wording, AssignWording):
                    raise TypeError(f"wording must be an AssignWording or None, got {type(wording).__name__}")
                resolved_wording = wording
            elif op_name is not None:
                resolved_wording = AssignWording(op=op_name)
            else:
                resolved_wording = _DEFAULT_ASSIGN_WORDING
            allowed_roles = _validate_model_roles(roles)
            plan = prepare(stack)
            if not isinstance(plan, CanonicalAssignPlan):
                raise TypeError(f"prepare must return a CanonicalAssignPlan, got {type(plan).__name__}")
            agree_hash = state_hash(plan.agreement.state) if plan.agreement is not None else None
            return resolved_wording, allowed_roles, plan, agree_hash

        resolved_wording, allowed_roles, plan, agree_hash = run_phase(
            resolved_group, prepare_phase_name or f"preparing {initial_op}", prepare_and_check
        )
        val_phase = validate_phase_name or f"validating the model for {resolved_wording.op}"
        plc_phase = place_phase_name or f"placing weights for {resolved_wording.op}"

        if resolved_group.size > 1:
            roles_mode = (sorted(allowed_roles), plan.agreement is not None, plan.validate_model is not None)
            resolved_group.agree(
                f"the roles and agreement mode for {resolved_wording.op}",
                state_hash(roles_mode),
                shown=roles_mode,
            )
            if plan.agreement is not None:
                assert agree_hash is not None
                resolved_group.agree(plan.agreement.what, agree_hash, shown=plan.agreement.shown)
            targets_and_pad = (list(plan.target_names), sorted(plan.allow_row_padding))
            resolved_group.agree(
                f"the target names and row-padding options for {resolved_wording.op}",
                state_hash(targets_and_pad),
                shown=targets_and_pad,
            )

        def collect_and_validate():
            if resolved_subset is not None and _shares_mesh(set(local_coords()), mesh_device()):
                raise CheckpointError(
                    f"ranks={list(resolved_subset)} holds only part of this process's mesh; "
                    "every rank sharing the mesh must take part"
                )
            fsdp_states = reshard_fsdp_modules(model)
            live_tensors = [lt for lt in collect_model(model) if lt.info.role in allowed_roles]
            by_name = alias_map(((lt.key, lt.info.live_keys, lt) for lt in live_tensors), MODEL_PREFIX)
            infos = {lt.key[len(MODEL_PREFIX) :]: lt.info for lt in live_tensors}

            target_live: dict[str, LiveTensor] = {}
            seen_keys: dict[str, str] = {}
            for name in plan.target_names:
                lt = by_name.get(name)
                if lt is None:
                    continue
                if lt.key in seen_keys:
                    raise CheckpointError(
                        f"{name} and {seen_keys[lt.key]} name the same tied parameter ({lt.key}); pass only one of them"
                    )
                seen_keys[lt.key] = name
                primary = lt.key[len(MODEL_PREFIX) :]
                check_canonical_fusion(lt.key, lt.info.transform, lt.info.tp_split, fused_name=lt.fused_name)
                target_live[primary] = lt

            pad_primaries: set[str] = set()
            matched_pad: set[str] = set()
            for name in plan.allow_row_padding:
                lt = by_name.get(name)
                if lt is None:
                    continue
                primary = lt.key[len(MODEL_PREFIX) :]
                if primary not in target_live:
                    raise ValueError(f"{name}: allow_row_padding names a parameter not in target_names")
                pad_primaries.add(primary)
                matched_pad.add(name)

            matched_bytes = (
                checked_payload(
                    json.dumps({"targets": sorted(seen_keys.values()), "pad": sorted(matched_pad)}).encode(),
                    "this rank's matched keys",
                )
                if resolved_group.size > 1
                else b""
            )
            return fsdp_states, infos, by_name, target_live, pad_primaries, matched_bytes

        fsdp_states, infos, by_name, target_live, pad_primaries, matched_bytes = run_phase(
            resolved_group, val_phase, collect_and_validate
        )

        if resolved_group.size > 1:
            gathered = resolved_group.gather(matched_bytes)

            def judge() -> bytes | None:
                if not resolved_group.is_coordinator:
                    return None
                union_targets: set[str] = set()
                union_pad: set[str] = set()
                for part in gathered:
                    decoded = json.loads(part.decode("utf-8"))
                    union_targets.update(decoded["targets"])
                    union_pad.update(decoded["pad"])
                unknown_targets = sorted(set(plan.target_names) - union_targets)
                unknown_pad = sorted(set(plan.allow_row_padding) - union_pad)
                if unknown_pad and not unknown_targets:
                    raise ValueError(f"allow_row_padding names parameters the model does not have: {unknown_pad}")
                return checked_payload(json.dumps(unknown_targets).encode(), "the unexpected keys")

            unknown_targets = json.loads(
                resolved_group.broadcast(resolved_group.phase("judging the unexpected keys", judge))
            )
            unknown_pad: list[str] = []
        else:
            unknown_targets = sorted(name for name in plan.target_names if name not in by_name)
            unknown_pad = sorted(name for name in plan.allow_row_padding if name not in by_name)
        if unknown_targets:
            raise UnexpectedKeyError(f"the model has no parameters named {unknown_targets}")
        if unknown_pad:
            raise ValueError(f"allow_row_padding names parameters the model does not have: {unknown_pad}")

        if plan.validate_model is not None:
            run_phase(resolved_group, val_phase, lambda: plan.validate_model(infos))

        declared_targets = frozenset(plan.target_names)
        seen_placed: set[str] = set()
        stream_crc = [0]
        check_stream_crc = resolved_group.size > 1 and verify_stream_crc

        def resolved_stream() -> Iterator[tuple[str, LiveTensor, np.ndarray]]:
            it = iter(plan.stream())
            while True:
                try:
                    raw_name, raw_array = next(it)
                except StopIteration:
                    return
                if not isinstance(raw_name, str) or raw_name not in declared_targets:
                    del raw_array
                    raise UnexpectedKeyError(f"{raw_name}: not declared in target_names")
                if check_stream_crc:
                    stream_crc[0] = _update_array_crc(stream_crc[0], raw_name, np.asarray(raw_array))
                lt = by_name.get(raw_name)
                if lt is None:
                    del raw_array
                    continue
                primary = lt.key[len(MODEL_PREFIX) :]
                if primary in seen_placed:
                    del raw_array
                    raise CheckpointError(f"{raw_name}: parameter ({primary}) yielded twice")
                seen_placed.add(primary)
                # Drop this frame's reference to raw_array before yielding so _place_canonical_entries can free it.
                box = [raw_array]
                del raw_array
                yield primary, lt, box.pop()

        def validate_and_reshape(primary: str, lt: LiveTensor, raw_array: np.ndarray) -> np.ndarray:
            info = lt.info
            arr = np.asarray(raw_array)
            pad = primary in pad_primaries
            _check_canonical_shape_compat(primary, arr.shape, info.canonical_shape, allow_row_padding=pad)
            _check_assign_dtype(primary, arr, info.dtype, op_name=resolved_wording.op)
            return _reshape_canonical_array(
                primary, arr, info.canonical_shape, allow_row_padding=pad, dtype=LOGICAL_DTYPES[info.dtype]
            )

        def check_complete(placed_names: list[str]) -> None:
            if missing := sorted(set(target_live) - set(placed_names)):
                raise MissingKeyError(f"{resolved_wording.op}: stream ended without yielding {missing}")

        placed = _place_canonical_entries(
            fsdp_states,
            resolved_stream(),
            total=len(target_live),
            group=resolved_group,
            wording=resolved_wording,
            phase_name=plc_phase,
            preserve_single_errors=preserve_single_errors,
            validate_and_reshape=None if prevalidated else validate_and_reshape,
            on_complete=check_complete,
            drain_when_empty=verify_stream_crc,
        )
        if check_stream_crc:
            # Mask to 31 bits so the CRC fits distributed_context_allgather_int's signed 32-bit int.
            resolved_group.agree(
                f"the streamed tensor contents for {resolved_wording.op} "
                "(weights were already placed on disagreeing ranks; reload or restart)",
                stream_crc[0] & 0x7FFFFFFF,
            )
    return tuple(placed)


def assign_canonical_stream(
    model,
    prepare: Callable[[ExitStack], CanonicalAssignPlan],
    *,
    roles: Iterable[str] | None = ("param",),
    op_name: str | None = None,
    wording: AssignWording | None = None,
    ranks: Sequence[int] | None = None,
) -> tuple[str, ...]:
    """Stream canonical arrays into *model* with upfront validation, single FSDP reshard, per-parameter placement,
    partial-failure advice, and multi-rank ``tt-run`` coordination.

    *prepare* receives an :class:`ExitStack` (closed on return or error) and runs **before** any FSDP reshard so
    format-level validation (file existence, headers, shapes, tied weights) leaves the live model untouched on failure.
    ``roles`` selects which model tensor roles are matched (``"param"``, ``"buffer"``, or ``None`` for both). Pass at
    most one of *op_name* or *wording* to customize user-facing phase names and partial-failure advice.

    Collective under ``tt-run``: every rank in the context must call ``assign_canonical_stream`` unless *ranks* scopes
    the call (e.g. ``ranks=[0]`` when only rank 0 owns a whole mesh). When running with more than one rank, streamed
    tensor contents are verified across ranks via a running CRC32 after placement, and any non-``CheckpointError``
    exception raised in *prepare*, *validate_model*, or placement (such as ``TypeError``, ``ValueError``,
    ``FileNotFoundError``, ``RuntimeError``, or ``OSError``) is wrapped in ``CheckpointError`` on every rank (preserving
    the original exception as ``__cause__`` on failing ranks); on a single process (or single-rank ``ranks=[r]``), those
    exceptions propagate directly.
    """
    return _assign_canonical_stream(
        model,
        prepare,
        roles=roles,
        wording=wording,
        op_name=op_name,
        ranks=ranks,
        preserve_single_errors=True,
        prevalidated=False,
        verify_stream_crc=True,
    )


def assign_canonical(model, arrays: Mapping[str, np.ndarray], *, ranks: Sequence[int] | None = None) -> None:
    """Write canonical ``arrays`` (``{name: array}``, names as ``model.parameters()`` gives them, or any tied alias
    recorded in ``live_keys``) into the live ``model``: the inverse of ``canonical_parameters``. Each array is laid out
    for its parameter's parallelism (a fused weight's segments interleaved per TP shard, a padded vocab with zero
    padding rows) and distributed as the parameter is, every device getting its own piece. Lower-rank arrays with
    omitted leading size-1 dimensions (e.g. ``(out, in)`` for a ``[1, 1, out, in]`` weight) and 3-D stacked arrays
    ``(D, rows, cols)`` for ``(D, 1, ..., rows, cols)`` parameters are reshaped to the parameter's canonical shape.
    Supports every checkpointable parameter dtype (``NUMPY_CARRIERS``): floating parameters (``BF16``, ``F32``) accept
    ``bfloat16``, ``float16`` and ``float32`` arrays and refuse ``float64`` downcasts, integer/bool arrays, non-finite
    inputs, and conversions that overflow to non-finite values; integer parameters accept integer arrays whose values
    fit in the target range. Every array is checked before any parameter is written, so each rank holds every array,
    whole, in host memory until the call returns; to bound that for a full model, assign the parameters in batches
    (each call is a collective).

    Collective under ``tt-run``: every rank must call ``assign_canonical`` with the same ``(name, shape, dtype)``
    arrays and equal values in the same order unless *ranks* scopes the call (e.g. ``ranks=[0]``); ranks agree on a
    hash of that list (including a CRC32 of each array's bytes when running with more than one rank) before any FSDP
    reshard or device write. Unknown names are judged over the union of ranks (supporting multi-mesh and pipeline worlds
    where ranks hold different parameters), and each rank places only the parameters it holds."""
    group, subset_members = _group_for_ranks(ranks, wrap_errors=True)
    converted: dict[str, np.ndarray] = {}
    canonical: dict[str, np.ndarray] = {}

    def prepare(_stack: ExitStack) -> CanonicalAssignPlan:
        if not isinstance(arrays, Mapping):
            raise TypeError(f"arrays must be a mapping of parameter names to arrays, got {type(arrays).__name__}")
        signature: list[tuple] = []
        for name, array in arrays.items():
            if not isinstance(name, str):
                raise TypeError(f"parameter names must be str, not {type(name).__name__}")
            arr = np.asarray(array)
            converted[name] = arr
            crc = _array_bytes_crc(arr) if group.size > 1 else 0
            signature.append((name, arr.shape, str(arr.dtype), crc))
        if "" in converted:
            raise UnexpectedKeyError("the model has no parameters named ['']")

        def validate_arrays(infos: Mapping[str, TensorInfo]) -> None:
            by_alias = alias_map(
                ((f"{MODEL_PREFIX}{primary}", info.live_keys, primary) for primary, info in infos.items()),
                MODEL_PREFIX,
            )
            for name, arr in converted.items():
                primary = by_alias.get(name)
                if primary is None:
                    continue
                info = infos[primary]
                canonical_arr = _reshape_canonical_array(name, arr, info.canonical_shape)
                _check_assign_dtype(name, arr, info.dtype)
                canonical[name] = canonical_arr

        return CanonicalAssignPlan(
            target_names=tuple(converted),
            stream=lambda: canonical.items(),
            validate_model=validate_arrays,
            agreement=RankAgreement(
                what="the arrays to assign (names, shapes, dtypes and values, in order)",
                state=signature,
                shown=signature,
            ),
        )

    _assign_canonical_stream(
        model,
        prepare,
        roles=("param",),
        wording=_DEFAULT_ASSIGN_WORDING,
        op_name=None,
        ranks=None,
        preserve_single_errors=False,
        prevalidated=True,
        verify_stream_crc=False,
        prepare_phase_name="checking the arrays",
        validate_phase_name="validating the arrays against the model",
        place_phase_name="placing the parameters",
        group=group,
        subset_members=subset_members,
    )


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

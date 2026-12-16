# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Write a TTML model or DCP checkpoint as a HuggingFace model directory.

A model class declares its conversion contract via ``@classmethod def hf_spec(cls, config, parameter_names=None)``.
This module executes those declarative :class:`~ttml.formats.WeightRule` entries on host canonical arrays (obtained
through ``ttml.distributed_checkpointing``'s public API only) and owns everything format-specific: dtypes, overflow
checks, sharding into ``model*.safetensors`` + ``model.safetensors.index.json`` as ``save_pretrained`` lays them out,
per-file replacement rolled back on error, and copying/syncing config and tokenizer files alongside.
"""

from __future__ import annotations

import copy
import json
import math
import operator
import os
import re
import shutil
import struct
import sys
import tempfile
import warnings
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import ml_dtypes
import numpy as np
import ttnn

import ttml.distributed_checkpointing as dcp
from ttml.formats import CustomTransform, PathLike, WeightRule, apply_to_target, check_canonical_shape

from ._spec import (
    HF_DTYPE_NAMES,
    HF_FLOAT_DTYPES,
    ConfigPatcher,
    HfSpec,
    HfSpecLike,
    chain_config_patchers,
    check_fused_layout,
    check_spec_kind,
    resolve_rule_primaries,
    resolve_spec,
)

# What a model directory needs besides the weights to load with AutoModelForCausalLM / AutoTokenizer.
HF_CONFIG_FILES = (
    "config.json",
    "generation_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "chat_template.jinja",
    # BPE tokenizers (GPT-2, Qwen) ship these as well.
    "added_tokens.json",
    "merges.txt",
    "vocab.json",
)

WEIGHTS_NAME = "model.safetensors"
WEIGHTS_INDEX_NAME = "model.safetensors.index.json"

_MODEL_PREFIX = "model/"
_BF16 = np.dtype(ml_dtypes.bfloat16)
_STORED_DTYPE_NAMES: Mapping[str, np.dtype] = {
    "BF16": _BF16,
    "F32": np.dtype(np.float32),
}
_SAFETENSORS_DTYPE_TAGS: Mapping[np.dtype, str] = {dt: tag for tag, dt in HF_FLOAT_DTYPES.items()}
_EXPORT_DTYPES = frozenset(HF_FLOAT_DTYPES.values())
_RANGE_BLOCK = 2 * 1024 * 1024  # 2M elements (8 MiB float32 temporary)
_INT_RE = re.compile(r"([0-9]+)")


def _native_dtype(dt: np.dtype) -> np.dtype:
    return dt if dt.byteorder in ("=", "|") else dt.newbyteorder("=")


_SHARD_SIZE_UNITS: Mapping[str, int] = {"TB": 10**12, "GB": 10**9, "MB": 10**6, "KB": 10**3}


def _validate_max_shard_size(max_shard_size: int | str) -> int:
    """Validate *max_shard_size* and return a positive byte count (matching HF's ``TB``/``GB``/``MB``/``KB`` units)."""
    if isinstance(max_shard_size, (bool, np.bool_)):
        raise TypeError("max_shard_size must be a positive int or size string, not bool")
    if isinstance(max_shard_size, str):
        raw = max_shard_size.strip()
        unit = raw[-2:].upper()
        if unit not in _SHARD_SIZE_UNITS:
            raise ValueError(
                f"max_shard_size unit {unit!r} not supported; expected one of TB, GB, MB, KB. Got {max_shard_size!r}"
            )
        try:
            num = float(raw[:-2].strip())
        except ValueError as err:
            raise ValueError(f"could not parse max_shard_size {max_shard_size!r}: {err}") from None
        scaled = num * _SHARD_SIZE_UNITS[unit]
        if not math.isfinite(scaled) or scaled <= 0:
            raise ValueError(f"max_shard_size must be finite and positive, got {max_shard_size!r}")
        size = int(scaled)
        if size <= 0:
            raise ValueError(f"max_shard_size must be at least 1 byte, got {max_shard_size!r}")
        return size
    try:
        size = operator.index(max_shard_size)
    except TypeError:
        raise TypeError(
            f"max_shard_size must be a positive int or size string, got {type(max_shard_size).__name__}"
        ) from None
    if size <= 0:
        raise ValueError(f"max_shard_size must be positive, got {size}")
    return size


def _save_safetensors_streaming(
    tensors: Mapping[str, np.ndarray],
    path: Path,
    *,
    metadata: Mapping[str, str] | None = None,
) -> None:
    """Write a ``.safetensors`` file by streaming each tensor's bytes directly without duplicating the whole shard."""
    header: dict[str, Any] = {}
    if metadata:
        for k, v in metadata.items():
            if not (isinstance(k, str) and isinstance(v, str)):
                raise ValueError(f"safetensors metadata must map str -> str, got {k!r}: {type(v).__name__}")
        header["__metadata__"] = dict(metadata)
    offset = 0
    for name, raw in tensors.items():
        if name == "__metadata__":
            raise ValueError("'__metadata__' is reserved by the safetensors format and cannot be a tensor name")
        native = _native_dtype(raw.dtype)
        tag = _SAFETENSORS_DTYPE_TAGS.get(native)
        if tag is None:
            raise ValueError(f"{name}: unsupported safetensors dtype {raw.dtype}")
        end = offset + raw.nbytes
        header[name] = {"dtype": tag, "shape": list(raw.shape), "data_offsets": [offset, end]}
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad

    with open(path, "wb") as out:
        out.write(struct.pack("<Q", len(header_bytes)))
        out.write(header_bytes)
        for raw in tensors.values():
            if raw.nbytes == 0:
                continue
            arr = raw
            if arr.dtype.byteorder == ">" or (sys.byteorder == "big" and arr.dtype.byteorder == "="):
                arr = arr.astype(arr.dtype.newbyteorder("<"))
            if not arr.flags.c_contiguous:
                arr = np.ascontiguousarray(arr)
            out.write(memoryview(arr.reshape(-1).view(np.uint8)))
            del arr


def _export_dtype(
    dtype: np.dtype | type | None,
    stored: set[np.dtype],
    *,
    buffer_stored: Collection[np.dtype] = (),
) -> np.dtype:
    """The numpy dtype to write. *dtype* overrides; otherwise the one dtype the parameters share (allowing mapped
    buffers to widen losslessly into it, e.g. bf16 buffers under float32 master weights)."""
    if dtype is not None:
        try:
            resolved = np.dtype(dtype)
        except TypeError:
            resolved = None
        if resolved not in _EXPORT_DTYPES:
            names = ", ".join(sorted(item.name for item in _EXPORT_DTYPES))
            raise ValueError(f"dtype must be one of {names}; the loaders read those back. Got {dtype!r}")
        return resolved
    if len(stored) == 1:
        param_dtype = next(iter(stored))
        if all(np.can_cast(buf_dt, param_dtype, "safe") for buf_dt in buffer_stored):
            return param_dtype
    elif not stored and len(set(buffer_stored)) == 1:
        return next(iter(buffer_stored))
    combined = set(stored) | set(buffer_stored)
    names = ", ".join(sorted(item.name for item in combined)) or "none"
    what = "parameters and mapped buffers" if buffer_stored else "parameters"
    raise ValueError(f"{what} are stored as {names}; pass dtype to write them as one dtype")


def _finite_range_blocks(value: np.ndarray, *, widen_f32: bool) -> tuple[Any, Any]:
    """Finite min and max of a non-empty float array computed in ``_RANGE_BLOCK`` chunks to cap temporary memory."""
    lo = hi = None
    if value.flags.c_contiguous or value.flags.f_contiguous:
        flat = value.ravel(order="K")
        blocks = (flat[s : s + _RANGE_BLOCK] for s in range(0, value.size, _RANGE_BLOCK))
    elif value.ndim >= 2:
        row_elems = max(1, value.size // value.shape[0])
        step = max(1, _RANGE_BLOCK // row_elems)
        blocks = (np.ascontiguousarray(value[s : s + step]) for s in range(0, value.shape[0], step))
    else:
        flat = np.ascontiguousarray(value)
        blocks = (flat[s : s + _RANGE_BLOCK] for s in range(0, flat.size, _RANGE_BLOCK))
    for raw_blk in blocks:
        blk = raw_blk.astype(np.float32) if widen_f32 else raw_blk
        blo, bhi = blk.min(), blk.max()
        if not (np.isfinite(blo) and np.isfinite(bhi)):
            finite = blk[np.isfinite(blk)]
            if finite.size == 0:
                continue
            blo, bhi = finite.min(), finite.max()
        if lo is None or blo < lo:
            lo = blo
        if hi is None or bhi > hi:
            hi = bhi
    return lo, hi


def _finite_range_f32_blocks(value: np.ndarray) -> tuple[np.float32 | None, np.float32 | None]:
    """Finite min and max of a non-empty 2-byte float array computed in float32 blocks.

    NumPy's reductions on ``ml_dtypes.bfloat16`` are unvectorised (~25x slower than casting); widening to float32 is
    exact and bounds temporary memory to ``_RANGE_BLOCK`` elements.
    """
    return _finite_range_blocks(value, widen_f32=True)


def _cast_for_export(name: str, value: np.ndarray, target: np.dtype) -> np.ndarray:
    """Cast *value* to *target*, refusing non-real dtypes and narrowing casts that overflow finite values."""
    native = _native_dtype(value.dtype)
    is_float = native in _EXPORT_DTYPES or np.issubdtype(native, np.floating)
    is_int = native.kind in ("i", "u")
    if not (is_float or is_int):
        raise ValueError(f"{name}: cannot export {value.dtype} tensor as {target}")
    if value.dtype == target:
        return value
    # float16 finite range (<= 65504) fits completely inside bfloat16 (<= 3.39e38), so it cannot overflow.
    can_overflow = not (np.can_cast(native, target, "safe") or (native == np.float16 and target == _BF16))
    if value.size > 0 and can_overflow:
        with np.errstate(over="ignore", invalid="ignore"):
            if is_float and native.itemsize == 2:
                lo, hi = _finite_range_f32_blocks(value)
            else:
                lo, hi = value.min(), value.max()
                if is_float and not (np.isfinite(lo) and np.isfinite(hi)):
                    lo, hi = _finite_range_blocks(value, widen_f32=False)
            if lo is not None:
                cast_lo = np.asarray(lo).astype(target)
                cast_hi = np.asarray(hi).astype(target)
                if not (np.isfinite(cast_lo) and np.isfinite(cast_hi)):
                    raise ValueError(
                        f"{name}: converting {value.dtype} tensor to {target} overflows to non-finite values"
                    )
    with np.errstate(over="ignore", invalid="ignore"):
        return value.astype(target, copy=False)


def _check_rank_zero(caller: str) -> None:
    """Prevent concurrent multi-rank writes into the same output directory."""
    if not ttnn.distributed_context_is_initialized():
        return
    size = int(ttnn.distributed_context_get_size())
    if size > 1 and int(ttnn.distributed_context_get_rank()) != 0:
        rank = int(ttnn.distributed_context_get_rank())
        raise RuntimeError(
            f"{caller} writes from rank 0 only (called on rank {rank} of {size}); "
            "guard the call with `if rank == 0:` or run offline in a single process"
        )


def _natural_key(name: str) -> tuple[tuple[int, int | str], ...]:
    return tuple((0, int(part)) if (part.isascii() and part.isdigit()) else (1, part) for part in _INT_RE.split(name))


def _rule_sort_key(rule: WeightRule) -> tuple[int, tuple[tuple[int, int | str], ...], str]:
    """Order rules deterministically, grouped like HF ``save_pretrained`` (embeddings, layers in numeric index
    order, final norm, lm_head, then any other tensors; alphabetical within a layer) — so live and offline exports cut
    identical shards."""
    hf_name = rule.target.tensors[0].name
    ttml_name = rule.ttml.tensors[0].name
    if any(tok in hf_name.split(".") for tok in ("embed_tokens", "wte", "wpe")):
        group = 0
    elif ".layers." in hf_name or ".h." in hf_name or hf_name.startswith(("layers.", "h.")):
        group = 1
    elif hf_name.endswith(("norm.weight", "norm.bias", "ln_f.weight", "ln_f.bias")):
        group = 2
    elif hf_name.startswith("lm_head."):
        group = 3
    else:
        group = 4
    return (group, _natural_key(hf_name), ttml_name)


def _order_rules(rules: Sequence[WeightRule]) -> tuple[WeightRule, ...]:
    return tuple(sorted(rules, key=_rule_sort_key))


def _refuse_unmapped(names: Iterable[str], mapped: Iterable[str], *, caller: str = "export") -> None:
    if unmapped := sorted(set(names) - set(mapped)):
        detail = "".join(f"\n  {name}" for name in unmapped)
        raise NotImplementedError(
            f"{caller} has no HF tensor to write these parameters to, and would drop them:{detail}"
        )


def _validate_export(
    rules: Sequence[WeightRule],
    entries: Mapping[str, Any],
    dtype: np.dtype | type | None,
    *,
    source: str,
    caller: str,
) -> tuple[np.dtype, bool]:
    """Validate *rules* against live ``TensorInfo`` or checkpoint ``Entry`` metadata (resolving tied aliases from
    ``live_keys``) and return ``(written_dtype, has_buffers)``."""
    name_to_primary = dcp.alias_map(
        ((f"{_MODEL_PREFIX}{key}", entry.live_keys, key) for key, entry in entries.items()),
        _MODEL_PREFIX,
    )
    seen_primary = resolve_rule_primaries(rules, name_to_primary, missing_msg=f"the {source} has no parameters")
    required_params = {key for key, entry in entries.items() if entry.role == "param"}
    _refuse_unmapped(required_params, seen_primary, caller=caller)
    param_stored: set[np.dtype] = set()
    buffer_stored: set[np.dtype] = set()
    has_buffers = False
    for rule in rules:
        if len(rule.ttml.tensors) == 1:
            info = entries[name_to_primary[rule.ttml.tensors[0].name]]
            check_fused_layout(rule, info.transform, info.tp_split)
        for ref in rule.ttml.tensors:
            info = entries[name_to_primary[ref.name]]
            is_buffer = info.role == "buffer"
            has_buffers = has_buffers or is_buffer
            check_canonical_shape(ref.name, ref.shape, info.canonical_shape)
            if dtype is None:
                if (numpy_dtype := _STORED_DTYPE_NAMES.get(info.dtype)) is None:
                    verb = "stored" if source == "model" else "saved"
                    raise ValueError(
                        f"{ref.name}: {verb} as {info.dtype}; pass dtype to export it as float32, float16, or bfloat16"
                    )
                (buffer_stored if is_buffer else param_stored).add(numpy_dtype)
    return _export_dtype(dtype, param_stored, buffer_stored=buffer_stored), has_buffers


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"config.json contains non-standard JSON constant {token!r}")


def _prepare_config_json(
    source_config: Path,
    written: np.dtype,
    patch_hf_config: ConfigPatcher | None,
    *,
    warn_stacklevel: int = 3,
) -> str | None:
    """Read, sync, and serialize ``config.json`` up front so malformed JSON or patcher errors fail before any parameter
    is read. Returns the serialized JSON text when the config changed, or ``None`` when the source file can be copied
    verbatim."""
    original = json.loads(source_config.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    if not isinstance(original, dict):
        raise ValueError(f"config.json must contain a JSON object, got {type(original).__name__}")
    patched = copy.deepcopy(original)
    dtype_name = HF_DTYPE_NAMES[written]
    if "torch_dtype" in patched or "dtype" not in patched:
        patched["torch_dtype"] = dtype_name
    if "dtype" in patched:
        patched["dtype"] = dtype_name
    if patch_hf_config is not None:
        patch_hf_config(patched)
    else:
        warnings.warn(
            "hf_source_dir contains config.json but no patch_hf_config was provided; only dtype fields will be "
            "synced (architecture fields such as tie_word_embeddings or num_hidden_layers will be copied unchanged)",
            UserWarning,
            stacklevel=warn_stacklevel,
        )
    serialized = json.dumps(patched, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if serialized != json.dumps(original, indent=2, sort_keys=True, allow_nan=False) + "\n":
        return serialized
    return None


def _validate_out_dir(out_path: Path) -> Path:
    """Validate that *out_path* and every traversed component is a directory (or not yet created) and return its
    resolved path. Rejects regular files, dangling symlinks, dangling-symlink ancestors, and ``file/..`` paths."""
    anchor = Path(out_path.anchor) if out_path.is_absolute() else Path.cwd().resolve()
    parts = out_path.parts[1:] if out_path.is_absolute() else out_path.parts
    cur = anchor
    for part in parts:
        if part in ("", "."):
            continue
        if part == "..":
            if (cur.exists() or cur.is_symlink()) and not cur.is_dir():
                raise NotADirectoryError(f"out_dir exists and is not a directory: {out_path}")
            if cur.is_symlink():
                cur = cur.resolve()
            cur = cur.parent
            continue
        cur = cur / part
        if (cur.exists() or cur.is_symlink()) and not cur.is_dir():
            raise NotADirectoryError(f"out_dir exists and is not a directory: {out_path}")
        if cur.is_symlink():
            cur = cur.resolve()
    resolved = out_path.resolve()
    if (resolved.exists() or resolved.is_symlink()) and not resolved.is_dir():
        raise NotADirectoryError(f"out_dir exists and is not a directory: {out_path}")
    return resolved


def _choose_staging_parent(resolved_out: Path) -> Path:
    """Prefer a sibling directory on the same filesystem so a hard kill never pollutes *out_dir*, falling back to
    staging inside *out_dir* when *out_dir* is a mountpoint on another filesystem or its parent is not writable."""
    parent = resolved_out.parent
    if resolved_out.is_dir():
        try:
            same_fs = os.stat(resolved_out).st_dev == os.stat(parent).st_dev
        except OSError:
            same_fs = False
        if not same_fs or not os.access(parent, os.W_OK | os.X_OK):
            return resolved_out
    return parent


def _detach_views_if_needed(
    casted_map: dict[str, np.ndarray],
    rule: WeightRule,
    tensor_to_filename: Mapping[str, str],
) -> None:
    """Copy non-owning views when keeping them would pin dead/foreign bytes or cross a shard boundary.

    Runs in its own frame so temporary loop references to backing arrays never outlive this call.
    """
    if not casted_map:
        return
    has_custom = any(
        isinstance(tr, CustomTransform) for ref in (*rule.ttml.tensors, *rule.target.tensors) for tr in ref.transforms
    )
    views_by_base: dict[int, tuple[Any, list[str]]] = {}
    for hf_name, arr in casted_map.items():
        if not arr.flags.owndata:
            base: Any = arr
            while isinstance(base.base, np.ndarray):
                base = base.base
            views_by_base.setdefault(id(base), (base, []))[1].append(hf_name)
    for base, view_names in views_by_base.values():
        must_detach = (
            has_custom
            or not (isinstance(base, np.ndarray) and base.flags.owndata)
            or len({tensor_to_filename[n] for n in view_names}) > 1
            or sum(casted_map[n].nbytes for n in view_names) < base.nbytes
        )
        if must_detach:
            for n in view_names:
                casted_map[n] = casted_map[n].copy()


def _write(
    parameters: Iterable[tuple[str, np.ndarray]],
    spec: HfSpec,
    out_dir: PathLike,
    *,
    dtype: np.dtype | type,
    hf_source_dir: PathLike | None = None,
    max_shard_size: int | str = "5GB",
    patch_hf_config: ConfigPatcher | None = None,
    warn_stacklevel: int = 4,
) -> Path:
    from huggingface_hub import split_state_dict_into_shards_factory

    if dtype is None:
        names = ", ".join(sorted(item.name for item in _EXPORT_DTYPES))
        raise ValueError(f"write requires an explicit dtype ({names})")
    written = _export_dtype(dtype, set())
    if not isinstance(spec, HfSpec):
        raise TypeError(f"spec must be an HfSpec, got {type(spec).__name__}")
    if spec.check_export is not None:
        spec.check_export()
    resolved_patch = chain_config_patchers(spec.patch_hf_config, patch_hf_config)

    rules = spec.rules
    ttml_to_rule_idx = {ref.name: idx for idx, rule in enumerate(rules) for ref in rule.ttml.tensors}
    expected_ttml = set(ttml_to_rule_idx)
    shapes = {ref.name: ref.shape for rule in rules for ref in rule.target.tensors}
    if "__metadata__" in shapes:
        raise ValueError("'__metadata__' is reserved by the safetensors format and cannot be a tensor name")
    validated_shard_size = _validate_max_shard_size(max_shard_size)

    out_path = Path(out_dir)
    resolved_out = _validate_out_dir(out_path)
    source_dir: Path | None = None
    if hf_source_dir is not None:
        source_dir = Path(hf_source_dir)
        if not source_dir.is_dir():
            raise FileNotFoundError(f"hf_source_dir does not exist or is not a directory: {source_dir}")
        if resolved_out == source_dir.resolve():
            raise ValueError(f"out_dir and hf_source_dir must be different directories: {out_path}")

    split = split_state_dict_into_shards_factory(
        shapes,
        get_storage_size=lambda shape: int(np.prod(shape)) * written.itemsize,
        filename_pattern="model{suffix}.safetensors",
        max_shard_size=validated_shard_size,
    )

    # Check predictable directory collisions up front, before reading any parameter or writing any shard.
    planned_names = set(split.filename_to_tensors)
    if split.is_sharded:
        planned_names.add(WEIGHTS_INDEX_NAME)
    source_config_files: list[str] = []
    if source_dir is not None:
        for file_name in HF_CONFIG_FILES:
            cand = source_dir / file_name
            if cand.is_file():
                source_config_files.append(file_name)
            elif cand.is_dir():
                raise IsADirectoryError(f"expected file in hf_source_dir, got directory: {cand}")
            elif cand.is_symlink():
                raise FileNotFoundError(f"broken symlink in hf_source_dir: {cand}")
        planned_names.update(source_config_files)
    stale_candidates: list[Path] = [
        resolved_out / WEIGHTS_NAME,
        resolved_out / WEIGHTS_INDEX_NAME,
        *resolved_out.glob("model-*-of-*.safetensors"),
    ]
    if source_dir is not None:
        stale_candidates.extend(resolved_out / file_name for file_name in HF_CONFIG_FILES)
    stale = list(dict.fromkeys(stale_candidates))
    for candidate in [*(resolved_out / name for name in sorted(planned_names)), *stale]:
        if candidate.is_dir() and not candidate.is_symlink():
            raise IsADirectoryError(f"cannot replace directory in out_dir with exported file: {candidate}")

    # Validate, patch, and serialize config.json up front before reading any parameter or writing any shard.
    prepared_config_text: str | None = None
    if source_dir is not None and "config.json" in source_config_files:
        prepared_config_text = _prepare_config_json(
            source_dir / "config.json", written, resolved_patch, warn_stacklevel=warn_stacklevel
        )

    staging_parent = _choose_staging_parent(resolved_out)
    created_parents: list[Path] = []
    probe = staging_parent
    while not probe.exists():
        created_parents.append(probe)
        if probe.parent == probe:
            break
        probe = probe.parent

    staging_path: Path | None = None
    keep_staging = False
    try:
        staging_parent.mkdir(parents=True, exist_ok=True)
        staging_path = Path(tempfile.mkdtemp(dir=staging_parent, prefix=f".hf_export_{resolved_out.name}_"))
        remaining_shards = dict(split.filename_to_tensors)
        pending: dict[str, np.ndarray] = {}
        rule_buffers: dict[int, dict[str, np.ndarray]] = {}
        seen: set[str] = set()
        for name, array in parameters:
            rule_idx = ttml_to_rule_idx.get(name)
            if rule_idx is None:
                raise NotImplementedError(f"{name}: no HF tensor to write it to, and the export would drop it")
            if name in seen:
                raise RuntimeError(f"{name}: given twice")
            seen.add(name)
            rule = rules[rule_idx]
            if len(rule.ttml.tensors) == 1:
                ttml_vals: dict[str, np.ndarray] | None = {name: array}
            else:
                buf = rule_buffers.setdefault(rule_idx, {})
                buf[name] = array
                ttml_vals = rule_buffers.pop(rule_idx) if len(buf) == len(rule.ttml.tensors) else None
                del buf
            del array
            if ttml_vals is None:
                continue
            converted = apply_to_target(ttml_vals, rule, copy=False)
            del ttml_vals
            casted_map: dict[str, np.ndarray] = {}
            while converted:
                hf_name, value = converted.popitem()
                casted_map[hf_name] = _cast_for_export(hf_name, value, written)
                del value
            _detach_views_if_needed(casted_map, rule, split.tensor_to_filename)
            pending.update(casted_map)
            del casted_map
            # Flush every shard whose tensors are all in, even if parameters arrive out of rule order.
            ready = [fn for fn, names in remaining_shards.items() if all(tensor in pending for tensor in names)]
            for filename in ready:
                names = remaining_shards.pop(filename)
                tensors = {tensor: pending.pop(tensor) for tensor in names}
                _save_safetensors_streaming(tensors, staging_path / filename, metadata={"format": "pt"})
                del tensors
        if missing := sorted(expected_ttml - seen):
            raise RuntimeError(f"no values were given for {missing}")
        if rule_buffers or remaining_shards or pending:
            raise RuntimeError(
                f"incomplete shard write: remaining shards={sorted(remaining_shards)}, pending={sorted(pending)}"
            )
        if split.is_sharded:
            index = {
                "metadata": {
                    "total_parameters": sum(int(np.prod(shape)) for shape in shapes.values()),
                    **split.metadata,
                },
                "weight_map": split.tensor_to_filename,
            }
            (staging_path / WEIGHTS_INDEX_NAME).write_text(
                json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        if source_dir is not None:
            for file_name in source_config_files:
                if file_name == "config.json" and prepared_config_text is not None:
                    (staging_path / file_name).write_text(prepared_config_text, encoding="utf-8")
                else:
                    shutil.copyfile(source_dir / file_name, staging_path / file_name)

        created_out = not resolved_out.exists()
        resolved_out.mkdir(parents=True, exist_ok=True)
        if created_out:
            created_parents.insert(0, resolved_out)
        staged_files = list(staging_path.iterdir())
        new_names = {staged_file.name for staged_file in staged_files}
        backup_path = staging_path / ".backup"
        backup_path.mkdir()
        backed_up: list[tuple[Path, Path]] = []
        installed: list[Path] = []
        try:
            for staged_file in staged_files:
                target = resolved_out / staged_file.name
                existed = target.exists() or target.is_symlink()
                if existed:
                    backup = backup_path / staged_file.name
                    os.replace(target, backup)
                    backed_up.append((backup, target))
                os.replace(staged_file, target)
                if not existed:
                    installed.append(target)
            for path in stale:
                if path.name not in new_names and (path.exists() or path.is_symlink()):
                    backup = backup_path / path.name
                    os.replace(path, backup)
                    backed_up.append((backup, path))
        except BaseException as install_err:
            try:
                for target in reversed(installed):
                    target.unlink(missing_ok=True)
                for backup, target in reversed(backed_up):
                    os.replace(backup, target)
            except BaseException as restore_err:
                keep_staging = True
                msg = (
                    f"export install failed ({install_err!r}) and rollback failed ({restore_err!r}); "
                    f"prior files are preserved in {backup_path}"
                )
                if not isinstance(restore_err, Exception):
                    warnings.warn(msg, RuntimeWarning, stacklevel=warn_stacklevel - 1)
                    raise
                raise RuntimeError(msg) from restore_err
            raise
    except BaseException:
        if staging_path is not None and not keep_staging:
            path_to_clean, staging_path = staging_path, None
            shutil.rmtree(path_to_clean, ignore_errors=True)
        for parent in created_parents:
            try:
                parent.rmdir()
            except FileNotFoundError:
                continue
            except OSError:
                break
        raise
    finally:
        if staging_path is not None and not keep_staging:
            try:
                shutil.rmtree(staging_path)
            except OSError as err:
                # On NFS, a reader holding a replaced shard open causes `.backup` unlink to leave `.nfs...`
                # files; the new export is already installed, so warn instead of failing the completed export.
                warnings.warn(
                    f"export succeeded, but could not remove staging directory {staging_path}: {err}",
                    RuntimeWarning,
                    stacklevel=warn_stacklevel - 1,
                )
    return out_path if out_path.is_dir() else resolved_out


def write(
    parameters: Iterable[tuple[str, np.ndarray]],
    spec: HfSpec,
    out_dir: PathLike,
    *,
    dtype: np.dtype | type,
    hf_source_dir: PathLike | None = None,
    max_shard_size: int | str = "5GB",
    patch_hf_config: ConfigPatcher | None = None,
) -> Path:
    """Write canonical *parameters*, ``(name, array)`` pairs, as a HuggingFace model directory according to *spec*.

    Every TTML parameter *spec* maps must come exactly once; each :class:`~ttml.formats.WeightRule` transforms its TTML
    tensors into HF tensors (:func:`~ttml.formats.apply_to_target`) and writes them as *dtype*. Weights are laid out as
    ``save_pretrained`` lays them out: one ``model.safetensors``, or shards of at most *max_shard_size* with
    ``model.safetensors.index.json``, following *spec*'s rule order. A shard is written as soon as its tensors are in, so
    host RAM holds about one shard when parameters arrive in rule order. Config and tokenizer files of *hf_source_dir*
    are copied alongside with ``config.json`` updated to match *dtype* and patched by ``spec.patch_hf_config`` followed
    by *patch_hf_config* (if both are omitted while *hf_source_dir* contains ``config.json``, a ``UserWarning`` is
    emitted). Rank-0 / single-process only.
    """
    _check_rank_zero("write")
    return _write(
        parameters,
        spec,
        out_dir,
        dtype=dtype,
        hf_source_dir=hf_source_dir,
        max_shard_size=max_shard_size,
        patch_hf_config=patch_hf_config,
    )


def export(
    model: Any,
    out_dir: PathLike,
    *,
    hf_source_dir: PathLike | None = None,
    max_shard_size: int | str = "5GB",
    dtype: np.dtype | type | None = None,
    spec: HfSpecLike | None = None,
    patch_hf_config: ConfigPatcher | None = None,
) -> Path:
    """Write the parameters (and any mapped buffers) of the live *model* as a HuggingFace model directory (:func:`write`).

    By default, resolves ``type(model).hf_spec(model.config, parameter_names)`` (fail-closed: raises ``TypeError`` if
    the model class does not define ``hf_spec``). Pass *spec* to override (an :class:`HfSpec`, a ``(ModelClass,
    config)`` pair, or a callable ``parameter_names -> HfSpec``). An explicit *patch_hf_config* chains after the
    resolved spec's own ``patch_hf_config`` (if neither is set when *hf_source_dir* contains ``config.json``, a
    ``UserWarning`` is emitted). Each parameter is gathered to the host and put in canonical layout first
    (:func:`~ttml.distributed_checkpointing.canonical_parameters`), so DP, FSDP, and TP models export identically to a
    single-device model; FSDP modules left gathered raise :class:`~ttml.distributed_checkpointing.CheckpointError`.
    Rank-0 / single-process only; for multi-host TP/FSDP jobs, save a DCP checkpoint and run
    :func:`export_from_checkpoint` on rank 0 or offline.
    """
    _check_rank_zero("export")
    check_spec_kind(model, spec)
    infos = dcp.inspect_model(model, roles=("param", "buffer"))
    param_names = tuple(key for key, info in infos.items() if info.role == "param")
    resolved = resolve_spec(spec, param_names, model=model)
    if resolved.check_export is not None:
        resolved.check_export()
    written, _ = _validate_export(resolved.rules, infos, dtype, source="model", caller="export")
    ordered_spec = HfSpec(
        rules=_order_rules(resolved.rules),
        patch_hf_config=resolved.patch_hf_config,
        check_export=resolved.check_export,
    )
    ordered_names = ordered_spec.ttml_names
    return _write(
        dcp.canonical_parameters(model, names=ordered_names, roles=("param", "buffer"), preserve_order=True),
        ordered_spec,
        out_dir,
        dtype=written,
        hf_source_dir=hf_source_dir,
        max_shard_size=max_shard_size,
        patch_hf_config=patch_hf_config,
    )


def export_from_checkpoint(
    ckpt_dir: PathLike,
    spec: HfSpecLike,
    out_dir: PathLike,
    *,
    hf_source_dir: PathLike | None = None,
    max_shard_size: int | str = "5GB",
    dtype: np.dtype | type | None = None,
    patch_hf_config: ConfigPatcher | None = None,
) -> Path:
    """Write the model parameters (and any mapped buffers) of the DCP checkpoint at *ckpt_dir* as a HuggingFace model
    directory, on the host with no device: the offline counterpart of :func:`export`, for runs sharded over many devices
    or hosts.

    *spec* is an :class:`HfSpec`, a ``(ModelClass, config)`` pair where ``ModelClass`` defines ``hf_spec``, or a
    callable ``parameter_names -> HfSpec``. An explicit *patch_hf_config* chains after the resolved spec's own
    ``patch_hf_config`` (if neither is set when *hf_source_dir* contains ``config.json``, a ``UserWarning`` is emitted).
    Rank-0 / single-process only.
    """
    _check_rank_zero("export_from_checkpoint")
    check_spec_kind(None, spec)
    index = dcp.read_index(str(ckpt_dir))
    entries = {
        key[len(_MODEL_PREFIX) :]: entry
        for key, entry in index.entries.items()
        if key.startswith(_MODEL_PREFIX) and entry.role in ("param", "buffer")
    }
    param_names = tuple(key for key, entry in entries.items() if entry.role == "param")
    resolved = resolve_spec(spec, param_names)
    if resolved.check_export is not None:
        resolved.check_export()
    written, has_buffers = _validate_export(
        resolved.rules, entries, dtype, source="checkpoint", caller="export_from_checkpoint"
    )
    ordered_spec = HfSpec(
        rules=_order_rules(resolved.rules),
        patch_hf_config=resolved.patch_hf_config,
        check_export=resolved.check_export,
    )
    ordered_names = ordered_spec.ttml_names
    iter_role = None if has_buffers else "param"
    return _write(
        dcp.iter_canonical(str(ckpt_dir), role=iter_role, names=ordered_names, preserve_order=True, index=index),
        ordered_spec,
        out_dir,
        dtype=written,
        hf_source_dir=hf_source_dir,
        max_shard_size=max_shard_size,
        patch_hf_config=patch_hf_config,
    )

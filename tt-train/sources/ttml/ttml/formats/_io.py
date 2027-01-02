# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared format-agnostic safetensors I/O, staging, and dtype-casting helpers.

Reused by ``ttml.formats.hf`` and ``ttml.formats.peft`` (and future external format packages) so neither reaches into
another format package's private modules.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import struct
import sys
import tempfile
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import ttnn

from ttml.common.utils import (
    BF16_DTYPE,
    FLOAT_INPUT_DTYPES,
    finite_range,
    native_dtype,
    range_fits_dtype,
    validate_names,
)

from ._spec import AddOffset, CustomTransform, RopePermute, TensorTransform, Transpose, WeightRule

FLOAT_DTYPES: Mapping[str, np.dtype] = MappingProxyType(
    {
        "F32": np.dtype(np.float32),
        "BF16": BF16_DTYPE,
        "F16": np.dtype(np.float16),
    }
)
_SAFETENSORS_DTYPE_TAGS: Mapping[np.dtype, str] = MappingProxyType({dt: tag for tag, dt in FLOAT_DTYPES.items()})


def validate_str_collection(values: Any, *, source: str, item_desc: str = "parameter names") -> tuple[str, ...]:
    """Validate *values* as a non-mapping iterable of non-empty ``str`` items (rejecting ``str``/``bytes``/``memoryview``/``Mapping``)."""
    return validate_names(values, source=source, item_desc=item_desc, reject_non_seq=True)


def reject_json_constant(token: str, *, filename: str = "config.json") -> Any:
    """``json.loads(..., parse_constant=...)`` hook rejecting non-standard ``NaN``/``Infinity`` tokens."""
    raise ValueError(f"{filename} contains non-standard JSON constant {token!r}")


def check_rank_zero(caller: str) -> None:
    """Prevent concurrent multi-rank writes into the same output directory."""
    if ttnn.distributed_context_is_initialized():
        size = int(ttnn.distributed_context_get_size())
        if size > 1 and int(ttnn.distributed_context_get_rank()) != 0:
            rank = int(ttnn.distributed_context_get_rank())
            raise RuntimeError(
                f"{caller} writes from rank 0 only (called on rank {rank} of {size}); "
                "guard the call with `if rank == 0:` or run offline in a single process"
            )
        return
    if os.environ.get("TT_METAL_MPI_INIT") == "never":
        return
    # Reject any nonzero launcher rank first (e.g. `srun --mpi=pmix` sets PMIX_RANK without PMIX_SIZE).
    for rank_var in ("OMPI_COMM_WORLD_RANK", "PMIX_RANK"):
        raw_rank = os.environ.get(rank_var)
        if not raw_rank:
            continue
        try:
            rank = int(raw_rank)
        except ValueError:
            continue
        if rank != 0:
            raise RuntimeError(
                f"{caller} writes from rank 0 only (called on rank {rank} via {rank_var}); "
                "guard the call with `if rank == 0:` or run offline in a single process"
            )
    # Fail closed when a multi-rank world size is set without an explicit rank=0 variable.
    for size_var, rank_var in (("OMPI_COMM_WORLD_SIZE", "OMPI_COMM_WORLD_RANK"), ("PMIX_SIZE", "PMIX_RANK")):
        raw_size = os.environ.get(size_var)
        if not raw_size:
            continue
        try:
            size = int(raw_size)
        except ValueError:
            continue
        if size > 1:
            raw_rank = os.environ.get(rank_var)
            try:
                rank = int(raw_rank) if raw_rank else None
            except ValueError:
                rank = None
            if rank != 0:
                raise RuntimeError(
                    f"{caller} writes from rank 0 only ({size_var}={size} with {rank_var}={raw_rank!r}); "
                    "guard the call with `if rank == 0:` or run offline in a single process"
                )


def export_dtype(
    dtype: np.dtype | type | None,
    stored: set[np.dtype],
) -> np.dtype:
    """The numpy dtype to write: *dtype* overrides, else the one dtype every parameter shares."""
    if dtype is not None:
        try:
            resolved = np.dtype(dtype)
        except TypeError:
            resolved = None
        if resolved not in FLOAT_INPUT_DTYPES:
            names = ", ".join(sorted(item.name for item in FLOAT_INPUT_DTYPES))
            raise ValueError(f"dtype must be one of {names}; the loaders read those back. Got {dtype!r}")
        return resolved
    if len(stored) == 1:
        return next(iter(stored))
    names = ", ".join(sorted(item.name for item in stored)) or "none"
    raise ValueError(f"parameters are stored as {names}; pass dtype to write them as one dtype")


def cast_for_export(name: str, value: np.ndarray, target: np.dtype) -> np.ndarray:
    """Cast *value* to *target*, refusing non-real dtypes and narrowing casts that overflow finite values."""
    native = native_dtype(value.dtype)
    is_float = native in FLOAT_INPUT_DTYPES or np.issubdtype(native, np.floating)
    is_int = native.kind in ("i", "u")
    if not (is_float or is_int):
        raise ValueError(f"{name}: cannot export {value.dtype} tensor as {target}")
    if value.dtype == target:
        return value
    # float16 finite range (<= 65504) fits completely inside bfloat16 (<= 3.39e38), so it cannot overflow.
    can_overflow = not (np.can_cast(native, target, "safe") or (native == np.float16 and target == BF16_DTYPE))
    if value.size > 0 and can_overflow:
        with np.errstate(over="ignore", invalid="ignore"):
            if is_float and native.itemsize == 2:
                lo, hi = finite_range(value, widen_f32=True)
            else:
                lo, hi = value.min(), value.max()
                if is_float and not (np.isfinite(lo) and np.isfinite(hi)):
                    lo, hi = finite_range(value, widen_f32=False)
            if lo is not None and not range_fits_dtype(lo, hi, target):
                raise ValueError(f"{name}: converting {value.dtype} tensor to {target} overflows to non-finite values")
    with np.errstate(over="ignore", invalid="ignore"):
        return value.astype(target, copy=False)


def save_safetensors_streaming(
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
        native = native_dtype(raw.dtype)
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


def validate_out_dir(out_path: Path) -> Path:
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


def staged_install(
    out_path: Path,
    resolved_out: Path,
    stage_fn: Callable[[Path], None],
    *,
    prefix: str,
    label: str = "export",
    stale: Sequence[Path] = (),
    warn_stacklevel: int = 3,
) -> Path:
    """Run *stage_fn(staging_path)* into a temporary directory on the same filesystem, then atomically replace files
    in *resolved_out* with rollback on error and cleanup of any newly created parent directories."""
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
        staging_path = Path(tempfile.mkdtemp(dir=staging_parent, prefix=f"{prefix}{resolved_out.name}_"))
        stage_fn(staging_path)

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
                if target.exists() or target.is_symlink():
                    backup = backup_path / staged_file.name
                    backed_up.append((backup, target))
                    os.replace(target, backup)
                else:
                    installed.append(target)
                os.replace(staged_file, target)
            for path in stale:
                if path.name not in new_names and (path.exists() or path.is_symlink()):
                    backup = backup_path / path.name
                    backed_up.append((backup, path))
                    os.replace(path, backup)
        except BaseException as install_err:
            try:
                for target in reversed(installed):
                    target.unlink(missing_ok=True)
                for backup, target in reversed(backed_up):
                    if backup.exists() or backup.is_symlink():
                        os.replace(backup, target)
            except BaseException as restore_err:
                keep_staging = True
                msg = (
                    f"{label} install failed ({install_err!r}) and rollback failed ({restore_err!r}); "
                    f"prior files are preserved in {backup_path}"
                )
                if not isinstance(restore_err, Exception):
                    warnings.warn(msg, RuntimeWarning, stacklevel=warn_stacklevel)
                    raise
                if not isinstance(install_err, Exception):
                    warnings.warn(msg, RuntimeWarning, stacklevel=warn_stacklevel)
                    raise install_err from restore_err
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
                    f"{label} succeeded, but could not remove staging directory {staging_path}: {err}",
                    RuntimeWarning,
                    stacklevel=warn_stacklevel,
                )
    return out_path if out_path.is_dir() else resolved_out


def _fn_sig(fn: Any) -> Any:
    if fn is None:
        return None
    return (
        getattr(fn, "__module__", None),
        getattr(fn, "__qualname__", None) or getattr(fn, "__name__", None),
        type(fn).__qualname__,
    )


_BUILTIN_TRANSFORMS = (Transpose, RopePermute, AddOffset)


def _transform_sig(tr: TensorTransform) -> Any:
    """Process-stable signature for rank agreement; post-placement CRC32 backstops custom transform behavior."""
    if type(tr) in _BUILTIN_TRANSFORMS:
        return (
            type(tr).__qualname__,
            [(f.name, getattr(tr, f.name)) for f in dataclasses.fields(tr)],
        )
    if isinstance(tr, CustomTransform):
        return (
            type(tr).__qualname__,
            _fn_sig(tr.to_ttml),
            _fn_sig(tr.to_target),
            _fn_sig(tr.shape_to_ttml),
            _fn_sig(tr.shape_to_target),
        )
    return (type(tr).__module__, type(tr).__qualname__)


def rule_agreement_sig(rule: WeightRule) -> tuple[Any, ...]:
    """Process-stable, JSON-serializable agreement signature for a :class:`WeightRule`."""
    return (
        rule.ttml.combine,
        [(r.name, r.shape, [_transform_sig(tr) for tr in r.transforms]) for r in rule.ttml.tensors],
        rule.target.combine,
        [(r.name, r.shape, [_transform_sig(tr) for tr in r.transforms]) for r in rule.target.tensors],
    )

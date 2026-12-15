# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Write a TTML model or DCP checkpoint as a HuggingFace model directory.

A model declares its conversions as an :class:`HfSpec` (or a plain ``{parameter name: HfTensors}`` layout). This module
owns the format-specific writing that is identical across models: dtypes, sharding into ``model*.safetensors`` +
``model.safetensors.index.json`` as ``save_pretrained`` lays them out, per-file replacement rolled back on error, and
copying (and syncing) config and tokenizer files alongside.

The parameters come in canonical layout (``ttml.distributed_checkpointing``): what a single-device, TP=1 model holds,
without vocab padding. So the same writer exports a model trained with DP, FSDP or TP in-process (:func:`export`), and
a dcp checkpoint on the host with no device (:func:`export_from_checkpoint`).
"""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import tempfile
import warnings
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import ml_dtypes
import numpy as np

import ttnn

from ..._canonical import _BF16_RANGE_BLOCK, _canonical_parameters_from_live, _iter_canonical_from_index
from ..._index import alias_map, read_index
from ..._state_dict import MODEL_PREFIX, check_fsdp_resharded, collect_model
from ._spec import (
    ConfigPatcher,
    HfLayoutProvider,
    HfSpec,
    HfSpecProvider,
    HfTensors,
    chain_config_patchers,
    check_canonical_shape,
    check_fused_layout,
    check_spec_kind,
    resolve_spec,
    split_hf_tensors,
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

# Dtype names a DCP TensorInfo or checkpoint Entry records, mapped to numpy dtypes. float16 is not stored in TTML,
# but loaders read it, so an explicit ``dtype`` may still ask for it.
_STORED_DTYPE_NAMES = {"F32": np.dtype(np.float32), "BF16": np.dtype(ml_dtypes.bfloat16)}
_EXPORT_DTYPES = frozenset((*_STORED_DTYPE_NAMES.values(), np.dtype(np.float16)))
_HF_DTYPE_NAMES = {
    np.dtype(np.float32): "float32",
    np.dtype(ml_dtypes.bfloat16): "bfloat16",
    np.dtype(np.float16): "float16",
}

_INT_RE = re.compile(r"(\d+)")


def _export_dtype(dtype: np.dtype | type | None, stored: set[np.dtype]) -> np.dtype:
    """The numpy dtype to write. *dtype* overrides; otherwise the one dtype the parameters share."""
    if dtype is not None:
        try:
            resolved = np.dtype(dtype)
        except TypeError:
            resolved = None
        if resolved not in _EXPORT_DTYPES:
            names = ", ".join(sorted(item.name for item in _EXPORT_DTYPES))
            raise ValueError(f"dtype must be one of {names}; the loaders read those back. Got {dtype!r}")
        return resolved
    if len(stored) != 1:
        names = ", ".join(sorted(item.name for item in stored)) or "none"
        raise ValueError(f"parameters are stored as {names}; pass dtype to write them as one dtype")
    return next(iter(stored))


def _finite_range_f32_blocks(value: np.ndarray) -> tuple[np.float32 | None, np.float32 | None]:
    """Finite min and max of a non-empty 2-byte float array computed in float32 blocks.

    NumPy's reductions on ``ml_dtypes.bfloat16`` are unvectorised (~25x slower than casting); widening to float32 is
    exact and bounds temporary memory to ``_BF16_RANGE_BLOCK`` elements.
    """
    flat = value.ravel(order="K") if (value.flags.c_contiguous or value.flags.f_contiguous) else value.flat
    lo = hi = None
    for s in range(0, value.size, _BF16_RANGE_BLOCK):
        blk = flat[s : s + _BF16_RANGE_BLOCK].astype(np.float32)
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


def _cast_for_export(name: str, value: np.ndarray, target: np.dtype) -> np.ndarray:
    """Cast *value* to *target*, refusing non-real dtypes and narrowing casts that overflow finite values."""
    native = value.dtype if value.dtype.byteorder in ("=", "|") else value.dtype.newbyteorder("=")
    is_float = native in _EXPORT_DTYPES or np.issubdtype(native, np.floating)
    is_int = native.kind in ("i", "u")
    if not (is_float or is_int):
        raise ValueError(f"{name}: cannot export {value.dtype} tensor as {target}")
    if value.dtype == target:
        return value
    if value.size > 0 and not np.can_cast(native, target, "safe"):
        with np.errstate(over="ignore", invalid="ignore"):
            if is_float and native.itemsize == 2:
                lo, hi = _finite_range_f32_blocks(value)
            else:
                lo, hi = value.min(), value.max()
                if is_float and not (np.isfinite(lo) and np.isfinite(hi)):
                    finite = value[np.isfinite(value)]
                    if finite.size > 0:
                        lo, hi = finite.min(), finite.max()
                    else:
                        lo = hi = None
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
    return tuple((0, int(part)) if part.isdigit() else (1, part) for part in _INT_RE.split(name))


def _layout_sort_key(item: tuple[str, HfTensors]) -> tuple[int, tuple[tuple[int, int | str], ...], str]:
    """Order parameters deterministically, grouped like HF ``save_pretrained`` (embeddings, layers in numeric index
    order, final norm, lm_head, then any other tensors; alphabetical within a layer) — so live and offline exports cut
    identical shards."""
    param_name, held = item
    hf_name = held.tensors[0].name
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
    return (group, _natural_key(hf_name), param_name)


def _order_layout(layout: Mapping[str, HfTensors]) -> dict[str, HfTensors]:
    return dict(sorted(layout.items(), key=_layout_sort_key))


def _refuse_unmapped(names: Iterable[str], mapped: Iterable[str], *, caller: str = "export") -> None:
    if unmapped := sorted(set(names) - set(mapped)):
        detail = "".join(f"\n  {name}" for name in unmapped)
        raise NotImplementedError(
            f"{caller} has no HF tensor to write these parameters to, and would drop them:{detail}"
        )


def _validate_export(
    layout: Mapping[str, HfTensors],
    entries: Mapping[str, Any],
    dtype: np.dtype | type | None,
    *,
    source: str,
    caller: str,
) -> np.dtype:
    """Validate *layout* against live ``TensorInfo`` or checkpoint ``Entry`` metadata (resolving tied aliases from
    ``live_keys``) and resolve the output dtype."""
    name_to_primary = alias_map(
        ((f"{MODEL_PREFIX}{key}", entry.live_keys, key) for key, entry in entries.items()),
        MODEL_PREFIX,
    )
    if missing := sorted(set(layout) - set(name_to_primary)):
        raise RuntimeError(f"the {source} has no parameters {missing}")
    seen_primary: dict[str, str] = {}
    for name in layout:
        primary = name_to_primary[name]
        if primary in seen_primary:
            raise ValueError(
                f"{name} and {seen_primary[primary]} map the same tied parameter ({primary}); include only one"
            )
        seen_primary[primary] = name
    _refuse_unmapped(entries, seen_primary, caller=caller)
    stored: set[np.dtype] = set()
    for name, held in layout.items():
        info = entries[name_to_primary[name]]
        check_fused_layout(name, held, info.transform, info.tp_split)
        check_canonical_shape(name, held, info.canonical_shape)
        if dtype is None:
            if (numpy_dtype := _STORED_DTYPE_NAMES.get(info.dtype)) is None:
                verb = "stored" if source == "model" else "saved"
                raise ValueError(
                    f"{name}: {verb} as {info.dtype}; pass dtype to export it as float32, float16, or bfloat16"
                )
            stored.add(numpy_dtype)
    return _export_dtype(dtype, stored)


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
    original = json.loads(source_config.read_text(encoding="utf-8"))
    if not isinstance(original, dict):
        raise ValueError(f"config.json must contain a JSON object, got {type(original).__name__}")
    patched = copy.deepcopy(original)
    dtype_name = _HF_DTYPE_NAMES[written]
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
    if patched != original:
        return json.dumps(patched, indent=2, sort_keys=True) + "\n"
    return None


def _validate_out_dir(out_path: Path) -> Path:
    """Validate that *out_path* and every traversed component is a directory (or not yet created) and return its
    resolved path. Rejects regular files, dangling symlinks, dangling-symlink ancestors, and ``file/..`` paths."""
    anchor = Path(out_path.anchor) if out_path.is_absolute() else Path.cwd()
    parts = out_path.parts[1:] if out_path.is_absolute() else out_path.parts
    cur = anchor
    for part in parts:
        if part in ("", "."):
            continue
        if part == "..":
            if (cur.exists() or cur.is_symlink()) and not cur.is_dir():
                raise NotADirectoryError(f"out_dir exists and is not a directory: {out_path}")
            cur = cur.parent
            continue
        cur = cur / part
        if (cur.exists() or cur.is_symlink()) and not cur.is_dir():
            raise NotADirectoryError(f"out_dir exists and is not a directory: {out_path}")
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


def _write(
    parameters: Iterable[tuple[str, np.ndarray]],
    layout: Mapping[str, HfTensors],
    out_dir: str | os.PathLike,
    *,
    dtype: np.dtype | type,
    hf_source_dir: str | os.PathLike | None = None,
    max_shard_size: int | str = "5GB",
    patch_hf_config: ConfigPatcher | None = None,
    warn_stacklevel: int = 4,
) -> Path:
    from huggingface_hub import split_state_dict_into_shards_factory
    from safetensors.numpy import save_file

    if dtype is None:
        names = ", ".join(sorted(item.name for item in _EXPORT_DTYPES))
        raise ValueError(f"write requires an explicit dtype ({names})")
    written = _export_dtype(dtype, set())
    spec = HfSpec(layout=layout, patch_hf_config=patch_hf_config)
    shapes = {tensor.name: tensor.shape for held in spec.layout.values() for tensor in held.tensors}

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
        max_shard_size=max_shard_size,
    )

    # Check predictable directory collisions up front, before reading any parameter or writing any shard.
    planned_names = set(split.filename_to_tensors)
    if split.is_sharded:
        planned_names.add(WEIGHTS_INDEX_NAME)
    source_config_files: list[str] = []
    if source_dir is not None:
        source_config_files = [file_name for file_name in HF_CONFIG_FILES if (source_dir / file_name).is_file()]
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
            source_dir / "config.json", written, spec.patch_hf_config, warn_stacklevel=warn_stacklevel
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
    committed = False
    try:
        staging_parent.mkdir(parents=True, exist_ok=True)
        staging_path = Path(tempfile.mkdtemp(dir=staging_parent, prefix=f".hf_export_{resolved_out.name}_"))
        remaining_shards = dict(split.filename_to_tensors)
        pending: dict[str, np.ndarray] = {}
        seen: set[str] = set()
        for name, array in parameters:
            if name not in layout:
                raise NotImplementedError(f"{name}: no HF tensor to write it to, and the export would drop it")
            if name in seen:
                raise RuntimeError(f"{name}: given twice")
            seen.add(name)
            for hf_name, value in split_hf_tensors(array, layout[name]).items():
                pending[hf_name] = _cast_for_export(hf_name, value, written)
                del value
            del array
            # Flush every shard whose tensors are all in, even if parameters arrive out of layout order.
            ready = [fn for fn, names in remaining_shards.items() if all(tensor in pending for tensor in names)]
            for filename in ready:
                names = remaining_shards.pop(filename)
                tensors = {tensor: pending.pop(tensor) for tensor in names}
                save_file(tensors, str(staging_path / filename), metadata={"format": "pt"})
                del tensors
        if missing := sorted(set(layout) - seen):
            raise RuntimeError(f"no values were given for {missing}")
        if remaining_shards or pending:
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
            committed = True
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
                if isinstance(restore_err, KeyboardInterrupt):
                    warnings.warn(msg, RuntimeWarning, stacklevel=warn_stacklevel - 1)
                    raise
                raise RuntimeError(msg) from restore_err
            raise
    except BaseException:
        if staging_path is not None and not keep_staging:
            shutil.rmtree(staging_path, ignore_errors=True)
            staging_path = None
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
                if committed:
                    # On NFS, a reader holding a replaced shard open causes `.backup` unlink to leave `.nfs...`
                    # files; the new export is already installed, so warn instead of failing the completed export.
                    warnings.warn(
                        f"export succeeded, but could not remove staging directory {staging_path}: {err}",
                        RuntimeWarning,
                        stacklevel=warn_stacklevel - 1,
                    )
                else:
                    shutil.rmtree(staging_path, ignore_errors=True)
    return out_path if out_path.is_dir() else resolved_out


def write(
    parameters: Iterable[tuple[str, np.ndarray]],
    layout: Mapping[str, HfTensors],
    out_dir: str | os.PathLike,
    *,
    dtype: np.dtype | type,
    hf_source_dir: str | os.PathLike | None = None,
    max_shard_size: int | str = "5GB",
    patch_hf_config: ConfigPatcher | None = None,
) -> Path:
    """Write the canonical *parameters*, ``(name, array)`` pairs, as a HuggingFace model directory.

    Every parameter *layout* maps must come exactly once; each is split into the HF tensors its layout names
    (``split_hf_tensors``) and written as *dtype*. The weights are laid out as ``save_pretrained`` lays them out: one
    ``model.safetensors``, or shards of at most *max_shard_size* (``model-00001-of-00004.safetensors``, ...) with
    ``model.safetensors.index.json``, the shards following *layout*'s order. A shard is written as soon as its tensors
    are in, so the host holds about one shard when the parameters come in *layout*'s order. The config and tokenizer
    files of *hf_source_dir* (the checkpoint the model was loaded from) are copied alongside, with ``config.json``
    updated when the exported dtype or *patch_hf_config* differs from the source, so the directory loads with
    ``AutoModelForCausalLM.from_pretrained``. Rank-0 / single-process only (raises ``RuntimeError`` on non-zero ranks in
    a multi-rank distributed context). Output files are staged on the same filesystem and installed by per-file
    replacement, rolled back on error.
    """
    _check_rank_zero("write")
    return _write(
        parameters,
        layout,
        out_dir,
        dtype=dtype,
        hf_source_dir=hf_source_dir,
        max_shard_size=max_shard_size,
        patch_hf_config=patch_hf_config,
    )


def export(
    model: Any,
    out_dir: str | os.PathLike,
    *,
    hf_source_dir: str | os.PathLike | None = None,
    max_shard_size: int | str = "5GB",
    dtype: np.dtype | type | None = None,
    spec: (
        HfSpec
        | Mapping[str, HfTensors]
        | Callable[[Iterable[str]], HfSpec | Mapping[str, HfTensors]]
        | HfSpecProvider
        | HfLayoutProvider
        | None
    ) = None,
    patch_hf_config: ConfigPatcher | None = None,
) -> Path:
    """Write the parameters of the live *model* as a HuggingFace model directory (:func:`write`).

    By default, the parameter-to-HF conversion comes from ``model.hf_spec(parameter_names)`` (falling back to
    ``model.hf_layout(parameter_names)``); pass *spec* to override it (an :class:`HfSpec`, layout mapping, callable,
    or config/provider defining ``hf_spec`` / ``hf_layout``). Each parameter is gathered to the host and put in
    canonical layout first (``canonical_parameters``), so a model sharded over DP, FSDP or TP exports the same files
    as on one device. Rank-0 / single-process only (raises ``RuntimeError`` on non-zero ranks in a multi-rank
    distributed context); for multi-host or multi-rank jobs, save a dcp checkpoint and run
    :func:`export_from_checkpoint` on rank 0 or offline. The weights are written as *dtype* (float32, float16, or
    bfloat16; by default the dtype the parameters are stored in). When *hf_source_dir* is given, *patch_hf_config*
    (if provided) mutates the copied ``config.json`` dict in place after the model/spec's own config patcher; if
    ``config.json`` is copied with no config patcher at all, a ``UserWarning`` is emitted.

    Raises, before anything is written:
        CheckpointError: an FSDP module is still gathered (call ``reshard()`` first).
        TypeError: *spec* was omitted and *model* defines neither ``hf_spec()`` nor ``hf_layout()``, or *spec* has an
            unsupported type.
        NotImplementedError: the model has a parameter *spec* does not map: the export would drop it.
        RuntimeError: called on a non-zero rank in a multi-rank distributed context; *spec* names a parameter the model
            lacks; or a parameter's canonical shape disagrees with *spec*.
        ValueError: *dtype* is not float32, float16, or bfloat16; or it was left unset and the parameters are
            stored as more than one dtype, or as a dtype this export cannot write; or *spec* maps two keys to the same
            tied parameter; or a fused parameter's declared segments disagree with the HF tensors *spec* cuts it into
            (``check_fused_layout``); or a narrowing cast overflows to non-finite values.
    """
    _check_rank_zero("export")
    check_spec_kind(model, spec)
    check_fsdp_resharded(model)
    live_params = [live for live in collect_model(model) if live.info.role == "param"]
    infos = {live.key[len(MODEL_PREFIX) :]: live.info for live in live_params}
    resolved = (
        resolve_spec(model, tuple(infos))
        if spec is None
        else resolve_spec(spec, tuple(infos), fallback_patch_owner=model)
    )
    written = _validate_export(resolved.layout, infos, dtype, source="model", caller="export")
    ordered = _order_layout(resolved.layout)
    resolved_patch = chain_config_patchers(resolved.patch_hf_config, patch_hf_config)
    return _write(
        _canonical_parameters_from_live(live_params, names=ordered, preserve_order=True),
        ordered,
        out_dir,
        dtype=written,
        hf_source_dir=hf_source_dir,
        max_shard_size=max_shard_size,
        patch_hf_config=resolved_patch,
    )


def export_from_checkpoint(
    ckpt_dir: str | os.PathLike,
    spec: (
        HfSpec
        | Mapping[str, HfTensors]
        | Callable[[Iterable[str]], HfSpec | Mapping[str, HfTensors]]
        | HfSpecProvider
        | HfLayoutProvider
    ),
    out_dir: str | os.PathLike,
    *,
    hf_source_dir: str | os.PathLike | None = None,
    max_shard_size: int | str = "5GB",
    dtype: np.dtype | type | None = None,
    patch_hf_config: ConfigPatcher | None = None,
) -> Path:
    """Write the model parameters of the dcp checkpoint at *ckpt_dir* as a HuggingFace model directory, on the host
    with no device: the offline counterpart of :func:`export`, for a run sharded over many devices or hosts.

    Rank-0 / single-process only: raises ``RuntimeError`` if called on a non-zero rank in a multi-rank distributed
    context (guard with ``if rank == 0:`` after ``dcp.save(...)`` or run offline in a single process). *spec* is an
    :class:`HfSpec`, a layout mapping, a callable ``parameter_names -> HfSpec | layout``, or a model/config providing
    ``.hf_spec(parameter_names)`` or ``.hf_layout(parameter_names)``. By default the weights keep the dtype they were
    saved in. A fused parameter's segments, as the checkpoint recorded them, must agree with the layout
    (``check_fused_layout``). When *hf_source_dir* is given, *patch_hf_config* (if provided) mutates the copied
    ``config.json`` dict in place after *spec*'s own config patcher; if ``config.json`` is copied with no config patcher
    at all, a ``UserWarning`` is emitted.
    """
    _check_rank_zero("export_from_checkpoint")
    index = read_index(str(ckpt_dir))
    params = {
        key[len(MODEL_PREFIX) :]: entry
        for key, entry in index.entries.items()
        if key.startswith(MODEL_PREFIX) and entry.role == "param"
    }
    resolved = resolve_spec(spec, tuple(params))
    written = _validate_export(resolved.layout, params, dtype, source="checkpoint", caller="export_from_checkpoint")
    ordered = _order_layout(resolved.layout)
    resolved_patch = chain_config_patchers(resolved.patch_hf_config, patch_hf_config)
    return _write(
        _iter_canonical_from_index(str(ckpt_dir), index, role="param", names=ordered, preserve_order=True),
        ordered,
        out_dir,
        dtype=written,
        hf_source_dir=hf_source_dir,
        max_shard_size=max_shard_size,
        patch_hf_config=resolved_patch,
    )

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
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

import ttml.distributed_checkpointing as dcp
from ttml.common.utils import BF16_DTYPE as _BF16, STORED_FLOAT_DTYPES as _STORED_FLOAT_DTYPES, finite_range
from ttml.formats import (
    EXPORT_DTYPES as _EXPORT_DTYPES,
    CustomTransform,
    PathLike,
    WeightRule,
    apply_to_target,
    cast_for_export as _cast_for_export_impl,
    check_canonical_shape,
    check_rank_zero as _check_rank_zero,
    choose_staging_parent as _choose_staging_parent_impl,
    export_dtype as _export_dtype,
    reject_json_constant as _reject_json_constant,
    save_safetensors_streaming as _save_safetensors_streaming,
    staged_install as _staged_install_impl,
    validate_out_dir as _validate_out_dir,
)

from ._spec import (
    HF_DTYPE_NAMES,
    HF_FLOAT_DTYPES,
    ConfigPatcher,
    HfSpec,
    HfSpecLike,
    chain_config_patchers,
    check_fused_layout,
    check_spec_kind,
    read_hf_config,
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
_STORED_DTYPE_NAMES: Mapping[str, np.dtype] = {tag: HF_FLOAT_DTYPES[tag] for tag in _STORED_FLOAT_DTYPES}
_INT_RE = re.compile(r"([0-9]+)")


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


def _cast_for_export(name: str, value: np.ndarray, target: np.dtype) -> np.ndarray:
    return _cast_for_export_impl(name, value, target, finite_range_fn=finite_range)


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
) -> np.dtype:
    """Validate *rules* against live ``TensorInfo`` or checkpoint ``Entry`` metadata (resolving tied aliases from
    ``live_keys``) and resolve the output dtype."""
    name_to_primary = dcp.alias_map(
        ((f"{_MODEL_PREFIX}{key}", entry.live_keys, key) for key, entry in entries.items()),
        _MODEL_PREFIX,
    )
    seen_primary = resolve_rule_primaries(rules, name_to_primary, missing_msg=f"the {source} has no parameters")
    required_params = {key for key, entry in entries.items() if entry.role == "param"}
    _refuse_unmapped(required_params, seen_primary, caller=caller)
    stored: set[np.dtype] = set()
    for rule in rules:
        if len(rule.ttml.tensors) == 1:
            info = entries[name_to_primary[rule.ttml.tensors[0].name]]
            check_fused_layout(rule, info.transform, info.tp_split)
        for ref in rule.ttml.tensors:
            info = entries[name_to_primary[ref.name]]
            check_canonical_shape(ref.name, ref.shape, info.canonical_shape)
            if dtype is None:
                if (numpy_dtype := _STORED_DTYPE_NAMES.get(info.dtype)) is None:
                    verb = "stored" if source == "model" else "saved"
                    raise ValueError(
                        f"{ref.name}: {verb} as {info.dtype}; pass dtype to export it as float32, float16, or bfloat16"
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
    original = read_hf_config(source_config)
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


def _choose_staging_parent(resolved_out: Path) -> Path:
    return _choose_staging_parent_impl(resolved_out, stat_fn=os.stat)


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


def _staged_install(
    out_path: Path,
    resolved_out: Path,
    stage_fn: Callable[[Path], None],
    *,
    prefix: str,
    label: str = "export",
    stale: Sequence[Path] = (),
    warn_stacklevel: int = 3,
) -> Path:
    return _staged_install_impl(
        out_path,
        resolved_out,
        stage_fn,
        prefix=prefix,
        label=label,
        stale=stale,
        warn_stacklevel=warn_stacklevel,
        replace_fn=os.replace,
        rmtree_fn=shutil.rmtree,
        stat_fn=os.stat,
    )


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

    def _stage_hf(staging_path: Path) -> None:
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

    return _staged_install(
        out_path,
        resolved_out,
        _stage_hf,
        prefix=".hf_export_",
        label="export",
        stale=stale,
        warn_stacklevel=warn_stacklevel,
    )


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
    """Write canonical *parameters*, ``(name, array)`` pairs (not a mapping; pass ``state_dict.items()``), as a
    HuggingFace model directory according to *spec*.

    Every TTML parameter *spec* maps must come exactly once; each :class:`~ttml.formats.WeightRule` transforms its TTML
    tensors into HF tensors (:func:`~ttml.formats.apply_to_target`) and writes them as *dtype*. Yielded arrays may be
    retained without copying until their shard is flushed, so producers must not mutate or reuse an array buffer between
    yields. Weights are laid out as ``save_pretrained`` lays them out: one ``model.safetensors``, or shards of at most
    *max_shard_size* with ``model.safetensors.index.json``, following *spec*'s rule order. A shard is written as soon as
    its tensors are in, so host RAM holds about one shard when parameters arrive in rule order. Config and tokenizer
    files of *hf_source_dir* are copied alongside with ``config.json`` updated to match *dtype* and patched in place
    (return values are ignored) by ``spec.patch_hf_config`` followed by *patch_hf_config* (if both are omitted while
    *hf_source_dir* contains ``config.json``, a ``UserWarning`` is emitted). Rank-0 / single-process only.
    """
    _check_rank_zero("write")
    if isinstance(parameters, Mapping):
        raise TypeError(
            "parameters must be an iterable of (name, array) pairs, not a Mapping (pass parameters.items())"
        )
    return _write(
        parameters,
        spec,
        out_dir,
        dtype=dtype,
        hf_source_dir=hf_source_dir,
        max_shard_size=max_shard_size,
        patch_hf_config=patch_hf_config,
    )


def _export_from_entries(
    entries: Mapping[str, Any],
    spec: HfSpecLike | None,
    out_dir: PathLike,
    make_stream: Callable[[tuple[str, ...]], Iterable[tuple[str, np.ndarray]]],
    *,
    source: str,
    caller: str,
    dtype: np.dtype | type | None,
    hf_source_dir: PathLike | None,
    max_shard_size: int | str,
    patch_hf_config: ConfigPatcher | None,
    model: Any | None = None,
) -> Path:
    resolved = resolve_spec(spec, tuple(entries), model=model)
    if resolved.check_export is not None:
        resolved.check_export()
    written = _validate_export(resolved.rules, entries, dtype, source=source, caller=caller)
    ordered_spec = HfSpec(
        rules=_order_rules(resolved.rules),
        patch_hf_config=resolved.patch_hf_config,
    )
    return _write(
        make_stream(ordered_spec.ttml_names),
        ordered_spec,
        out_dir,
        dtype=written,
        hf_source_dir=hf_source_dir,
        max_shard_size=max_shard_size,
        patch_hf_config=patch_hf_config,
        warn_stacklevel=5,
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
    """Write the parameters of the live *model* as a HuggingFace model directory (:func:`write`).

    By default, resolves ``type(model).hf_spec(model.config, parameter_names)`` (fail-closed: raises ``TypeError`` if
    the model class does not define ``hf_spec``). Pass *spec* to override (an :class:`HfSpec`, a ``(ModelClass,
    config)`` pair, or a callable ``parameter_names -> HfSpec``). An explicit *patch_hf_config* mutates the copied
    ``config.json`` dict in place (return value ignored) and chains after the resolved spec's own ``patch_hf_config``
    (if neither is set when *hf_source_dir* contains ``config.json``, a ``UserWarning`` is emitted). Each parameter is
    gathered to the host and put in canonical layout first (:func:`~ttml.distributed_checkpointing.canonical_parameters`),
    so DP, FSDP, and TP models export identically to a single-device model; FSDP modules left gathered raise
    :class:`~ttml.distributed_checkpointing.CheckpointError`. Rank-0 / single-process only; for multi-host TP/FSDP jobs,
    save a DCP checkpoint and run :func:`export_from_checkpoint` on rank 0 or offline.
    """
    _check_rank_zero("export")
    check_spec_kind(model, spec)
    infos = dcp.inspect_model(model, roles=("param",))
    return _export_from_entries(
        infos,
        spec,
        out_dir,
        lambda ordered_names: dcp.canonical_parameters(
            model, names=ordered_names, roles=("param",), preserve_order=True
        ),
        source="model",
        caller="export",
        dtype=dtype,
        hf_source_dir=hf_source_dir,
        max_shard_size=max_shard_size,
        patch_hf_config=patch_hf_config,
        model=model,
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
    """Write the model parameters of the DCP checkpoint at *ckpt_dir* as a HuggingFace model directory, on the host
    with no device: the offline counterpart of :func:`export`, for runs sharded over many devices or hosts.

    *spec* is an :class:`HfSpec`, a ``(ModelClass, config)`` pair where ``ModelClass`` defines ``hf_spec``, or a
    callable ``parameter_names -> HfSpec``. An explicit *patch_hf_config* mutates the copied ``config.json`` dict in
    place (return value ignored) and chains after the resolved spec's own ``patch_hf_config`` (if neither is set when
    *hf_source_dir* contains ``config.json``, a ``UserWarning`` is emitted). Rank-0 / single-process only.
    """
    _check_rank_zero("export_from_checkpoint")
    check_spec_kind(None, spec)
    index = dcp.read_index(str(ckpt_dir))
    params = {
        key[len(_MODEL_PREFIX) :]: entry
        for key, entry in index.entries.items()
        if key.startswith(_MODEL_PREFIX) and entry.role == "param"
    }
    return _export_from_entries(
        params,
        spec,
        out_dir,
        lambda ordered_names: dcp.iter_canonical(
            str(ckpt_dir), role="param", names=ordered_names, preserve_order=True, index=index
        ),
        source="checkpoint",
        caller="export_from_checkpoint",
        dtype=dtype,
        hf_source_dir=hf_source_dir,
        max_shard_size=max_shard_size,
        patch_hf_config=patch_hf_config,
    )

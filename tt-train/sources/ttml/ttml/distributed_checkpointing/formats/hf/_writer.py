# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Write a TTML model or DCP checkpoint as a HuggingFace model directory.

A model declares its conversions as an :class:`HfSpec` (or a plain ``{parameter name: HfTensors}`` layout). This module
owns the format-specific writing that is identical across models: dtypes, sharding into ``model*.safetensors`` +
``model.safetensors.index.json`` as ``save_pretrained`` lays them out, staged replacement with rollback, and copying
(and optionally patching) config and tokenizer files alongside.

The parameters come in canonical layout (``ttml.distributed_checkpointing``): what a single-device, TP=1 model holds,
without vocab padding. So the same writer exports a model trained with DP, FSDP or TP in-process (:func:`export`), and
a dcp checkpoint on the host with no device (:func:`export_from_checkpoint`).
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Protocol

import ml_dtypes
import numpy as np

import ttnn

from ..._canonical import canonical_parameters, iter_canonical
from ..._index import read_index
from ..._state_dict import MODEL_PREFIX, check_fsdp_resharded, collect_model
from ._spec import ConfigPatcher, HfSpec, HfTensors, check_canonical_shape, check_fused_layout, split_hf_tensors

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

# A parameter's stored dtype, as numpy writes it. float16 is not stored, but loaders read it, so an explicit
# ``dtype`` may still ask for it.
_STORED_DTYPES = {
    ttnn.DataType.FLOAT32: np.dtype(np.float32),
    ttnn.DataType.BFLOAT16: np.dtype(ml_dtypes.bfloat16),
}
# The same, by the dtype name a dcp checkpoint records.
_CHECKPOINT_DTYPES = {"F32": np.dtype(np.float32), "BF16": np.dtype(ml_dtypes.bfloat16)}
_EXPORT_DTYPES = frozenset((*_STORED_DTYPES.values(), np.dtype(np.float16)))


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


def _refuse_unmapped(names: Iterable[str], layout: Mapping[str, HfTensors], *, caller: str = "export") -> None:
    if unmapped := sorted(set(names) - set(layout)):
        detail = "".join(f"\n  {name}" for name in unmapped)
        raise NotImplementedError(
            f"{caller} has no HF tensor to write these parameters to, and would drop them:{detail}"
        )


def _resolve_config_patch(obj: Any) -> ConfigPatcher | None:
    patch = getattr(obj, "patch_hf_config", None)
    if callable(patch):
        return patch
    patch = getattr(getattr(obj, "config", None), "patch_hf_config", None)
    return patch if callable(patch) else None


def _coerce_spec(value: Any, *, source: str = "spec") -> HfSpec:
    if isinstance(value, HfSpec):
        return value
    if isinstance(value, Mapping):
        return HfSpec(layout=value)
    raise TypeError(
        f"{source} must resolve to an HfSpec or a mapping of parameter names to HfTensors, got {type(value).__name__}"
    )


def write(
    parameters: Iterable[tuple[str, np.ndarray]],
    layout: Mapping[str, HfTensors],
    out_dir: str | os.PathLike,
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
    files of *hf_source_dir* (the checkpoint the model was loaded from) are copied alongside, so the directory loads
    with ``AutoModelForCausalLM.from_pretrained``. Output files are staged and moved into *out_dir* only after all
    shards succeed, replacing any earlier export's weights with rollback on error.
    """
    from huggingface_hub import split_state_dict_into_shards_factory
    from safetensors.numpy import save_file

    if dtype is None:
        names = ", ".join(sorted(item.name for item in _EXPORT_DTYPES))
        raise ValueError(f"write requires an explicit dtype ({names})")
    written = _export_dtype(dtype, set())
    if not layout:
        raise ValueError("layout must map at least one parameter")
    shapes: dict[str, tuple[int, ...]] = {}
    for held in layout.values():
        for tensor in held.tensors:
            if tensor.name in shapes:
                raise ValueError(f"duplicate HF tensor name in layout: {tensor.name}")
            shapes[tensor.name] = tensor.shape

    out_path = Path(out_dir)
    if (out_path.exists() or out_path.is_symlink()) and not out_path.is_dir():
        raise NotADirectoryError(f"out_dir exists and is not a directory: {out_path}")
    source_dir: Path | None = None
    if hf_source_dir is not None:
        source_dir = Path(hf_source_dir)
        if not source_dir.is_dir():
            raise FileNotFoundError(f"hf_source_dir does not exist or is not a directory: {source_dir}")
        if out_path.resolve() == source_dir.resolve():
            raise ValueError(f"out_dir and hf_source_dir must be different directories: {out_path}")

    split = split_state_dict_into_shards_factory(
        shapes,
        get_storage_size=lambda shape: int(np.prod(shape)) * written.itemsize,
        filename_pattern="model{suffix}.safetensors",
        max_shard_size=max_shard_size,
    )

    resolved_out = out_path.resolve()
    staging_parent = resolved_out if resolved_out.is_dir() else resolved_out.parent
    created_parents: list[Path] = []
    probe = staging_parent
    while not probe.exists():
        created_parents.append(probe)
        if probe.parent == probe:
            break
        probe = probe.parent
    staging_parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=staging_parent, prefix=".hf_export_") as staging:
            staging_path = Path(staging)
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
                    pending[hf_name] = value.astype(written, copy=False)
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
                (staging_path / WEIGHTS_INDEX_NAME).write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
            if source_dir is not None:
                for file_name in HF_CONFIG_FILES:
                    source = source_dir / file_name
                    if source.is_file():
                        shutil.copy2(source, staging_path / file_name)
                config_file = staging_path / "config.json"
                if patch_hf_config is not None and config_file.is_file():
                    original = json.loads(config_file.read_text(encoding="utf-8"))
                    patched = dict(original)
                    result = patch_hf_config(patched)
                    updated = patched if result is None else result
                    if updated != original:
                        config_file.write_text(json.dumps(updated, indent=2, sort_keys=True) + "\n", encoding="utf-8")

            created_out = not resolved_out.exists()
            out_path.mkdir(parents=True, exist_ok=True)
            if created_out:
                created_parents.insert(0, resolved_out)
            staged_files = list(staging_path.iterdir())
            new_names = {staged_file.name for staged_file in staged_files}
            # A previous export's shards would be loaded alongside these.
            stale = list(
                dict.fromkeys(
                    [out_path / WEIGHTS_NAME, out_path / WEIGHTS_INDEX_NAME, *out_path.glob("model-*-of-*.safetensors")]
                )
            )
            for candidate in [*(out_path / sf.name for sf in staged_files), *stale]:
                if candidate.is_dir() and not candidate.is_symlink():
                    raise IsADirectoryError(f"cannot replace directory in out_dir with exported file: {candidate}")
            backup_path = staging_path / ".backup"
            backup_path.mkdir()
            backed_up: list[tuple[Path, Path]] = []
            installed: list[Path] = []
            try:
                for staged_file in staged_files:
                    target = out_path / staged_file.name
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
            except BaseException:
                for target in reversed(installed):
                    target.unlink(missing_ok=True)
                for backup, target in reversed(backed_up):
                    os.replace(backup, target)
                raise
    except BaseException:
        for parent in created_parents:
            try:
                parent.rmdir()
            except OSError:
                break
        raise
    return out_path


class _HfSpecProvider(Protocol):
    def hf_spec(self, parameter_names: Iterable[str] | None = None) -> HfSpec: ...


class _HfLayoutProvider(Protocol):
    def hf_layout(self, parameter_names: Iterable[str] | None = None) -> Mapping[str, HfTensors]: ...


def _resolve_model_spec(model: Any, spec: HfSpec | Mapping[str, HfTensors] | None) -> HfSpec:
    if spec is not None:
        resolved = _coerce_spec(spec, source="spec")
        if resolved.patch_hf_config is None:
            patch = _resolve_config_patch(model)
            if patch is not None:
                return HfSpec(layout=resolved.layout, patch_hf_config=patch)
        return resolved
    spec_fn = getattr(model, "hf_spec", None)
    if callable(spec_fn):
        return _coerce_spec(spec_fn(), source=f"{type(model).__name__}.hf_spec()")
    layout_fn = getattr(model, "hf_layout", None)
    if callable(layout_fn):
        resolved = _coerce_spec(layout_fn(), source=f"{type(model).__name__}.hf_layout()")
        patch = _resolve_config_patch(model)
        return HfSpec(layout=resolved.layout, patch_hf_config=patch) if patch is not None else resolved
    raise TypeError(f"{type(model).__name__} does not define hf_spec() or hf_layout(); pass spec explicitly")


def export(
    model: Any,
    out_dir: str | os.PathLike,
    hf_source_dir: str | os.PathLike | None = None,
    max_shard_size: int | str = "5GB",
    dtype: np.dtype | type | None = None,
    spec: HfSpec | Mapping[str, HfTensors] | None = None,
    patch_hf_config: ConfigPatcher | None = None,
) -> Path:
    """Write the parameters of the live *model* as a HuggingFace model directory (:func:`write`).

    By default, the parameter-to-HF conversion comes from ``model.hf_spec()`` (falling back to ``model.hf_layout()``);
    pass *spec* to override it. Each parameter is gathered to the host and put in canonical layout first
    (``canonical_parameters``), so a model sharded over DP, FSDP or TP exports the same files as on one device.
    Intended for single-process (or rank-0) export; for multi-host or multi-rank jobs, save a dcp checkpoint and use
    :func:`export_from_checkpoint`. The weights are written as *dtype* (float32, float16, or bfloat16; by default the
    dtype the parameters are stored in).

    Raises, before anything is written:
        CheckpointError: an FSDP module is still gathered (call ``reshard()`` first).
        TypeError: *spec* was omitted and *model* defines neither ``hf_spec()`` nor ``hf_layout()``.
        NotImplementedError: the model has a parameter *spec* does not map: the export would drop it.
        RuntimeError: *spec* names a parameter the model lacks, or a parameter's canonical shape disagrees with *spec*.
        ValueError: *dtype* is not float32, float16, or bfloat16; or it was left unset and the parameters are
            stored as more than one dtype, or as a dtype this export cannot write; or a fused parameter's declared
            segments disagree with the HF tensors *spec* cuts it into (``check_fused_layout``).
    """
    resolved = _resolve_model_spec(model, spec)
    layout = resolved.layout
    check_fsdp_resharded(model)
    parameters = model.parameters()
    _refuse_unmapped(parameters, layout, caller="export")
    if missing := sorted(set(layout) - set(parameters)):
        raise RuntimeError(f"the model has no parameters {missing}")
    infos = {live.key[len(MODEL_PREFIX) :]: live.info for live in collect_model(model) if live.info.role == "param"}
    for name in parameters:
        held = layout[name]
        check_fused_layout(name, held, infos[name].transform, infos[name].tp_split)
        check_canonical_shape(name, held, infos[name].canonical_shape)
    stored: set[np.dtype] = set()
    if dtype is None:
        for name in layout:
            param_dtype = parameters[name].dtype()
            if (numpy_dtype := _STORED_DTYPES.get(param_dtype)) is None:
                raise ValueError(
                    f"{name}: stored as {param_dtype}; pass dtype to export it as float32, float16, or bfloat16"
                )
            stored.add(numpy_dtype)
    written = _export_dtype(dtype, stored)
    # In the order canonical_parameters gives them, so each shard is written as soon as it is complete.
    ordered = {name: layout[name] for name in parameters}
    resolved_patch = resolved.patch_hf_config if patch_hf_config is None else patch_hf_config
    return write(
        canonical_parameters(model, names=ordered),
        ordered,
        out_dir,
        written,
        hf_source_dir,
        max_shard_size,
        patch_hf_config=resolved_patch,
    )


def export_from_checkpoint(
    ckpt_dir: str | os.PathLike,
    spec: (
        HfSpec
        | Mapping[str, HfTensors]
        | Callable[[Iterable[str]], HfSpec | Mapping[str, HfTensors]]
        | _HfSpecProvider
        | _HfLayoutProvider
    ),
    out_dir: str | os.PathLike,
    hf_source_dir: str | os.PathLike | None = None,
    max_shard_size: int | str = "5GB",
    dtype: np.dtype | type | None = None,
    patch_hf_config: ConfigPatcher | None = None,
) -> Path:
    """Write the model parameters of the dcp checkpoint at *ckpt_dir* as a HuggingFace model directory, on the host
    with no device: the offline counterpart of :func:`export`, for a run sharded over many devices or hosts. *spec* is
    an :class:`HfSpec`, a layout mapping, a callable ``parameter_names -> HfSpec | layout``, or a model/config
    providing ``.hf_spec(parameter_names)`` or ``.hf_layout(parameter_names)``. By default the weights keep the dtype
    they were saved in. A fused parameter's segments, as the checkpoint recorded them, must agree with the layout
    (``check_fused_layout``)."""
    params = {
        key[len(MODEL_PREFIX) :]: entry
        for key, entry in read_index(str(ckpt_dir)).entries.items()
        if key.startswith(MODEL_PREFIX) and entry.role == "param"
    }
    if isinstance(spec, (HfSpec, Mapping)):
        resolved = _coerce_spec(spec, source="spec")
    elif callable(getattr(spec, "hf_spec", None)):
        resolved = _coerce_spec(spec.hf_spec(tuple(params)), source="spec")
    elif callable(getattr(spec, "hf_layout", None)):
        resolved = _coerce_spec(spec.hf_layout(tuple(params)), source="spec")
    elif callable(spec):
        resolved = _coerce_spec(spec(tuple(params)), source="spec")
    else:
        raise TypeError(
            "spec must be an HfSpec, a mapping, a callable, or provide hf_spec(parameter_names) / "
            f"hf_layout(parameter_names); got {type(spec).__name__}"
        )
    resolved_layout = resolved.layout
    _refuse_unmapped(params, resolved_layout, caller="export_from_checkpoint")
    if missing := sorted(set(resolved_layout) - set(params)):
        raise RuntimeError(f"the checkpoint has no parameters {missing}")
    for name, held in resolved_layout.items():
        check_fused_layout(name, held, params[name].transform, params[name].tp_split)
        check_canonical_shape(name, held, params[name].canonical_shape)
    stored: set[np.dtype] = set()
    if dtype is None:
        for name in resolved_layout:
            if (numpy_dtype := _CHECKPOINT_DTYPES.get(params[name].dtype)) is None:
                raise ValueError(f"{name}: saved as {params[name].dtype}; pass dtype to export it")
            stored.add(numpy_dtype)
    written = _export_dtype(dtype, stored)
    ordered = {name: resolved_layout[name] for name in sorted(resolved_layout)}  # iter_canonical gives the keys sorted
    resolved_patch = (
        (resolved.patch_hf_config or _resolve_config_patch(spec)) if patch_hf_config is None else patch_hf_config
    )
    return write(
        iter_canonical(str(ckpt_dir)),
        ordered,
        out_dir,
        written,
        hf_source_dir,
        max_shard_size,
        patch_hf_config=resolved_patch,
    )

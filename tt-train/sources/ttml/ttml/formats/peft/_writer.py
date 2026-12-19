# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""PEFT LoRA adapter exporters (live model and offline DCP checkpoint)."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

import ttml.distributed_checkpointing as dcp
from ttml.formats import (
    FormatSpec,
    cast_for_export,
    check_rank_zero,
    export_dtype,
    save_safetensors_streaming,
    staged_install,
    validate_out_dir,
    validate_positive_int,
    validate_str_collection,
)

from ._spec import (
    ADAPTER_CONFIG_NAME,
    ADAPTER_WEIGHTS_NAME,
    LoraLayer,
    _adapted_weight,
    _check_finite_number,
    _common_root,
    _infer_trainable_root,
    _leaf,
    _lora_layers,
    _match_target_names,
    _validate_adapter_config_args,
    adapter_config,
    lora_to_peft,
    validate_lora_layer_metadata,
)


def _validate_adapter_out_dir(out_path: Path) -> Path:
    resolved_out = validate_out_dir(out_path)
    for file_name in (ADAPTER_WEIGHTS_NAME, ADAPTER_CONFIG_NAME):
        candidate = resolved_out / file_name
        if candidate.is_dir() and not candidate.is_symlink():
            raise IsADirectoryError(f"cannot replace directory in out_dir with exported file: {candidate}")
    return resolved_out


def _check_spec_exportable(spec: FormatSpec) -> None:
    check_export = getattr(spec, "check_export", None)
    if callable(check_export):
        check_export()


def _write_adapter_validated(
    layers: Sequence[LoraLayer],
    arrays: Mapping[str, np.ndarray],
    config: Mapping[str, Any],
    out_path: Path,
    resolved_out: Path,
    written: np.dtype,
) -> Path:
    config_text = json.dumps(config, indent=2, sort_keys=True, allow_nan=False) + "\n"

    tensors: dict[str, np.ndarray] = {}
    for layer in layers:
        for key, value in lora_to_peft(arrays[layer.a], arrays[layer.b], layer).items():
            if key in tensors:
                raise ValueError(f"{key}: written by more than one LoRA layer")
            if not np.isfinite(value).all():
                raise ValueError(f"{key}: adapter contains non-finite values (NaN or Inf)")
            tensors[key] = cast_for_export(key, value, written)

    def _stage_peft(staging_path: Path) -> None:
        save_safetensors_streaming(tensors, staging_path / ADAPTER_WEIGHTS_NAME, metadata={"format": "pt"})
        (staging_path / ADAPTER_CONFIG_NAME).write_text(config_text, encoding="utf-8")

    return staged_install(
        out_path,
        resolved_out,
        _stage_peft,
        prefix=".peft_export_",
        label="PEFT export",
        warn_stacklevel=4,
    )


def _write_adapter(
    layers: Sequence[LoraLayer],
    arrays: Mapping[str, np.ndarray],
    config: Mapping[str, Any],
    out_dir: str | os.PathLike,
    dtype: np.dtype | type,
) -> Path:
    """Atomically write ``adapter_model.safetensors`` and ``adapter_config.json`` in *out_dir*."""
    if dtype is None:
        raise ValueError("dtype is required and must be float32, float16, or bfloat16")
    written = export_dtype(dtype, set())
    out_path = Path(out_dir)
    resolved_out = _validate_adapter_out_dir(out_path)
    return _write_adapter_validated(layers, arrays, config, out_path, resolved_out, written)


def export_peft(
    model: Any,
    spec: FormatSpec,
    out_dir: str | os.PathLike,
    base_model_name_or_path: str,
    use_rslora: bool = False,
    lora_dropout: float = 0.0,
    revision: str | None = None,
    dtype: np.dtype | type = np.float32,
) -> Path:
    """Write the LoRA adapters of the live *model* as a PEFT adapter directory, which ``PeftModel.from_pretrained``
    loads onto the HF model *base_model_name_or_path*. Each adapter is gathered in canonical layout first, so any
    DP/FSDP/TP layout on rank 0 writes the same files. A ``B`` whose row order disagrees with *spec* is refused before
    anything is written (:func:`check_fused_layout`).

    Rank-0 / single-process only: rank 0 must hold every LoRA parameter whole across its local mesh (single-host
    DP/TP/FSDP). For multi-host sharded models (e.g. multi-host TP), save a DCP checkpoint and run
    :func:`export_peft_from_checkpoint` offline on the host."""
    check_rank_zero("export_peft")
    if not isinstance(base_model_name_or_path, str) or not base_model_name_or_path.strip():
        raise ValueError("base_model_name_or_path is required: PEFT loads an adapter onto that model")
    _validate_adapter_config_args(base_model_name_or_path, use_rslora, lora_dropout, revision)
    if not isinstance(spec, FormatSpec):
        raise TypeError(f"spec must be a FormatSpec (e.g. from Model.hf_spec()), got {type(spec).__name__}")
    _check_spec_exportable(spec)
    if dtype is None:
        raise ValueError("dtype is required and must be float32, float16, or bfloat16")
    written = export_dtype(dtype, set())
    out_path = Path(out_dir)
    resolved_out = _validate_adapter_out_dir(out_path)

    infos = dcp.inspect_model(model, roles=("param",))
    layers = _lora_layers(model, spec, infos=infos)
    lora_names = {name for layer in layers for name in (layer.a, layer.b)}
    extra_trainable = sorted(
        name for name, tensor in model.parameters().items() if name not in lora_names and tensor.get_requires_grad()
    )
    if extra_trainable:
        raise ValueError(
            "export_peft writes bias='none' and modules_to_save=None, so it would drop trainable non-LoRA "
            f"parameters: {extra_trainable[:4]}"
        )
    for layer in layers:
        if layer.a not in infos or layer.b not in infos:
            raise ValueError(f"{layer.a}/{layer.b}: LoRA parameters missing from dcp.inspect_model")
        validate_lora_layer_metadata(layer, infos[layer.a], infos[layer.b])

    config = adapter_config(layers, base_model_name_or_path, use_rslora, lora_dropout, revision, spec=spec)
    arrays = dict(dcp.canonical_parameters(model, names=[name for layer in layers for name in (layer.a, layer.b)]))
    return _write_adapter_validated(layers, arrays, config, out_path, resolved_out, written)


def export_peft_from_checkpoint(
    ckpt_dir: str | os.PathLike,
    spec: FormatSpec,
    out_dir: str | os.PathLike,
    base_model_name_or_path: str,
    target_modules: Iterable[str],
    lora_alpha: float,
    use_rslora: bool = False,
    lora_dropout: float = 0.0,
    revision: str | None = None,
    dtype: np.dtype | type = np.float32,
    *,
    per_projection: bool = True,
) -> Path:
    """Write the LoRA adapters in the DCP checkpoint at *ckpt_dir* as a PEFT adapter directory, on the host with no
    device: the offline counterpart of :func:`export_peft`. Rank-0 / single-process only.

    Pass ``per_projection=False`` when exporting a checkpoint trained with shared-A fused layers (no ``LoraBlocks``).
    With the default ``per_projection=True``, a single-slot ``lora_A`` on a multi-projection fused weight is refused
    rather than silently exported as a shared-A adapter."""
    check_rank_zero("export_peft_from_checkpoint")
    if not isinstance(base_model_name_or_path, str) or not base_model_name_or_path.strip():
        raise ValueError("base_model_name_or_path is required: PEFT loads an adapter onto that model")
    _validate_adapter_config_args(base_model_name_or_path, use_rslora, lora_dropout, revision)
    if not isinstance(spec, FormatSpec):
        raise TypeError(f"spec must be a FormatSpec (e.g. from Model.hf_spec()), got {type(spec).__name__}")
    _check_spec_exportable(spec)
    if not isinstance(per_projection, bool):
        raise TypeError(f"per_projection must be bool, got {type(per_projection).__name__}")
    wanted_tuple = validate_str_collection(target_modules, source="target_modules", item_desc="HF projection names")
    if not wanted_tuple:
        raise ValueError("target_modules must be non-empty")
    alpha = _check_finite_number(lora_alpha, name="lora_alpha")
    if dtype is None:
        raise ValueError("dtype is required and must be float32, float16, or bfloat16")
    written = export_dtype(dtype, set())
    out_path = Path(out_dir)
    resolved_out = _validate_adapter_out_dir(out_path)

    index = dcp.read_index(str(ckpt_dir))
    entries = {
        key[len("model/") :]: entry
        for key, entry in index.entries.items()
        if key.startswith("model/") and entry.role == "param"
    }
    orphan_b = sorted(
        name for name in entries if name.endswith("/lora_B") and f"{name[: -len('/lora_B')]}/lora_A" not in entries
    )
    if orphan_b:
        raise ValueError(f"{orphan_b[0]}: the checkpoint holds lora_B with no matching lora_A")

    lora_a_names = sorted(name for name in entries if name.endswith("/lora_A"))
    lora_prefixes = [name[: -len("/lora_A")] for name in lora_a_names]
    wanted = set(wanted_tuple)
    layers: list[LoraLayer] = []
    seen: set[str] = set()
    seen_rules: dict[str, str] = {}
    ckpt_root = _infer_trainable_root(lora_prefixes, spec) if index.trainable_only else _common_root(list(entries))
    for name, prefix in zip(lora_a_names, lora_prefixes, strict=True):
        b_name = f"{prefix}/lora_B"
        if b_name not in entries:
            raise ValueError(f"{prefix}: the checkpoint holds its lora_A but no lora_B")
        key, rule = _adapted_weight(prefix, spec, model_root=ckpt_root)
        if key in seen_rules:
            raise ValueError(f"{prefix}: maps to the same spec rule {key!r} as {seen_rules[key]}")
        seen_rules[key] = prefix
        adapted, matched = _match_target_names(rule, wanted)
        projections = [_leaf(ref.name) for ref in rule.target.tensors]
        a_shape = entries[name].canonical_shape
        b_shape = entries[b_name].canonical_shape
        if len(a_shape) < 2:
            raise ValueError(f"{name}: expected at least a 2-D canonical shape, got {a_shape}")
        if len(b_shape) < 2:
            raise ValueError(f"{b_name}: expected at least a 2-D canonical shape, got {b_shape}")
        rank = validate_positive_int(int(b_shape[-1]), what=f"{b_name}.rank")
        a_rows = int(a_shape[-2])
        slots, rest = divmod(a_rows, rank)
        n_targets = len(rule.target.tensors)
        if not rest and n_targets == 1 and slots == 1 and adapted == (True,):
            shared = True  # single projection
        elif not rest and n_targets > 1 and not per_projection and slots == 1 and all(adapted):
            shared = True  # fused layer trained without LoraBlocks (shared A across all projections)
        elif not rest and n_targets > 1 and per_projection and slots == sum(adapted) and slots > 0:
            shared = False  # an adapter per adapted projection (LoraBlocks)
        else:
            hint = ""
            if not rest and n_targets > 1 and per_projection and slots == 1 and all(adapted):
                hint = "; pass per_projection=False if this checkpoint was trained with a shared A (no LoraBlocks)"
            raise ValueError(
                f"{prefix}: lora_A has {a_rows} rows for adapters of rank {rank} on "
                f"{projections}, which target_modules {sorted(wanted)} do not match{hint}"
            )
        scaling = alpha / (math.sqrt(rank) if use_rslora else rank)
        layer = LoraLayer(name, b_name, rule, adapted, shared, rank, scaling)
        validate_lora_layer_metadata(layer, entries[name], entries[b_name])
        seen.update(matched)
        layers.append(layer)
    if not layers:
        raise ValueError(f"{ckpt_dir} holds no LoRA adapters")
    if index.trainable_only:
        lora_names = {name for layer in layers for name in (layer.a, layer.b)}
        extra_trainable = sorted(name for name in entries if name not in lora_names)
        if extra_trainable:
            raise ValueError(
                "export_peft_from_checkpoint writes bias='none' and modules_to_save=None, so it would drop "
                f"trainable non-LoRA parameters saved in the checkpoint: {extra_trainable[:4]}"
            )
    if unknown := sorted(wanted - seen):
        raise ValueError(f"target_modules names {unknown}, which no adapter in the checkpoint adapts")
    config = adapter_config(layers, base_model_name_or_path, use_rslora, lora_dropout, revision, spec=spec)
    arrays = dict(
        dcp.iter_canonical(str(ckpt_dir), names=[name for layer in layers for name in (layer.a, layer.b)], index=index)
    )
    return _write_adapter_validated(layers, arrays, config, out_path, resolved_out, written)

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""PEFT LoRA adapter exporter for live models."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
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
)

from ._spec import (
    ADAPTER_CONFIG_NAME,
    ADAPTER_WEIGHTS_NAME,
    LoraLayer,
    _lora_layers,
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
    DP/TP/FSDP)."""
    check_rank_zero("export_peft")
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

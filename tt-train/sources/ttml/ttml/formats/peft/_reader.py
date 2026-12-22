# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""PEFT LoRA adapter loader (``load_peft``)."""

from __future__ import annotations

import functools
import json
import os
import zlib
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np

import ttml.distributed_checkpointing as dcp
from ttml.common.utils import BF16_DTYPE, STORED_FLOAT_DTYPES, range_fits_dtype, validate_non_empty_str
from ttml.formats import (
    FLOAT_DTYPES,
    FormatSpec,
    reject_json_constant,
    rule_agreement_sig,
)

from ._spec import (
    ADAPTER_CONFIG_NAME,
    ADAPTER_WEIGHTS_NAME,
    LoraLayer,
    _check_config,
    _check_peft_array_dtype,
    _normalize_peft_key_map,
    lora_layers,
    peft_keys,
    peft_to_lora,
    validate_lora_layer_metadata,
)

_LOAD_WORDING = dcp.AssignWording(
    op="peft.load_peft",
    item_noun="LoRA adapters",
    past_verb="loaded",
    partly="the model's adapters are partly loaded",
    retry="load again or discard it",
    verb="loading",
)


def load_peft(
    model: Any,
    spec: FormatSpec,
    adapter_dir: str | os.PathLike,
    base_model_name_or_path: str | None = None,
    *,
    ranks: Sequence[int] | None = None,
) -> None:
    """Load the PEFT adapter in *adapter_dir* into the LoRA layers of the live *model*, the inverse of
    :func:`export_peft`. Every check runs before any parameter is written:

    - **Before FSDP resharding (``prepare``):** path/file existence, ``adapter_config.json``, tensor keys/shapes/dtypes,
      finiteness (NaN/Inf), shared-A equality, and cross-rank agreement (config, spec, and per-tensor CRC32). Failures
      here leave gathered FSDP state untouched.
    - **After FSDP resharding, before any write (``validate_model``):** live parameter presence, stored dtype
      (``BF16``/``F32``), TP ``fused_segments`` layout, and ``F32 -> BF16`` narrowing overflow against each parameter's
      live stored dtype. Failures here leave all parameter values untouched, though gathered FSDP modules have been
      resharded.

    Collective under ``tt-run``: every rank in the context must call ``load_peft`` unless *ranks* scopes the call
    (e.g. ``ranks=[0]`` when only rank 0 owns the model). Every participating rank reads *adapter_dir* directly once, so
    in multi-host runs *adapter_dir* must be on a shared filesystem or replicated identically on every host."""

    def prepare(_stack: ExitStack) -> dcp.CanonicalAssignPlan:
        from safetensors import safe_open

        if not isinstance(spec, FormatSpec):
            raise TypeError(f"spec must be a FormatSpec (e.g. from Model.hf_spec()), got {type(spec).__name__}")
        if base_model_name_or_path is not None:
            validate_non_empty_str(base_model_name_or_path, name="base_model_name_or_path")
        adapter_path = Path(adapter_dir)
        if not adapter_path.exists():
            raise FileNotFoundError(f"PEFT adapter directory does not exist: {adapter_path}")
        if not adapter_path.is_dir():
            raise NotADirectoryError(f"PEFT adapter path is not a directory: {adapter_path}")
        config_path = adapter_path / ADAPTER_CONFIG_NAME
        weights_path = adapter_path / ADAPTER_WEIGHTS_NAME
        for path in (config_path, weights_path):
            if path.is_symlink() and not path.exists():
                raise FileNotFoundError(f"Broken PEFT adapter symlink: {path}")
            if not path.is_file():
                raise FileNotFoundError(f"Missing PEFT adapter file: {path}")

        config = json.loads(
            config_path.read_text(encoding="utf-8"),
            parse_constant=functools.partial(reject_json_constant, filename=ADAPTER_CONFIG_NAME),
        )
        layers = lora_layers(model, spec)
        _check_config(config, layers, base_model_name_or_path)

        expected_shapes: dict[str, tuple[int, int]] = {}
        shared_a_owner: dict[str, tuple[LoraLayer, list[str]]] = {}
        for layer in layers:
            in_features = layer.rule.target.tensors[0].shape[1]
            adapted_refs = [ref for ref, has in zip(layer.rule.target.tensors, layer.adapted, strict=True) if has]
            shared_names = [ref.name for ref in adapted_refs] if (layer.shared_a and len(adapted_refs) >= 2) else []
            for ref in adapted_refs:
                key_a, key_b = peft_keys(ref.name)
                if key_a in expected_shapes or key_b in expected_shapes:
                    raise ValueError(f"{key_a}/{key_b}: mapped by more than one LoRA layer")
                expected_shapes[key_a] = (layer.rank, in_features)
                expected_shapes[key_b] = (ref.shape[0], layer.rank)
                if shared_names:
                    shared_a_owner[key_a] = (layer, shared_names)

        # Single-pass read and validation: check dtype, shape, finiteness, BF16 range, shared-A equality, and
        # per-tensor CRC32 before any FSDP reshard, retaining the validated arrays for stream() so the adapter file
        # is never read twice (and cannot change between prepare() and placement).
        manifest: list[tuple[str, str, str, tuple[int, ...], int]] = []
        bf16_overflows: set[str] = set()
        validated_tensors: dict[str, np.ndarray] = {}
        shared_a_first: dict[str, str] = {}
        with safe_open(str(weights_path), framework="np") as handle:
            raw_keys = _normalize_peft_key_map(handle.keys())
            missing = sorted(expected_shapes.keys() - raw_keys.keys())
            unexpected = sorted(raw_keys.keys() - expected_shapes.keys())
            if missing or unexpected:
                raise ValueError(
                    f"the adapter's tensors are not the model's LoRA layers' (missing {missing[:4]}, "
                    f"unexpected {unexpected[:4]})"
                )
            for norm_key in sorted(expected_shapes):
                raw_key = raw_keys[norm_key]
                header = handle.get_slice(raw_key)
                stored_dtype = str(header.get_dtype())
                if stored_dtype not in FLOAT_DTYPES:
                    allowed = ", ".join(FLOAT_DTYPES)
                    raise ValueError(f"{raw_key}: stored as {stored_dtype}; only {allowed} PEFT adapters load")
                shape = tuple(int(d) for d in header.get_shape())
                if shape != expected_shapes[norm_key]:
                    raise ValueError(
                        f"{norm_key}: has shape {shape}, the model's adapter needs {expected_shapes[norm_key]}"
                    )
                value = _check_peft_array_dtype(norm_key, handle.get_tensor(raw_key))
                if not np.isfinite(value).all():
                    raise ValueError(f"{norm_key}: adapter contains non-finite values (NaN or Inf)")
                if stored_dtype == "F32" and value.size > 0:
                    lo, hi = float(value.min()), float(value.max())
                    if not range_fits_dtype(lo, hi, BF16_DTYPE):
                        bf16_overflows.add(norm_key)
                crc = 0 if value.size == 0 else zlib.crc32(np.ascontiguousarray(value).reshape(-1).view(np.uint8))
                manifest.append((norm_key, raw_key, stored_dtype, shape, crc))
                if norm_key in shared_a_owner:
                    owner_layer, shared_names = shared_a_owner[norm_key]
                    first_key = shared_a_first.setdefault(owner_layer.a, norm_key)
                    if first_key != norm_key and not np.array_equal(validated_tensors[first_key], value):
                        raise ValueError(
                            f"{shared_names}: the adapter has a different A per projection, but {owner_layer.a} is "
                            f"one A for all of them; load it into a model with LoraBlocks on this layer "
                            f"(target_blocks)"
                        )
                validated_tensors[norm_key] = value

        logical_dir = os.path.abspath(os.fspath(adapter_path))
        layer_sig = [
            (
                layer.a,
                layer.b,
                rule_agreement_sig(layer.rule),
                layer.adapted,
                layer.shared_a,
                layer.rank,
                layer.scaling,
            )
            for layer in layers
        ]
        agreement_state = (logical_dir, config, manifest, layer_sig, base_model_name_or_path)
        agreement_shown = (logical_dir, len(manifest), len(layers), base_model_name_or_path)

        def validate_model(infos: Mapping[str, dcp.TensorInfo]) -> None:
            for layer in layers:
                if layer.a not in infos or layer.b not in infos:
                    raise ValueError(f"{layer.a}/{layer.b}: LoRA parameters missing from model")
                validate_lora_layer_metadata(
                    layer,
                    infos[layer.a],
                    infos[layer.b],
                    allowed_dtypes=STORED_FLOAT_DTYPES,
                    caller="load_peft",
                )
                if bf16_overflows:
                    for ref, has_adapter in zip(layer.rule.target.tensors, layer.adapted, strict=True):
                        if not has_adapter:
                            continue
                        key_a, key_b = peft_keys(ref.name)
                        if infos[layer.a].dtype == "BF16" and key_a in bf16_overflows:
                            raise ValueError(f"{key_a}: converting float32 adapter to BF16 overflows to non-finite")
                        if infos[layer.b].dtype == "BF16" and key_b in bf16_overflows:
                            raise ValueError(f"{key_b}: converting float32 adapter to BF16 overflows to non-finite")

        def stream() -> Iterator[tuple[str, np.ndarray]]:
            for layer in layers:
                layer_tensors: dict[str, np.ndarray] = {}
                for ref, has_adapter in zip(layer.rule.target.tensors, layer.adapted, strict=True):
                    if not has_adapter:
                        continue
                    for key in peft_keys(ref.name):
                        layer_tensors[key] = validated_tensors.pop(key)
                a, b = peft_to_lora(layer_tensors, layer)
                del layer_tensors
                yield layer.a, a
                yield layer.b, b

        target_names = tuple(name for layer in layers for name in (layer.a, layer.b))
        return dcp.CanonicalAssignPlan(
            target_names=target_names,
            stream=stream,
            validate_model=validate_model,
            agreement=dcp.RankAgreement("the PEFT adapter and target LoRA layers", agreement_state, agreement_shown),
        )

    dcp.assign_canonical_stream(
        model,
        prepare,
        roles=("param",),
        wording=_LOAD_WORDING,
        ranks=ranks,
    )

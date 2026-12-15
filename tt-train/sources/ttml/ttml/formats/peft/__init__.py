# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""LoRA adapters between ttml and HuggingFace PEFT (``adapter_config.json`` + ``adapter_model.safetensors``).

Built on ``ttml.formats`` (:class:`~ttml.formats.FormatSpec` / :class:`~ttml.formats.WeightRule`) and
``ttml.distributed_checkpointing``'s public canonical API, with no private DCP imports.

A model's HF spec (``Llama.hf_spec``, ``Qwen3.hf_spec``, ...) declares which HF tensors each base weight holds as row
blocks, and any invertible row transforms (e.g. :class:`~ttml.formats.RopePermute`: ``W = M @ W_hf``). A LoRA layer
adapts one such weight:

- With ``LoraBlocks`` (``ttml.modules.LoraBlocks``) each adapted projection has its own adapter: ``A``
  (``[n*r, in]``) stacks their ``A_i``, and ``B`` (``[out, r]``) holds each ``B_i`` in its projection's rows (zero for
  unadapted projections).
- Without, the layer has one adapter over all its rows: its projections share ``A``, which PEFT gives each of them a
  copy of. Reading such an adapter back requires the copies to be equal.

``B``'s rows are mapped by the same linear row transforms as the base weight, since
``M @ W_hf + s * B @ A == M @ (W_hf + s * M^-1 @ B @ A)``. Rules that map more than linear row blocks (1-D norms,
3-D stacked experts, ``Transpose`` Conv1D weights, ``AddOffset``) cannot hold a PEFT adapter.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import ttml.distributed_checkpointing as dcp
from ttml.formats import AddOffset, FormatSpec, Transpose, WeightRule
from ttml.formats.hf import check_fused_layout

PEFT_PREFIX = "base_model.model."
ADAPTER_CONFIG_NAME = "adapter_config.json"
ADAPTER_WEIGHTS_NAME = "adapter_model.safetensors"

__all__ = [
    "ADAPTER_CONFIG_NAME",
    "ADAPTER_WEIGHTS_NAME",
    "LoraLayer",
    "PEFT_PREFIX",
    "adapter_config",
    "export_peft",
    "export_peft_from_checkpoint",
    "load_peft",
    "lora_layers",
    "lora_targets",
    "lora_to_peft",
    "peft_keys",
    "peft_to_lora",
    "with_peft_prefix",
]


@dataclass(frozen=True)
class LoraLayer:
    """One LoRA layer of a model, as PEFT sees it."""

    a: str  # the name of its lora_A in model.parameters()
    b: str  # lora_B's
    rule: WeightRule  # the HF WeightRule of the adapted base weight
    adapted: tuple[bool, ...]  # which target tensors of rule have an adapter
    shared_a: bool  # one A for all of them (no LoraBlocks)
    rank: int
    scaling: float


def peft_keys(name: str) -> tuple[str, str]:
    """The PEFT names of the A and B weights adapting the HF tensor *name*."""
    module = PEFT_PREFIX + name.removesuffix(".weight")
    return f"{module}.lora_A.weight", f"{module}.lora_B.weight"


def _leaf(name: str) -> str:
    """``model.layers.0.self_attn.q_proj.weight`` -> ``q_proj``."""
    return name.removesuffix(".weight").rsplit(".", 1)[-1]


def _check_peft_adaptable(key: str, rule: WeightRule) -> None:
    if (
        len(rule.ttml.tensors) != 1
        or len(rule.ttml.tensors[0].shape) != 2
        or rule.target.combine not in ("single", "concat_rows")
        or rule.ttml.tensors[0].transforms
        or any(isinstance(tr, (Transpose, AddOffset)) for ref in rule.target.tensors for tr in ref.transforms)
    ):
        raise ValueError(f"{key}: holds its HF tensors as more than row blocks, so it can't hold a PEFT adapter")


def _rules_by_path(spec: FormatSpec) -> dict[str, tuple[str, WeightRule]]:
    if not isinstance(spec, FormatSpec):
        raise TypeError(f"spec must be a FormatSpec (e.g. from Model.hf_spec()), got {type(spec).__name__}")
    by_path: dict[str, tuple[str, WeightRule]] = {}
    for rule in spec.rules:
        if len(rule.ttml.tensors) != 1:
            continue
        key = rule.ttml.tensors[0].name
        suffix = key.split("/", 1)[1] if "/" in key else key
        by_path[suffix] = (key, rule)
    return by_path


def _adapted_weight(prefix: str, spec: FormatSpec) -> tuple[str, WeightRule]:
    """The spec rule of the base weight the LoRA layer at *prefix* adapts. A wrapper like ``LoraModel`` renames the
    parameters, so the two are matched by the path their names end with."""
    by_path = _rules_by_path(spec)
    parts = f"{prefix}/weight".split("/")
    found = next((by_path["/".join(parts[i:])] for i in range(1, len(parts)) if "/".join(parts[i:]) in by_path), None)
    if found is None:
        raise ValueError(f"{prefix}: LoRA adapts a weight the model's HF spec does not map")
    key, rule = found
    _check_peft_adaptable(key, rule)
    return key, rule


def lora_layers(model: Any, spec: FormatSpec) -> list[LoraLayer]:
    """Every LoRA layer of *model* (a module with ``lora_A``, ``lora_B`` and the base ``weight``), with what its base
    weight holds per *spec*. A wrapper like ``LoraModel`` renames the parameters; a layer is matched to its rule by
    the path the two names end with."""
    params = model.parameters()
    root = next(iter(params)).split("/", 1)[0]
    layers = []
    for path, module in model.named_modules():
        lora_a, lora_b = getattr(module, "lora_A", None), getattr(module, "lora_B", None)
        if lora_a is None or lora_b is None or getattr(module, "weight", None) is None:
            continue
        prefix = "/".join([root, *path.split(".")]) if path else root
        key, rule = _adapted_weight(prefix, spec)
        rank = int(lora_b.tensor.shape()[-1])
        blocks = getattr(module, "blocks", None)
        if blocks is None:
            adapted, shared = (True,) * len(rule.target.tensors), True
        else:
            expected_rows = tuple(ref.shape[0] for ref in rule.target.tensors)
            if blocks.rows != expected_rows:
                raise ValueError(f"{prefix}: LoraBlocks rows {blocks.rows} are not the rows of {key}'s HF tensors")
            adapted, shared = blocks.adapted, False
        layers.append(LoraLayer(f"{prefix}/lora_A", f"{prefix}/lora_B", rule, adapted, shared, rank, module.scaling))
    if not layers:
        raise ValueError("the model has no LoRA layers")
    return layers


def _two_d(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array)
    return array.reshape(array.shape[-2:]) if array.ndim > 2 else array


def lora_to_peft(a: np.ndarray, b: np.ndarray, layer: LoraLayer) -> dict[str, np.ndarray]:
    """One LoRA layer's canonical ``(lora_A, lora_B)`` -> the PEFT tensors of the HF projections it adapts."""
    a, b = _two_d(a), _two_d(b)
    tensors = layer.rule.target.tensors
    rows, rank = [ref.shape[0] for ref in tensors], layer.rank
    if b.shape != (sum(rows), rank):
        raise ValueError(f"{layer.b}: shape {b.shape}; {[ref.name for ref in tensors]} need {(sum(rows), rank)}")
    slots = 1 if layer.shared_a else sum(layer.adapted)
    if a.shape[0] != slots * rank:
        raise ValueError(f"{layer.a}: {a.shape[0]} rows for {slots} adapter(s) of rank {rank}")
    b_blocks = list(np.split(b, np.cumsum(rows)[:-1]))
    out, slot = {}, 0
    for ref, b_block, has_adapter in zip(tensors, b_blocks, layer.adapted, strict=True):
        if not has_adapter:
            continue
        for tr in reversed(ref.transforms):
            b_block = tr.inverse_np(b_block)
        key_a, key_b = peft_keys(ref.name)
        a_block = a if layer.shared_a else a[slot * rank : (slot + 1) * rank]
        out[key_a] = np.ascontiguousarray(a_block)
        out[key_b] = np.ascontiguousarray(b_block)
        slot += 1
    return out


def peft_to_lora(tensors: Mapping[str, np.ndarray], layer: LoraLayer) -> tuple[np.ndarray, np.ndarray]:
    """The PEFT tensors of the HF projections one LoRA layer adapts -> its canonical ``(lora_A, lora_B)``, float32.

    A layer without ``LoraBlocks`` shares one ``A``, so its projections' ``A``s must be equal (as this module writes
    them); an adapter trained per projection loads only into a model with ``LoraBlocks``."""
    target_refs = layer.rule.target.tensors
    rank, in_features = layer.rank, target_refs[0].shape[1]
    a_blocks, b_blocks = [], []
    for ref, has_adapter in zip(target_refs, layer.adapted, strict=True):
        if not has_adapter:
            b_blocks.append(np.zeros((ref.shape[0], rank), dtype=np.float32))
            continue
        key_a, key_b = peft_keys(ref.name)
        a_i, b_i = np.asarray(tensors[key_a], dtype=np.float32), np.asarray(tensors[key_b], dtype=np.float32)
        for key, value, shape in ((key_a, a_i, (rank, in_features)), (key_b, b_i, (ref.shape[0], rank))):
            if value.shape != shape:
                raise ValueError(f"{key}: has shape {value.shape}, the model's adapter needs {shape}")
        for tr in ref.transforms:
            b_i = tr.forward_np(b_i)
        a_blocks.append(a_i)
        b_blocks.append(b_i)
    if layer.shared_a:
        if any(not np.array_equal(a_blocks[0], other) for other in a_blocks[1:]):
            names = [ref.name for ref, has in zip(target_refs, layer.adapted, strict=True) if has]
            raise ValueError(
                f"{names}: the adapter has a different A per projection, but {layer.a} is one A for all of them; "
                f"load it into a model with LoraBlocks on this layer (target_blocks)"
            )
        a = a_blocks[0]
    else:
        a = np.concatenate(a_blocks, axis=0)
    return a, np.concatenate(b_blocks, axis=0)


def _alpha(rank: int, scaling: float, use_rslora: bool) -> float:
    return scaling * (math.sqrt(rank) if use_rslora else rank)


def _target_modules(layers: Sequence[LoraLayer]) -> list[str]:
    """PEFT's ``target_modules``: the projections' leaf names when every layer adapts the same ones, else their full
    module names, so PEFT adapts exactly the modules the adapter has weights for."""
    names = [ref.name for layer in layers for ref, has in zip(layer.rule.target.tensors, layer.adapted) if has]
    modules = sorted({name.removesuffix(".weight") for name in names})
    leaves = sorted({_leaf(name) for name in names})
    every = {
        ref.name.removesuffix(".weight")
        for layer in layers
        for ref in layer.rule.target.tensors
        if _leaf(ref.name) in leaves
    }
    return leaves if every == set(modules) else modules


def adapter_config(
    layers: Sequence[LoraLayer],
    base_model_name_or_path: str,
    use_rslora: bool = False,
    lora_dropout: float = 0.0,
    revision: str | None = None,
    task_type: str = "CAUSAL_LM",
) -> dict[str, Any]:
    """The ``adapter_config.json`` ``PeftModel.save_pretrained`` writes for *layers*, which must share a rank and a
    scaling (PEFT's per-module ``rank_pattern`` / ``alpha_pattern`` are not supported)."""
    ranks = {layer.rank for layer in layers}
    scalings = {round(layer.scaling, 9) for layer in layers}
    if len(ranks) != 1 or len(scalings) != 1:
        raise ValueError(f"the LoRA layers mix ranks {sorted(ranks)} or scalings {sorted(scalings)}")
    rank, scaling = ranks.pop(), layers[0].scaling
    alpha = _alpha(rank, scaling, use_rslora)
    return {
        "peft_type": "LORA",
        "task_type": task_type,
        "base_model_name_or_path": base_model_name_or_path,
        "revision": revision,
        "r": rank,
        "lora_alpha": int(alpha) if float(alpha).is_integer() else alpha,
        "lora_dropout": lora_dropout,
        "target_modules": _target_modules(layers),
        "bias": "none",
        "fan_in_fan_out": False,
        "use_rslora": use_rslora,
        "use_dora": False,
        "modules_to_save": None,
        "init_lora_weights": True,
        "layers_to_transform": None,
        "layers_pattern": None,
        "rank_pattern": {},
        "alpha_pattern": {},
        "inference_mode": True,
    }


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
    DP/FSDP/TP layout writes the same files. A ``B`` whose row order disagrees with *spec* is refused before anything
    is written (:func:`check_fused_layout`)."""
    if not base_model_name_or_path:
        raise ValueError("base_model_name_or_path is required: PEFT loads an adapter onto that model")
    layers = lora_layers(model, spec)
    infos = dcp.inspect_model(model, roles=("param",))
    for layer in layers:
        check_fused_layout(layer.rule, infos[layer.b].transform, infos[layer.b].tp_split)
    config = adapter_config(layers, base_model_name_or_path, use_rslora, lora_dropout, revision)
    arrays = dict(dcp.canonical_parameters(model, names=[name for layer in layers for name in (layer.a, layer.b)]))
    return _write_adapter(layers, arrays, config, out_dir, dtype)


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
) -> Path:
    """Write the LoRA adapters in the DCP checkpoint at *ckpt_dir* as a PEFT adapter directory, on the host with no
    device: the offline counterpart of :func:`export_peft`."""
    if not base_model_name_or_path:
        raise ValueError("base_model_name_or_path is required: PEFT loads an adapter onto that model")
    index = dcp.read_index(str(ckpt_dir))
    entries = {
        key[len("model/") :]: entry
        for key, entry in index.entries.items()
        if key.startswith("model/") and entry.role == "param"
    }
    wanted = set(target_modules)
    layers: list[LoraLayer] = []
    seen: set[str] = set()
    for name in sorted(entries):
        if not name.endswith("/lora_A"):
            continue
        prefix = name[: -len("/lora_A")]
        b_name = f"{prefix}/lora_B"
        if b_name not in entries:
            raise ValueError(f"{prefix}: the checkpoint holds its lora_A but no lora_B")
        _key, rule = _adapted_weight(prefix, spec)
        adapted = tuple(_leaf(ref.name) in wanted for ref in rule.target.tensors)
        projections = [_leaf(ref.name) for ref in rule.target.tensors]
        rank = int(entries[b_name].canonical_shape[-1])
        slots, rest = divmod(int(entries[name].canonical_shape[-2]), rank)
        if not rest and slots == 1 and all(adapted):
            shared = True  # one adapter over every row: a single projection, or a fused layer's shared A
        elif not rest and len(rule.target.tensors) > 1 and slots == sum(adapted):
            shared = False  # an adapter per adapted projection (LoraBlocks)
        else:
            raise ValueError(
                f"{prefix}: lora_A has {entries[name].canonical_shape[-2]} rows for adapters of rank {rank} on "
                f"{projections}, which target_modules {sorted(wanted)} do not match"
            )
        check_fused_layout(rule, entries[b_name].transform, entries[b_name].tp_split)
        seen.update(p for p, has in zip(projections, adapted) if has)
        scaling = lora_alpha / (math.sqrt(rank) if use_rslora else rank)
        layers.append(LoraLayer(name, b_name, rule, adapted, shared, rank, scaling))
    if not layers:
        raise ValueError(f"{ckpt_dir} holds no LoRA adapters")
    if unknown := sorted(wanted - seen):
        raise ValueError(f"target_modules names {unknown}, which no adapter in the checkpoint adapts")
    config = adapter_config(layers, base_model_name_or_path, use_rslora, lora_dropout, revision)
    arrays = dict(
        dcp.iter_canonical(str(ckpt_dir), names=[name for layer in layers for name in (layer.a, layer.b)], index=index)
    )
    return _write_adapter(layers, arrays, config, out_dir, dtype)


def _write_adapter(
    layers: Sequence[LoraLayer], arrays: Mapping[str, np.ndarray], config: Mapping[str, Any], out_dir, dtype
) -> Path:
    """``adapter_model.safetensors`` and ``adapter_config.json`` in *out_dir*, from canonical ``(lora_A, lora_B)``."""
    from safetensors.numpy import save_file

    tensors: dict[str, np.ndarray] = {}
    for layer in layers:
        for key, value in lora_to_peft(arrays[layer.a], arrays[layer.b], layer).items():
            tensors[key] = value.astype(np.dtype(dtype))
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_path / ADAPTER_WEIGHTS_NAME), metadata={"format": "pt"})
    (out_path / ADAPTER_CONFIG_NAME).write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    return out_path


def with_peft_prefix(tensors: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """*tensors* named as ``save_pretrained`` names them: some tools leave off the ``base_model.model.`` prefix."""
    return {key if key.startswith(PEFT_PREFIX) else PEFT_PREFIX + key: value for key, value in tensors.items()}


def _check_config(config: Mapping[str, Any], layers: Sequence[LoraLayer], base_model: str | None) -> None:
    if config.get("peft_type", "LORA") != "LORA":
        raise ValueError(f"not a LoRA adapter: peft_type {config.get('peft_type')!r}")
    for key in ("rank_pattern", "alpha_pattern"):
        if config.get(key):
            raise ValueError(f"the adapter sets {key}; per-module ranks and alphas are not supported")
    if config.get("fan_in_fan_out") or config.get("use_dora") or config.get("bias", "none") != "none":
        raise ValueError("the adapter uses fan_in_fan_out, DoRA or trained biases, which these layers don't have")
    if base_model is not None and config.get("base_model_name_or_path") != base_model:
        raise ValueError(
            f"the adapter is for {config.get('base_model_name_or_path')!r}, not the model it is loaded onto "
            f"({base_model!r})"
        )
    rank, use_rslora = int(config["r"]), bool(config.get("use_rslora", False))
    scaling = float(config["lora_alpha"]) / (math.sqrt(rank) if use_rslora else rank)
    for layer in layers:
        if layer.rank != rank or not math.isclose(layer.scaling, scaling, rel_tol=1e-6):
            raise ValueError(
                f"{layer.a}: rank {layer.rank} and scaling {layer.scaling}; the adapter has rank {rank} and "
                f"scaling {scaling}"
            )


def load_peft(
    model: Any,
    spec: FormatSpec,
    adapter_dir: str | os.PathLike,
    base_model_name_or_path: str | None = None,
) -> None:
    """Load the PEFT adapter in *adapter_dir* into the LoRA layers of the live *model*, the inverse of
    :func:`export_peft`. Every check runs before any parameter is written."""
    from safetensors.numpy import load_file

    adapter_path = Path(adapter_dir)
    config = json.loads((adapter_path / ADAPTER_CONFIG_NAME).read_text())
    layers = lora_layers(model, spec)
    _check_config(config, layers, base_model_name_or_path)
    tensors = with_peft_prefix(load_file(str(adapter_path / ADAPTER_WEIGHTS_NAME)))
    expected = {
        key
        for layer in layers
        for ref, has_adapter in zip(layer.rule.target.tensors, layer.adapted)
        if has_adapter
        for key in peft_keys(ref.name)
    }
    missing, unexpected = sorted(expected - tensors.keys()), sorted(tensors.keys() - expected)
    if missing or unexpected:
        raise ValueError(
            f"the adapter's tensors are not the model's LoRA layers' (missing {missing[:4]}, "
            f"unexpected {unexpected[:4]})"
        )
    arrays = {}
    for layer in layers:
        arrays[layer.a], arrays[layer.b] = peft_to_lora(tensors, layer)
    dcp.assign_canonical(model, arrays)


def lora_targets(
    spec: FormatSpec, hf_modules: Iterable[str], per_projection: bool = True
) -> tuple[list[str], dict[str, Any]]:
    """``(target_modules, target_blocks)`` for ``ttml.modules.LoraConfig`` that adapt the HF projections named
    *hf_modules* (``q_proj``, ``v_proj``, ...) of a model with HF spec *spec*."""
    from ttml.modules import LoraBlocks

    if not isinstance(spec, FormatSpec):
        raise TypeError(f"spec must be a FormatSpec (e.g. from Model.hf_spec()), got {type(spec).__name__}")
    wanted = set(hf_modules)
    targets, blocks, seen = [], {}, set()
    for rule in spec.rules:
        if len(rule.ttml.tensors) != 1:
            continue
        key = rule.ttml.tensors[0].name
        adapted = tuple(_leaf(ref.name) in wanted for ref in rule.target.tensors)
        if not any(adapted):
            continue
        _check_peft_adaptable(key, rule)
        seen.update(_leaf(ref.name) for ref, has in zip(rule.target.tensors, adapted) if has)
        module = key.split("/", 1)[1].removesuffix("/weight").replace("/", ".")
        pattern = rf"^{re.escape(module)}$"
        targets.append(pattern)
        if len(rule.target.tensors) > 1:
            if per_projection:
                blocks[pattern] = LoraBlocks(tuple(ref.shape[0] for ref in rule.target.tensors), adapted)
            elif not all(adapted):
                names = [_leaf(ref.name) for ref in rule.target.tensors]
                raise ValueError(f"{key} fuses {names}: without an adapter per projection, name all of them or none")
    if unknown := sorted(wanted - seen):
        raise ValueError(f"the model has no HF projections named {unknown}")
    return targets, blocks

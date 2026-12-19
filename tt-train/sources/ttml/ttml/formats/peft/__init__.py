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
3-D stacked experts, ``Transpose`` Conv1D weights, ``AddOffset``, embeddings, or raw non-``/weight`` parameters)
cannot hold a PEFT linear adapter.
"""

from __future__ import annotations

import functools
import json
import math
import os
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import ttml.distributed_checkpointing as dcp
from ttml.formats import FormatSpec, RopePermute, WeightRule, check_canonical_shape
from ttml.formats.hf import HF_FLOAT_DTYPES, check_fused_layout
from ttml.formats.hf._reader import _rule_agreement_sig
from ttml.formats.hf._spec import validate_str_collection
from ttml.formats.hf._writer import (
    _BF16,
    _cast_for_export,
    _check_rank_zero,
    _export_dtype,
    _native_dtype,
    _reject_json_constant,
    _save_safetensors_streaming,
    _staged_install,
    _validate_out_dir,
)

PEFT_PREFIX = "base_model.model."
ADAPTER_CONFIG_NAME = "adapter_config.json"
ADAPTER_WEIGHTS_NAME = "adapter_model.safetensors"

_ALLOWED_PEFT_DTYPES = frozenset(HF_FLOAT_DTYPES.values())
_STORED_FLOAT_DTYPES = frozenset({"BF16", "F32"})
_EMBEDDING_LEAVES = frozenset({"embed_tokens", "wte", "wpe"})
_SUPPORTED_TARGET_TRANSFORMS = (RopePermute,)
_UNSUPPORTED_PEFT_BOOL_KEYS = ("fan_in_fan_out", "use_dora", "use_qalora", "lora_bias")
_UNSUPPORTED_PEFT_NONEMPTY_KEYS = (
    "rank_pattern",
    "alpha_pattern",
    "modules_to_save",
    "layer_replication",
    "target_parameters",
    "corda_config",
    "eva_config",
    "megatron_config",
)
_LOAD_WORDING = dcp.AssignWording(
    op="peft.load_peft",
    item_noun="LoRA adapters",
    past_verb="loaded",
    partly="the model's adapters are partly loaded",
    retry="load again or discard it",
    verb="loading",
)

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
        or not key.endswith("/weight")
        or rule.target.combine not in ("single", "concat_rows")
        or rule.ttml.tensors[0].transforms
        or any(not isinstance(tr, _SUPPORTED_TARGET_TRANSFORMS) for ref in rule.target.tensors for tr in ref.transforms)
    ):
        raise ValueError(f"{key}: holds its HF tensors as more than row blocks, so it can't hold a PEFT adapter")
    emb = [ref.name for ref in rule.target.tensors if _leaf(ref.name) in _EMBEDDING_LEAVES]
    if emb:
        raise ValueError(
            f"{key}: maps embedding weight(s) {emb}; PEFT linear LoRA adapters (lora_A/lora_B) cannot adapt embeddings"
        )


def _check_finite_number(value: Any, *, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a finite real number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _check_positive_int(value: Any, *, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a positive int, got {type(value).__name__}")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be a positive int, got {result}")
    return result


def _check_non_empty_str(value: Any, *, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _single_tensor_rules(spec: FormatSpec) -> list[tuple[str, WeightRule]]:
    if not isinstance(spec, FormatSpec):
        raise TypeError(f"spec must be a FormatSpec (e.g. from Model.hf_spec()), got {type(spec).__name__}")
    return [(rule.ttml.tensors[0].name, rule) for rule in spec.rules if len(rule.ttml.tensors) == 1]


def _common_root(names: Sequence[str]) -> tuple[str, ...]:
    """Longest common slash-separated root shared by *names*, leaving at least one module segment before the leaf."""
    dirs = list(dict.fromkeys(tuple(n.split("/")[:-1]) for n in names if "/" in n))
    if not dirs:
        return ()
    if len(dirs) == 1:
        return (dirs[0][0],) if len(dirs[0]) >= 2 else ()
    max_len = min(len(d) for d in dirs) - 1
    if max_len <= 0:
        return ()
    common: list[str] = []
    for i in range(max_len):
        seg = dirs[0][i]
        if all(d[i] == seg for d in dirs[1:]):
            common.append(seg)
        else:
            break
    return tuple(common)


def _adapted_weight(
    prefix: str,
    spec: FormatSpec,
    *,
    model_root: tuple[str, ...] | None = None,
) -> tuple[str, WeightRule]:
    """The spec rule of the base weight the LoRA layer at *prefix* adapts.

    Matches by exact key first, then by canonical relative module path after stripping the model's wrapper root
    (e.g. ``LoraModel/model/``) and the spec's common root (e.g. ``Llama/`` or ``Wrapper/backbone/``). Never falls
    back to partial trailing segments, so unmapped layers or extra transformer blocks cannot alias another rule.
    """
    entries = _single_tensor_rules(spec)
    target = f"{prefix}/weight"
    exact = [pair for pair in entries if pair[0] == target]
    if len(exact) == 1:
        key, rule = exact[0]
        _check_peft_adaptable(key, rule)
        return key, rule

    spec_root = _common_root([key for key, _ in entries])
    by_rel: dict[str, list[tuple[str, WeightRule]]] = {}
    for key, rule in entries:
        kparts = key.split("/")
        if len(kparts) < 3:
            continue  # 2-segment keys ("x/weight") match only by exact key above, never by bare "weight"
        rels = set()
        if spec_root and tuple(kparts[: len(spec_root)]) == spec_root:
            rels.add("/".join(kparts[len(spec_root) :]))
        rels.add("/".join(kparts[1:]))
        for rel in rels:
            by_rel.setdefault(rel, []).append((key, rule))

    parts = target.split("/")
    candidates: list[str] = []
    if model_root and len(parts) > len(model_root) + 1 and tuple(parts[: len(model_root)]) == model_root:
        candidates.append("/".join(parts[len(model_root) :]))
    if len(parts) >= 3:
        cand1 = "/".join(parts[1:])
        if cand1 not in candidates:
            candidates.append(cand1)
    if len(parts) >= 4 and parts[0] == "LoraModel" and parts[1] == "model":
        cand2 = "/".join(parts[2:])
        if cand2 not in candidates:
            candidates.append(cand2)

    for cand in candidates:
        matches = by_rel.get(cand)
        if matches is not None:
            if len(matches) > 1:
                raise ValueError(f"{prefix}: relative path {cand!r} matches multiple rules in spec")
            key, rule = matches[0]
            _check_peft_adaptable(key, rule)
            return key, rule

    raise ValueError(f"{prefix}: LoRA adapts a weight the model's HF spec does not map")


def _expected_lora_shapes(layer: LoraLayer) -> tuple[tuple[int, int], tuple[int, int]]:
    tensors = layer.rule.target.tensors
    in_features = tensors[0].shape[1]
    out_features = sum(ref.shape[0] for ref in tensors)
    slots = 1 if layer.shared_a else sum(layer.adapted)
    return (slots * layer.rank, in_features), (out_features, layer.rank)


def _lora_layers(model: Any, spec: FormatSpec, *, infos: Mapping[str, dcp.TensorInfo] | None = None) -> list[LoraLayer]:
    if not isinstance(spec, FormatSpec):
        raise TypeError(f"spec must be a FormatSpec (e.g. from Model.hf_spec()), got {type(spec).__name__}")
    params = model.parameters()
    if not params:
        raise ValueError("the model has no LoRA layers")
    param_names = list(params)
    root = param_names[0].split("/", 1)[0]
    model_root = _common_root(param_names)
    layers: list[LoraLayer] = []
    seen_rules: dict[str, str] = {}
    for path, module in model.named_modules():
        lora_a, lora_b = getattr(module, "lora_A", None), getattr(module, "lora_B", None)
        if lora_a is None or lora_b is None or getattr(module, "weight", None) is None:
            continue
        prefix = "/".join([root, *path.split(".")]) if path else root
        key, rule = _adapted_weight(prefix, spec, model_root=model_root)
        if key in seen_rules:
            raise ValueError(f"{prefix}: maps to the same spec rule {key!r} as {seen_rules[key]}")
        seen_rules[key] = prefix
        a_name, b_name = f"{prefix}/lora_A", f"{prefix}/lora_B"
        if infos is not None and b_name in infos:
            rank = int(infos[b_name].canonical_shape[-1])
        elif hasattr(module, "rank"):
            rank = _check_positive_int(module.rank, name=f"{prefix}.rank")
        else:
            rank = _check_positive_int(int(lora_b.tensor.shape()[-1]), name=f"{prefix}.rank")
        scaling = _check_finite_number(module.scaling, name=f"{prefix}.scaling")
        blocks = getattr(module, "blocks", None)
        if blocks is None:
            adapted, shared = (True,) * len(rule.target.tensors), True
        else:
            expected_rows = tuple(ref.shape[0] for ref in rule.target.tensors)
            if blocks.rows != expected_rows:
                raise ValueError(f"{prefix}: LoraBlocks rows {blocks.rows} are not the rows of {key}'s HF tensors")
            adapted, shared = blocks.adapted, False
        layers.append(LoraLayer(a_name, b_name, rule, adapted, shared, rank, scaling))
    if not layers:
        raise ValueError("the model has no LoRA layers")
    return layers


def lora_layers(model: Any, spec: FormatSpec) -> list[LoraLayer]:
    """Every LoRA layer of *model* (a module with ``lora_A``, ``lora_B`` and the base ``weight``), with what its base
    weight holds per *spec*. A wrapper like ``LoraModel`` renames the parameters; a layer is matched to its rule by
    the path the two names end with."""
    return _lora_layers(model, spec)


def _two_d(array: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(array)
    if arr.ndim < 2 or any(dim != 1 for dim in arr.shape[:-2]):
        raise ValueError(f"{name}: expected a 2-D weight (with optional leading size-1 dims), got shape {arr.shape}")
    return arr.reshape(arr.shape[-2:]) if arr.ndim > 2 else arr


def _check_peft_array_dtype(key: str, value: Any) -> np.ndarray:
    arr = np.asarray(value)
    if _native_dtype(arr.dtype) not in _ALLOWED_PEFT_DTYPES:
        allowed = ", ".join(sorted(dt.name for dt in _ALLOWED_PEFT_DTYPES))
        raise ValueError(f"{key}: expected a {allowed} tensor, got {arr.dtype}")
    return arr.astype(np.float32, copy=False)


def lora_to_peft(a: np.ndarray, b: np.ndarray, layer: LoraLayer) -> dict[str, np.ndarray]:
    """One LoRA layer's canonical ``(lora_A, lora_B)`` -> the PEFT tensors of the HF projections it adapts."""
    a, b = _two_d(a, layer.a), _two_d(b, layer.b)
    tensors = layer.rule.target.tensors
    rows, rank = [ref.shape[0] for ref in tensors], layer.rank
    expected_a, expected_b = _expected_lora_shapes(layer)
    if b.shape != expected_b:
        raise ValueError(f"{layer.b}: shape {b.shape}; {[ref.name for ref in tensors]} need {expected_b}")
    if a.shape != expected_a:
        raise ValueError(f"{layer.a}: shape {a.shape}; {[ref.name for ref in tensors]} need {expected_a}")
    b_blocks = list(np.split(b, np.cumsum(rows)[:-1]))
    out, slot = {}, 0
    for ref, b_block, has_adapter in zip(tensors, b_blocks, layer.adapted, strict=True):
        if not has_adapter:
            if np.any(b_block):
                raise ValueError(
                    f"{layer.b}: rows for unadapted projection {ref.name} are non-zero; "
                    f"target_modules disagrees with the trained adapter"
                )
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
        a_i = _check_peft_array_dtype(key_a, tensors[key_a])
        b_i = _check_peft_array_dtype(key_b, tensors[key_b])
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


def _target_modules(layers: Sequence[LoraLayer], *, spec: FormatSpec | None = None) -> list[str]:
    """PEFT's ``target_modules``: the projections' leaf names when every layer in *spec* (or *layers* when *spec* is
    omitted) adapts the same ones, else their full module names, so PEFT adapts exactly the modules the adapter has
    weights for."""
    names = [ref.name for layer in layers for ref, has in zip(layer.rule.target.tensors, layer.adapted) if has]
    modules = sorted({name.removesuffix(".weight") for name in names})
    leaves = sorted({_leaf(name) for name in names})
    rules = spec.rules if spec is not None else [layer.rule for layer in layers]
    every = {
        ref.name.removesuffix(".weight") for rule in rules for ref in rule.target.tensors if _leaf(ref.name) in leaves
    }
    return leaves if every == set(modules) else modules


def adapter_config(
    layers: Sequence[LoraLayer],
    base_model_name_or_path: str,
    use_rslora: bool = False,
    lora_dropout: float = 0.0,
    revision: str | None = None,
    task_type: str = "CAUSAL_LM",
    *,
    spec: FormatSpec | None = None,
) -> dict[str, Any]:
    """The ``adapter_config.json`` ``PeftModel.save_pretrained`` writes for *layers*, which must share a rank and a
    scaling (PEFT's per-module ``rank_pattern`` / ``alpha_pattern`` are not supported)."""
    if not layers:
        raise ValueError("layers must be non-empty")
    _check_non_empty_str(base_model_name_or_path, name="base_model_name_or_path")
    _check_non_empty_str(task_type, name="task_type")
    if not isinstance(use_rslora, bool):
        raise TypeError(f"use_rslora must be bool, got {type(use_rslora).__name__}")
    dropout = _check_finite_number(lora_dropout, name="lora_dropout")
    if not (0.0 <= dropout < 1.0):
        raise ValueError(f"lora_dropout must be in [0.0, 1.0), got {dropout}")
    if revision is not None and not isinstance(revision, str):
        raise TypeError(f"revision must be str or None, got {type(revision).__name__}")
    if spec is not None and not isinstance(spec, FormatSpec):
        raise TypeError(f"spec must be a FormatSpec or None, got {type(spec).__name__}")

    ranks = {_check_positive_int(layer.rank, name=f"{layer.a}.rank") for layer in layers}
    scalings = [_check_finite_number(layer.scaling, name=f"{layer.a}.scaling") for layer in layers]
    scaling0 = scalings[0]
    if len(ranks) != 1 or any(not math.isclose(s, scaling0, rel_tol=1e-6) for s in scalings[1:]):
        raise ValueError(f"the LoRA layers mix ranks {sorted(ranks)} or scalings {sorted(set(scalings))}")
    rank = ranks.pop()
    alpha = _alpha(rank, scaling0, use_rslora)
    return {
        "peft_type": "LORA",
        "task_type": task_type,
        "base_model_name_or_path": base_model_name_or_path,
        "revision": revision,
        "r": rank,
        "lora_alpha": int(alpha) if float(alpha).is_integer() else alpha,
        "lora_dropout": dropout,
        "target_modules": _target_modules(layers, spec=spec),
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


def _validate_adapter_out_dir(out_path: Path) -> Path:
    resolved_out = _validate_out_dir(out_path)
    for file_name in (ADAPTER_WEIGHTS_NAME, ADAPTER_CONFIG_NAME):
        candidate = resolved_out / file_name
        if candidate.is_dir() and not candidate.is_symlink():
            raise IsADirectoryError(f"cannot replace directory in out_dir with exported file: {candidate}")
    return resolved_out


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
    is written (:func:`check_fused_layout`). Rank-0 / single-process only."""
    _check_rank_zero("export_peft")
    if not isinstance(base_model_name_or_path, str) or not base_model_name_or_path.strip():
        raise ValueError("base_model_name_or_path is required: PEFT loads an adapter onto that model")
    if dtype is None:
        raise ValueError("dtype is required and must be float32, float16, or bfloat16")
    written = _export_dtype(dtype, set())
    _validate_adapter_out_dir(Path(out_dir))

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
        check_fused_layout(layer.rule, infos[layer.b].transform, infos[layer.b].tp_split)
        expected_a, expected_b = _expected_lora_shapes(layer)
        check_canonical_shape(layer.a, expected_a, infos[layer.a].canonical_shape)
        check_canonical_shape(layer.b, expected_b, infos[layer.b].canonical_shape)

    config = adapter_config(layers, base_model_name_or_path, use_rslora, lora_dropout, revision, spec=spec)
    arrays = dict(dcp.canonical_parameters(model, names=[name for layer in layers for name in (layer.a, layer.b)]))
    return _write_adapter(layers, arrays, config, out_dir, written)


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
    device: the offline counterpart of :func:`export_peft`. Rank-0 / single-process only."""
    _check_rank_zero("export_peft_from_checkpoint")
    if not isinstance(base_model_name_or_path, str) or not base_model_name_or_path.strip():
        raise ValueError("base_model_name_or_path is required: PEFT loads an adapter onto that model")
    if not isinstance(spec, FormatSpec):
        raise TypeError(f"spec must be a FormatSpec (e.g. from Model.hf_spec()), got {type(spec).__name__}")
    wanted_tuple = validate_str_collection(target_modules, source="target_modules", item_desc="HF projection names")
    if not wanted_tuple:
        raise ValueError("target_modules must be non-empty")
    alpha = _check_finite_number(lora_alpha, name="lora_alpha")
    if not isinstance(use_rslora, bool):
        raise TypeError(f"use_rslora must be bool, got {type(use_rslora).__name__}")
    if dtype is None:
        raise ValueError("dtype is required and must be float32, float16, or bfloat16")
    written = _export_dtype(dtype, set())
    _validate_adapter_out_dir(Path(out_dir))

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

    wanted = set(wanted_tuple)
    layers: list[LoraLayer] = []
    seen: set[str] = set()
    seen_rules: dict[str, str] = {}
    ckpt_root = _common_root(list(entries)) if not index.trainable_only else None
    for name in sorted(entries):
        if not name.endswith("/lora_A"):
            continue
        prefix = name[: -len("/lora_A")]
        b_name = f"{prefix}/lora_B"
        if b_name not in entries:
            raise ValueError(f"{prefix}: the checkpoint holds its lora_A but no lora_B")
        key, rule = _adapted_weight(prefix, spec, model_root=ckpt_root)
        if key in seen_rules:
            raise ValueError(f"{prefix}: maps to the same spec rule {key!r} as {seen_rules[key]}")
        seen_rules[key] = prefix
        adapted = tuple(
            _leaf(ref.name) in wanted or ref.name.removesuffix(".weight") in wanted for ref in rule.target.tensors
        )
        projections = [_leaf(ref.name) for ref in rule.target.tensors]
        rank = _check_positive_int(int(entries[b_name].canonical_shape[-1]), name=f"{b_name}.rank")
        a_rows = int(entries[name].canonical_shape[-2])
        slots, rest = divmod(a_rows, rank)
        if not rest and slots == 1 and all(adapted):
            shared = True  # one adapter over every row: a single projection, or a fused layer's shared A
        elif not rest and len(rule.target.tensors) > 1 and slots == sum(adapted) and slots > 0:
            shared = False  # an adapter per adapted projection (LoraBlocks)
        else:
            raise ValueError(
                f"{prefix}: lora_A has {a_rows} rows for adapters of rank {rank} on "
                f"{projections}, which target_modules {sorted(wanted)} do not match"
            )
        check_fused_layout(rule, entries[b_name].transform, entries[b_name].tp_split)
        scaling = alpha / (math.sqrt(rank) if use_rslora else rank)
        layer = LoraLayer(name, b_name, rule, adapted, shared, rank, scaling)
        expected_a, expected_b = _expected_lora_shapes(layer)
        check_canonical_shape(name, expected_a, entries[name].canonical_shape)
        check_canonical_shape(b_name, expected_b, entries[b_name].canonical_shape)
        for ref, has in zip(rule.target.tensors, adapted, strict=True):
            if not has:
                continue
            leaf = _leaf(ref.name)
            qual = ref.name.removesuffix(".weight")
            if leaf in wanted:
                seen.add(leaf)
            if qual in wanted:
                seen.add(qual)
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
    return _write_adapter(layers, arrays, config, out_dir, written)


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
    written = _export_dtype(dtype, set())
    out_path = Path(out_dir)
    resolved_out = _validate_adapter_out_dir(out_path)
    config_text = json.dumps(config, indent=2, sort_keys=True, allow_nan=False) + "\n"

    tensors: dict[str, np.ndarray] = {}
    for layer in layers:
        for key, value in lora_to_peft(arrays[layer.a], arrays[layer.b], layer).items():
            if key in tensors:
                raise ValueError(f"{key}: written by more than one LoRA layer")
            tensors[key] = _cast_for_export(key, value, written)

    def _stage_peft(staging_path: Path) -> None:
        _save_safetensors_streaming(tensors, staging_path / ADAPTER_WEIGHTS_NAME, metadata={"format": "pt"})
        (staging_path / ADAPTER_CONFIG_NAME).write_text(config_text, encoding="utf-8")

    return _staged_install(
        out_path,
        resolved_out,
        _stage_peft,
        prefix=".peft_export_",
        label="PEFT export",
        warn_stacklevel=4,
    )


def _normalize_peft_key_map(keys: Iterable[str]) -> dict[str, str]:
    """Map PEFT-prefixed key -> original key, refusing empty keys and prefixed/unprefixed collisions."""
    out: dict[str, str] = {}
    for key in keys:
        if not isinstance(key, str) or not key:
            raise ValueError(f"PEFT tensor keys must be non-empty strings, got {key!r}")
        normalized = key if key.startswith(PEFT_PREFIX) else PEFT_PREFIX + key
        if normalized in out:
            raise ValueError(f"{key!r}: collides with another tensor already mapped to {normalized!r}")
        out[normalized] = key
    return out


def with_peft_prefix(tensors: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """*tensors* named as ``save_pretrained`` names them: some tools leave off the ``base_model.model.`` prefix."""
    key_map = _normalize_peft_key_map(tensors)
    return {normalized: tensors[raw] for normalized, raw in key_map.items()}


def _check_config(config: Any, layers: Sequence[LoraLayer], base_model: str | None) -> None:
    if not isinstance(config, Mapping):
        raise ValueError(f"{ADAPTER_CONFIG_NAME} must contain a JSON object, got {type(config).__name__}")
    if config.get("peft_type") != "LORA":
        raise ValueError(f"not a LoRA adapter: peft_type {config.get('peft_type')!r}")
    for key in _UNSUPPORTED_PEFT_NONEMPTY_KEYS:
        if config.get(key):
            raise ValueError(f"the adapter sets {key}, which is not supported by load_peft")
    for key in _UNSUPPORTED_PEFT_BOOL_KEYS:
        if config.get(key):
            raise ValueError(f"the adapter sets {key}, which these layers don't support")
    bias = config.get("bias", "none")
    if bias not in (None, "none"):
        raise ValueError(f"the adapter uses trained biases (bias={bias!r}), which these layers don't support")
    if base_model is not None and config.get("base_model_name_or_path") != base_model:
        raise ValueError(
            f"the adapter is for {config.get('base_model_name_or_path')!r}, not the model it is loaded onto "
            f"({base_model!r})"
        )
    if "r" not in config or "lora_alpha" not in config:
        raise ValueError(f"{ADAPTER_CONFIG_NAME} must specify 'r' and 'lora_alpha'")
    rank = _check_positive_int(config["r"], name=f"{ADAPTER_CONFIG_NAME}['r']")
    alpha = _check_finite_number(config["lora_alpha"], name=f"{ADAPTER_CONFIG_NAME}['lora_alpha']")
    raw_rslora = config.get("use_rslora", False)
    if not isinstance(raw_rslora, bool):
        raise ValueError(f"{ADAPTER_CONFIG_NAME}['use_rslora'] must be a bool, got {type(raw_rslora).__name__}")
    scaling = alpha / (math.sqrt(rank) if raw_rslora else rank)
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
    *,
    ranks: Sequence[int] | None = None,
) -> None:
    """Load the PEFT adapter in *adapter_dir* into the LoRA layers of the live *model*, the inverse of
    :func:`export_peft`. Every check runs before any parameter is written.

    Collective under ``tt-run``: every rank in the context must call ``load_peft`` unless *ranks* scopes the call
    (e.g. ``ranks=[0]`` when only rank 0 owns the model)."""

    def prepare(stack: ExitStack) -> dcp.CanonicalAssignPlan:
        from safetensors import safe_open

        if not isinstance(spec, FormatSpec):
            raise TypeError(f"spec must be a FormatSpec (e.g. from Model.hf_spec()), got {type(spec).__name__}")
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
            parse_constant=functools.partial(_reject_json_constant, filename=ADAPTER_CONFIG_NAME),
        )
        layers = lora_layers(model, spec)
        _check_config(config, layers, base_model_name_or_path)

        handle = stack.enter_context(safe_open(str(weights_path), framework="np"))
        raw_keys = _normalize_peft_key_map(handle.keys())
        expected_shapes: dict[str, tuple[int, int]] = {}
        for layer in layers:
            in_features = layer.rule.target.tensors[0].shape[1]
            for ref, has_adapter in zip(layer.rule.target.tensors, layer.adapted, strict=True):
                if not has_adapter:
                    continue
                key_a, key_b = peft_keys(ref.name)
                if key_a in expected_shapes or key_b in expected_shapes:
                    raise ValueError(f"{key_a}/{key_b}: mapped by more than one LoRA layer")
                expected_shapes[key_a] = (layer.rank, in_features)
                expected_shapes[key_b] = (ref.shape[0], layer.rank)

        missing = sorted(expected_shapes.keys() - raw_keys.keys())
        unexpected = sorted(raw_keys.keys() - expected_shapes.keys())
        if missing or unexpected:
            raise ValueError(
                f"the adapter's tensors are not the model's LoRA layers' (missing {missing[:4]}, "
                f"unexpected {unexpected[:4]})"
            )

        manifest: list[tuple[str, str, str, tuple[int, ...]]] = []
        bf16_overflows: set[str] = set()
        for norm_key in sorted(expected_shapes):
            raw_key = raw_keys[norm_key]
            header = handle.get_slice(raw_key)
            stored_dtype = str(header.get_dtype())
            if stored_dtype not in HF_FLOAT_DTYPES:
                allowed = ", ".join(HF_FLOAT_DTYPES)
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
                with np.errstate(over="ignore", invalid="ignore"):
                    peak = np.asarray(np.abs(value).max(), dtype=np.float32).astype(_BF16)
                if not np.isfinite(peak):
                    bf16_overflows.add(norm_key)
            del value
            manifest.append((norm_key, raw_key, stored_dtype, shape))

        # Check shared-A equality up front so no parameter is written if a per-projection adapter is loaded into a
        # shared-A model.
        for layer in layers:
            if not layer.shared_a:
                continue
            adapted_refs = [ref for ref, has in zip(layer.rule.target.tensors, layer.adapted, strict=True) if has]
            if len(adapted_refs) < 2:
                continue
            first_a = _check_peft_array_dtype(
                peft_keys(adapted_refs[0].name)[0], handle.get_tensor(raw_keys[peft_keys(adapted_refs[0].name)[0]])
            )
            for ref in adapted_refs[1:]:
                key_a = peft_keys(ref.name)[0]
                other_a = _check_peft_array_dtype(key_a, handle.get_tensor(raw_keys[key_a]))
                if not np.array_equal(first_a, other_a):
                    names = [r.name for r in adapted_refs]
                    raise ValueError(
                        f"{names}: the adapter has a different A per projection, but {layer.a} is one A for all of "
                        f"them; load it into a model with LoraBlocks on this layer (target_blocks)"
                    )

        logical_dir = os.path.abspath(os.fspath(adapter_path))
        layer_sig = [
            (
                layer.a,
                layer.b,
                _rule_agreement_sig(layer.rule),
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
                check_fused_layout(layer.rule, infos[layer.b].transform, infos[layer.b].tp_split)
                expected_a, expected_b = _expected_lora_shapes(layer)
                for name, shape in ((layer.a, expected_a), (layer.b, expected_b)):
                    info = infos[name]
                    if info.dtype not in _STORED_FLOAT_DTYPES:
                        supported = ", ".join(sorted(_STORED_FLOAT_DTYPES))
                        raise ValueError(f"{name}: load_peft supports {supported} parameters, not {info.dtype}")
                    check_canonical_shape(name, shape, info.canonical_shape)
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
                        layer_tensors[key] = np.asarray(handle.get_tensor(raw_keys[key]))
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


def lora_targets(
    spec: FormatSpec, hf_modules: Iterable[str], per_projection: bool = True
) -> tuple[list[str], dict[str, Any]]:
    """``(target_modules, target_blocks)`` for ``ttml.modules.LoraConfig`` that adapt the HF projections named
    *hf_modules* (``q_proj``, ``v_proj``, ...) of a model with HF spec *spec*."""
    from ttml.modules import LoraBlocks

    if not isinstance(spec, FormatSpec):
        raise TypeError(f"spec must be a FormatSpec (e.g. from Model.hf_spec()), got {type(spec).__name__}")
    if not isinstance(per_projection, bool):
        raise TypeError(f"per_projection must be bool, got {type(per_projection).__name__}")
    wanted_tuple = validate_str_collection(hf_modules, source="hf_modules", item_desc="HF projection names")
    if not wanted_tuple:
        raise ValueError("hf_modules must be non-empty")
    wanted = set(wanted_tuple)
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
        tail = key.split("/", 1)[1]
        if not tail.endswith("/weight"):
            raise ValueError(f"{key}: cannot derive a child module path for LoraModel")
        module = tail[: -len("/weight")].replace("/", ".")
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

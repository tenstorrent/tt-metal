# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""PEFT LoRA adapter data model, spec/layer mapping, config validation, and numpy conversions."""

from __future__ import annotations

import math
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

import ttml.distributed_checkpointing as dcp
from ttml.common.utils import native_dtype
from ttml.formats import (
    FormatSpec,
    RopePermute,
    WeightRule,
    check_canonical_shape,
    validate_positive_int,
    validate_str_collection,
)
from ttml.formats.hf import HF_FLOAT_DTYPES, check_fused_layout

PEFT_PREFIX = "base_model.model."
ADAPTER_CONFIG_NAME = "adapter_config.json"
ADAPTER_WEIGHTS_NAME = "adapter_model.safetensors"

_ALLOWED_PEFT_DTYPES = frozenset(HF_FLOAT_DTYPES.values())
_EMBEDDING_LEAVES = frozenset({"embed_tokens", "wte", "wpe"})
_SUPPORTED_TARGET_TRANSFORMS = (RopePermute,)

# Keys explicitly validated in _check_config (handled with dedicated semantic checks below).
_EXPLICITLY_VALIDATED_CONFIG_KEYS = frozenset(
    {
        "peft_type",
        "r",
        "lora_alpha",
        "use_rslora",
        "bias",
        "base_model_name_or_path",
        "init_lora_weights",
    }
)
# Known-inert PEFT metadata/selection keys whose truthy values do not change adapter math or weight semantics
# (module selection is already verified by exact tensor key and shape matching). Any key outside this union with a
# truthy value is rejected fail-closed so unsupported PEFT features (DoRA, QALoRA, PiSSA/OLoRA, aLoRA, LoftQ, CorDA,
# EVA, LoRA-GA, Arrow, BD-LoRA, fan_in_fan_out, rank_pattern/alpha_pattern, modules_to_save, lora_bias, etc.) never
# load silently with wrong semantics.
_ALLOWED_INERT_CONFIG_KEYS = frozenset(
    {
        "task_type",
        "revision",
        "lora_dropout",
        "target_modules",
        "exclude_modules",
        "layers_to_transform",
        "layers_pattern",
        "inference_mode",
        "auto_mapping",
        "peft_version",
        "megatron_core",
        "qalora_group_size",
    }
)
_ALLOWED_CONFIG_KEYS = _EXPLICITLY_VALIDATED_CONFIG_KEYS | _ALLOWED_INERT_CONFIG_KEYS
_ALLOWED_INIT_LORA_STRINGS = frozenset({"gaussian", "orthogonal"})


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

    def __post_init__(self) -> None:
        _check_non_empty_str(self.a, name="LoraLayer.a")
        _check_non_empty_str(self.b, name="LoraLayer.b")
        if not isinstance(self.rule, WeightRule):
            raise TypeError(f"LoraLayer.rule must be a WeightRule, got {type(self.rule).__name__}")
        if not isinstance(self.adapted, tuple) or not all(isinstance(flag, bool) for flag in self.adapted):
            raise TypeError("LoraLayer.adapted must be a tuple of bool")
        if len(self.adapted) != len(self.rule.target.tensors):
            raise ValueError(
                f"LoraLayer.adapted length ({len(self.adapted)}) must match rule target count "
                f"({len(self.rule.target.tensors)})"
            )
        if not any(self.adapted):
            raise ValueError("LoraLayer.adapted must adapt at least one projection")
        if not isinstance(self.shared_a, bool):
            raise TypeError(f"LoraLayer.shared_a must be bool, got {type(self.shared_a).__name__}")
        validate_positive_int(self.rank, what="LoraLayer.rank")
        _check_finite_number(self.scaling, name="LoraLayer.scaling")


def peft_keys(name: str) -> tuple[str, str]:
    """The PEFT names of the A and B weights adapting the HF tensor *name*."""
    module = PEFT_PREFIX + name.removesuffix(".weight")
    return f"{module}.lora_A.weight", f"{module}.lora_B.weight"


def _leaf(name: str) -> str:
    """``model.layers.0.self_attn.q_proj.weight`` -> ``q_proj``."""
    return name.removesuffix(".weight").rsplit(".", 1)[-1]


def _qual(name: str) -> str:
    """``model.layers.0.self_attn.q_proj.weight`` -> ``model.layers.0.self_attn.q_proj``."""
    return name.removesuffix(".weight")


def _match_target_names(rule: WeightRule, wanted: Collection[str]) -> tuple[tuple[bool, ...], set[str]]:
    """Match a rule's HF target tensors against leaf or qualified module names in *wanted*."""
    adapted: list[bool] = []
    matched: set[str] = set()
    for ref in rule.target.tensors:
        leaf = _leaf(ref.name)
        qual = _qual(ref.name)
        hit_leaf = leaf in wanted
        hit_qual = qual in wanted
        adapted.append(hit_leaf or hit_qual)
        if hit_leaf:
            matched.add(leaf)
        if hit_qual:
            matched.add(qual)
    return tuple(adapted), matched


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


def _relative_rule_index(entries: Sequence[tuple[str, WeightRule]]) -> dict[str, list[tuple[str, WeightRule]]]:
    spec_root = _common_root([key for key, _ in entries])
    by_rel: dict[str, list[tuple[str, WeightRule]]] = {}
    for key, rule in entries:
        kparts = key.split("/")
        if len(kparts) < 3:
            continue  # 2-segment keys ("x/weight") match only by exact key, never by bare "weight"
        rels = set()
        if spec_root and tuple(kparts[: len(spec_root)]) == spec_root:
            rels.add("/".join(kparts[len(spec_root) :]))
        rels.add("/".join(kparts[1:]))
        for rel in rels:
            by_rel.setdefault(rel, []).append((key, rule))
    return by_rel


def _infer_trainable_root(prefixes: Sequence[str], spec: FormatSpec) -> tuple[str, ...] | None:
    """Infer a single wrapper root shared by every LoRA prefix in a ``trainable_only=True`` checkpoint.

    Unlike ``_common_root`` (which over-strips when only one block is adapted), this only accepts a wrapper prefix
    whose stripped paths match full canonical relative spec paths for every LoRA layer in the checkpoint.
    """
    if not prefixes:
        return None
    entries = _single_tensor_rules(spec)
    exact_keys = {key for key, _ in entries}
    by_rel = _relative_rule_index(entries)
    per_prefix_roots: list[set[tuple[str, ...]]] = []
    for prefix in prefixes:
        target = f"{prefix}/weight"
        if target in exact_keys:
            return None
        parts = target.split("/")
        roots: set[tuple[str, ...]] = set()
        for cut in range(1, len(parts) - 1):
            rel = "/".join(parts[cut:])
            matches = by_rel.get(rel)
            if matches is not None and len(matches) == 1:
                roots.add(tuple(parts[:cut]))
        if not roots:
            return None
        per_prefix_roots.append(roots)
    shared = set.intersection(*per_prefix_roots)
    if not shared:
        return None
    if len(shared) == 1:
        return next(iter(shared))
    # A multi-segment spec_root (e.g. "Wrapper/backbone") indexes both kparts[len(spec_root):] and kparts[1:], so
    # multiple wrapper cuts can legitimately map every prefix to the exact same rule. Accept them when unambiguous.
    ordered = sorted(shared, key=len)
    for prefix in prefixes:
        parts = f"{prefix}/weight".split("/")
        resolved_keys = {by_rel["/".join(parts[len(root) :])][0][0] for root in ordered}
        if len(resolved_keys) != 1:
            return None
    return ordered[0]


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

    by_rel = _relative_rule_index(entries)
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


def validate_lora_layer_metadata(
    layer: LoraLayer,
    a_info: Any,
    b_info: Any,
    *,
    allowed_dtypes: Collection[str] | None = None,
    caller: str = "load_peft",
) -> None:
    """Validate fusion layout, canonical shapes, and (optionally) stored float dtypes for one LoRA layer."""
    check_fused_layout(layer.rule, b_info.transform, b_info.tp_split)
    expected_a, expected_b = _expected_lora_shapes(layer)
    for name, expected, info in ((layer.a, expected_a, a_info), (layer.b, expected_b, b_info)):
        if allowed_dtypes is not None and info.dtype not in allowed_dtypes:
            supported = ", ".join(sorted(allowed_dtypes))
            raise ValueError(f"{name}: {caller} supports {supported} parameters, not {info.dtype}")
        check_canonical_shape(name, expected, info.canonical_shape)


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
            rank = validate_positive_int(int(infos[b_name].canonical_shape[-1]), what=f"{prefix}.rank")
        elif hasattr(module, "rank"):
            rank = validate_positive_int(module.rank, what=f"{prefix}.rank")
        else:
            rank = validate_positive_int(int(lora_b.tensor.shape()[-1]), what=f"{prefix}.rank")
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
    if native_dtype(arr.dtype) not in _ALLOWED_PEFT_DTYPES:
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
    modules = sorted({_qual(name) for name in names})
    leaves = sorted({_leaf(name) for name in names})
    rules = spec.rules if spec is not None else [layer.rule for layer in layers]
    every = {_qual(ref.name) for rule in rules for ref in rule.target.tensors if _leaf(ref.name) in leaves}
    return leaves if every == set(modules) else modules


def _validate_adapter_config_args(
    base_model_name_or_path: str,
    use_rslora: bool,
    lora_dropout: float,
    revision: str | None,
    task_type: str = "CAUSAL_LM",
) -> float:
    _check_non_empty_str(base_model_name_or_path, name="base_model_name_or_path")
    _check_non_empty_str(task_type, name="task_type")
    if not isinstance(use_rslora, bool):
        raise TypeError(f"use_rslora must be bool, got {type(use_rslora).__name__}")
    dropout = _check_finite_number(lora_dropout, name="lora_dropout")
    if not (0.0 <= dropout < 1.0):
        raise ValueError(f"lora_dropout must be in [0.0, 1.0), got {dropout}")
    if revision is not None and not isinstance(revision, str):
        raise TypeError(f"revision must be str or None, got {type(revision).__name__}")
    return dropout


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
    dropout = _validate_adapter_config_args(base_model_name_or_path, use_rslora, lora_dropout, revision, task_type)
    if spec is not None and not isinstance(spec, FormatSpec):
        raise TypeError(f"spec must be a FormatSpec or None, got {type(spec).__name__}")

    ranks = {validate_positive_int(layer.rank, what=f"{layer.a}.rank") for layer in layers}
    scalings = [_check_finite_number(layer.scaling, name=f"{layer.a}.scaling") for layer in layers]
    scaling0 = scalings[0]
    if len(ranks) != 1 or any(not math.isclose(s, scaling0, rel_tol=1e-6) for s in scalings[1:]):
        raise ValueError(f"the LoRA layers mix ranks {sorted(ranks)} or scalings {sorted(set(scalings))}")
    rank = ranks.pop()
    alpha = _alpha(rank, scaling0, use_rslora)
    if not math.isfinite(alpha):
        raise ValueError(f"computed lora_alpha is not finite (rank={rank}, scaling={scaling0!r})")
    rounded = round(alpha)
    lora_alpha: int | float = int(rounded) if math.isclose(alpha, rounded, rel_tol=1e-12, abs_tol=0.0) else alpha
    return {
        "peft_type": "LORA",
        "task_type": task_type,
        "base_model_name_or_path": base_model_name_or_path,
        "revision": revision,
        "r": rank,
        "lora_alpha": lora_alpha,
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
    bias = config.get("bias", "none")
    if bias not in (None, "none"):
        raise ValueError(f"the adapter uses trained biases (bias={bias!r}), which these layers don't support")
    init_lora_weights = config.get("init_lora_weights", True)
    if (
        init_lora_weights is not None
        and not isinstance(init_lora_weights, bool)
        and not (isinstance(init_lora_weights, str) and init_lora_weights in _ALLOWED_INIT_LORA_STRINGS)
    ):
        raise ValueError(
            f"the adapter sets init_lora_weights={init_lora_weights!r}, which is not supported by load_peft"
        )
    for key, value in config.items():
        if key not in _ALLOWED_CONFIG_KEYS and bool(value):
            raise ValueError(f"the adapter sets {key}, which is not supported by load_peft")
    if base_model is not None and config.get("base_model_name_or_path") != base_model:
        raise ValueError(
            f"the adapter is for {config.get('base_model_name_or_path')!r}, not the model it is loaded onto "
            f"({base_model!r})"
        )
    if "r" not in config or "lora_alpha" not in config:
        raise ValueError(f"{ADAPTER_CONFIG_NAME} must specify 'r' and 'lora_alpha'")
    rank = validate_positive_int(config["r"], what=f"{ADAPTER_CONFIG_NAME}['r']")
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


def lora_targets(
    spec: FormatSpec, hf_modules: Iterable[str], per_projection: bool = True
) -> tuple[list[str], dict[str, Any]]:
    """``(target_modules, target_blocks)`` for ``ttml.modules.LoraConfig`` that adapt the HF projections named
    *hf_modules* (leaf names like ``q_proj``, ``v_proj`` or qualified HF paths like
    ``model.layers.0.mlp.gate_proj``) of a model with HF spec *spec*."""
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
        adapted, matched = _match_target_names(rule, wanted)
        if not any(adapted):
            continue
        _check_peft_adaptable(key, rule)
        seen.update(matched)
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

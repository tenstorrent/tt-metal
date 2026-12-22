# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""HuggingFace-specific conversion spec, config-sync helpers, and model-class spec resolution."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

import ttml.distributed_checkpointing as dcp
from ttml.common.utils import (
    BF16_DTYPE as _BF16,
    NON_SEQ_ITERABLES as _NON_SEQ_ITERABLES,
    has_rope_scaling,
    is_positive_finite,
    validate_names as _validate_names,
)
from ttml.formats import (
    AddOffset,
    FormatSpec,
    GroupLayout,
    Transpose,
    WeightRule,
    validate_positive_int,
    validate_rules,
)

if TYPE_CHECKING:
    from ._reader import HfCheckpoint

# Float dtypes supported in HuggingFace safetensors checkpoints and exports.
HF_FLOAT_DTYPES: Mapping[str, np.dtype] = MappingProxyType(
    {
        "F32": np.dtype(np.float32),
        "BF16": _BF16,
        "F16": np.dtype(np.float16),
    }
)
HF_DTYPE_NAMES: Mapping[np.dtype, str] = MappingProxyType({dt: dt.name for dt in HF_FLOAT_DTYPES.values()})

# Mutate a copied HF config.json dict in place (return value is ignored).
ConfigPatcher = Callable[[dict[str, Any]], Any]


def validate_aliases(aliases: Any, *, source: str) -> dict[str, str]:
    """Validate that *aliases* maps non-empty ``str`` tensor names to non-empty ``str`` tensor names."""
    if not isinstance(aliases, Mapping):
        raise TypeError(f"{source} must be a mapping of str to str, got {type(aliases).__name__}")
    validated: dict[str, str] = {}
    for key, value in aliases.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError(f"{source} must map str to str, got ({type(key).__name__}, {type(value).__name__})")
        if not key or not value:
            raise ValueError(f"{source} keys and values must be non-empty strings")
        validated[key] = value
    return validated


def validate_str_collection(values: Any, *, source: str, item_desc: str = "parameter names") -> tuple[str, ...]:
    """Validate *values* as a non-mapping iterable of non-empty ``str`` items (rejecting ``str``/``bytes``/``memoryview``/``Mapping``)."""
    return _validate_names(values, source=source, item_desc=item_desc, reject_non_seq=True)


@dataclass(frozen=True)
class HfLoadPlan:
    """Optional per-checkpoint adjustments returned by :attr:`HfSpec.prepare_load`."""

    rules: tuple[WeightRule, ...] | None = None
    aliases: Mapping[str, str] = field(default_factory=dict)
    allow_row_padding: Collection[str] = ()
    slice_rows: Collection[str] = ()

    def __post_init__(self) -> None:
        if self.rules is not None:
            object.__setattr__(self, "rules", validate_rules(self.rules, source="HfLoadPlan.rules"))
        object.__setattr__(
            self, "aliases", MappingProxyType(validate_aliases(self.aliases, source="HfLoadPlan.aliases"))
        )
        object.__setattr__(
            self,
            "allow_row_padding",
            validate_str_collection(self.allow_row_padding, source="HfLoadPlan.allow_row_padding"),
        )
        object.__setattr__(
            self,
            "slice_rows",
            validate_str_collection(self.slice_rows, source="HfLoadPlan.slice_rows"),
        )

    def __hash__(self) -> int:
        return hash((self.rules, tuple(sorted(self.aliases.items())), self.allow_row_padding, self.slice_rows))


@dataclass(frozen=True)
class HfSpec(FormatSpec):
    """Model-specific conversion contract between canonical TTML parameters and a HuggingFace checkpoint.

    Model classes declare ``@classmethod def hf_spec(cls, config, parameter_names=None) -> HfSpec``; ``ttml.formats.hf``
    executes the spec's declarative :class:`~ttml.formats.WeightRule` entries and owns reading and writing safetensors
    directories. When provided, ``patch_hf_config`` mutates a copied ``config.json`` dict in place (any return value is
    ignored).
    """

    patch_hf_config: ConfigPatcher | None = None
    canonical_name: Callable[[str], str] | None = None
    aliases: Mapping[str, str] = field(default_factory=dict)
    ignored_key_suffixes: tuple[str, ...] = ()
    # (embed_key, head_key) for architectures that support weight tying:
    # - when head_key is unmapped (weight-tied model), load() refuses a checkpoint shipping a distinct head_key;
    # - when head_key is mapped (untied model) and only head_key is missing while embed_key is present, load() hints
    #   to enable weight tying or pass aliases={head_key: embed_key} to hf.load().
    tied_embeddings: tuple[str, str] | None = None
    # Called before FSDP reshard with (checkpoint, param_names, spec); ``param_names`` holds ``role == "param"`` names.
    prepare_load: Callable[[HfCheckpoint, AbstractSet[str], HfSpec], HfLoadPlan | None] | None = None
    # Called before reading parameters or writing files during export; raise to refuse HF-incompatible configs.
    check_export: Callable[[], None] | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.patch_hf_config is not None and not callable(self.patch_hf_config):
            raise TypeError(
                f"HfSpec.patch_hf_config must be callable or None, got {type(self.patch_hf_config).__name__}"
            )
        if self.canonical_name is not None and not callable(self.canonical_name):
            raise TypeError(f"HfSpec.canonical_name must be callable or None, got {type(self.canonical_name).__name__}")
        object.__setattr__(self, "aliases", MappingProxyType(validate_aliases(self.aliases, source="HfSpec.aliases")))
        object.__setattr__(
            self,
            "ignored_key_suffixes",
            validate_str_collection(
                self.ignored_key_suffixes, source="HfSpec.ignored_key_suffixes", item_desc="suffix strings"
            ),
        )
        if self.tied_embeddings is not None:
            if isinstance(self.tied_embeddings, _NON_SEQ_ITERABLES) or not isinstance(self.tied_embeddings, Sequence):
                raise TypeError(
                    "HfSpec.tied_embeddings must be a (embed_key, head_key) 2-tuple of str or None, "
                    f"got {type(self.tied_embeddings).__name__}"
                )
            if len(self.tied_embeddings) != 2:
                raise ValueError(f"HfSpec.tied_embeddings must have length 2, got {len(self.tied_embeddings)}")
            embed_key, head_key = self.tied_embeddings
            if not isinstance(embed_key, str) or not isinstance(head_key, str):
                raise TypeError(
                    "HfSpec.tied_embeddings elements must be str, "
                    f"got ({type(embed_key).__name__}, {type(head_key).__name__})"
                )
            if not embed_key or not head_key:
                raise ValueError("HfSpec.tied_embeddings elements must be non-empty strings")
            if embed_key == head_key:
                raise ValueError(f"HfSpec.tied_embeddings embed_key and head_key must differ, got {embed_key!r}")
            object.__setattr__(self, "tied_embeddings", (embed_key, head_key))
        if self.prepare_load is not None and not callable(self.prepare_load):
            raise TypeError(f"HfSpec.prepare_load must be callable or None, got {type(self.prepare_load).__name__}")
        if self.check_export is not None and not callable(self.check_export):
            raise TypeError(f"HfSpec.check_export must be callable or None, got {type(self.check_export).__name__}")

    def __hash__(self) -> int:
        return hash(
            (
                self.rules,
                self.patch_hf_config,
                self.canonical_name,
                tuple(sorted(self.aliases.items())),
                self.ignored_key_suffixes,
                self.tied_embeddings,
                self.prepare_load,
                self.check_export,
            )
        )


class HfSpecProvider(Protocol):
    """Protocol implemented by model classes that expose ``@classmethod def hf_spec(cls, config, parameter_names=None)``."""

    @classmethod
    def hf_spec(cls, config: Any, parameter_names: Iterable[str] | None = None) -> HfSpec:
        ...


HfSpecLike = HfSpec | tuple[type[HfSpecProvider], Any] | Callable[[tuple[str, ...]], HfSpec]

_SPEC_KIND_ERROR = (
    "spec must be an HfSpec, a (ModelClass, config) pair where ModelClass defines hf_spec(config, parameter_names), "
    "or a callable parameter_names -> HfSpec; got "
)


def chain_config_patchers(*patchers: ConfigPatcher | None) -> ConfigPatcher | None:
    """Compose non-None ``ConfigPatcher`` callables in order (each mutating the config dict in place)."""
    active: list[ConfigPatcher] = []
    for patcher in patchers:
        if patcher is None:
            continue
        if not callable(patcher):
            raise TypeError(f"patch_hf_config must be callable or None, got {type(patcher).__name__}")
        if patcher not in active:
            active.append(patcher)
    if not active:
        return None
    if len(active) == 1:
        return active[0]

    def _chained(hf_config: dict[str, Any]) -> None:
        for patcher in active:
            patcher(hf_config)

    return _chained


def sync_tie_word_embeddings(tied: bool, hf_config: dict[str, Any], *, default: bool = False) -> None:
    """Keep ``tie_word_embeddings`` in *hf_config* consistent with *tied* without inserting redundant defaults."""
    if tied and hf_config.get("tie_word_embeddings", default) is not True:
        hf_config["tie_word_embeddings"] = True
    elif not tied and hf_config.get("tie_word_embeddings", default) is not False:
        hf_config["tie_word_embeddings"] = False


_MISSING = object()

_LLAMA3_ROPE_KEYS = (
    "rope_type",
    "type",
    "rope_theta",
    "factor",
    "original_max_position_embeddings",
    "high_freq_factor",
    "low_freq_factor",
)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"config.json contains non-standard JSON constant {token!r}")


def read_hf_config(path: str | os.PathLike) -> dict[str, Any]:
    """Read a HuggingFace ``config.json`` from *path* (a model directory or the JSON file itself)."""
    p = Path(path)
    if p.is_dir():
        p = p / "config.json"
    data = json.loads(p.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    if not isinstance(data, dict):
        raise ValueError(f"{p} must contain a JSON object, got {type(data).__name__}")
    return data


def hf_config_get(raw_cfg: Any, key: str, default: Any = None) -> Any:
    """Read *key* from an HF config mapping or attribute object, returning *default* when absent."""
    return raw_cfg.get(key, default) if isinstance(raw_cfg, Mapping) else getattr(raw_cfg, key, default)


def check_hf_config(
    raw_cfg: Any,
    *,
    model_type: str,
    model_label: str,
    hidden_act: str | None = "silu",
) -> None:
    """Refuse HF configs with a mismatched ``model_type``, ``quantization_config``, or unsupported ``hidden_act``."""
    if (got_type := hf_config_get(raw_cfg, "model_type", model_type)) != model_type:
        raise ValueError(f"model_type {got_type!r} is not a {model_label} checkpoint")
    if (quantization := hf_config_get(raw_cfg, "quantization_config", None)) is not None:
        method = hf_config_get(quantization, "quant_method", "unknown")
        raise ValueError(f"quantized checkpoints ({method}) are not supported")
    if hidden_act is not None and (got_act := hf_config_get(raw_cfg, "hidden_act", hidden_act)) != hidden_act:
        raise ValueError(f"hidden_act {got_act!r} is not supported, only {hidden_act!r}")


def _same_value(a: object, b: object) -> bool:
    return isinstance(a, (bool, np.bool_)) == isinstance(b, (bool, np.bool_)) and bool(a == b)


def _same_dict(cur: dict[str, Any], expected: dict[str, Any]) -> bool:
    return cur.keys() == expected.keys() and all(_same_value(cur[k], v) for k, v in expected.items())


def sync_hf_fields(
    hf_config: dict[str, Any],
    values: Mapping[str, Any],
    *,
    defaults: Mapping[str, Any] = MappingProxyType({}),
) -> None:
    """Update *hf_config* entries in *values* only when they differ from the stored value (or *defaults* when absent)."""
    for key, value in values.items():
        cur = hf_config.get(key, defaults.get(key, _MISSING))
        if cur is _MISSING or not _same_value(cur, value):
            hf_config[key] = value


def parse_rope_config(
    raw_cfg: Any,
    *,
    default_theta: float = 10000.0,
) -> tuple[float, dict[str, Any] | None]:
    """Parse ``rope_theta`` and optional Llama-3 RoPE scaling from an HF config mapping or attribute object.

    Supports both ``transformers`` v4 (``rope_theta`` + ``rope_scaling``) and v5 (``rope_parameters``), preferring a
    non-empty ``rope_scaling`` over ``rope_parameters`` when both are present (matching ``transformers`` v5). Rejects
    contradictory ``rope_type`` / ``type`` keys, unexpected scaling keys on ``default`` or ``llama3``, unsupported rope
    types, and non-positive / non-finite parameters. Returns ``(rope_theta, llama3_kwargs_or_none)``.
    """
    raw_rope_scaling = hf_config_get(raw_cfg, "rope_scaling", None)
    raw_rope_params = hf_config_get(raw_cfg, "rope_parameters", None)
    for field_name, val in (("rope_scaling", raw_rope_scaling), ("rope_parameters", raw_rope_params)):
        if val is not None and not isinstance(val, Mapping):
            raise TypeError(f"{field_name} must be a mapping or None, got {type(val).__name__}")

    rope_params: Mapping[str, Any] = raw_rope_scaling or raw_rope_params or {}
    rt_v5 = rope_params.get("rope_type")
    rt_v4 = rope_params.get("type")
    if rt_v5 is not None and rt_v4 is not None and rt_v5 != rt_v4:
        raise ValueError(f"conflicting rope_type {rt_v5!r} and type {rt_v4!r} in rope scaling config")
    raw_rope_type = rt_v5 if rt_v5 is not None else rt_v4
    rope_type = "default" if raw_rope_type is None else raw_rope_type

    llama3: dict[str, Any] | None = None
    if rope_type == "llama3":
        if extra := sorted(k for k in rope_params if k not in _LLAMA3_ROPE_KEYS):
            raise ValueError(f"unrecognized llama3 rope scaling keys {extra!r} are not supported")
        factor = rope_params.get("factor")
        orig_len = rope_params.get("original_max_position_embeddings")
        if (
            not is_positive_finite(factor)
            or isinstance(orig_len, (bool, np.bool_))
            or not isinstance(orig_len, (int, np.integer))
            or orig_len <= 0
        ):
            raise ValueError(
                "llama3 rope scaling requires positive 'factor' and positive int 'original_max_position_embeddings' "
                f"(got factor={factor!r}, original_max_position_embeddings={orig_len!r})"
            )
        raw_high = rope_params.get("high_freq_factor")
        raw_low = rope_params.get("low_freq_factor")
        high_freq = 4.0 if raw_high is None else raw_high
        low_freq = 1.0 if raw_low is None else raw_low
        if not (is_positive_finite(high_freq) and is_positive_finite(low_freq)) or low_freq >= high_freq:
            raise ValueError(
                "llama3 rope scaling requires positive finite low_freq_factor < high_freq_factor "
                f"(got low_freq_factor={low_freq!r}, high_freq_factor={high_freq!r})"
            )
        llama3 = {
            "scaling_factor": float(factor),
            "original_context_length": int(orig_len),
            "high_freq_factor": float(high_freq),
            "low_freq_factor": float(low_freq),
        }
    elif rope_type == "default":
        if any(k not in ("rope_theta", "rope_type", "type") for k in rope_params):
            raise ValueError(f"unrecognized rope scaling config {dict(rope_params)!r} is not supported")
    else:
        raise ValueError(f"rope type {rope_type!r} is not supported, only 'llama3' and 'default'")

    raw_theta = rope_params.get("rope_theta")
    if raw_theta is None:
        raw_theta = hf_config_get(raw_cfg, "rope_theta", None)
    rope_theta = default_theta if raw_theta is None else raw_theta
    if not is_positive_finite(rope_theta):
        raise ValueError(f"rope_theta must be a finite positive number, got {rope_theta!r}")
    return float(rope_theta), llama3


def _llama3_fields(rs: Any) -> dict[str, Any]:
    return {
        "factor": rs.scaling_factor,
        "high_freq_factor": rs.high_freq_factor,
        "low_freq_factor": rs.low_freq_factor,
        "original_max_position_embeddings": rs.original_context_length,
    }


def sync_rope_config(config: Any, hf_config: dict[str, Any], *, default_theta: float | None = 10000.0) -> None:
    """Keep RoPE fields (``rope_theta``, ``rope_parameters``, ``rope_scaling``) consistent with *config* across
    ``transformers`` v4 and v5 schemas. Pass ``default_theta=None`` to always write ``rope_theta`` explicitly under the
    legacy schema (e.g. Qwen3, whose HF and TTML defaults differ)."""
    theta_default: object = _MISSING if default_theta is None else default_theta
    rs = getattr(config, "rope_scaling", None)
    llama3 = _llama3_fields(rs) if has_rope_scaling(rs) else None
    is_unscaled = llama3 is None and rs is not None
    has_rope_params = isinstance(hf_config.get("rope_parameters"), dict)
    if has_rope_params:
        cur = hf_config["rope_parameters"]
        if llama3 is not None:
            expected = {"rope_type": "llama3", "rope_theta": config.rope_theta, **llama3}
            if not _same_dict(cur, expected):
                hf_config["rope_parameters"] = expected
        elif is_unscaled:
            expected = {"rope_type": "default", "rope_theta": config.rope_theta}
            if not _same_dict(cur, expected):
                hf_config["rope_parameters"] = expected
        elif not _same_value(cur.get("rope_theta"), config.rope_theta):
            hf_config["rope_parameters"] = {**cur, "rope_theta": config.rope_theta}
        if "rope_theta" in hf_config and not _same_value(hf_config["rope_theta"], config.rope_theta):
            hf_config["rope_theta"] = config.rope_theta
        if not isinstance(hf_config.get("rope_scaling"), dict):
            return
    elif not _same_value(hf_config.get("rope_theta", theta_default), config.rope_theta):
        hf_config["rope_theta"] = config.rope_theta

    cur_scaling = hf_config.get("rope_scaling")
    if rs is None:
        if isinstance(cur_scaling, dict):
            if "rope_theta" in cur_scaling and not _same_value(cur_scaling["rope_theta"], config.rope_theta):
                hf_config["rope_scaling"] = {**cur_scaling, "rope_theta": config.rope_theta}
            if has_rope_params and not _same_value(hf_config.get("rope_theta", theta_default), config.rope_theta):
                hf_config["rope_theta"] = config.rope_theta
        return
    if llama3 is not None:
        expected_scaling = {"rope_type": "llama3", **llama3}
        cur_is_matching = (
            isinstance(cur_scaling, dict)
            and set(cur_scaling).issubset({"rope_type", "type", *llama3})
            and cur_scaling.get("rope_type", "llama3") == "llama3"
            and cur_scaling.get("type", "llama3") == "llama3"
            and ("rope_type" in cur_scaling or "type" in cur_scaling)
            and all(_same_value(cur_scaling.get(k), v) for k, v in llama3.items())
        )
        if not cur_is_matching:
            hf_config["rope_scaling"] = expected_scaling
        if has_rope_params and not _same_value(hf_config.get("rope_theta", theta_default), config.rope_theta):
            hf_config["rope_theta"] = config.rope_theta
    elif isinstance(cur_scaling, dict):
        # Clear any dict rope_scaling when unscaled unless it is a clean default dict with no rope_parameters
        # sibling (transformers v5 prefers a dict rope_scaling over rope_parameters) and no stale/null rope_theta.
        if (
            cur_scaling.get("rope_type", "default") != "default"
            or cur_scaling.get("type", "default") != "default"
            or ("rope_type" not in cur_scaling and "type" not in cur_scaling)
            or not set(cur_scaling).issubset({"rope_type", "type", "rope_theta"})
            or has_rope_params
            or ("rope_theta" in cur_scaling and not _same_value(cur_scaling["rope_theta"], config.rope_theta))
        ):
            hf_config["rope_scaling"] = None


def _is_model_config_pair(spec: Any) -> bool:
    return isinstance(spec, tuple) and len(spec) == 2 and isinstance(spec[0], type)


def _check_model_cls_has_hf_spec(model_cls: type) -> Callable[..., Any]:
    spec_fn = getattr(model_cls, "hf_spec", None)
    if not callable(spec_fn):
        raise TypeError(
            f"{model_cls.__name__} does not define hf_spec(config, parameter_names); "
            "cannot convert it to or from HuggingFace format"
        )
    return spec_fn


def _reject_class_spec(spec: type) -> None:
    if callable(getattr(spec, "hf_spec", None)):
        raise TypeError(f"{_SPEC_KIND_ERROR}class {spec.__name__} (pass ({spec.__name__}, config) instead)")
    raise TypeError(f"{_SPEC_KIND_ERROR}class {spec.__name__}")


def _checked_hf_spec(result: Any, source: str) -> HfSpec:
    if not isinstance(result, HfSpec):
        raise TypeError(f"{source} must return an HfSpec, got {type(result).__name__}")
    return result


def _validate_spec_source(
    model: Any | None,
    spec: HfSpecLike | None,
) -> Callable[[tuple[str, ...]], HfSpec]:
    """Validate *spec* (or *model*'s ``hf_spec``) and return a resolver ``parameter_names -> HfSpec``."""
    if spec is None:
        if model is None:
            raise TypeError("spec is required when no live model is provided")
        model_cls = type(model)
        spec_fn = _check_model_cls_has_hf_spec(model_cls)
        if not hasattr(model, "config"):
            raise TypeError(f"{model_cls.__name__} has no .config attribute; pass spec explicitly")
        return lambda names: _checked_hf_spec(spec_fn(model.config, names), f"{model_cls.__name__}.hf_spec()")
    if isinstance(spec, HfSpec):
        return lambda _names: spec
    if _is_model_config_pair(spec):
        model_cls, config = spec
        spec_fn = _check_model_cls_has_hf_spec(model_cls)
        return lambda names: _checked_hf_spec(spec_fn(config, names), f"{model_cls.__name__}.hf_spec()")
    if isinstance(spec, type):
        _reject_class_spec(spec)
    if callable(spec):
        return lambda names: _checked_hf_spec(spec(names), "spec callable")
    raise TypeError(f"{_SPEC_KIND_ERROR}{type(spec).__name__}")


def check_spec_kind(model: Any | None, spec: HfSpecLike | None) -> None:
    """Fail fast on invalid *spec* or a model class lacking ``hf_spec`` before touching device state."""
    _validate_spec_source(model, spec)


def resolve_spec(
    spec: HfSpecLike | None,
    parameter_names: tuple[str, ...],
    *,
    model: Any | None = None,
) -> HfSpec:
    """Resolve *spec* (or ``type(model).hf_spec(model.config, parameter_names)`` when omitted) into an :class:`HfSpec`.

    Fail-closed: raises ``TypeError`` if the model class does not define ``hf_spec`` or if *spec* does not return an
    :class:`HfSpec`.
    """
    return _validate_spec_source(model, spec)(parameter_names)


def resolve_rule_primaries(
    rules: Sequence[WeightRule],
    name_to_primary: Mapping[str, str],
    *,
    require_known: bool = True,
    missing_msg: str = "the spec maps parameters the model does not have:",
) -> dict[str, str]:
    """Resolve every TTML name referenced by *rules* to its primary model/checkpoint name, refusing duplicate aliases
    pointing to the same tied parameter (and unknown names when *require_known* is True)."""
    ttml_names = [ref.name for rule in rules for ref in rule.ttml.tensors]
    if require_known and (missing := sorted(set(ttml_names) - set(name_to_primary))):
        raise RuntimeError(f"{missing_msg} {missing}")
    seen_primary: dict[str, str] = {}
    for name in ttml_names:
        primary = name_to_primary[name] if require_known else name_to_primary.get(name, name)
        if primary in seen_primary:
            raise ValueError(
                f"{name} and {seen_primary[primary]} map the same tied parameter ({primary}); include only one"
            )
        seen_primary[primary] = name
    return seen_primary


def normalize_rules_to_primaries(
    rules: Sequence[WeightRule],
    name_to_primary: Mapping[str, str],
    *,
    require_known: bool = True,
    missing_msg: str = "the spec maps parameters the model does not have:",
) -> tuple[WeightRule, ...]:
    """Rewrite known TTML tied-parameter aliases in *rules* to their primary names, refusing duplicate aliases pointing
    to the same tied parameter (and optionally unknown names when *require_known* is True)."""
    resolve_rule_primaries(rules, name_to_primary, require_known=require_known, missing_msg=missing_msg)
    normalized: list[WeightRule] = []
    for rule in rules:
        if all(name_to_primary.get(ref.name, ref.name) == ref.name for ref in rule.ttml.tensors):
            normalized.append(rule)
            continue
        ttml_refs = tuple(replace(ref, name=name_to_primary.get(ref.name, ref.name)) for ref in rule.ttml.tensors)
        normalized.append(WeightRule(ttml=GroupLayout(ttml_refs, rule.ttml.combine), target=rule.target))
    return tuple(normalized)


def check_fused_layout(rule: WeightRule, transform: Any, tp_split: Sequence[int]) -> None:
    """Refuse a TP-sharded fused TTML parameter whose row/column layout in DCP disagrees with *rule*'s HF cuts.

    Applies to ``1 TTML <-> N target`` rules with ``combine`` in ``("concat_rows", "concat_cols")``: when the parameter
    is TP-sharded along the fused axis, DCP puts it back in canonical order using the layer's ``fused_segments``, and
    *rule* cuts those canonical segments into HF tensors. Comparing the DCP ``transform`` against
    :func:`~ttml.distributed_checkpointing.fused_segments` catches segment-size mismatches under TP up front (at TP=1,
    or when two equal-size segments are swapped, both sides produce the same transform).
    """
    if not isinstance(rule, WeightRule):
        raise TypeError(f"rule must be a WeightRule, got {type(rule).__name__}")
    if not isinstance(transform, (dcp.Identity, dcp.Pad, dcp.Segments)):
        raise TypeError(f"transform must be a DCP Transform, got {type(transform).__name__}")
    if isinstance(tp_split, _NON_SEQ_ITERABLES) or not isinstance(tp_split, Sequence):
        raise TypeError(f"tp_split must be a sequence of positive ints, got {type(tp_split).__name__}")
    if len(rule.ttml.tensors) != 1 or len(rule.target.tensors) < 2:
        return
    combine = rule.target.combine
    if combine not in ("concat_rows", "concat_cols"):
        return

    ttml_ref = rule.ttml.tensors[0]
    name = ttml_ref.name
    validated_split = tuple(validate_positive_int(s, what=f"{name}: tp_split entries") for s in tp_split)
    is_1d = len(ttml_ref.shape) == 1
    ndim = len(validated_split)
    min_ndim = 1 if is_1d else 2
    if ndim < min_ndim:
        raise ValueError(f"{name}: expected at least {min_ndim}-D tp_split, got {validated_split}")

    block_shapes = [ref.block_shape(direction="forward") for ref in rule.target.tensors]
    if combine == "concat_cols":
        sizes = tuple(int(s[0] if len(s) == 1 else s[1]) for s in block_shapes)
    else:
        sizes = tuple(int(s[0]) for s in block_shapes)

    # Map the intermediate combine axis into the TTML tensor's own axis space using an allowlist.
    ttml_combine = combine
    for tr in ttml_ref.transforms:
        if isinstance(tr, Transpose):
            ttml_combine = "concat_rows" if ttml_combine == "concat_cols" else "concat_cols"
        elif isinstance(tr, AddOffset):
            continue
        else:
            raise ValueError(
                f"{name}: cannot verify fused_segments layout through {type(tr).__name__} on the TTML tensor"
            )

    if ttml_combine == "concat_cols":
        dim = ndim - 1
        axis_label = "columns"
    else:
        dim = ndim - 2
        axis_label = "rows"

    shards = validated_split[dim]
    target_names = ", ".join(ref.name for ref in rule.target.tensors)
    try:
        expected = dcp.fused_segments(dim, sizes, shards)
    except dcp.LayoutError as err:
        raise ValueError(
            f"{name}: its HF tensors ({target_names}) cannot split over {shards} TP shards: {err}"
        ) from None
    if transform != expected:
        raise ValueError(
            f"{name}: dcp orders its {axis_label} as {transform.to_json()}, but the HF spec cuts them into "
            f"{target_names} of {list(sizes)} {axis_label}, which over {shards} TP shards is {expected.to_json()}; "
            f"the layer's fused_segments and the model's HF spec disagree"
        )


def embedding_rules(
    root: str,
    names: AbstractSet[str] | None,
    *,
    vocab_size: int,
    hidden_size: int,
    tied: bool,
    hf_embed: str = "model.embed_tokens.weight",
    hf_head: str = "lm_head.weight",
) -> list[WeightRule]:
    """Build the 1 tied or 2 untied token-embedding / LM-head rules for a causal LM under *root*."""
    shape = (vocab_size, hidden_size)
    head_name = f"{root}/fc/weight"
    embed_name = f"{root}/tok_emb/weight"
    if tied:
        survivor = embed_name if (names is not None and head_name not in names and embed_name in names) else head_name
        return [WeightRule.one_to_one(survivor, hf_embed, shape)]
    return [
        WeightRule.one_to_one(embed_name, hf_embed, shape),
        WeightRule.one_to_one(head_name, hf_head, shape),
    ]


def check_parameter_coverage(
    parameter_names: Iterable[str],
    rules: Sequence[WeightRule],
    *,
    model_name: str,
    exempt: Collection[str] = (),
    extra_lines: Sequence[tuple[str, str]] = (),
    hint: str | None = None,
) -> None:
    """Refuse a load when *rules* leaves any non-exempt model parameter uncovered or names a parameter the model lacks."""
    if not isinstance(model_name, str):
        raise TypeError(f"model_name must be str, got {type(model_name).__name__}")
    if not model_name.strip():
        raise ValueError(f"model_name must be a non-empty str, got {model_name!r}")
    names = set(validate_str_collection(parameter_names, source="parameter_names"))
    exempt_names = set(validate_str_collection(exempt, source="exempt"))
    validated_rules = validate_rules(rules, source="rules")
    targets = {ref.name for rule in validated_rules for ref in rule.ttml.tensors}
    uncovered = sorted(names - targets - exempt_names)
    unknown = sorted(targets - names)
    if not uncovered and not unknown and not extra_lines:
        return
    detail = "".join(f"\n  {'no rule feeds':<20}{name}" for name in uncovered)
    detail += "".join(f"\n  {'no such parameter':<20}{name}" for name in unknown)
    detail += "".join(f"\n  {label:<20}{name}" for label, name in extra_lines)
    footer = (
        hint if hint is not None else f"Update {model_name}.hf_spec() (or pass a matching config) to match the model."
    )
    raise RuntimeError(f"the loader and this {model_name} disagree about its parameters:{detail}\n{footer}")

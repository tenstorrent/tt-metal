# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""HuggingFace-specific conversion spec, config-sync helpers, and model-class spec resolution."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Protocol

import ml_dtypes
import numpy as np

import ttml.distributed_checkpointing as dcp
from ttml.formats import (
    AddOffset,
    FormatSpec,
    GroupLayout,
    Transpose,
    WeightRule,
    validate_positive_int,
    validate_rules,
    validate_str_iterable,
)

if TYPE_CHECKING:
    from ._reader import HfCheckpoint

_BF16 = np.dtype(ml_dtypes.bfloat16)

# Float dtypes supported in HuggingFace safetensors checkpoints and exports.
HF_FLOAT_DTYPES: Mapping[str, np.dtype] = MappingProxyType(
    {
        "F32": np.dtype(np.float32),
        "BF16": _BF16,
        "F16": np.dtype(np.float16),
    }
)
HF_DTYPE_NAMES: Mapping[np.dtype, str] = MappingProxyType(
    {
        np.dtype(np.float32): "float32",
        _BF16: "bfloat16",
        np.dtype(np.float16): "float16",
    }
)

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


_NON_SEQ_ITERABLES = (str, bytes, bytearray, memoryview, Mapping)


def validate_str_collection(values: Any, *, source: str, item_desc: str = "parameter names") -> tuple[str, ...]:
    """Validate *values* as a non-mapping iterable of non-empty ``str`` items (rejecting ``str``/``bytes``/``memoryview``/``Mapping``)."""
    if isinstance(values, _NON_SEQ_ITERABLES):
        raise TypeError(f"{source} must be an iterable of {item_desc}, not {type(values).__name__}")
    return validate_str_iterable(values, source=source, item_desc=item_desc)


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
    directories.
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
            if isinstance(self.tied_embeddings, (str, bytes, bytearray, memoryview)) or not isinstance(
                self.tied_embeddings, Sequence
            ):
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


def sync_rope_config(config: Any, hf_config: dict[str, Any], *, clear_scaling: bool = False) -> None:
    """Keep RoPE fields (``rope_theta``, ``rope_parameters``, ``rope_scaling``) consistent with *config* across
    ``transformers`` v4 and v5 schemas.

    When *config* has no ``rope_scaling`` attribute (``None``), existing scaling entries are preserved unless
    *clear_scaling* is True (for architectures such as DeepSeek that only implement unscaled RoPE).
    """
    rs = getattr(config, "rope_scaling", None)
    has_llama3 = rs is not None and rs.scaling_factor != 0.0 and rs.original_context_length != 0
    is_unscaled = not has_llama3 and (clear_scaling or rs is not None)
    has_rope_params = isinstance(hf_config.get("rope_parameters"), dict)
    if has_rope_params:
        cur = hf_config["rope_parameters"]
        if has_llama3:
            expected = {
                "rope_type": "llama3",
                "rope_theta": config.rope_theta,
                "factor": rs.scaling_factor,
                "high_freq_factor": rs.high_freq_factor,
                "low_freq_factor": rs.low_freq_factor,
                "original_max_position_embeddings": rs.original_context_length,
            }
            if cur != expected:
                hf_config["rope_parameters"] = expected
        elif is_unscaled:
            expected = {"rope_type": "default", "rope_theta": config.rope_theta}
            if cur != expected:
                hf_config["rope_parameters"] = expected
        elif cur.get("rope_theta") != config.rope_theta:
            hf_config["rope_parameters"] = {**cur, "rope_theta": config.rope_theta}
        if "rope_theta" in hf_config and hf_config["rope_theta"] != config.rope_theta:
            hf_config["rope_theta"] = config.rope_theta
        if not isinstance(hf_config.get("rope_scaling"), dict):
            return
    elif hf_config.get("rope_theta", 10000.0) != config.rope_theta:
        hf_config["rope_theta"] = config.rope_theta

    cur_scaling = hf_config.get("rope_scaling")
    if not has_llama3 and not is_unscaled:
        if isinstance(cur_scaling, dict):
            if "rope_theta" in cur_scaling and cur_scaling["rope_theta"] != config.rope_theta:
                hf_config["rope_scaling"] = {**cur_scaling, "rope_theta": config.rope_theta}
            if has_rope_params and hf_config.get("rope_theta", 10000.0) != config.rope_theta:
                hf_config["rope_theta"] = config.rope_theta
        return
    if has_llama3:
        expected_scaling = {
            "rope_type": "llama3",
            "factor": rs.scaling_factor,
            "high_freq_factor": rs.high_freq_factor,
            "low_freq_factor": rs.low_freq_factor,
            "original_max_position_embeddings": rs.original_context_length,
        }
        cur_is_matching = (
            isinstance(cur_scaling, dict)
            and set(cur_scaling).issubset(
                {
                    "rope_type",
                    "type",
                    "factor",
                    "high_freq_factor",
                    "low_freq_factor",
                    "original_max_position_embeddings",
                }
            )
            and cur_scaling.get("rope_type", "llama3") == "llama3"
            and cur_scaling.get("type", "llama3") == "llama3"
            and ("rope_type" in cur_scaling or "type" in cur_scaling)
            and cur_scaling.get("factor") == rs.scaling_factor
            and cur_scaling.get("high_freq_factor") == rs.high_freq_factor
            and cur_scaling.get("low_freq_factor") == rs.low_freq_factor
            and cur_scaling.get("original_max_position_embeddings") == rs.original_context_length
        )
        if not cur_is_matching:
            hf_config["rope_scaling"] = expected_scaling
        if has_rope_params and hf_config.get("rope_theta", 10000.0) != config.rope_theta:
            hf_config["rope_theta"] = config.rope_theta
    elif isinstance(cur_scaling, dict):
        # Clear any dict rope_scaling when unscaled unless it is a clean default dict with no rope_parameters
        # sibling (transformers v5 prefers a dict rope_scaling over rope_parameters) and no stale/null rope_theta.
        if (
            cur_scaling.get("rope_type", "default") != "default"
            or cur_scaling.get("type", "default") != "default"
            or not set(cur_scaling).issubset({"rope_type", "type", "rope_theta"})
            or has_rope_params
            or ("rope_theta" in cur_scaling and cur_scaling["rope_theta"] != config.rope_theta)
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


def check_spec_kind(model: Any | None, spec: HfSpecLike | None) -> None:
    """Fail fast on invalid *spec* or a model class lacking ``hf_spec`` before touching device state."""
    if spec is None:
        if model is None:
            raise TypeError("spec is required when no live model is provided")
        _check_model_cls_has_hf_spec(type(model))
        if not hasattr(model, "config"):
            raise TypeError(f"{type(model).__name__} has no .config attribute; pass spec explicitly")
        return
    if isinstance(spec, HfSpec):
        return
    if _is_model_config_pair(spec):
        _check_model_cls_has_hf_spec(spec[0])
        return
    if isinstance(spec, type):
        _reject_class_spec(spec)
    if callable(spec):
        return
    raise TypeError(f"{_SPEC_KIND_ERROR}{type(spec).__name__}")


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
    if spec is None:
        if model is None:
            raise TypeError("spec is required when no live model is provided")
        model_cls = type(model)
        spec_fn = _check_model_cls_has_hf_spec(model_cls)
        if not hasattr(model, "config"):
            raise TypeError(f"{model_cls.__name__} has no .config attribute; pass spec explicitly")
        result = spec_fn(model.config, parameter_names)
        if not isinstance(result, HfSpec):
            raise TypeError(f"{model_cls.__name__}.hf_spec() must return an HfSpec, got {type(result).__name__}")
        return result
    if isinstance(spec, HfSpec):
        return spec
    if _is_model_config_pair(spec):
        model_cls, config = spec
        spec_fn = _check_model_cls_has_hf_spec(model_cls)
        result = spec_fn(config, parameter_names)
        if not isinstance(result, HfSpec):
            raise TypeError(f"{model_cls.__name__}.hf_spec() must return an HfSpec, got {type(result).__name__}")
        return result
    if isinstance(spec, type):
        _reject_class_spec(spec)
    if callable(spec):
        result = spec(parameter_names)
        if not isinstance(result, HfSpec):
            raise TypeError(f"spec callable must return an HfSpec, got {type(result).__name__}")
        return result
    raise TypeError(f"{_SPEC_KIND_ERROR}{type(spec).__name__}")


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
    """Refuse a fused TTML parameter whose row/column order in DCP disagrees with the HF tensors *rule* cuts it into.

    Applies to ``1 TTML <-> N target`` rules with ``combine`` in ``("concat_rows", "concat_cols")``: DCP puts a fused
    parameter back in canonical order using the layer's ``fused_segments``, and *rule* cuts those canonical segments
    into HF tensors. If the two disagree on segment sizes, rows would be cut in the wrong places silently; comparing
    the DCP ``transform`` against :func:`~ttml.distributed_checkpointing.fused_segments` catches any mismatch up front.
    """
    if not isinstance(rule, WeightRule):
        raise TypeError(f"rule must be a WeightRule, got {type(rule).__name__}")
    if not isinstance(transform, (dcp.Identity, dcp.Pad, dcp.Segments)):
        raise TypeError(f"transform must be a DCP Transform, got {type(transform).__name__}")
    if isinstance(tp_split, (str, bytes, bytearray, memoryview, Mapping)) or not isinstance(tp_split, Sequence):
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


def resolve_tied_name(
    root: str,
    names: Iterable[str] | None,
    candidates: Sequence[str] = ("fc/weight", "tok_emb/weight"),
) -> str:
    """Return the first ``f"{root}/{suffix}"`` present in *names*, defaulting to ``candidates[0]``."""
    if not isinstance(root, str) or not root.strip("/") or root.endswith("/"):
        raise ValueError("root must be a non-empty string without a trailing '/'")
    validated = validate_str_collection(candidates, source="candidates", item_desc="candidate suffixes")
    if not validated:
        raise ValueError("candidates must be non-empty")
    for suffix in validated:
        if not suffix.strip("/") or suffix.startswith("/") or suffix.endswith("/"):
            raise ValueError(f"candidates elements must not start or end with '/', got {suffix!r}")
    if names is not None:
        name_set = set(validate_str_collection(names, source="names"))
        for suffix in validated:
            cand = f"{root}/{suffix}"
            if cand in name_set:
                return cand
    return f"{root}/{validated[0]}"


def check_parameter_coverage(
    parameter_names: Iterable[str],
    rules: Sequence[WeightRule],
    *,
    model_name: str,
) -> None:
    """Refuse a load when *rules* leaves any model parameter (``role == 'param'``) uncovered.

    Unknown rule targets (including mapped ``role == 'buffer'`` entries) are checked separately against the full
    parameter + buffer alias table by :func:`~ttml.formats.hf.load`.
    """
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError(f"model_name must be a non-empty str, got {model_name!r}")
    names = set(validate_str_collection(parameter_names, source="parameter_names"))
    validated_rules = validate_rules(rules, source="rules")
    targets = {ref.name for rule in validated_rules for ref in rule.ttml.tensors}
    if uncovered := sorted(names - targets):
        detail = "".join(f"\n  {'no rule feeds':<20}{name}" for name in uncovered)
        raise RuntimeError(
            f"the loader and this {model_name} disagree about its parameters:{detail}\n"
            f"Update {model_name}.hf_spec() (or pass a matching config) to match the model."
        )

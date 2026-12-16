# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Read HuggingFace safetensors checkpoints into a TTML model through its declarative :class:`HfSpec`.

Uses only ``ttml.distributed_checkpointing``'s public canonical API (:func:`dcp.model_parameter_aliases` and
:func:`dcp.assign_canonical_stream`) for FSDP resharding, sharded placement, partial-load advice, and multi-rank
coordination.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import operator
import os
import types
import zlib
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

import ttml.distributed_checkpointing as dcp
from ttml.formats import (
    CustomTransform,
    PathLike,
    TensorTransform,
    WeightRule,
    apply_to_ttml,
    check_canonical_shape,
)

from ._spec import (
    HF_FLOAT_DTYPES,
    HfLoadPlan,
    HfSpecLike,
    check_fused_layout,
    check_spec_kind,
    normalize_rules_to_primaries,
    resolve_spec,
    validate_aliases,
    validate_str_collection,
)

SliceKey = slice | int | tuple[slice | int, ...]

_TIED_CHECK_CHUNK_ROWS = 4096
_DEFAULT_ALLOWED_DTYPES = tuple(HF_FLOAT_DTYPES)
_STORED_FLOAT_DTYPES = frozenset({"BF16", "F32"})
_UINT_BY_ITEMSIZE = {2: np.uint16, 4: np.uint32}
_LOAD_WORDING = dcp.AssignWording(
    op="hf.load",
    item_noun="parameters",
    past_verb="loaded",
    partly="the model is partly loaded",
    retry="load again or discard it",
    verb="loading",
)


def _check_stored_dtype(name: str, dtype: str, allowed: Collection[str] = _DEFAULT_ALLOWED_DTYPES) -> None:
    if dtype not in allowed:
        raise RuntimeError(f"{name}: stored as {dtype}; only {', '.join(allowed)} checkpoints load")


class HfCheckpoint:
    """The tensors in a directory of ``.safetensors`` files, by name. Each tensor is read only when asked for.

    *canonical_name* maps a file's tensor name to the name a spec uses (GPT-2's ``transformer.`` prefix, which
    ``save_pretrained`` adds and hub files lack, say); two tensors that map to one name are refused.
    *allowed_dtypes* defaults to ``("F32", "BF16", "F16")`` so quantized checkpoints are refused before reading; pass
    ``None`` to allow reading any safetensors dtype."""

    def __init__(
        self,
        directory: PathLike,
        canonical_name: Callable[[str], str] | None = None,
        *,
        allowed_dtypes: Collection[str] | None = _DEFAULT_ALLOWED_DTYPES,
    ) -> None:
        from safetensors import safe_open

        if canonical_name is not None and not callable(canonical_name):
            raise TypeError(f"canonical_name must be callable or None, got {type(canonical_name).__name__}")
        if allowed_dtypes is None:
            self._allowed_dtypes: tuple[str, ...] | None = None
        else:
            validated_dtypes = validate_str_collection(allowed_dtypes, source="allowed_dtypes", item_desc="dtype names")
            if not validated_dtypes:
                raise ValueError("allowed_dtypes must be non-empty or None")
            self._allowed_dtypes = validated_dtypes
        dir_path = Path(directory)
        if not dir_path.exists():
            raise FileNotFoundError(f"Checkpoint directory does not exist: {dir_path}")
        if not dir_path.is_dir():
            raise NotADirectoryError(f"Checkpoint path is not a directory: {dir_path}")
        # Keep the logical path (matching dcp.load) so per-host symlinks to local caches agree across ranks.
        self._directory: str = os.path.abspath(os.fspath(dir_path))
        files: list[Path] = []
        for path in sorted(dir_path.glob("*.safetensors")):
            if path.is_dir():
                continue
            if path.is_symlink() and not path.exists():
                raise FileNotFoundError(f"Broken safetensors symlink: {path}")
            if path.is_file():
                files.append(path)
        if not files:
            raise FileNotFoundError(f"No .safetensors files found in {dir_path}")
        self._files = ExitStack()
        self._where: dict[str, tuple[Any, str]] = {}
        try:
            for path in files:
                file = self._files.enter_context(safe_open(str(path), framework="np"))
                for raw in file.keys():
                    name = canonical_name(raw) if canonical_name is not None else raw
                    if not isinstance(name, str):
                        raise TypeError(
                            f"canonical_name({raw!r}) must return a non-empty str, got {type(name).__name__}"
                        )
                    if not name:
                        raise ValueError(f"canonical_name({raw!r}) must return a non-empty str, got ''")
                    if name in self._where:
                        raise RuntimeError(f"{raw}: collides with another tensor already read as {name}")
                    self._where[name] = (file, raw)
        except BaseException:
            self._files.close()
            raise
        self.names: frozenset[str] = frozenset(self._where)

    def close(self) -> None:
        """Close all open safetensors file handles."""
        self._files.close()

    def __enter__(self) -> HfCheckpoint:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __contains__(self, name: object) -> bool:
        return name in self._where

    def _checked_header(self, name: str) -> tuple[Any, str, Any]:
        file, raw = self._where[name]
        header = file.get_slice(raw)
        if self._allowed_dtypes is not None:
            _check_stored_dtype(raw, str(header.get_dtype()), self._allowed_dtypes)
        return file, raw, header

    def dtype(self, name: str) -> str:
        """The stored safetensors dtype name of *name* (e.g. ``"BF16"``, ``"F32"``, ``"F8_E4M3"``)."""
        file, raw = self._where[name]
        return str(file.get_slice(raw).get_dtype())

    def _manifest(self) -> list[tuple[str, str, str, tuple[int, ...]]]:
        """Deterministic ``(name, raw, dtype, shape)`` summary of every tensor header for multi-rank agreement."""
        entries: list[tuple[str, str, str, tuple[int, ...]]] = []
        for name in sorted(self._where):
            file, raw = self._where[name]
            header = file.get_slice(raw)
            entries.append((name, raw, str(header.get_dtype()), tuple(int(d) for d in header.get_shape())))
        return entries

    def shape(self, name: str) -> tuple[int, ...]:
        """The shape of *name*, from the file header. Raises if its dtype is not in *allowed_dtypes*."""
        _, _, header = self._checked_header(name)
        return tuple(header.get_shape())

    def slice(self, name: str, key: SliceKey) -> np.ndarray:
        """Read a slice of *name* (e.g. ``slice(0, n)``) without materializing the full tensor."""
        _, _, header = self._checked_header(name)
        return np.asarray(header[key])

    def __getitem__(self, name: str) -> np.ndarray:
        file, raw, _ = self._checked_header(name)
        return np.asarray(file.get_tensor(raw))


@dataclass(frozen=True)
class LoadResult:
    """Summary returned by :func:`load`.

    * ``loaded``: primary model parameter and mapped buffer names assigned from the checkpoint.
    * ``left_at_init``: primary model parameters (``role == "param"``) not mapped by the spec (kept at their existing
      values); unmapped internal buffers are omitted.
    * ``unused``: checkpoint tensor names not consumed by any rule (excluding ``ignored_key_suffixes``).
    """

    loaded: tuple[str, ...]
    left_at_init: tuple[str, ...]
    unused: tuple[str, ...]

    def __str__(self) -> str:
        lines = [f"Loaded {len(self.loaded)} parameters."]
        if self.left_at_init:
            lines.append(
                f"Left at their initial values: {len(self.left_at_init)} parameters the spec does not map "
                "(kept as they were):"
            )
            lines += [f"  - {name}" for name in self.left_at_init]
        if self.unused:
            lines.append(f"Note: {len(self.unused)} checkpoint tensors were not used:")
            lines += [f"  - {name}" for name in self.unused]
        return "\n".join(lines)


def _arrays_equal(a: np.ndarray, b: np.ndarray) -> bool:
    if (
        a.dtype == b.dtype
        and a.shape == b.shape
        and a.flags.c_contiguous
        and b.flags.c_contiguous
        and (uint := _UINT_BY_ITEMSIZE.get(a.dtype.itemsize)) is not None
        and np.array_equal(a.view(uint), b.view(uint))
    ):
        return True
    try:
        return bool(np.array_equal(a, b, equal_nan=True))
    except TypeError:
        return bool(np.array_equal(a.astype(np.float32), b.astype(np.float32), equal_nan=True))


def _check_tied_embeddings(
    checkpoint: HfCheckpoint,
    rules: Sequence[WeightRule],
    tied_embeddings: tuple[str, str],
    *,
    source: Callable[[str], str | None] | None = None,
) -> None:
    """Refuse an untied checkpoint whose ``lm_head`` differs from the embedding when loading into a tied model."""
    embed_key, head_key = tied_embeddings
    resolve = source if source is not None else (lambda name: name if name in checkpoint.names else None)
    mapped_sources = {
        resolved for rule in rules for ref in rule.target.tensors if (resolved := resolve(ref.name)) is not None
    }
    embed_src = resolve(embed_key)
    head_src = resolve(head_key)
    if head_src is None or head_src in mapped_sources or embed_src is None or embed_src not in mapped_sources:
        return
    for src in (head_src, embed_src):
        _check_stored_dtype(src, checkpoint.dtype(src), _DEFAULT_ALLOWED_DTYPES)
    head_shape = checkpoint.shape(head_src)
    embed_shape = checkpoint.shape(embed_src)
    mismatch = head_shape != embed_shape
    if not mismatch:
        if head_shape and head_shape[0] > _TIED_CHECK_CHUNK_ROWS:
            for start in range(0, head_shape[0], _TIED_CHECK_CHUNK_ROWS):
                chunk = slice(start, min(start + _TIED_CHECK_CHUNK_ROWS, head_shape[0]))
                if not _arrays_equal(checkpoint.slice(head_src, chunk), checkpoint.slice(embed_src, chunk)):
                    mismatch = True
                    break
        elif not _arrays_equal(checkpoint[head_src], checkpoint[embed_src]):
            mismatch = True
    if mismatch:
        raise RuntimeError(
            f"the checkpoint ships a {head_src} that differs from {embed_src}, which a "
            "weight-tied model has no parameter for; disable weight tying (e.g. weight_tying=Disabled) to load it."
        )


def _check_missing_sources(
    rules: Sequence[WeightRule],
    source: Callable[[str], str | None],
    *,
    tied_embeddings: tuple[str, str] | None = None,
) -> dict[str, str]:
    """Raise an informative error if any HF tensor required by *rules* is absent from *source*, else return the
    resolved ``{hf_name: checkpoint_key}`` map."""
    resolved: dict[str, str] = {}
    missing: dict[str, list[str]] = {}
    for rule in rules:
        rule_missing: list[str] = []
        for ref in rule.target.tensors:
            src = source(ref.name)
            if src is None:
                rule_missing.append(ref.name)
            else:
                resolved[ref.name] = src
        if rule_missing:
            label = ", ".join(ref.name for ref in rule.ttml.tensors)
            missing[label] = rule_missing
    if missing:
        detail = "".join(
            f"\n  {param}: the checkpoint has no {', '.join(sources)}" for param, sources in missing.items()
        )
        hint = ""
        if tied_embeddings is not None:
            embed_key, head_key = tied_embeddings
            if (embed_src := source(embed_key)) is not None and all(
                sources == [head_key] for sources in missing.values()
            ):
                hint = (
                    f"\nA tied checkpoint ships no {head_key}; enable weight tying (e.g. weight_tying=Enabled) "
                    f"or pass aliases={{{head_key!r}: {embed_src!r}}} to hf.load()."
                )
        raise RuntimeError(f"the checkpoint lacks tensors the model needs:{detail}{hint}")
    return resolved


def _sig_sort_key(item: Any) -> str:
    return json.dumps(item, sort_keys=True, separators=(",", ":"))


def _dataclass_sig(value: Any, _seen: frozenset[int]) -> Any:
    obj_id = id(value)
    if obj_id in _seen:
        return ("cycle", type(value).__qualname__)
    next_seen = _seen | {obj_id}
    return (
        "dataclass",
        type(value).__module__,
        type(value).__qualname__,
        [(f.name, _arg_sig(getattr(value, f.name), next_seen)) for f in dataclasses.fields(value)],
    )


def _arg_sig(value: Any, _seen: frozenset[int] = frozenset()) -> Any:
    if isinstance(value, np.ndarray):
        crc = (
            0
            if (value.size == 0 or value.dtype.hasobject)
            else zlib.crc32(np.ascontiguousarray(value).reshape(-1).view(np.uint8))
        )
        return ("ndarray", list(value.shape), str(value.dtype), crc)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _dataclass_sig(value, _seen)
    if isinstance(value, types.SimpleNamespace):
        obj_id = id(value)
        if obj_id in _seen:
            return ("cycle", "SimpleNamespace")
        next_seen = _seen | {obj_id}
        return (
            "SimpleNamespace",
            sorted((k, _arg_sig(v, next_seen)) for k, v in vars(value).items()),
        )
    if callable(value):
        return _callable_sig(value, _seen)
    if isinstance(value, (list, tuple, set, frozenset, Mapping)):
        obj_id = id(value)
        if obj_id in _seen:
            return ("cycle", type(value).__name__)
        next_seen = _seen | {obj_id}
        if isinstance(value, (list, tuple)):
            return (type(value).__name__, [_arg_sig(v, next_seen) for v in value])
        if isinstance(value, (set, frozenset)):
            return (type(value).__name__, sorted((_arg_sig(v, next_seen) for v in value), key=_sig_sort_key))
        return (
            "mapping",
            sorted(((_arg_sig(k, next_seen), _arg_sig(v, next_seen)) for k, v in value.items()), key=_sig_sort_key),
        )
    if type(value).__repr__ is object.__repr__:
        return ("object", type(value).__module__, type(value).__qualname__)
    return repr(value)


def _callable_sig(fn: Any, _seen: frozenset[int] = frozenset()) -> Any:
    """Process-stable identifier for a callable (avoids ASLR memory addresses from default ``repr``)."""
    if fn is None:
        return None
    if isinstance(fn, functools.partial):
        obj_id = id(fn)
        if obj_id in _seen:
            return ("cycle", "partial")
        next_seen = _seen | {obj_id}
        return (
            "partial",
            _callable_sig(fn.func, next_seen),
            [_arg_sig(a, next_seen) for a in fn.args],
            sorted((k, _arg_sig(v, next_seen)) for k, v in (fn.keywords or {}).items()),
        )
    if dataclasses.is_dataclass(fn) and not isinstance(fn, type):
        return _dataclass_sig(fn, _seen)
    if isinstance(fn, types.MethodType):
        if id(fn.__self__) in _seen:
            return ("cycle", "method")
        return (
            "method",
            getattr(fn.__func__, "__module__", None),
            getattr(fn.__func__, "__qualname__", None) or getattr(fn.__func__, "__name__", None),
            _arg_sig(fn.__self__, _seen),
        )
    if isinstance(fn, (operator.itemgetter, operator.attrgetter, operator.methodcaller)):
        obj_id = id(fn)
        if obj_id in _seen:
            return ("cycle", type(fn).__qualname__)
        return ("operator", type(fn).__qualname__, _arg_sig(fn.__reduce__(), _seen | {obj_id}))
    return (
        getattr(fn, "__module__", None),
        getattr(fn, "__qualname__", None) or getattr(fn, "__name__", None),
        type(fn).__qualname__,
    )


def _transform_sig(tr: TensorTransform) -> Any:
    if isinstance(tr, CustomTransform):
        return (
            type(tr).__qualname__,
            _callable_sig(tr.to_ttml),
            _callable_sig(tr.to_target),
            _callable_sig(tr.shape_to_ttml),
            _callable_sig(tr.shape_to_target),
        )
    return _arg_sig(tr)


def _rule_agreement_sig(rule: WeightRule) -> tuple[Any, ...]:
    return (
        rule.ttml.combine,
        [(r.name, r.shape, [_transform_sig(tr) for tr in r.transforms]) for r in rule.ttml.tensors],
        rule.target.combine,
        [(r.name, r.shape, [_transform_sig(tr) for tr in r.transforms]) for r in rule.target.tensors],
    )


def load(
    model: Any,
    directory: PathLike | HfCheckpoint,
    *,
    spec: HfSpecLike | None = None,
    canonical_name: Callable[[str], str] | None = None,
    aliases: Mapping[str, str] | None = None,
    allow_row_padding: Collection[str] | None = None,
    slice_rows: Collection[str] | None = None,
    ranks: Sequence[int] | None = None,
) -> LoadResult:
    """Load the HuggingFace checkpoint in *directory* into *model* using ``type(model).hf_spec(model.config, ...)``.

    Fail-closed: raises ``TypeError`` before touching device state if the model class does not define ``hf_spec`` (and
    *spec* was not provided). *directory* may be a path or an already-open :class:`HfCheckpoint` (a pre-opened
    checkpoint keeps its own name normalization, so *canonical_name* cannot be passed alongside it). Each
    :class:`WeightRule` transforms its HF tensor(s) into canonical TTML array(s) (:func:`apply_to_ttml`) and streams
    them into *model* through :func:`dcp.assign_canonical_stream`.

    Optional overrides:
    * *spec*: override ``type(model).hf_spec`` with an :class:`HfSpec`, ``(ModelClass, config)`` pair, or callable.
    * *canonical_name*: override ``spec.canonical_name`` when opening a path *directory*.
    * *aliases*: fallback ``{expected_hf_name: checkpoint_key}`` entries merged over ``spec.aliases`` and
      ``HfLoadPlan.aliases`` (caller wins per key).
    * *allow_row_padding*: parameter names permitted to zero-pad trailing rows up to their canonical shape. When
      ``None`` (default), inherits ``HfLoadPlan.allow_row_padding``; pass an explicit iterable (including ``()``) to
      override the plan.
    * *slice_rows*: 1-to-1 untransformed 2-D parameter names whose checkpoint tensor may have more rows than the spec
      and should be sliced to ``spec_tensor.shape[0]`` rows on read. When ``None`` (default), inherits
      ``HfLoadPlan.slice_rows``; pass an explicit iterable (including ``()``) to override the plan.
    * *ranks*: optional rank subset under ``tt-run`` (e.g. ``ranks=[0]`` when only rank 0 owns the model).

    Collective under ``tt-run``: every rank in the context must call ``load`` unless *ranks* scopes the call. When
    running with more than one rank, ranks agree on checkpoint metadata and options before FSDP resharding and on a
    CRC32 of the streamed tensor contents after placement, and non-``CheckpointError`` errors (``TypeError``,
    ``ValueError``, ``FileNotFoundError``, ``NotADirectoryError``, ``RuntimeError``, ``OSError``) are wrapped in
    :class:`dcp.CheckpointError` on every rank (with the original error as ``__cause__`` on failing ranks).

    Argument/spec validation, checkpoint presence, float dtypes, checkpoint shapes, and tied-embedding checks all run
    before any FSDP reshard. Model-side checks (stored float dtypes, fusion layouts, and canonical shapes) run after
    FSDP resharding and before clearing ``_cached_shards`` or writing any parameter.
    """
    state: dict[str, Any] = {}

    def prepare(stack: ExitStack) -> dcp.CanonicalAssignPlan:
        check_spec_kind(model, spec)
        if isinstance(directory, HfCheckpoint) and canonical_name is not None:
            raise ValueError("canonical_name cannot be passed when directory is already an HfCheckpoint")
        if canonical_name is not None and not callable(canonical_name):
            raise TypeError(f"canonical_name must be callable or None, got {type(canonical_name).__name__}")
        caller_aliases = validate_aliases(aliases, source="aliases") if aliases is not None else {}
        caller_pad_allowed = (
            validate_str_collection(allow_row_padding, source="allow_row_padding")
            if allow_row_padding is not None
            else None
        )
        caller_slice_rows = validate_str_collection(slice_rows, source="slice_rows") if slice_rows is not None else None

        param_names, pre_by_name = dcp.model_parameter_aliases(model, include_buffers=True)
        resolved = resolve_spec(spec, param_names, model=model)
        resolved_canon = canonical_name if canonical_name is not None else resolved.canonical_name

        ckpt = (
            directory
            if isinstance(directory, HfCheckpoint)
            else stack.enter_context(HfCheckpoint(directory, resolved_canon))
        )

        plan_aliases: Mapping[str, str] = {}
        plan_pad: tuple[str, ...] = ()
        plan_slices: tuple[str, ...] = ()
        active_rules = resolved.rules

        if resolved.prepare_load is not None:
            normalized_rules = normalize_rules_to_primaries(resolved.rules, pre_by_name, require_known=False)
            normalized_spec = replace(resolved, rules=normalized_rules)
            active_rules = normalized_rules
            load_plan = resolved.prepare_load(ckpt, frozenset(param_names), normalized_spec)
            if load_plan is not None:
                if not isinstance(load_plan, HfLoadPlan):
                    raise TypeError(f"prepare_load must return an HfLoadPlan or None, got {type(load_plan).__name__}")
                if load_plan.rules is not None:
                    active_rules = load_plan.rules
                plan_aliases = load_plan.aliases
                plan_pad = tuple(load_plan.allow_row_padding)
                plan_slices = tuple(load_plan.slice_rows)

        merged_aliases: dict[str, str] = {**resolved.aliases, **plan_aliases, **caller_aliases}
        effective_pad = plan_pad if caller_pad_allowed is None else caller_pad_allowed
        effective_slices = plan_slices if caller_slice_rows is None else caller_slice_rows
        pad_allowed: tuple[str, ...] = tuple(sorted({pre_by_name.get(name, name) for name in effective_pad}))
        pad_allowed_set = frozenset(pad_allowed)
        slice_names: tuple[str, ...] = tuple(sorted({pre_by_name.get(name, name) for name in effective_slices}))

        active_rules = normalize_rules_to_primaries(
            active_rules,
            pre_by_name,
            require_known=True,
            missing_msg="the spec maps parameters the model does not have:",
        )
        ttml_to_rule = {ref.name: (rule, ref) for rule in active_rules for ref in rule.ttml.tensors}

        row_slices: dict[str, int] = {}
        for name in slice_names:
            if name not in ttml_to_rule:
                raise ValueError(f"{name}: slice_rows names a parameter not in spec")
            rule, ref = ttml_to_rule[name]
            target_ref = rule.target.tensors[0]
            if (
                rule.ttml.combine != "single"
                or rule.target.combine != "single"
                or len(rule.ttml.tensors) != 1
                or len(rule.target.tensors) != 1
                or len(ref.shape) != 2
                or len(target_ref.shape) != 2
                or target_ref.transforms
                or ref.transforms
            ):
                raise ValueError(f"{name}: slice_rows supports only a 1-to-1 untransformed 2-D HF tensor")
            row_slices[name] = target_ref.shape[0]

        for name in pad_allowed:
            if name not in ttml_to_rule:
                raise ValueError(f"{name}: allow_row_padding names a parameter not in spec")
            _, ref = ttml_to_rule[name]
            if len(ref.shape) != 2:
                raise ValueError(f"{name}: allow_row_padding supports only 2-D parameters")

        def source(name: str) -> str | None:
            if name in ckpt.names:
                return name
            alias = merged_aliases.get(name)
            return alias if alias in ckpt.names else None

        resolved_sources = _check_missing_sources(active_rules, source, tied_embeddings=resolved.tied_embeddings)

        # Map target tensor name -> spec rows when its 1-to-1 TTML parameter requests row slicing.
        target_slices = {ttml_to_rule[name][0].target.tensors[0].name: n_rows for name, n_rows in row_slices.items()}

        for rule in active_rules:
            for ref in rule.target.tensors:
                src = resolved_sources[ref.name]
                _check_stored_dtype(src, ckpt.dtype(src), _DEFAULT_ALLOWED_DTYPES)
                shape = ckpt.shape(src)
                if ref.name in target_slices:
                    n_rows = target_slices[ref.name]
                    if len(shape) != 2 or shape[0] < n_rows or shape[1] != ref.shape[1]:
                        raise RuntimeError(
                            f"{src}: has shape {list(shape)}; "
                            f"the model's config implies [>= {n_rows}, {ref.shape[1]}]"
                        )
                elif shape != ref.shape:
                    raise RuntimeError(f"{src}: has shape {list(shape)}; the model's config implies {list(ref.shape)}")

        if resolved.tied_embeddings is not None:
            _check_tied_embeddings(ckpt, active_rules, resolved.tied_embeddings, source=source)

        agreement_state = (
            ckpt._directory,
            ckpt._manifest(),
            [_rule_agreement_sig(rule) for rule in active_rules],
            sorted(merged_aliases.items()),
            list(pad_allowed),
            list(slice_names),
        )
        agreement_shown = (
            ckpt._directory,
            len(ckpt.names),
            len(active_rules),
            sorted(merged_aliases.items()),
            list(pad_allowed),
            list(slice_names),
        )

        state["param_names"] = param_names
        state["ckpt_names"] = ckpt.names
        state["ignored_suffixes"] = resolved.ignored_key_suffixes
        state["used"] = frozenset(resolved_sources.values())

        def validate_model(infos: Mapping[str, dcp.TensorInfo]) -> None:
            for rule in active_rules:
                if len(rule.ttml.tensors) == 1:
                    info = infos[rule.ttml.tensors[0].name]
                    check_fused_layout(rule, info.transform, info.tp_split)
                for ref in rule.ttml.tensors:
                    info = infos[ref.name]
                    if info.dtype not in _STORED_FLOAT_DTYPES:
                        supported = ", ".join(sorted(_STORED_FLOAT_DTYPES))
                        raise ValueError(f"{ref.name}: hf.load supports {supported} parameters, not {info.dtype}")
                    check_canonical_shape(
                        ref.name, ref.shape, info.canonical_shape, allow_row_padding=ref.name in pad_allowed_set
                    )

        def stream() -> Iterator[tuple[str, np.ndarray]]:
            for rule in active_rules:
                values: dict[str, np.ndarray] = {}
                for ref in rule.target.tensors:
                    src = resolved_sources[ref.name]
                    if ref.name in target_slices:
                        values[ref.name] = ckpt.slice(src, slice(0, target_slices[ref.name]))
                    else:
                        values[ref.name] = ckpt[src]
                ttml_arrays = apply_to_ttml(values, rule)
                del values
                # Pop each entry before yielding so this generator frame does not pin arrays during placement.
                for ttml_name in list(ttml_arrays):
                    yield ttml_name, ttml_arrays.pop(ttml_name)
                del ttml_arrays

        target_names = tuple(ref.name for rule in active_rules for ref in rule.ttml.tensors)
        return dcp.CanonicalAssignPlan(
            target_names=target_names,
            stream=stream,
            validate_model=validate_model,
            allow_row_padding=pad_allowed,
            agreement=dcp.RankAgreement("the HF checkpoint and load options", agreement_state, agreement_shown),
        )

    loaded = dcp.assign_canonical_stream(
        model,
        prepare,
        roles=("param", "buffer"),
        wording=_LOAD_WORDING,
        ranks=ranks,
    )
    ignored = state["ignored_suffixes"]
    unused = tuple(
        sorted(name for name in state["ckpt_names"] - state["used"] if not ignored or not name.endswith(ignored))
    )
    return LoadResult(
        loaded=loaded,
        left_at_init=tuple(sorted(set(state["param_names"]) - set(loaded))),
        unused=unused,
    )

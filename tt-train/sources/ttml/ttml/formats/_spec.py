# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Format-agnostic declarative weight conversion primitives and NumPy rule executor.

Models declare how canonical TTML parameters map to external-format tensors as a sequence of symmetric
:class:`WeightRule` entries. Each rule links one or more canonical TTML :class:`TensorRef` entries to one or more
target-format :class:`TensorRef` entries through a :class:`GroupLayout` (``"single"``, ``"concat_rows"``, ``"concat_cols"``,
or ``"stack_dim0"``) and declarative, invertible :class:`TensorTransform` descriptors (:class:`Transpose`,
:class:`RopePermute`, :class:`AddOffset`, or :class:`CustomTransform`).

Because rules and transforms are pure data, the same model spec drives bidirectional host NumPy conversions
(:func:`apply_to_ttml` / :func:`apply_to_target`) as well as future on-device ``ttnn`` executors that inspect or
selectively skip transforms (e.g. skipping :class:`RopePermute` when targeting ``tt-transformers`` with
``hf_rope=False``).
"""

from __future__ import annotations

import math
import operator
import os
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import ml_dtypes
import numpy as np

from ttml.common.utils import permute_proj_rows, unpermute_proj_rows

PathLike = str | os.PathLike[str]
CombineKind = Literal["single", "concat_rows", "concat_cols", "stack_dim0"]
_COMBINE_KINDS: frozenset[str] = frozenset({"single", "concat_rows", "concat_cols", "stack_dim0"})
_BF16 = np.dtype(ml_dtypes.bfloat16)
_FLOAT_DTYPES = frozenset({np.dtype(np.float32), _BF16, np.dtype(np.float16)})


def validate_positive_int(value: Any, *, what: str) -> int:
    """Validate that *value* is a positive integer (rejecting ``bool``, ``np.bool_``, and ``float``)."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{what} must be int, not bool")
    try:
        num = operator.index(value)
    except TypeError:
        raise TypeError(f"{what} must be int, got {type(value).__name__}") from None
    if num <= 0:
        raise ValueError(f"{what} must be positive, got {num}")
    return num


def validate_str_iterable(values: Any, *, source: str, item_desc: str = "strings") -> tuple[str, ...]:
    """Validate *values* as an iterable of non-empty ``str`` items (rejecting bare ``str``/``bytes``)."""
    if isinstance(values, (str, bytes, bytearray)):
        raise TypeError(f"{source} must be an iterable of {item_desc}, not {type(values).__name__}")
    if not isinstance(values, Iterable):
        raise TypeError(f"{source} must be an iterable of {item_desc}, got {type(values).__name__}")
    result: list[str] = []
    for item in values:
        if not isinstance(item, str):
            raise TypeError(f"{source} elements must be str, got {type(item).__name__}")
        if not item:
            raise ValueError(f"{source} elements must be non-empty strings")
        result.append(item)
    return tuple(result)


def resolve_root(
    parameter_names: Iterable[str] | None,
    root: str | None,
    *,
    anchor: str,
    default: str,
) -> tuple[str, set[str] | None]:
    """Validate *parameter_names* and resolve a model's module-root prefix.

    When *root* is omitted, infers the prefix from *parameter_names* via *anchor* (supporting nested wrapper prefixes),
    falling back to the first ``"/"``-separated component, or *default* when *parameter_names* has none. When *root* is
    given explicitly, validates it as a non-empty ``str`` and returns it directly.
    """
    if not isinstance(anchor, str):
        raise TypeError(f"anchor must be str, got {type(anchor).__name__}")
    stripped_anchor = anchor.lstrip("/")
    if not stripped_anchor:
        raise ValueError("anchor must be a non-empty string")
    if not isinstance(default, str):
        raise TypeError(f"default must be str, got {type(default).__name__}")
    if not default.strip("/") or default.endswith("/"):
        raise ValueError("default must be a non-empty string without a trailing '/'")
    names: set[str] | None = (
        set(validate_str_iterable(parameter_names, source="parameter_names", item_desc="parameter names"))
        if parameter_names is not None
        else None
    )
    if root is None:
        suffix = f"/{stripped_anchor}"
        if (
            names
            and (
                found := next(
                    (n for n in sorted(names) if n.endswith(suffix) and n.removesuffix(suffix).strip("/")),
                    None,
                )
            )
            is not None
        ):
            resolved_root = found.removesuffix(suffix).rstrip("/")
        elif names and (prefixes := [p for n in names if "/" in n and (p := n.split("/", 1)[0])]):
            resolved_root = min(prefixes)
        else:
            resolved_root = default
    else:
        if not isinstance(root, str):
            raise TypeError(f"root must be str or None, got {type(root).__name__}")
        if not root.strip("/") or root.endswith("/"):
            raise ValueError("root must be a non-empty string without a trailing '/'")
        resolved_root = root
    return resolved_root, names


# ---------------------------------------------------------------------------
# Declarative, invertible tensor transforms
# ---------------------------------------------------------------------------


class TensorTransform:
    """Base class for declarative, invertible single-tensor transforms between target and TTML conventions.

    ``forward`` maps from external-target convention into TTML convention; ``inverse`` maps back.
    """

    def forward_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        raise NotImplementedError

    def inverse_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        raise NotImplementedError

    def forward_np(self, array: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def inverse_np(self, array: np.ndarray) -> np.ndarray:
        raise NotImplementedError


@dataclass(frozen=True)
class Transpose(TensorTransform):
    """2-D matrix transpose (e.g. GPT-2 Conv1D ``[in, out]`` <-> linear ``[out, in]``)."""

    def _check_2d(self, shape: tuple[int, ...]) -> tuple[int, int]:
        if len(shape) != 2:
            raise ValueError(f"Transpose applies only to 2-D tensors, got shape {shape}")
        return shape[1], shape[0]

    def forward_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        return self._check_2d(shape)

    def inverse_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        return self._check_2d(shape)

    def forward_np(self, array: np.ndarray) -> np.ndarray:
        if not isinstance(array, np.ndarray):
            raise TypeError(f"Transpose expects np.ndarray, got {type(array).__name__}")
        self._check_2d(array.shape)
        return array.T

    def inverse_np(self, array: np.ndarray) -> np.ndarray:
        if not isinstance(array, np.ndarray):
            raise TypeError(f"Transpose expects np.ndarray, got {type(array).__name__}")
        self._check_2d(array.shape)
        return array.T


@dataclass(frozen=True)
class RopePermute(TensorTransform):
    """Per-head RoPE row permutation between HF half-split layout and TTML interleaved-pair layout.

    Applies along axis 0 for both 2-D projections (``num_heads > 1``) and 1-D per-head norms (``num_heads = 1``).
    When ``rotary_dim`` is set, only the leading ``rotary_dim`` rows of each head are rotated.
    """

    num_heads: int
    rotary_dim: int | None = None

    def __post_init__(self) -> None:
        heads = validate_positive_int(self.num_heads, what="RopePermute.num_heads")
        object.__setattr__(self, "num_heads", heads)
        if self.rotary_dim is not None:
            rdim = validate_positive_int(self.rotary_dim, what="RopePermute.rotary_dim")
            if rdim % 2 != 0:
                raise ValueError(f"RopePermute.rotary_dim must be even, got {rdim}")
            object.__setattr__(self, "rotary_dim", rdim)

    def _check_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        if len(shape) not in (1, 2):
            raise ValueError(f"RopePermute applies to 1-D or 2-D tensors, got shape {shape}")
        rows = shape[0]
        if rows % self.num_heads != 0:
            raise ValueError(f"RopePermute: rows {rows} not divisible by num_heads {self.num_heads}")
        per_head = rows // self.num_heads
        if self.rotary_dim is None:
            if per_head % 2 != 0:
                raise ValueError(f"RopePermute: rows per head {per_head} must be even")
        elif self.rotary_dim > per_head:
            raise ValueError(f"RopePermute: rotary_dim {self.rotary_dim} exceeds rows per head {per_head}")
        return shape

    def forward_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        return self._check_shape(shape)

    def inverse_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        return self._check_shape(shape)

    def forward_np(self, array: np.ndarray) -> np.ndarray:
        if not isinstance(array, np.ndarray):
            raise TypeError(f"RopePermute expects np.ndarray, got {type(array).__name__}")
        self._check_shape(array.shape)
        return unpermute_proj_rows(array, self.num_heads, self.rotary_dim)

    def inverse_np(self, array: np.ndarray) -> np.ndarray:
        if not isinstance(array, np.ndarray):
            raise TypeError(f"RopePermute expects np.ndarray, got {type(array).__name__}")
        self._check_shape(array.shape)
        return permute_proj_rows(array, self.num_heads, self.rotary_dim)


@dataclass(frozen=True)
class AddOffset(TensorTransform):
    """Constant additive offset: ``+delta`` going target -> TTML and ``-delta`` going TTML -> target."""

    delta: float

    def __post_init__(self) -> None:
        if isinstance(self.delta, (bool, np.bool_)) or not isinstance(
            self.delta, (int, float, np.integer, np.floating, ml_dtypes.bfloat16)
        ):
            raise TypeError(f"AddOffset.delta must be a finite float, got {type(self.delta).__name__}")
        try:
            val = float(self.delta)
        except OverflowError:
            raise ValueError(f"AddOffset.delta must be finite, got {self.delta!r}") from None
        if not math.isfinite(val):
            raise ValueError(f"AddOffset.delta must be finite, got {self.delta!r}")
        object.__setattr__(self, "delta", val)

    def forward_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        return shape

    def inverse_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        return shape

    def _shift(self, array: np.ndarray, sign: float) -> np.ndarray:
        if not isinstance(array, np.ndarray):
            raise TypeError(f"AddOffset expects np.ndarray, got {type(array).__name__}")
        native = array.dtype if array.dtype.byteorder in ("=", "|") else array.dtype.newbyteorder("=")
        if native not in _FLOAT_DTYPES and not np.issubdtype(native, np.floating):
            raise ValueError(f"AddOffset requires a floating-point array, got {array.dtype}")
        delta = sign * self.delta
        if native == _BF16:
            tmp = array.astype(np.float32)
            tmp += np.float32(delta)
            return tmp.astype(array.dtype)
        return (array + np.asarray(delta, dtype=native)).astype(array.dtype, copy=False)

    def forward_np(self, array: np.ndarray) -> np.ndarray:
        return self._shift(array, 1.0)

    def inverse_np(self, array: np.ndarray) -> np.ndarray:
        return self._shift(array, -1.0)


@dataclass(frozen=True)
class CustomTransform(TensorTransform):
    """Host-only escape hatch for model-specific invertible array transforms not yet modeled declaratively."""

    to_ttml: Callable[[np.ndarray], np.ndarray]
    to_target: Callable[[np.ndarray], np.ndarray]
    shape_to_ttml: Callable[[tuple[int, ...]], tuple[int, ...]] | None = None
    shape_to_target: Callable[[tuple[int, ...]], tuple[int, ...]] | None = None

    def __post_init__(self) -> None:
        if not callable(self.to_ttml) or not callable(self.to_target):
            raise TypeError("CustomTransform.to_ttml and to_target must be callable")
        if self.shape_to_ttml is not None and not callable(self.shape_to_ttml):
            raise TypeError("CustomTransform.shape_to_ttml must be callable or None")
        if self.shape_to_target is not None and not callable(self.shape_to_target):
            raise TypeError("CustomTransform.shape_to_target must be callable or None")

    def forward_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(self.shape_to_ttml(shape)) if self.shape_to_ttml is not None else shape

    def inverse_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(self.shape_to_target(shape)) if self.shape_to_target is not None else shape

    def forward_np(self, array: np.ndarray) -> np.ndarray:
        return np.asarray(self.to_ttml(array))

    def inverse_np(self, array: np.ndarray) -> np.ndarray:
        return np.asarray(self.to_target(array))


# ---------------------------------------------------------------------------
# Symmetric N <-> M WeightRule & FormatSpec
# ---------------------------------------------------------------------------


def _apply_shape_transforms(
    shape: tuple[int, ...],
    transforms: tuple[TensorTransform, ...],
    *,
    direction: Literal["forward", "inverse"],
) -> tuple[int, ...]:
    cur = shape
    if direction == "forward":
        for tr in transforms:
            cur = tr.forward_shape(cur)
    else:
        for tr in reversed(transforms):
            cur = tr.inverse_shape(cur)
    return cur


def _normalize_transforms(transforms: Any, *, owner: str) -> tuple[TensorTransform, ...]:
    if isinstance(transforms, TensorTransform):
        return (transforms,)
    if isinstance(transforms, (str, bytes, bytearray, memoryview, Mapping)) or not isinstance(transforms, Iterable):
        raise TypeError(f"{owner}: transforms must be an iterable of TensorTransform, got {type(transforms).__name__}")
    result = tuple(transforms)
    for tr in result:
        if not isinstance(tr, TensorTransform):
            raise TypeError(f"{owner}: transforms elements must be TensorTransform, got {type(tr).__name__}")
    return result


@dataclass(frozen=True)
class TensorRef:
    """One named tensor (either canonical TTML or external target) with its own shape and optional transforms."""

    name: str
    shape: tuple[int, ...]
    transforms: tuple[TensorTransform, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError(f"TensorRef.name must be str, got {type(self.name).__name__}")
        if not self.name:
            raise ValueError("TensorRef.name must be non-empty")
        if isinstance(self.shape, (str, bytes, bytearray, memoryview, Mapping)) or not isinstance(self.shape, Iterable):
            raise TypeError(
                f"{self.name}: TensorRef.shape must be an iterable of positive ints, got {type(self.shape).__name__}"
            )
        shape = tuple(validate_positive_int(dim, what=f"{self.name}: tensor shape dims") for dim in self.shape)
        if len(shape) not in (1, 2, 3):
            raise ValueError(f"{self.name}: expected a 1-D, 2-D, or 3-D tensor shape, got {shape}")
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "transforms", _normalize_transforms(self.transforms, owner=self.name))

    def block_shape(self, *, direction: Literal["forward", "inverse"] = "forward") -> tuple[int, ...]:
        """The tensor's shape after applying its transforms into the rule's shared intermediate space."""
        return _apply_shape_transforms(self.shape, self.transforms, direction=direction)


def _combine_shapes(
    shapes: Sequence[tuple[int, ...]],
    combine: CombineKind,
    *,
    names: Sequence[str],
) -> tuple[int, ...]:
    if combine == "single":
        if len(shapes) != 1:
            raise ValueError(f"{list(names)}: combine='single' requires exactly one tensor, got {len(shapes)}")
        return shapes[0]
    if len({len(s) for s in shapes}) > 1:
        raise ValueError(f"{list(names)}: tensors in one GroupLayout must share one rank, got {list(shapes)}")
    ndim = len(shapes[0])
    if combine == "concat_rows":
        if ndim != 2:
            raise ValueError(f"{list(names)}: combine='concat_rows' requires 2-D tensors, got rank {ndim}")
        if len({s[1] for s in shapes}) > 1:
            raise ValueError(f"{list(names)}: combine='concat_rows' tensors must share one column count")
        return (sum(s[0] for s in shapes), shapes[0][1])
    if combine == "concat_cols":
        if ndim == 1:
            return (sum(s[0] for s in shapes),)
        if ndim == 2:
            if len({s[0] for s in shapes}) > 1:
                raise ValueError(f"{list(names)}: combine='concat_cols' 2-D tensors must share one row count")
            return (shapes[0][0], sum(s[1] for s in shapes))
        raise ValueError(f"{list(names)}: combine='concat_cols' requires 1-D or 2-D tensors, got rank {ndim}")
    if combine == "stack_dim0":
        if ndim not in (1, 2):
            raise ValueError(f"{list(names)}: combine='stack_dim0' requires 1-D or 2-D tensors, got rank {ndim}")
        if len(set(shapes)) > 1:
            raise ValueError(f"{list(names)}: combine='stack_dim0' tensors must share one block shape")
        first = shapes[0]
        return (len(shapes), 1, first[0]) if ndim == 1 else (len(shapes), first[0], first[1])
    raise ValueError(f"unsupported combine kind {combine!r}")


@dataclass(frozen=True)
class GroupLayout:
    """One side of a :class:`WeightRule`: one or more :class:`TensorRef` entries combined into one intermediate array."""

    tensors: tuple[TensorRef, ...]
    combine: CombineKind = "single"

    def __post_init__(self) -> None:
        if isinstance(self.tensors, TensorRef):
            tensors = (self.tensors,)
        elif isinstance(self.tensors, (str, bytes, bytearray, memoryview, Mapping)) or not isinstance(
            self.tensors, Iterable
        ):
            raise TypeError(f"GroupLayout.tensors must be an iterable of TensorRef, got {type(self.tensors).__name__}")
        else:
            tensors = tuple(self.tensors)
        if not tensors:
            raise ValueError("GroupLayout requires at least one TensorRef")
        for ref in tensors:
            if not isinstance(ref, TensorRef):
                raise TypeError(f"GroupLayout elements must be TensorRef, got {type(ref).__name__}")
        if len({ref.name for ref in tensors}) != len(tensors):
            raise ValueError(f"{[ref.name for ref in tensors]}: duplicate tensor names in GroupLayout")
        if not isinstance(self.combine, str) or self.combine not in _COMBINE_KINDS:
            raise ValueError(f"GroupLayout.combine must be one of {sorted(_COMBINE_KINDS)}, got {self.combine!r}")
        if self.combine == "single" and len(tensors) != 1:
            raise ValueError(f"{[ref.name for ref in tensors]}: combine='single' requires exactly one TensorRef")
        object.__setattr__(self, "tensors", tensors)

    def combined_shape(self, *, direction: Literal["forward", "inverse"]) -> tuple[int, ...]:
        """The intermediate shape this group forms when transformed in *direction*."""
        block_shapes = [ref.block_shape(direction=direction) for ref in self.tensors]
        return _combine_shapes(block_shapes, self.combine, names=[ref.name for ref in self.tensors])


def _default_combine(shapes: Sequence[tuple[int, ...]]) -> CombineKind:
    if len(shapes) == 1:
        return "single"
    return "concat_cols" if len(shapes[0]) == 1 else "concat_rows"


@dataclass(frozen=True)
class WeightRule:
    """Symmetric mapping between canonical TTML tensors (``ttml``) and external-format tensors (``target``).

    Supports 1 <-> 1, 1 TTML <-> N target (TTML fuses), N TTML <-> 1 target (target fuses), and general N <-> M
    re-packing through the shared intermediate shape ``ttml.combined_shape('inverse') == target.combined_shape('forward')``.
    """

    ttml: GroupLayout
    target: GroupLayout

    def __post_init__(self) -> None:
        if not isinstance(self.ttml, GroupLayout):
            raise TypeError(f"WeightRule.ttml must be GroupLayout, got {type(self.ttml).__name__}")
        if not isinstance(self.target, GroupLayout):
            raise TypeError(f"WeightRule.target must be GroupLayout, got {type(self.target).__name__}")
        ttml_mid = self.ttml.combined_shape(direction="inverse")
        target_mid = self.target.combined_shape(direction="forward")
        if ttml_mid != target_mid:
            raise ValueError(
                f"WeightRule intermediate shapes disagree: ttml {[r.name for r in self.ttml.tensors]} -> {ttml_mid} "
                f"vs target {[r.name for r in self.target.tensors]} -> {target_mid}"
            )

    @classmethod
    def one_to_one(
        cls,
        ttml_name: str,
        target_name: str,
        target_shape: Sequence[int],
        *,
        transforms: Sequence[TensorTransform] | TensorTransform = (),
    ) -> WeightRule:
        """Convenience constructor for a 1 <-> 1 mapping; infers the TTML shape by applying *transforms* forward."""
        target_ref = TensorRef(target_name, target_shape, transforms=transforms)
        ttml_ref = TensorRef(ttml_name, target_ref.block_shape(direction="forward"))
        return cls(ttml=GroupLayout((ttml_ref,), "single"), target=GroupLayout((target_ref,), "single"))

    @classmethod
    def fuse(
        cls,
        ttml_name: str,
        targets: Sequence[TensorRef],
        *,
        combine: CombineKind | None = None,
    ) -> WeightRule:
        """Convenience constructor for 1 TTML <-> N target (e.g. fused ``qkv_linear``, ``w_gate_up``, stacked EP)."""
        if isinstance(targets, (str, bytes, bytearray, memoryview, Mapping)) or not isinstance(targets, Iterable):
            raise TypeError(f"WeightRule.fuse targets must be an iterable of TensorRef, got {type(targets).__name__}")
        refs = tuple(targets)
        if not refs:
            raise ValueError("WeightRule.fuse requires at least one target TensorRef")
        for ref in refs:
            if not isinstance(ref, TensorRef):
                raise TypeError(f"WeightRule.fuse elements must be TensorRef, got {type(ref).__name__}")
        kind = (
            combine if combine is not None else _default_combine([ref.block_shape(direction="forward") for ref in refs])
        )
        target_group = GroupLayout(refs, kind)
        ttml_shape = target_group.combined_shape(direction="forward")
        return cls(ttml=GroupLayout((TensorRef(ttml_name, ttml_shape),), "single"), target=target_group)

    @classmethod
    def split(
        cls,
        ttml_tensors: Sequence[TensorRef],
        target_name: str,
        *,
        target_transforms: Sequence[TensorTransform] | TensorTransform = (),
        combine: CombineKind | None = None,
    ) -> WeightRule:
        """Convenience constructor for N TTML <-> 1 target (target fuses tensors TTML holds separately)."""
        if isinstance(ttml_tensors, (str, bytes, bytearray, memoryview, Mapping)) or not isinstance(
            ttml_tensors, Iterable
        ):
            raise TypeError(
                f"WeightRule.split ttml_tensors must be an iterable of TensorRef, got {type(ttml_tensors).__name__}"
            )
        refs = tuple(ttml_tensors)
        if not refs:
            raise ValueError("WeightRule.split requires at least one TTML TensorRef")
        for ref in refs:
            if not isinstance(ref, TensorRef):
                raise TypeError(f"WeightRule.split elements must be TensorRef, got {type(ref).__name__}")
        kind = (
            combine if combine is not None else _default_combine([ref.block_shape(direction="inverse") for ref in refs])
        )
        ttml_group = GroupLayout(refs, kind)
        mid_shape = ttml_group.combined_shape(direction="inverse")
        trs = _normalize_transforms(target_transforms, owner=f"WeightRule.split({target_name!r})")
        target_shape = _apply_shape_transforms(mid_shape, trs, direction="inverse")
        target_ref = TensorRef(target_name, target_shape, transforms=trs)
        return cls(ttml=ttml_group, target=GroupLayout((target_ref,), "single"))


def validate_rules(rules: Any, *, source: str = "rules") -> tuple[WeightRule, ...]:
    """Validate that *rules* is a non-empty iterable of :class:`WeightRule` with unique TTML and target names."""
    if isinstance(rules, (str, bytes, bytearray, memoryview, Mapping)) or not isinstance(rules, Iterable):
        raise TypeError(f"{source} must be an iterable of WeightRule, got {type(rules).__name__}")
    materialized = tuple(rules)
    if not materialized:
        raise ValueError(f"{source} must contain at least one WeightRule")
    seen_ttml: set[str] = set()
    seen_target: set[str] = set()
    for rule in materialized:
        if not isinstance(rule, WeightRule):
            raise TypeError(f"{source} elements must be WeightRule, got {type(rule).__name__}")
        for ref in rule.ttml.tensors:
            if ref.name in seen_ttml:
                raise ValueError(f"duplicate TTML tensor name in {source}: {ref.name}")
            seen_ttml.add(ref.name)
        for ref in rule.target.tensors:
            if ref.name in seen_target:
                raise ValueError(f"duplicate target tensor name in {source}: {ref.name}")
            seen_target.add(ref.name)
    return materialized


@dataclass(frozen=True)
class FormatSpec:
    """Format-agnostic bidirectional conversion contract built from declarative :class:`WeightRule` entries."""

    rules: tuple[WeightRule, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "rules", validate_rules(self.rules, source=f"{type(self).__name__}.rules"))

    @property
    def ttml_names(self) -> tuple[str, ...]:
        return tuple(ref.name for rule in self.rules for ref in rule.ttml.tensors)

    @property
    def target_names(self) -> tuple[str, ...]:
        return tuple(ref.name for rule in self.rules for ref in rule.target.tensors)


# ---------------------------------------------------------------------------
# Shape validation & symmetric NumPy rule executor
# ---------------------------------------------------------------------------


def check_canonical_shape(
    name: str,
    expected_shape: tuple[int, ...],
    canonical_shape: Sequence[int],
    *,
    allow_row_padding: bool = False,
) -> None:
    """Validate a TTML canonical tensor's *canonical_shape* against a :class:`TensorRef`'s logical *expected_shape*.

    TTML stores 1-D logical tensors as ``[1, ..., 1, cols]`` (rank >= 2), 2-D tensors as ``[1, ..., rows, cols]``
    (rank >= 2), and 3-D dim-0 stacked tensors as ``[D, 1, ..., rows, cols]`` (rank >= 3).
    """
    if isinstance(expected_shape, (str, bytes, bytearray, memoryview, Mapping)) or not isinstance(
        expected_shape, Iterable
    ):
        raise TypeError(
            f"{name}: expected_shape must be an iterable of positive ints, got {type(expected_shape).__name__}"
        )
    expected = tuple(validate_positive_int(dim, what=f"{name}: expected_shape dims") for dim in expected_shape)
    ndim = len(expected)
    if ndim not in (1, 2, 3):
        raise ValueError(f"{name}: expected a 1-D, 2-D, or 3-D expected_shape, got {expected}")
    if isinstance(canonical_shape, (str, bytes, bytearray, memoryview, Mapping)) or not isinstance(
        canonical_shape, Iterable
    ):
        raise TypeError(
            f"{name}: canonical_shape must be an iterable of positive ints, got {type(canonical_shape).__name__}"
        )
    shape = tuple(validate_positive_int(dim, what=f"{name}: canonical_shape dims") for dim in canonical_shape)
    if ndim == 3:
        if allow_row_padding:
            raise ValueError(f"{name}: allow_row_padding is not supported for 3-D stacked tensors")
        depth, rows, cols = expected
        if len(shape) < 3 or shape[0] != depth or any(d != 1 for d in shape[1:-2]) or shape[-2:] != (rows, cols):
            raise RuntimeError(
                f"{name}: canonical shape {shape} does not match expected stacked ({depth}, ..., {rows}, {cols})"
            )
        return
    expected_2d = (1, expected[0]) if ndim == 1 else expected
    if len(shape) < 2:
        raise RuntimeError(f"{name}: canonical shape {shape} does not match expected 2-D {expected_2d}")
    if len(shape) > 2:
        if any(dim != 1 for dim in shape[:-2]):
            raise RuntimeError(f"{name}: the leading dims of {shape} must be 1")
        shape_2d = shape[-2:]
    else:
        shape_2d = shape
    if ndim == 1 or not allow_row_padding:
        if shape_2d != expected_2d:
            raise RuntimeError(f"{name}: canonical shape {shape} does not match expected 2-D {expected_2d}")
    elif expected_2d[0] > shape_2d[0] or expected_2d[1] != shape_2d[1]:
        raise RuntimeError(f"{name}: canonical shape {shape} cannot hold expected 2-D {expected_2d}")


def _promoted_dtype(blocks: list[np.ndarray]) -> np.dtype | None:
    try:
        np.result_type(*(block.dtype for block in blocks))
        return None
    except TypeError:
        native_dtypes = [b.dtype if b.dtype.byteorder in ("=", "|") else b.dtype.newbyteorder("=") for b in blocks]
        if all(dt in _FLOAT_DTYPES or np.issubdtype(dt, np.floating) or dt.kind in ("i", "u") for dt in native_dtypes):
            # Mixed float16 + bfloat16 (or bfloat16 + wider ints) have no common numpy dtype; promote via float32.
            return np.result_type(np.float32, *(dt for dt in native_dtypes if dt != _BF16))
        raise


def _normalize_skip(
    skip_transforms: Collection[type[TensorTransform]] | type[TensorTransform],
) -> tuple[type[TensorTransform], ...]:
    if isinstance(skip_transforms, type):
        types: tuple[Any, ...] = (skip_transforms,)
    elif isinstance(skip_transforms, (str, bytes, bytearray, memoryview, Mapping)) or not isinstance(
        skip_transforms, Iterable
    ):
        raise TypeError(
            f"skip_transforms must be an iterable of TensorTransform subclasses, got {type(skip_transforms).__name__}"
        )
    else:
        types = tuple(skip_transforms)
    for cls in types:
        if not (isinstance(cls, type) and issubclass(cls, TensorTransform)):
            raise TypeError(f"skip_transforms must contain TensorTransform subclasses, got {cls!r}")
    return types


def _apply_np_transforms(
    array: np.ndarray,
    transforms: tuple[TensorTransform, ...],
    *,
    direction: Literal["forward", "inverse"],
    skip: tuple[type[TensorTransform], ...],
) -> np.ndarray:
    cur = array
    seq = transforms if direction == "forward" else tuple(reversed(transforms))
    for tr in seq:
        if skip and isinstance(tr, skip):
            continue
        cur = tr.forward_np(cur) if direction == "forward" else tr.inverse_np(cur)
    return cur


def _combine_blocks(blocks: list[np.ndarray], combine: CombineKind) -> np.ndarray:
    if combine == "single":
        return blocks[0]
    target = _promoted_dtype(blocks)
    kwargs: dict[str, Any] = {"dtype": target} if target is not None else {}
    if combine == "concat_rows":
        return np.concatenate(blocks, axis=0, **kwargs)
    if combine == "concat_cols":
        axis = 0 if blocks[0].ndim == 1 else 1
        return np.concatenate(blocks, axis=axis, **kwargs)
    if combine == "stack_dim0":
        if blocks[0].ndim == 1:
            return np.stack([b.reshape(1, -1) for b in blocks], axis=0, **kwargs)
        return np.stack(blocks, axis=0, **kwargs)
    raise ValueError(f"unsupported combine kind {combine!r}")


def _split_blocks(
    array: np.ndarray,
    block_shapes: Sequence[tuple[int, ...]],
    combine: CombineKind,
) -> list[np.ndarray]:
    if combine == "single":
        return [array]
    if combine == "concat_rows":
        sizes = [s[0] for s in block_shapes]
        return list(np.split(array, np.cumsum(sizes)[:-1], axis=0))
    if combine == "concat_cols":
        if len(block_shapes[0]) == 1:
            sizes = [s[0] for s in block_shapes]
            return list(np.split(array.reshape(-1), np.cumsum(sizes)[:-1]))
        sizes = [s[1] for s in block_shapes]
        return list(np.split(array, np.cumsum(sizes)[:-1], axis=1))
    if combine == "stack_dim0":
        is_1d = len(block_shapes[0]) == 1
        return [array[i].reshape(-1) if is_1d else array[i] for i in range(len(block_shapes))]
    raise ValueError(f"unsupported combine kind {combine!r}")


def _reshape_from_canonical(array: np.ndarray, ref: TensorRef) -> np.ndarray:
    """Validate and view a canonical TTML array (e.g. ``[1, 1, r, c]`` or ``[D, 1, r, c]``) as ``ref.shape``."""
    check_canonical_shape(ref.name, ref.shape, array.shape)
    return array.reshape(ref.shape)


def _execute_rule(
    values: Mapping[str, np.ndarray],
    src_group: GroupLayout,
    dst_group: GroupLayout,
    *,
    src_direction: Literal["forward", "inverse"],
    dst_direction: Literal["forward", "inverse"],
    src_is_ttml: bool,
    skip_transforms: Collection[type[TensorTransform]] | type[TensorTransform] = (),
    copy_views: bool = True,
) -> dict[str, np.ndarray]:
    if not isinstance(values, Mapping):
        raise TypeError(f"values must be a mapping of name -> array, got {type(values).__name__}")
    skip = _normalize_skip(skip_transforms)
    src_blocks: list[np.ndarray] = []
    src_raws: list[np.ndarray] = []
    for ref in src_group.tensors:
        if ref.name not in values:
            raise RuntimeError(f"{ref.name}: missing from values")
        raw = np.asarray(values[ref.name])
        src_raws.append(raw)
        if src_is_ttml:
            arr = _reshape_from_canonical(raw, ref)
        else:
            if tuple(raw.shape) != ref.shape:
                raise RuntimeError(f"{ref.name}: has shape {list(raw.shape)}; the model implies {list(ref.shape)}")
            arr = raw
        block = _apply_np_transforms(arr, ref.transforms, direction=src_direction, skip=skip)
        expected_block = ref.block_shape(direction=src_direction)
        if tuple(block.shape) != expected_block:
            raise RuntimeError(f"{ref.name}: block has shape {block.shape}, expected {expected_block}")
        src_blocks.append(block)

    intermediate = _combine_blocks(src_blocks, src_group.combine)
    del src_blocks
    # In the shared intermediate space, dst blocks have their shapes transformed toward the middle:
    # - target -> ttml (dst_direction="forward"): intermediate shape is inverse(ttml.shape)
    # - ttml -> target (dst_direction="inverse"): intermediate shape is forward(target.shape)
    dst_mid_dir: Literal["forward", "inverse"] = "inverse" if dst_direction == "forward" else "forward"
    dst_block_shapes = [ref.block_shape(direction=dst_mid_dir) for ref in dst_group.tensors]
    dst_blocks = _split_blocks(intermediate, dst_block_shapes, dst_group.combine)

    result: dict[str, np.ndarray] = {}
    for ref, block in zip(dst_group.tensors, dst_blocks, strict=True):
        out = _apply_np_transforms(block, ref.transforms, direction=dst_direction, skip=skip)
        if tuple(out.shape) != ref.shape:
            raise RuntimeError(f"{ref.name}: transformed tensor has shape {out.shape}, expected {ref.shape}")
        # On export with copy_views=True, ensure each returned tensor owns its buffer and does not alias
        # *values* (without copying again if a transform or combine step already allocated a fresh buffer).
        # On import, return the transformed array directly without an extra copy.
        if src_is_ttml:
            if copy_views and (not out.flags.owndata or any(np.shares_memory(out, v) for v in src_raws)):
                result[ref.name] = out.copy()
            else:
                result[ref.name] = out
        else:
            result[ref.name] = out.reshape(1, -1) if len(ref.shape) == 1 else out
    return result


def apply_to_ttml(
    target_values: Mapping[str, np.ndarray],
    rule: WeightRule,
    *,
    skip_transforms: Collection[type[TensorTransform]] | type[TensorTransform] = (),
) -> dict[str, np.ndarray]:
    """Convert target-format tensors in *target_values* into canonical TTML arrays according to *rule*."""
    if not isinstance(rule, WeightRule):
        raise TypeError(f"rule must be a WeightRule, got {type(rule).__name__}")
    return _execute_rule(
        target_values,
        rule.target,
        rule.ttml,
        src_direction="forward",
        dst_direction="forward",
        src_is_ttml=False,
        skip_transforms=skip_transforms,
    )


def apply_to_target(
    ttml_values: Mapping[str, np.ndarray],
    rule: WeightRule,
    *,
    skip_transforms: Collection[type[TensorTransform]] | type[TensorTransform] = (),
    copy: bool = True,
) -> dict[str, np.ndarray]:
    """Convert canonical TTML arrays in *ttml_values* into target-format tensors according to *rule*.

    When *copy* is True (default), each returned target tensor is an owned array that never aliases *ttml_values*.
    Pass ``copy=False`` when the caller will immediately cast or copy the result and wants to avoid a redundant copy.
    """
    if not isinstance(rule, WeightRule):
        raise TypeError(f"rule must be a WeightRule, got {type(rule).__name__}")
    return _execute_rule(
        ttml_values,
        rule.ttml,
        rule.target,
        src_direction="inverse",
        dst_direction="inverse",
        src_is_ttml=True,
        skip_transforms=skip_transforms,
        copy_views=copy,
    )

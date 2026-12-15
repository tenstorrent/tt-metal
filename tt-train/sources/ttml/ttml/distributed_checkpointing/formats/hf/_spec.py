# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Model-to-HuggingFace conversion contract and bidirectional tensor layout primitives.

A model declares an :class:`HfSpec` whose ``layout`` maps each TTML parameter name to an :class:`HfTensors` describing
which HF tensors its rows hold (a fused ``qkv`` parameter holds q, k and v) and how their rows are arranged
(``from_hf`` when loading from HF into TTML, ``to_hf`` when exporting from TTML back to HF). The spec is built from
the model's config, so it serves both live models and offline DCP checkpoints.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

import numpy as np

# (blocks, one per source) -> blocks of the same shapes.
BlockTransform = Callable[..., list[np.ndarray]]
# Mutate a copied HF config.json dict in place (return value is ignored).
ConfigPatcher = Callable[[dict[str, Any]], Any]


@dataclass(frozen=True)
class HfTensor:
    """One tensor of a HuggingFace checkpoint, held as a block of a TTML parameter: a 2-D tensor as a block of its
    rows, a 1-D tensor (a norm weight, a bias) as a block of its one row's columns."""

    name: str  # as HF names it, e.g. "model.layers.0.self_attn.q_proj.weight"
    shape: tuple[int, ...]  # its HF shape: 1-D for norm weights and biases, [out, in] otherwise

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError(f"HfTensor.name must be str, got {type(self.name).__name__}")
        if not self.name:
            raise ValueError("HfTensor.name must be non-empty")
        dims: list[int] = []
        for dim in self.shape:
            if isinstance(dim, (bool, np.bool_)):
                raise TypeError(f"{self.name}: HF tensor shape dims must be int, not bool")
            dims.append(operator.index(dim))
        shape = tuple(dims)
        object.__setattr__(self, "shape", shape)
        if len(shape) not in (1, 2):
            raise ValueError(f"{self.name}: expected a 1-D or 2-D HF tensor shape, got {shape}")
        if any(dim <= 0 for dim in shape):
            raise ValueError(f"{self.name}: HF tensor shape dims must be positive, got {shape}")

    @property
    def rows(self) -> int:
        """The rows it fills in the parameter: a 1-D tensor is part of one row."""
        return self.shape[0] if len(self.shape) == 2 else 1


@dataclass(frozen=True)
class HfTensors:
    """The HF tensors one TTML parameter holds as blocks, in order, and how their rows are laid out. 2-D tensors stack
    as rows (a fused ``[q; k; v]`` weight); 1-D tensors sit side by side in one row (a fused ``[k | v]`` bias)."""

    tensors: tuple[HfTensor, ...]
    # HF blocks -> TTML parameter blocks of the same shapes; None when the parameter holds them as HF does.
    from_hf: BlockTransform | None = None
    # TTML parameter blocks -> HF blocks: the inverse of `from_hf`.
    to_hf: BlockTransform | None = None

    def __post_init__(self) -> None:
        tensors = tuple(self.tensors)
        object.__setattr__(self, "tensors", tensors)
        if not tensors:
            raise ValueError("HfTensors requires at least one HfTensor")
        for tensor in tensors:
            if not isinstance(tensor, HfTensor):
                raise TypeError(f"HfTensors elements must be HfTensor, got {type(tensor).__name__}")
        if len({t.name for t in tensors}) != len(tensors):
            raise ValueError(f"{[t.name for t in tensors]}: duplicate HF tensor names in HfTensors")
        if (self.from_hf is None) != (self.to_hf is None):
            raise ValueError(f"{[t.name for t in tensors]}: from_hf and to_hf must both be set or both be None")
        if self.from_hf is not None and (not callable(self.from_hf) or not callable(self.to_hf)):
            raise TypeError(f"{[t.name for t in tensors]}: from_hf and to_hf must be callable")
        if len({len(t.shape) for t in tensors}) > 1:
            raise ValueError(f"{[t.name for t in tensors]}: a parameter holds 1-D or 2-D tensors, not both")
        if not self.is_row_vector and len({t.shape[1] for t in tensors}) > 1:
            raise ValueError(f"{[t.name for t in tensors]}: 2-D tensors stacked by rows must share one column count")

    @property
    def is_row_vector(self) -> bool:
        """Whether the tensors are 1-D, laid side by side in the parameter's one row."""
        return len(self.tensors[0].shape) == 1

    @property
    def expected_2d_shape(self) -> tuple[int, int]:
        """The 2-D canonical shape ``(rows, cols)`` this parameter must hold."""
        if self.is_row_vector:
            return 1, sum(tensor.shape[0] for tensor in self.tensors)
        return sum(tensor.rows for tensor in self.tensors), self.tensors[0].shape[1]


@dataclass(frozen=True)
class HfSpec:
    """Model-specific conversion contract between TTML parameters and a HuggingFace checkpoint.

    Models supply an ``HfSpec`` via ``hf_spec()`` (or a plain ``layout`` mapping via ``hf_layout()``); the format
    utilities in ``ttml.distributed_checkpointing.formats.hf`` apply it to export checkpoints.
    """

    layout: Mapping[str, HfTensors]
    patch_hf_config: ConfigPatcher | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.layout, Mapping):
            raise TypeError(
                f"HfSpec.layout must be a mapping of parameter names to HfTensors, got {type(self.layout).__name__}"
            )
        if not self.layout:
            raise ValueError("HfSpec.layout must map at least one parameter")
        seen_hf_names: set[str] = set()
        for key, value in self.layout.items():
            if not isinstance(key, str) or not isinstance(value, HfTensors):
                raise TypeError(
                    "HfSpec.layout must map str parameter names to HfTensors, "
                    f"got ({type(key).__name__}, {type(value).__name__})"
                )
            for tensor in value.tensors:
                if tensor.name in seen_hf_names:
                    raise ValueError(f"duplicate HF tensor name in HfSpec.layout: {tensor.name}")
                seen_hf_names.add(tensor.name)
        if self.patch_hf_config is not None and not callable(self.patch_hf_config):
            raise TypeError(
                f"HfSpec.patch_hf_config must be callable or None, got {type(self.patch_hf_config).__name__}"
            )


class HfSpecProvider(Protocol):
    def hf_spec(self, parameter_names: Iterable[str] | None = None) -> HfSpec:
        ...


class HfLayoutProvider(Protocol):
    def hf_layout(self, parameter_names: Iterable[str] | None = None) -> Mapping[str, HfTensors]:
        ...


def _resolve_config_patch(obj: Any) -> ConfigPatcher | None:
    patch = getattr(obj, "patch_hf_config", None)
    if callable(patch):
        return patch
    patch = getattr(getattr(obj, "config", None), "patch_hf_config", None)
    return patch if callable(patch) else None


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


def _coerce_spec(value: Any, *, source: str = "spec", fallback_patch_owner: Any = None) -> HfSpec:
    """Coerce an ``HfSpec`` or plain layout mapping into an ``HfSpec``.

    When *fallback_patch_owner* supplies a ``patch_hf_config`` (for example, the live model in ``hf.export``), it runs
    first so passing a plain mapping or an ``HfSpec`` with an extra patcher adds to the model's architecture sync
    rather than silently dropping it.
    """
    fallback = _resolve_config_patch(fallback_patch_owner) if fallback_patch_owner is not None else None
    if isinstance(value, HfSpec):
        if fallback is None:
            return value
        return HfSpec(layout=value.layout, patch_hf_config=chain_config_patchers(fallback, value.patch_hf_config))
    if isinstance(value, Mapping):
        return HfSpec(layout=value, patch_hf_config=fallback)
    raise TypeError(
        f"{source} must resolve to an HfSpec or a mapping of parameter names to HfTensors, got {type(value).__name__}"
    )


def check_spec_kind(model: Any, spec: Any) -> None:
    """Fail fast on invalid *spec* or missing model protocol before touching device state."""
    if spec is None:
        if not (callable(getattr(model, "hf_spec", None)) or callable(getattr(model, "hf_layout", None))):
            raise TypeError(f"{type(model).__name__} does not define hf_spec() or hf_layout(); pass spec explicitly")
        return
    if not (
        isinstance(spec, (HfSpec, Mapping))
        or callable(getattr(spec, "hf_spec", None))
        or callable(getattr(spec, "hf_layout", None))
        or callable(spec)
    ):
        raise TypeError(
            "spec must be an HfSpec, a mapping, a callable, or provide hf_spec(parameter_names) / "
            f"hf_layout(parameter_names); got {type(spec).__name__}"
        )


def resolve_spec(
    spec: Any,
    parameter_names: tuple[str, ...],
    *,
    fallback_patch_owner: Any = None,
) -> HfSpec:
    """Resolve an ``HfSpec``, provider (``hf_spec``/``hf_layout``), plain layout mapping, or callable into an
    :class:`HfSpec`."""
    if isinstance(spec, HfSpec):
        return _coerce_spec(spec, source="spec", fallback_patch_owner=fallback_patch_owner)
    if callable(spec_fn := getattr(spec, "hf_spec", None)):
        result = spec_fn(parameter_names)
        if not isinstance(result, HfSpec):
            raise TypeError(f"{type(spec).__name__}.hf_spec() must return an HfSpec, got {type(result).__name__}")
        return result
    if callable(layout_fn := getattr(spec, "hf_layout", None)):
        result = layout_fn(parameter_names)
        if not isinstance(result, Mapping):
            raise TypeError(
                f"{type(spec).__name__}.hf_layout() must return a mapping of parameter names to HfTensors, "
                f"got {type(result).__name__}"
            )
        return _coerce_spec(result, source=f"{type(spec).__name__}.hf_layout()", fallback_patch_owner=spec)
    if isinstance(spec, Mapping):
        return _coerce_spec(spec, source="spec", fallback_patch_owner=fallback_patch_owner)
    if callable(spec):
        return _coerce_spec(spec(parameter_names), source="spec", fallback_patch_owner=fallback_patch_owner)
    raise TypeError(
        "spec must be an HfSpec, a mapping, a callable, or provide hf_spec(parameter_names) / "
        f"hf_layout(parameter_names); got {type(spec).__name__}"
    )


def check_canonical_shape(name: str, held: HfTensors, canonical_shape: Sequence[int]) -> None:
    """Validate a parameter's canonical shape against *held* before anything is written."""
    shape = tuple(int(dim) for dim in canonical_shape)
    if len(shape) > 2:
        if any(dim != 1 for dim in shape[:-2]):
            raise RuntimeError(f"{name}: the leading dims of {shape} must be 1")
        shape = shape[-2:]
    expected = held.expected_2d_shape
    if len(shape) != 2 or shape != expected:
        raise RuntimeError(f"{name}: canonical shape {tuple(canonical_shape)} does not match expected 2-D {expected}")


def split_hf_tensors(array: np.ndarray, held: HfTensors) -> dict[str, np.ndarray]:
    """The HF tensors one parameter holds, from its canonical values: the inverse of how a loader assembles the
    parameter from them. *array* is ``[rows, cols]`` (or the parameter's ``[1, 1, rows, cols]``) and must have exactly
    the tensors' elements: a canonical array carries no vocab padding. 2-D tensors are cut from its rows, 1-D ones from
    its one row. Each tensor is a copy, never a view of *array*."""
    names = [tensor.name for tensor in held.tensors]
    array = np.asarray(array)
    check_canonical_shape(str(names), held, array.shape)
    array = array.reshape(array.shape[-2:])
    if held.is_row_vector:
        sizes = [tensor.shape[0] for tensor in held.tensors]
        blocks = np.split(array.reshape(-1), np.cumsum(sizes)[:-1])
    else:
        rows = [tensor.rows for tensor in held.tensors]
        blocks = np.split(array, np.cumsum(rows)[:-1])
    if held.to_hf is not None:
        blocks = held.to_hf(*blocks)
    if len(blocks) != len(held.tensors):
        raise RuntimeError(f"{names}: to_hf returned {len(blocks)} blocks, expected {len(held.tensors)}")
    result: dict[str, np.ndarray] = {}
    for tensor, block in zip(held.tensors, blocks, strict=True):
        if block.shape != tensor.shape:
            raise RuntimeError(f"{tensor.name}: block has shape {block.shape}, expected {tensor.shape}")
        result[tensor.name] = block.copy()
    return result


def check_fused_layout(name: str, held: HfTensors, transform: Any, tp_split: Sequence[int]) -> None:
    """Refuse a parameter whose row order in dcp disagrees with the HF tensors an export cuts it into.

    dcp puts a fused parameter's rows back in canonical order with the segment sizes its layer declares
    (``fused_segments``), recorded as the parameter's *transform* for the TP split *tp_split* of each of its dims. The
    export then cuts the canonical rows at the sizes of the HF tensors *held* names. The layer and the model's HF layout
    set those sizes separately, and if they disagreed the rows would be cut in the wrong places without an error, since
    the total still adds up. So the transform the HF sizes imply for this TP split must be the one dcp has. A parameter
    of one HF tensor, or one not split over TP along its fused dim, has nothing to reorder and passes.

    Raises:
        ValueError: the transform is not the one the HF sizes imply, or those sizes cannot split over the TP shards.
    """
    if len(held.tensors) < 2:
        return
    from ..._errors import LayoutError
    from ..._layouts import fused_segments

    ndim = len(tp_split)
    min_ndim = 1 if held.is_row_vector else 2
    if ndim < min_ndim:
        raise ValueError(f"{name}: expected at least {min_ndim}-D tp_split, got {tuple(tp_split)}")
    if held.is_row_vector:  # side by side in the parameter's one row
        dim, sizes = ndim - 1, tuple(int(tensor.shape[0]) for tensor in held.tensors)
    else:
        dim, sizes = ndim - 2, tuple(int(tensor.rows) for tensor in held.tensors)
    shards = int(tp_split[dim])
    names = ", ".join(tensor.name for tensor in held.tensors)
    try:
        expected = fused_segments(dim, sizes, shards)
    except LayoutError as err:
        raise ValueError(f"{name}: its HF tensors ({names}) cannot split over {shards} TP shards: {err}") from None
    if transform != expected:
        axis_label = "columns" if held.is_row_vector else "rows"
        raise ValueError(
            f"{name}: dcp orders its {axis_label} as {transform.to_json()}, but the HF layout cuts them into {names} "
            f"of {list(sizes)} {axis_label}, which over {shards} TP shards is {expected.to_json()}; the layer's "
            f"fused_segments and the model's HF layout disagree"
        )

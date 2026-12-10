# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Bidirectional HuggingFace <-> TTML parameter layout primitives and shared HF loader.

A model supplies a *layout*: ``{parameter name: HfTensors}``, describing which HF tensors each TTML parameter holds as
blocks of its rows (a fused ``qkv`` parameter holds q, k and v) and how their rows are arranged (``from_hf`` when
loading from HF into TTML, ``to_hf`` when exporting from TTML back to HF). The layout is built from the model's config,
so it serves both live models and DCP checkpoints.

This module owns the model-side layout contract and shared HF reader (``HfCheckpoint``, ``assemble_hf_tensors``,
``load_hf``, ``split_hf_tensors``). Format-specific writers (such as ``ttml.export.hf``) sit above ``ttml.models`` and
consume these layouts.
"""

from __future__ import annotations

import os
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Collection, Mapping, Sequence

import numpy as np

# (blocks, one per source) -> blocks of the same shapes.
BlockTransform = Callable[..., list[np.ndarray]]

_LOAD_HF_DTYPES = frozenset({"BF16", "F32"})


@dataclass(frozen=True)
class HfTensor:
    """One tensor of a HuggingFace checkpoint, held as a block of a TTML parameter: a 2-D tensor as a block of its
    rows, a 1-D tensor (a norm weight, a bias) as a block of its one row's columns."""

    name: str  # as HF names it, e.g. "model.layers.0.self_attn.q_proj.weight"
    shape: tuple[int, ...]  # its HF shape: 1-D for norm weights and biases, [out, in] otherwise
    # The parameter holds the tensor transposed: GPT-2's Conv1D stores [in, out] where a linear layer holds [out, in].
    transposed: bool = False

    def __post_init__(self) -> None:
        if len(self.shape) not in (1, 2):
            raise ValueError(f"{self.name}: expected a 1-D or 2-D HF tensor shape, got {self.shape}")
        if any(dim <= 0 for dim in self.shape):
            raise ValueError(f"{self.name}: HF tensor shape dims must be positive, got {self.shape}")
        if self.transposed and len(self.shape) != 2:
            raise ValueError(f"{self.name}: only a 2-D tensor can be held transposed")

    @property
    def block_shape(self) -> tuple[int, ...]:
        """The shape of the block as the parameter holds it."""
        return (self.shape[1], self.shape[0]) if self.transposed else self.shape

    @property
    def rows(self) -> int:
        """The rows it fills in the parameter: a 1-D tensor is part of one row."""
        if len(self.shape) != 2:
            return 1
        return self.shape[1] if self.transposed else self.shape[0]

    @property
    def cols(self) -> int:
        """The columns it fills in the parameter."""
        if len(self.shape) != 2:
            return self.shape[0]
        return self.shape[0] if self.transposed else self.shape[1]

    def to_block(self, value: np.ndarray) -> np.ndarray:
        """The tensor's HF *value* as the parameter holds it."""
        return value.T if self.transposed else value

    def from_block(self, block: np.ndarray) -> np.ndarray:
        """The parameter's *block* as HF holds the tensor."""
        return (block.T if self.transposed else block).reshape(self.shape)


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
        if not self.tensors:
            raise ValueError("HfTensors requires at least one HfTensor")
        if len({t.name for t in self.tensors}) != len(self.tensors):
            raise ValueError(f"{[t.name for t in self.tensors]}: duplicate HF tensor names in HfTensors")
        if (self.from_hf is None) != (self.to_hf is None):
            raise ValueError(f"{[t.name for t in self.tensors]}: from_hf and to_hf must both be set or both be None")
        if len({len(t.shape) for t in self.tensors}) > 1:
            raise ValueError(f"{[t.name for t in self.tensors]}: a parameter holds 1-D or 2-D tensors, not both")
        if not self.is_row_vector and len({t.cols for t in self.tensors}) > 1:
            raise ValueError(
                f"{[t.name for t in self.tensors]}: 2-D tensors stacked by rows must share one column count"
            )

    @property
    def is_row_vector(self) -> bool:
        """Whether the tensors are 1-D, laid side by side in the parameter's one row."""
        return len(self.tensors[0].shape) == 1

    @property
    def expected_2d_shape(self) -> tuple[int, int]:
        """The 2-D canonical shape ``(rows, cols)`` this parameter must hold."""
        if self.is_row_vector:
            return 1, sum(tensor.shape[0] for tensor in self.tensors)
        return sum(tensor.rows for tensor in self.tensors), self.tensors[0].cols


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


def split_hf_tensors(array: np.ndarray, held: HfTensors, *, apply_to_hf: bool = True) -> dict[str, np.ndarray]:
    """The HF tensors one parameter holds, from its canonical values: the inverse of ``assemble_hf_tensors``.
    *array* is ``[rows, cols]`` (or the parameter's ``[1, 1, rows, cols]``) and must have exactly the tensors'
    elements: a canonical array carries no vocab padding. 2-D tensors are cut from its rows, 1-D ones from its one row.
    Pass ``apply_to_hf=False`` to keep TTML's internal row order (e.g. tt-transformers / rollout sync). Each tensor is
    a copy, never a view of *array*."""
    names = [tensor.name for tensor in held.tensors]
    array = np.asarray(array)
    if array.ndim > 2:
        if any(n != 1 for n in array.shape[:-2]):
            raise RuntimeError(f"{names}: the leading dims of {array.shape} must be 1")
        array = array.reshape(array.shape[-2:])
    if held.is_row_vector:
        sizes = [tensor.shape[0] for tensor in held.tensors]
        if array.ndim != 2 or array.shape != (1, sum(sizes)):
            raise RuntimeError(f"{names}: need one row of {sum(sizes)} values, got {array.shape}")
        blocks = np.split(array.reshape(-1), np.cumsum(sizes)[:-1])
    else:
        rows = [tensor.rows for tensor in held.tensors]
        cols = held.tensors[0].cols
        if array.ndim != 2 or array.shape[0] != sum(rows):
            raise RuntimeError(f"{names}: need a 2-D array of {sum(rows)} rows, got {array.shape}")
        if array.shape[1] != cols:
            raise RuntimeError(f"{names}: need a 2-D array of shape {(sum(rows), cols)}, got {array.shape}")
        blocks = np.split(array, np.cumsum(rows)[:-1])
    if apply_to_hf and held.to_hf is not None:
        blocks = held.to_hf(*blocks)
    if len(blocks) != len(held.tensors):
        raise RuntimeError(f"{names}: to_hf returned {len(blocks)} blocks, expected {len(held.tensors)}")
    result: dict[str, np.ndarray] = {}
    for tensor, block in zip(held.tensors, blocks, strict=True):
        if block.shape != tensor.block_shape:
            raise RuntimeError(f"{tensor.name}: block has shape {block.shape}, expected {tensor.block_shape}")
        result[tensor.name] = tensor.from_block(block).copy()
    return result


def assemble_hf_tensors(values: Mapping[str, np.ndarray], held: HfTensors) -> np.ndarray:
    """One parameter's canonical ``[rows, cols]`` array from the HF tensors it holds: the inverse of
    ``split_hf_tensors``. *values* maps each tensor's name to its value, which must have the tensor's shape."""
    names = [tensor.name for tensor in held.tensors]
    blocks = []
    for tensor in held.tensors:
        if tensor.name not in values:
            raise RuntimeError(f"{tensor.name}: missing from values")
        value = np.asarray(values[tensor.name])
        if tuple(value.shape) != tuple(tensor.shape):
            raise RuntimeError(f"{tensor.name}: has shape {list(value.shape)}; the model implies {list(tensor.shape)}")
        blocks.append(tensor.to_block(value))
    if held.from_hf is not None:
        blocks = held.from_hf(*blocks)
    if len(blocks) != len(held.tensors):
        raise RuntimeError(f"{names}: from_hf returned {len(blocks)} blocks, expected {len(held.tensors)}")
    for tensor, block in zip(held.tensors, blocks, strict=True):
        if block.shape != tensor.block_shape:
            raise RuntimeError(f"{tensor.name}: block has shape {block.shape}, expected {tensor.block_shape}")
    if held.is_row_vector:
        return np.concatenate([block.reshape(-1) for block in blocks]).reshape(1, -1)
    return np.concatenate(blocks, axis=0)


# Float dtypes a checkpoint may store weights in; anything else (FP8, int8, packed 4-bit) is a quantized checkpoint.
_FLOAT_DTYPES = ("F32", "BF16", "F16")


class HfCheckpoint:
    """The tensors in a directory of ``.safetensors`` files, by name. Each tensor is read only when asked for.

    *canonical_name* maps a file's tensor name to the name a layout uses (GPT-2's ``transformer.`` prefix, which
    ``save_pretrained`` adds and the hub files lack, say); two tensors that map to one name are refused."""

    def __init__(self, directory: str | os.PathLike, canonical_name: Callable[[str], str] | None = None) -> None:
        from safetensors import safe_open

        files = sorted(Path(directory).glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"No .safetensors files found in {Path(directory)}")
        canonical_name = canonical_name or (lambda name: name)
        self._files = ExitStack()
        self._where: dict[str, tuple[Any, str]] = {}
        try:
            for path in files:
                file = self._files.enter_context(safe_open(str(path), framework="np"))
                for raw in file.keys():
                    name = canonical_name(raw)
                    if name in self._where:
                        raise RuntimeError(f"{raw}: collides with another tensor already read as {name}")
                    self._where[name] = (file, raw)
        except BaseException:
            self._files.close()
            raise
        self.names: frozenset[str] = frozenset(self._where)

    def __enter__(self) -> "HfCheckpoint":
        return self

    def __exit__(self, *exc) -> None:
        self._files.close()

    def shape(self, name: str) -> tuple[int, ...]:
        """The shape of *name*, from the file header. Raises if it is not stored as a float."""
        file, raw = self._where[name]
        header = file.get_slice(raw)
        if (dtype := header.get_dtype()) not in _FLOAT_DTYPES:
            raise RuntimeError(f"{raw}: stored as {dtype}; only {', '.join(_FLOAT_DTYPES)} checkpoints load")
        return tuple(header.get_shape())

    def __getitem__(self, name: str) -> np.ndarray:
        file, raw = self._where[name]
        self.shape(name)
        return np.asarray(file.get_tensor(raw))


@dataclass(frozen=True)
class LoadResult:
    loaded: tuple[str, ...]  # parameters assigned from the checkpoint
    left_at_init: tuple[str, ...]  # parameters of the model the layout does not map
    unused: tuple[str, ...]  # checkpoint tensors no parameter reads

    def __str__(self) -> str:
        lines = [f"Loaded {len(self.loaded)} parameters."]
        if self.left_at_init:
            lines.append(
                f"Left at their initial values: {len(self.left_at_init)} parameters the checkpoint has no tensor for:"
            )
            lines += [f"  - {name}" for name in self.left_at_init]
        if self.unused:
            lines.append(f"Note: {len(self.unused)} checkpoint tensors were not used:")
            lines += [f"  - {name}" for name in self.unused]
        return "\n".join(lines)


def load_hf(
    model: Any,
    layout: Mapping[str, HfTensors],
    directory: str | os.PathLike | HfCheckpoint,
    canonical_name: Callable[[str], str] | None = None,
    aliases: Mapping[str, str] | None = None,
    allow_row_padding: Collection[str] = (),
    slice_rows: Mapping[str, int] | None = None,
) -> LoadResult:
    """Load the HuggingFace checkpoint in *directory* into the parameters of *model* that *layout* maps.

    Each parameter is assembled from its HF tensors (``assemble_hf_tensors``). Parameters named in
    *allow_row_padding* may have fewer rows than the parameter's canonical shape and are zero-padded up to it (e.g. a
    checkpoint vocab smaller than ``config.vocab_size``); all other 2-D parameters must match their canonical shape
    exactly. Parameters named in *slice_rows* take the first ``slice_rows[name]`` rows of a single non-transposed 2-D
    HF tensor (e.g. GPT-2's ``wpe`` cut to ``block_size``). A tensor missing from the files is read under
    ``aliases[name]`` when given (an untied model's ``lm_head.weight`` from a tied checkpoint's embedding, say).

    Presence, float dtype, checkpoint shapes, parameter dtypes, fusion layouts, and canonical shapes are all checked
    before any parameter is written; ``from_hf`` runs per-parameter during streaming load. A parameter of the model
    that *layout* does not map keeps its value and is reported (a LoRA adapter, say).

    Raises:
        FileNotFoundError: *directory* has no .safetensors files.
        LayoutError: a fused parameter is TP-sharded without declaring ``fused_segments``.
        ValueError: a parameter's stored dtype is unsupported, *slice_rows* is invalid, or a fused parameter's declared
            segments disagree with *layout* (``check_fused_layout``).
        RuntimeError: *layout* maps a parameter the model lacks; the checkpoint lacks a tensor; a tensor is not
            stored as a float, or its shape is not the one the model's config implies.
    """
    import ttml
    from ttml.distributed_checkpointing._canonical import from_canonical
    from ttml.distributed_checkpointing._state_dict import (
        MODEL_PREFIX,
        NATIVE,
        check_canonical_fusion,
        collect_model,
        reshard_fsdp_modules,
    )

    fsdp_states = reshard_fsdp_modules(model)
    live = {lt.key[len(MODEL_PREFIX) :]: lt for lt in collect_model(model) if lt.info.role == "param"}
    if unknown := sorted(set(layout) - set(live)):
        raise RuntimeError(f"the layout maps parameters the model does not have: {unknown}")
    aliases = dict(aliases or {})
    pad_allowed = frozenset(allow_row_padding)
    row_slices = dict(slice_rows or {})
    for name, n_rows in row_slices.items():
        if name not in layout:
            raise ValueError(f"{name}: slice_rows names a parameter not in layout")
        held = layout[name]
        if len(held.tensors) != 1 or held.is_row_vector or held.tensors[0].transposed:
            raise ValueError(f"{name}: slice_rows supports only a single non-transposed 2-D HF tensor")
        if n_rows <= 0 or n_rows != held.tensors[0].shape[0]:
            raise ValueError(
                f"{name}: slice_rows={n_rows} must match the layout tensor rows {held.tensors[0].shape[0]}"
            )

    ctx = nullcontext(directory) if isinstance(directory, HfCheckpoint) else HfCheckpoint(directory, canonical_name)
    with ctx as checkpoint:

        def source(name: str) -> str | None:
            if name in checkpoint.names:
                return name
            alias = aliases.get(name)
            return alias if alias in checkpoint.names else None

        missing = sorted(t.name for held in layout.values() for t in held.tensors if source(t.name) is None)
        if missing:
            detail = "".join(f"\n  {name}" for name in missing)
            raise RuntimeError(f"the checkpoint lacks tensors the model needs:{detail}")
        for name, held in layout.items():
            for tensor in held.tensors:
                shape = checkpoint.shape(source(tensor.name))
                if name in row_slices:
                    n_rows = row_slices[name]
                    if len(shape) != 2 or shape[0] < n_rows or shape[1] != tensor.shape[1]:
                        raise RuntimeError(
                            f"{source(tensor.name)}: has shape {list(shape)}; "
                            f"the model's config implies [>= {n_rows}, {tensor.shape[1]}]"
                        )
                elif shape != tuple(tensor.shape):
                    raise RuntimeError(
                        f"{source(tensor.name)}: has shape {list(shape)}; the model's config implies {list(tensor.shape)}"
                    )
        for name, held in layout.items():
            lt = live[name]
            info = lt.info
            if info.dtype not in _LOAD_HF_DTYPES:
                supported = ", ".join(sorted(_LOAD_HF_DTYPES))
                raise ValueError(f"{name}: load_hf supports {supported} parameters, not {info.dtype}")
            check_canonical_fusion(lt.key, info.transform, info.tp_split, fused_name=lt.fused_name)
            check_fused_layout(name, held, info.transform, info.tp_split)
            shape = tuple(int(n) for n in info.canonical_shape)
            if len(shape) < 2 or any(dim != 1 for dim in shape[:-2]):
                raise RuntimeError(f"{name}: expected leading unit dims and rank >= 2, got {list(shape)}")
            rows, cols = shape[-2], shape[-1]
            expected_rows, expected_cols = held.expected_2d_shape
            if held.is_row_vector:
                if (rows, cols) != (1, expected_cols):
                    raise RuntimeError(
                        f"{name}: checkpoint gives shape [1, {expected_cols}], but parameter has canonical shape {list(shape)}"
                    )
            elif (expected_rows > rows or expected_cols != cols) or (name not in pad_allowed and expected_rows != rows):
                raise RuntimeError(
                    f"{name}: checkpoint gives shape [{expected_rows}, {expected_cols}], "
                    f"which does not fit canonical shape {list(shape)}"
                )

        for state in fsdp_states:
            state._cached_shards.clear()
        used: set[str] = set()
        for name, held in layout.items():
            values = {}
            for tensor in held.tensors:
                src = source(tensor.name)
                used.add(src)
                value = checkpoint[src]
                if name in row_slices:
                    value = value[: row_slices[name]]
                values[tensor.name] = value
            array = assemble_hf_tensors(values, held)
            lt = live[name]
            param, info = lt.tensor, lt.info
            canonical_shape = tuple(int(n) for n in info.canonical_shape)
            if array.shape[0] < canonical_shape[-2]:
                array = np.concatenate(
                    [array, np.zeros((canonical_shape[-2] - array.shape[0], array.shape[1]), array.dtype)]
                )
            device = from_canonical(array.reshape(canonical_shape), info.transform, info.global_shape)
            value = param.get_value(NATIVE)
            ttml.autograd.assign_numpy(
                param, device, layout=value.layout, mapper=ttml.Sharding.from_tensor(param).derive_mapper()
            )
            del values, array, device
        unused = tuple(sorted(checkpoint.names - used))
    return LoadResult(
        loaded=tuple(layout),
        left_at_init=tuple(sorted(set(live) - set(layout))),
        unused=unused,
    )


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
    from ttml.distributed_checkpointing import LayoutError
    from ttml.distributed_checkpointing._layouts import fused_segments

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


__all__ = [
    "BlockTransform",
    "HfCheckpoint",
    "HfTensor",
    "HfTensors",
    "LoadResult",
    "assemble_hf_tensors",
    "check_canonical_shape",
    "check_fused_layout",
    "load_hf",
    "split_hf_tensors",
]

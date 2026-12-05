# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Export a ttml model as a HuggingFace model directory, for any model that can say which HF tensors each of its
parameters holds.

A model supplies a *layout*: ``{parameter name: HfTensors}``, the HF tensors one parameter holds as blocks of its rows
(a fused ``qkv`` parameter holds q, k and v) and how their rows are arranged. The layout is built from the model's
config, so it serves a live model and a checkpoint alike. A model's loader owns its layout
(``ttml.models.llama.hf_layout``); this module owns what is the same for every model: splitting a parameter into its
HF tensors, the dtypes, the sharding of the weights into files as ``save_pretrained`` does it, and the config and
tokenizer files copied alongside.

The parameters come in canonical layout (``ttml.distributed_checkpointing``): what a single-device, TP=1 model holds,
without vocab padding. So the same writer exports a model trained with DP, FSDP or TP in-process (``export_hf``), and
a dcp checkpoint on the host with no device (``export_hf_from_checkpoint``).
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import ml_dtypes
import numpy as np

import ttnn

# (blocks, one per source) -> blocks of the same shapes.
BlockTransform = Callable[..., list[np.ndarray]]


@dataclass(frozen=True)
class HfTensor:
    """One tensor of a HuggingFace checkpoint, held as a block of a TTML parameter: a 2-D tensor as a block of its
    rows, a 1-D tensor (a norm weight, a bias) as a block of its one row's columns."""

    name: str  # as HF names it, e.g. "model.layers.0.self_attn.q_proj.weight"
    shape: tuple[int, ...]  # its HF shape: 1-D for norm weights and biases, [out, in] otherwise
    # The parameter holds the tensor transposed: GPT-2's Conv1D stores [in, out] where a linear layer holds [out, in].
    transposed: bool = False

    def __post_init__(self) -> None:
        if self.transposed and len(self.shape) != 2:
            raise ValueError(f"{self.name}: only a 2-D tensor can be held transposed")

    @property
    def rows(self) -> int:
        """The rows it fills in the parameter: a 1-D tensor is part of one row."""
        if len(self.shape) != 2:
            return 1
        return self.shape[1] if self.transposed else self.shape[0]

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
    # The HF blocks -> the parameter's, of the same shapes; None when the parameter holds them as HF does.
    transform: BlockTransform | None = None
    # The parameter's blocks -> the HF ones: the inverse of `transform`.
    inverse: BlockTransform | None = None

    def __post_init__(self) -> None:
        if (self.transform is None) != (self.inverse is None):
            raise ValueError(f"{[t.name for t in self.tensors]}: a transform needs its inverse, to export it back")
        if len({len(t.shape) for t in self.tensors}) > 1:
            raise ValueError(f"{[t.name for t in self.tensors]}: a parameter holds 1-D or 2-D tensors, not both")

    @property
    def is_row_vector(self) -> bool:
        """Whether the tensors are 1-D, laid side by side in the parameter's one row."""
        return len(self.tensors[0].shape) == 1


def split_hf_tensors(array: np.ndarray, held: HfTensors) -> dict[str, np.ndarray]:
    """The HF tensors one parameter holds, from its canonical values: the inverse of how a loader assembles the
    parameter from them. *array* is ``[rows, cols]`` (or the parameter's ``[1, 1, rows, cols]``) and must have exactly
    the tensors' elements: a canonical array carries no vocab padding. 2-D tensors are cut from its rows, 1-D ones from
    its one row. Each tensor is a copy, never a view of *array*."""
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
        if array.ndim != 2 or array.shape[0] != sum(rows):
            raise RuntimeError(f"{names}: need a 2-D array of {sum(rows)} rows, got {array.shape}")
        blocks = np.split(array, np.cumsum(rows)[:-1])
    if held.inverse is not None:
        blocks = held.inverse(*blocks)
    return {tensor.name: tensor.from_block(block).copy() for tensor, block in zip(held.tensors, blocks)}


def assemble_hf_tensors(values: Mapping[str, np.ndarray], held: HfTensors) -> np.ndarray:
    """One parameter's canonical ``[rows, cols]`` array from the HF tensors it holds: the inverse of
    ``split_hf_tensors``. *values* maps each tensor's name to its value, which must have the tensor's shape."""
    blocks = []
    for tensor in held.tensors:
        value = np.asarray(values[tensor.name])
        if tuple(value.shape) != tuple(tensor.shape):
            raise RuntimeError(f"{tensor.name}: has shape {list(value.shape)}; the model implies {list(tensor.shape)}")
        blocks.append(tensor.to_block(value))
    if held.transform is not None:
        blocks = held.transform(*blocks)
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
        from contextlib import ExitStack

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
        return np.asarray(file.get_tensor(raw)).astype(np.float32)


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
    directory: str | os.PathLike,
    canonical_name: Callable[[str], str] | None = None,
    aliases: Mapping[str, str] | None = None,
) -> LoadResult:
    """Load the HuggingFace checkpoint in *directory* into the parameters of *model* that *layout* maps.

    Each parameter is assembled from its HF tensors (``assemble_hf_tensors``) and its rows are zero-padded up to the
    parameter's own (a vocab rounded up to a tile). A tensor missing from the files is read under ``aliases[name]``
    when given (an untied model's ``lm_head.weight`` from a tied checkpoint's embedding, say). Every check runs before
    any parameter is written, so a failed load leaves the model unchanged. A parameter of the model that *layout* does
    not map keeps its value and is reported (a LoRA adapter, say).

    Raises:
        FileNotFoundError: *directory* has no .safetensors files.
        RuntimeError: *layout* maps a parameter the model lacks; the checkpoint lacks a tensor; a tensor is not
            stored as a float, or its shape is not the one the model's config implies.
    """
    import ttml

    parameters = model.parameters()
    if unknown := sorted(set(layout) - set(parameters)):
        raise RuntimeError(f"the layout maps parameters the model does not have: {unknown}")
    aliases = dict(aliases or {})
    with HfCheckpoint(directory, canonical_name) as checkpoint:

        def source(name: str) -> str | None:
            if name in checkpoint.names:
                return name
            alias = aliases.get(name)
            return alias if alias in checkpoint.names else None

        missing = sorted(t.name for held in layout.values() for t in held.tensors if source(t.name) is None)
        if missing:
            detail = "".join(f"\n  {name}" for name in missing)
            raise RuntimeError(f"the checkpoint lacks tensors the model needs:{detail}")
        for held in layout.values():
            for tensor in held.tensors:
                shape = checkpoint.shape(source(tensor.name))
                if shape != tuple(tensor.shape):
                    raise RuntimeError(
                        f"{source(tensor.name)}: has shape {list(shape)}; the model's config implies {list(tensor.shape)}"
                    )
        for name, held in layout.items():
            param = parameters[name]
            shape = tuple(int(n) for n in ttml.Sharding.from_tensor(param).global_shape)
            rows, cols = (shape[-2], shape[-1])
            needed = 1 if held.is_row_vector else sum(t.rows for t in held.tensors)
            width = sum(t.shape[0] for t in held.tensors) if held.is_row_vector else None
            if needed > rows or (width is not None and width != cols):
                raise RuntimeError(f"{name}: the checkpoint gives it {needed} rows, but it has {list(shape)}")

        used: set[str] = set()
        for name, held in layout.items():
            values = {tensor.name: checkpoint[source(tensor.name)] for tensor in held.tensors}
            used.update(source(tensor.name) for tensor in held.tensors)
            array = assemble_hf_tensors(values, held)
            param = parameters[name]
            sharding = ttml.Sharding.from_tensor(param)
            shape = tuple(int(n) for n in sharding.global_shape)
            if array.shape[0] < shape[-2]:
                array = np.concatenate([array, np.zeros((shape[-2] - array.shape[0], array.shape[1]), array.dtype)])
            ttml.autograd.assign_numpy(param, array.reshape(shape), mapper=sharding.derive_mapper())
        unused = tuple(sorted(checkpoint.names - used))
    return LoadResult(
        loaded=tuple(layout),
        left_at_init=tuple(sorted(set(parameters) - set(layout))),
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
        raise ValueError(
            f"{name}: dcp orders its rows as {transform.to_json()}, but the HF layout cuts them into {names} of "
            f"{list(sizes)} rows, which over {shards} TP shards is {expected.to_json()}; the layer's fused_segments "
            f"and the model's HF layout disagree"
        )


# What a model directory needs besides the weights to load with AutoModelForCausalLM / AutoTokenizer.
HF_CONFIG_FILES = (
    "config.json",
    "generation_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "chat_template.jinja",
    # BPE tokenizers (GPT-2, Qwen) ship these as well.
    "added_tokens.json",
    "merges.txt",
    "vocab.json",
)

WEIGHTS_NAME = "model.safetensors"
WEIGHTS_INDEX_NAME = "model.safetensors.index.json"

# A parameter's stored dtype, as numpy writes it. float16 is not stored, but loaders read it, so an explicit
# ``dtype`` may still ask for it.
_STORED_DTYPES = {
    ttnn.DataType.FLOAT32: np.dtype(np.float32),
    ttnn.DataType.BFLOAT16: np.dtype(ml_dtypes.bfloat16),
}
# The same, by the dtype name a dcp checkpoint records.
_CHECKPOINT_DTYPES = {"F32": np.dtype(np.float32), "BF16": np.dtype(ml_dtypes.bfloat16)}
_EXPORT_DTYPES = frozenset((*_STORED_DTYPES.values(), np.dtype(np.float16)))


def _export_dtype(dtype: np.dtype | type | None, stored: set[np.dtype]) -> np.dtype:
    """The numpy dtype to write. *dtype* overrides; otherwise the one dtype the parameters share."""
    if dtype is not None:
        try:
            resolved = np.dtype(dtype)
        except TypeError:
            resolved = None
        if resolved not in _EXPORT_DTYPES:
            names = ", ".join(sorted(item.name for item in _EXPORT_DTYPES))
            raise ValueError(f"dtype must be one of {names}; the loaders read those back. Got {dtype!r}")
        return resolved
    if len(stored) != 1:
        names = ", ".join(sorted(item.name for item in stored)) or "none"
        raise ValueError(f"parameters are stored as {names}; pass dtype to write them as one dtype")
    return next(iter(stored))


def _refuse_unmapped(names: Iterable[str], layout: Mapping[str, HfTensors]) -> None:
    if unmapped := sorted(set(names) - set(layout)):
        detail = "".join(f"\n  {name}" for name in unmapped)
        raise NotImplementedError(
            f"export_hf has no HF tensor to write these parameters to, and would drop them:{detail}"
        )


def write_hf(
    parameters: Iterable[tuple[str, np.ndarray]],
    layout: Mapping[str, HfTensors],
    out_dir: str | os.PathLike,
    dtype: np.dtype | type,
    hf_source_dir: str | os.PathLike | None = None,
    max_shard_size: int | str = "5GB",
) -> Path:
    """Write the canonical *parameters*, ``(name, array)`` pairs, as a HuggingFace model directory.

    Every parameter *layout* maps must come exactly once; each is split into the HF tensors its layout names
    (``split_hf_tensors``) and written as *dtype*. The weights are laid out as ``save_pretrained`` lays them out: one
    ``model.safetensors``, or shards of at most *max_shard_size* (``model-00001-of-00004.safetensors``, ...) with
    ``model.safetensors.index.json``, the shards following *layout*'s order. A shard is written as soon as its tensors
    are in, so the host holds about one shard when the parameters come in *layout*'s order. The config and tokenizer
    files of *hf_source_dir* (the checkpoint the model was loaded from) are copied alongside, so the directory loads
    with ``AutoModelForCausalLM.from_pretrained``. Files of an earlier export in *out_dir* are removed first.
    """
    from huggingface_hub import split_state_dict_into_shards_factory
    from safetensors.numpy import save_file

    written = np.dtype(dtype)
    shapes = {tensor.name: tensor.shape for held in layout.values() for tensor in held.tensors}
    split = split_state_dict_into_shards_factory(
        shapes,
        get_storage_size=lambda shape: int(np.prod(shape)) * written.itemsize,
        filename_pattern="model{suffix}.safetensors",
        max_shard_size=max_shard_size,
    )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    # A previous export's shards would be loaded alongside these.
    stale = [out_path / WEIGHTS_NAME, out_path / WEIGHTS_INDEX_NAME, *out_path.glob("model-*-of-*.safetensors")]
    for path in stale:
        path.unlink(missing_ok=True)

    shards = iter(split.filename_to_tensors.items())
    shard = next(shards, None)
    pending: dict[str, np.ndarray] = {}
    seen: set[str] = set()
    for name, array in parameters:
        if name not in layout:
            raise NotImplementedError(f"{name}: no HF tensor to write it to, and the export would drop it")
        if name in seen:
            raise RuntimeError(f"{name}: given twice")
        seen.add(name)
        for hf_name, value in split_hf_tensors(array, layout[name]).items():
            pending[hf_name] = value.astype(written, copy=False)
        # A shard is complete once all of its tensors are in.
        while shard is not None and all(tensor in pending for tensor in shard[1]):
            filename, names = shard
            tensors = {tensor: pending.pop(tensor) for tensor in names}
            save_file(tensors, str(out_path / filename), metadata={"format": "pt"})
            shard = next(shards, None)
    if missing := sorted(set(layout) - seen):
        raise RuntimeError(f"no values were given for {missing}")
    if split.is_sharded:
        index = {
            "metadata": {"total_parameters": sum(int(np.prod(shape)) for shape in shapes.values()), **split.metadata},
            "weight_map": split.tensor_to_filename,
        }
        (out_path / WEIGHTS_INDEX_NAME).write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
    if hf_source_dir is not None:
        for file_name in HF_CONFIG_FILES:
            source = Path(hf_source_dir) / file_name
            if source.is_file():
                shutil.copy2(source, out_path / file_name)
    return out_path


def export_hf(
    model: Any,
    layout: Mapping[str, HfTensors],
    out_dir: str | os.PathLike,
    hf_source_dir: str | os.PathLike | None = None,
    max_shard_size: int | str = "5GB",
    dtype: np.dtype | type | None = None,
) -> Path:
    """Write the parameters of the live *model* as a HuggingFace model directory (``write_hf``).

    Each parameter is gathered to the host and put in canonical layout first (``canonical_parameters``), so a model
    sharded over DP, FSDP or TP exports the same files as on one device. The weights are written as *dtype* (float32,
    float16, or bfloat16; by default the dtype the parameters are stored in).

    Raises, before anything is written:
        NotImplementedError: the model has a parameter *layout* does not map: the export would drop it.
        ValueError: *dtype* is not float32, float16, or bfloat16; or it was left unset and the parameters are
            stored as more than one dtype, or as a dtype this export cannot write; or a fused parameter's declared
            segments disagree with the HF tensors *layout* cuts it into (``check_fused_layout``).
    """
    from ttml.distributed_checkpointing import canonical_parameters
    from ttml.distributed_checkpointing._state_dict import collect_model

    parameters = model.parameters()
    _refuse_unmapped(parameters, layout)
    infos = {live.key[len("model/") :]: live.info for live in collect_model(model) if live.info.role == "param"}
    for name in parameters:
        if name in layout:
            check_fused_layout(name, layout[name], infos[name].transform, infos[name].tp_split)
    stored: set[np.dtype] = set()
    if dtype is None:
        for name in layout:
            param_dtype = parameters[name].dtype()
            if (numpy_dtype := _STORED_DTYPES.get(param_dtype)) is None:
                raise ValueError(
                    f"{name}: stored as {param_dtype}; pass dtype to export it as float32, float16, or bfloat16"
                )
            stored.add(numpy_dtype)
    written = _export_dtype(dtype, stored)
    # In the order canonical_parameters gives them, so each shard is written as soon as it is complete.
    ordered = {name: layout[name] for name in parameters if name in layout}
    return write_hf(
        canonical_parameters(model, names=ordered), ordered, out_dir, written, hf_source_dir, max_shard_size
    )


def export_hf_from_checkpoint(
    ckpt_dir: str | os.PathLike,
    layout: Mapping[str, HfTensors],
    out_dir: str | os.PathLike,
    hf_source_dir: str | os.PathLike | None = None,
    max_shard_size: int | str = "5GB",
    dtype: np.dtype | type | None = None,
) -> Path:
    """Write the model parameters of the dcp checkpoint at *ckpt_dir* as a HuggingFace model directory, on the host
    with no device: the offline counterpart of ``export_hf``, for a run sharded over many devices or hosts. *layout*
    is the model's, built from its config. By default the weights keep the dtype they were saved in. A fused
    parameter's segments, as the checkpoint recorded them, must agree with *layout* (``check_fused_layout``)."""
    from ttml.distributed_checkpointing import iter_canonical, read_index

    prefix = "model/"
    params = {
        key[len(prefix) :]: entry
        for key, entry in read_index(str(ckpt_dir)).entries.items()
        if key.startswith(prefix) and entry.role == "param"
    }
    _refuse_unmapped(params, layout)
    if missing := sorted(set(layout) - set(params)):
        raise RuntimeError(f"the checkpoint has no parameters {missing}")
    for name, held in layout.items():
        check_fused_layout(name, held, params[name].transform, params[name].tp_split)
    stored: set[np.dtype] = set()
    if dtype is None:
        for name in layout:
            if (numpy_dtype := _CHECKPOINT_DTYPES.get(params[name].dtype)) is None:
                raise ValueError(f"{name}: saved as {params[name].dtype}; pass dtype to export it")
            stored.add(numpy_dtype)
    written = _export_dtype(dtype, stored)
    ordered = {name: layout[name] for name in sorted(layout)}  # iter_canonical gives the keys sorted
    return write_hf(iter_canonical(str(ckpt_dir)), ordered, out_dir, written, hf_source_dir, max_shard_size)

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
import tempfile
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

    def __post_init__(self) -> None:
        if len(self.shape) not in (1, 2):
            raise ValueError(f"{self.name}: expected a 1-D or 2-D HF tensor shape, got {self.shape}")
        if any(dim <= 0 for dim in self.shape):
            raise ValueError(f"{self.name}: HF tensor shape dims must be positive, got {self.shape}")

    @property
    def rows(self) -> int:
        """The rows it fills in the parameter: a 1-D tensor is part of one row."""
        return self.shape[0] if len(self.shape) == 2 else 1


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
        if not self.tensors:
            raise ValueError("HfTensors requires at least one HfTensor")
        if (self.transform is None) != (self.inverse is None):
            raise ValueError(f"{[t.name for t in self.tensors]}: a transform needs its inverse, to export it back")
        if len({len(t.shape) for t in self.tensors}) > 1:
            raise ValueError(f"{[t.name for t in self.tensors]}: a parameter holds 1-D or 2-D tensors, not both")
        if not self.is_row_vector and len({t.shape[1] for t in self.tensors}) > 1:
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
        return sum(tensor.rows for tensor in self.tensors), self.tensors[0].shape[1]


def _check_canonical_shape(name: str, held: HfTensors, canonical_shape: Sequence[int]) -> None:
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
        cols = held.tensors[0].shape[1]
        if array.ndim != 2 or array.shape[0] != sum(rows):
            raise RuntimeError(f"{names}: need a 2-D array of {sum(rows)} rows, got {array.shape}")
        if array.shape[1] != cols:
            raise RuntimeError(f"{names}: need a 2-D array of shape {(sum(rows), cols)}, got {array.shape}")
        blocks = np.split(array, np.cumsum(rows)[:-1])
    if held.inverse is not None:
        blocks = held.inverse(*blocks)
    if len(blocks) != len(held.tensors):
        raise RuntimeError(f"{names}: inverse returned {len(blocks)} blocks, expected {len(held.tensors)}")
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
    with ``AutoModelForCausalLM.from_pretrained``. Output files are staged and moved into *out_dir* only after all
    shards succeed, replacing any earlier export's weights.
    """
    from huggingface_hub import split_state_dict_into_shards_factory
    from safetensors.numpy import save_file

    written = _export_dtype(dtype, set())
    if not layout:
        raise ValueError("layout must map at least one parameter")
    shapes: dict[str, tuple[int, ...]] = {}
    for held in layout.values():
        for tensor in held.tensors:
            if tensor.name in shapes:
                raise ValueError(f"duplicate HF tensor name in layout: {tensor.name}")
            shapes[tensor.name] = tensor.shape

    out_path = Path(out_dir)
    if out_path.exists() and not out_path.is_dir():
        raise NotADirectoryError(f"out_dir exists and is not a directory: {out_path}")
    source_dir: Path | None = None
    if hf_source_dir is not None:
        source_dir = Path(hf_source_dir)
        if not source_dir.is_dir():
            raise FileNotFoundError(f"hf_source_dir does not exist or is not a directory: {source_dir}")
        if out_path.resolve() == source_dir.resolve():
            raise ValueError(f"out_dir and hf_source_dir must be different directories: {out_path}")

    split = split_state_dict_into_shards_factory(
        shapes,
        get_storage_size=lambda shape: int(np.prod(shape)) * written.itemsize,
        filename_pattern="model{suffix}.safetensors",
        max_shard_size=max_shard_size,
    )

    resolved_out = out_path.resolve()
    staging_parent = resolved_out if resolved_out.is_dir() else resolved_out.parent
    staging_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=staging_parent, prefix=".hf_export_") as staging:
        staging_path = Path(staging)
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
                del value
            del array
            # A shard is complete once all of its tensors are in.
            while shard is not None and all(tensor in pending for tensor in shard[1]):
                filename, names = shard
                tensors = {tensor: pending.pop(tensor) for tensor in names}
                save_file(tensors, str(staging_path / filename), metadata={"format": "pt"})
                del tensors
                shard = next(shards, None)
        if missing := sorted(set(layout) - seen):
            raise RuntimeError(f"no values were given for {missing}")
        if shard is not None or pending:
            raise RuntimeError(f"incomplete shard write: remaining shard={shard}, pending={sorted(pending)}")
        if split.is_sharded:
            index = {
                "metadata": {
                    "total_parameters": sum(int(np.prod(shape)) for shape in shapes.values()),
                    **split.metadata,
                },
                "weight_map": split.tensor_to_filename,
            }
            (staging_path / WEIGHTS_INDEX_NAME).write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
        if source_dir is not None:
            for file_name in HF_CONFIG_FILES:
                source = source_dir / file_name
                if source.is_file():
                    shutil.copy2(source, staging_path / file_name)

        out_path.mkdir(parents=True, exist_ok=True)
        staged_files = list(staging_path.iterdir())
        new_names = {staged_file.name for staged_file in staged_files}
        # A previous export's shards would be loaded alongside these.
        stale = list(
            dict.fromkeys(
                [out_path / WEIGHTS_NAME, out_path / WEIGHTS_INDEX_NAME, *out_path.glob("model-*-of-*.safetensors")]
            )
        )
        backup_path = staging_path / ".backup"
        backup_path.mkdir()
        backed_up: list[tuple[Path, Path]] = []
        installed: list[Path] = []
        try:
            for staged_file in staged_files:
                target = out_path / staged_file.name
                existed = target.exists() or target.is_symlink()
                if existed:
                    backup = backup_path / staged_file.name
                    os.replace(target, backup)
                    backed_up.append((backup, target))
                os.replace(staged_file, target)
                if not existed:
                    installed.append(target)
            for path in stale:
                if path.name not in new_names and (path.exists() or path.is_symlink()):
                    backup = backup_path / path.name
                    os.replace(path, backup)
                    backed_up.append((backup, path))
        except BaseException:
            for target in reversed(installed):
                target.unlink(missing_ok=True)
            for backup, target in reversed(backed_up):
                os.replace(backup, target)
            raise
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
    sharded over DP, FSDP or TP exports the same files as on one device. Intended for single-process (or rank-0)
    export; for multi-host or multi-rank jobs, save a dcp checkpoint and use ``export_hf_from_checkpoint``. The weights
    are written as *dtype* (float32, float16, or bfloat16; by default the dtype the parameters are stored in).

    Raises, before anything is written:
        NotImplementedError: the model has a parameter *layout* does not map: the export would drop it.
        RuntimeError: *layout* names a parameter the model lacks, or a parameter's canonical shape disagrees with
            *layout*.
        ValueError: *dtype* is not float32, float16, or bfloat16; or it was left unset and the parameters are
            stored as more than one dtype, or as a dtype this export cannot write; or a fused parameter's declared
            segments disagree with the HF tensors *layout* cuts it into (``check_fused_layout``).
    """
    from ttml.distributed_checkpointing import canonical_parameters
    from ttml.distributed_checkpointing._state_dict import MODEL_PREFIX, collect_model, reshard_fsdp_modules

    reshard_fsdp_modules(model)
    parameters = model.parameters()
    _refuse_unmapped(parameters, layout)
    if missing := sorted(set(layout) - set(parameters)):
        raise RuntimeError(f"the model has no parameters {missing}")
    infos = {live.key[len(MODEL_PREFIX) :]: live.info for live in collect_model(model) if live.info.role == "param"}
    for name in parameters:
        held = layout[name]
        check_fused_layout(name, held, infos[name].transform, infos[name].tp_split)
        _check_canonical_shape(name, held, infos[name].canonical_shape)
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
    ordered = {name: layout[name] for name in parameters}
    return write_hf(
        canonical_parameters(model, names=ordered), ordered, out_dir, written, hf_source_dir, max_shard_size
    )


def export_hf_from_checkpoint(
    ckpt_dir: str | os.PathLike,
    layout: Mapping[str, HfTensors] | Callable[[Iterable[str]], Mapping[str, HfTensors]],
    out_dir: str | os.PathLike,
    hf_source_dir: str | os.PathLike | None = None,
    max_shard_size: int | str = "5GB",
    dtype: np.dtype | type | None = None,
) -> Path:
    """Write the model parameters of the dcp checkpoint at *ckpt_dir* as a HuggingFace model directory, on the host
    with no device: the offline counterpart of ``export_hf``, for a run sharded over many devices or hosts. *layout*
    is the model's, built from its config (either a mapping or a callable ``parameter_names -> layout``). By default
    the weights keep the dtype they were saved in. A fused parameter's segments, as the checkpoint recorded them, must
    agree with *layout* (``check_fused_layout``)."""
    from ttml.distributed_checkpointing import iter_canonical, read_index
    from ttml.distributed_checkpointing._state_dict import MODEL_PREFIX

    params = {
        key[len(MODEL_PREFIX) :]: entry
        for key, entry in read_index(str(ckpt_dir)).entries.items()
        if key.startswith(MODEL_PREFIX) and entry.role == "param"
    }
    resolved_layout = layout(params) if callable(layout) else layout
    _refuse_unmapped(params, resolved_layout)
    if missing := sorted(set(resolved_layout) - set(params)):
        raise RuntimeError(f"the checkpoint has no parameters {missing}")
    for name, held in resolved_layout.items():
        check_fused_layout(name, held, params[name].transform, params[name].tp_split)
        _check_canonical_shape(name, held, params[name].canonical_shape)
    stored: set[np.dtype] = set()
    if dtype is None:
        for name in resolved_layout:
            if (numpy_dtype := _CHECKPOINT_DTYPES.get(params[name].dtype)) is None:
                raise ValueError(f"{name}: saved as {params[name].dtype}; pass dtype to export it")
            stored.add(numpy_dtype)
    written = _export_dtype(dtype, stored)
    ordered = {name: resolved_layout[name] for name in sorted(resolved_layout)}  # iter_canonical gives the keys sorted
    return write_hf(iter_canonical(str(ckpt_dir)), ordered, out_dir, written, hf_source_dir, max_shard_size)

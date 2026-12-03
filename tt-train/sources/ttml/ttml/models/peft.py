# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""LoRA adapters between ttml and HuggingFace PEFT (``adapter_config.json`` + ``adapter_model.safetensors``).

A model's HF layout (``ttml.models.llama.hf_layout``, ...) says which HF tensors each base weight holds as row
blocks, and how their rows map to the weight's (Llama permutes q's and k's for RoPE: ``W = M @ W_hf``). A LoRA layer
adapts one such weight:

- With ``LoraBlocks`` (``ttml.modules.LoraBlocks``) each adapted projection has its own adapter, so the layer's
  ``(A, B)`` is exactly one PEFT adapter per adapted projection: ``A`` (``[n*r, in]``) stacks their ``A_i``, and
  ``B`` (``[out, r]``) holds each ``B_i`` in its projection's rows (zero for a projection that isn't adapted).
- Without, the layer has one adapter over all its rows: its projections share ``A``, which PEFT gives each of them
  a copy of. Reading such an adapter back needs the copies to be equal.

``B``'s rows are mapped as the weight's are, since ``M @ W_hf + s * B @ A == M @ (W_hf + s * M^-1 @ B @ A)``: the
layout's ``inverse`` takes ``B`` to PEFT's and its ``transform`` back. So a layout that maps more than rows (GPT-2's
transposed Conv1D weights) can't hold an adapter.

The adapter is written from canonical arrays (``ttml.distributed_checkpointing.canonical_parameters``) and read back
through ``assign_canonical``, so a TP model writes the adapter a single-device one does. ``export_peft_from_checkpoint``
writes it from a dcp checkpoint on the host, with no device. Both check that ``B``'s row order, as the fused layer
declares it to dcp, is the one the HF layout cuts it by (``ttml.models.hf.check_fused_layout``).
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .hf import HfTensors, check_fused_layout

PEFT_PREFIX = "base_model.model."
ADAPTER_CONFIG_NAME = "adapter_config.json"
ADAPTER_WEIGHTS_NAME = "adapter_model.safetensors"


@dataclass(frozen=True)
class LoraLayer:
    """One LoRA layer of a model, as PEFT sees it."""

    a: str  # the name of its lora_A in model.parameters()
    b: str  # lora_B's
    held: HfTensors  # the HF tensors the adapted base weight holds
    adapted: tuple[bool, ...]  # which of them have an adapter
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


def _adapted_weight(prefix: str, layout: Mapping[str, HfTensors]) -> tuple[str, HfTensors]:
    """The layout entry of the base weight the LoRA layer at *prefix* adapts. A wrapper like ``LoraModel`` renames the
    parameters, so the two are matched by the path their names end with. Only a weight that holds its HF tensors as
    row blocks can hold a PEFT adapter."""
    by_path = {key.split("/", 1)[1]: key for key in layout}
    parts = f"{prefix}/weight".split("/")
    key = next((by_path["/".join(parts[i:])] for i in range(1, len(parts)) if "/".join(parts[i:]) in by_path), None)
    if key is None:
        raise ValueError(f"{prefix}: LoRA adapts a weight the model's HF layout does not map")
    held = layout[key]
    if held.is_row_vector or any(t.transposed for t in held.tensors) or held.transform and not held.inverse:
        raise ValueError(f"{key}: holds its HF tensors as more than row blocks, so it can't hold a PEFT adapter")
    return key, held


def lora_layers(model: Any, layout: Mapping[str, HfTensors]) -> list[LoraLayer]:
    """Every LoRA layer of *model* (a module with ``lora_A``, ``lora_B`` and the base ``weight``), with what its base
    weight holds per *layout*. A wrapper like ``LoraModel`` renames the parameters; a layer is matched to its layout
    entry by the path the two names end with."""
    params = model.parameters()
    root = next(iter(params)).split("/", 1)[0]
    layers = []
    for path, module in model.named_modules():
        lora_a, lora_b = getattr(module, "lora_A", None), getattr(module, "lora_B", None)
        if lora_a is None or lora_b is None or getattr(module, "weight", None) is None:
            continue
        prefix = "/".join([root, *path.split(".")]) if path else root
        key, held = _adapted_weight(prefix, layout)
        rank = int(lora_b.tensor.shape()[-1])
        blocks = getattr(module, "blocks", None)
        if blocks is None:
            adapted, shared = (True,) * len(held.tensors), True
        else:
            if blocks.rows != tuple(t.rows for t in held.tensors):
                raise ValueError(f"{prefix}: LoraBlocks rows {blocks.rows} are not the rows of {key}'s HF tensors")
            adapted, shared = blocks.adapted, False
        layers.append(LoraLayer(f"{prefix}/lora_A", f"{prefix}/lora_B", held, adapted, shared, rank, module.scaling))
    if not layers:
        raise ValueError("the model has no LoRA layers")
    return layers


def _two_d(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array)
    return array.reshape(array.shape[-2:]) if array.ndim > 2 else array


def lora_to_peft(a: np.ndarray, b: np.ndarray, layer: LoraLayer) -> dict[str, np.ndarray]:
    """One LoRA layer's canonical ``(lora_A, lora_B)`` -> the PEFT tensors of the HF projections it adapts."""
    a, b = _two_d(a), _two_d(b)
    tensors = layer.held.tensors
    rows, rank = [t.rows for t in tensors], layer.rank
    if b.shape != (sum(rows), rank):
        raise ValueError(f"{layer.b}: shape {b.shape}; {[t.name for t in tensors]} need {(sum(rows), rank)}")
    slots = 1 if layer.shared_a else sum(layer.adapted)
    if a.shape[0] != slots * rank:
        raise ValueError(f"{layer.a}: {a.shape[0]} rows for {slots} adapter(s) of rank {rank}")
    b_blocks = np.split(b, np.cumsum(rows)[:-1])
    if layer.held.inverse is not None:
        b_blocks = layer.held.inverse(*b_blocks)
    out, slot = {}, 0
    for tensor, b_block, has_adapter in zip(tensors, b_blocks, layer.adapted):
        if not has_adapter:
            continue
        key_a, key_b = peft_keys(tensor.name)
        a_block = a if layer.shared_a else a[slot * rank : (slot + 1) * rank]
        out[key_a] = np.ascontiguousarray(a_block)
        out[key_b] = np.ascontiguousarray(b_block)
        slot += 1
    return out


def peft_to_lora(tensors: Mapping[str, np.ndarray], layer: LoraLayer) -> tuple[np.ndarray, np.ndarray]:
    """The PEFT tensors of the HF projections one LoRA layer adapts -> its canonical ``(lora_A, lora_B)``, float32.

    A layer without ``LoraBlocks`` shares one ``A``, so its projections' ``A``s must be equal (as this module writes
    them); an adapter trained per projection loads only into a model with ``LoraBlocks``."""
    rank, in_features = layer.rank, layer.held.tensors[0].shape[1]
    a_blocks, b_blocks = [], []
    for tensor, has_adapter in zip(layer.held.tensors, layer.adapted):
        if not has_adapter:
            b_blocks.append(np.zeros((tensor.rows, rank), dtype=np.float32))
            continue
        key_a, key_b = peft_keys(tensor.name)
        a_i, b_i = np.asarray(tensors[key_a], dtype=np.float32), np.asarray(tensors[key_b], dtype=np.float32)
        for key, value, shape in ((key_a, a_i, (rank, in_features)), (key_b, b_i, (tensor.rows, rank))):
            if value.shape != shape:
                raise ValueError(f"{key}: has shape {value.shape}, the model's adapter needs {shape}")
        a_blocks.append(a_i)
        b_blocks.append(b_i)
    if layer.shared_a:
        if any(not np.array_equal(a_blocks[0], other) for other in a_blocks[1:]):
            names = [t.name for t, has in zip(layer.held.tensors, layer.adapted) if has]
            raise ValueError(
                f"{names}: the adapter has a different A per projection, but {layer.a} is one A for all of them; "
                f"load it into a model with LoraBlocks on this layer (target_blocks)"
            )
        a = a_blocks[0]
    else:
        a = np.concatenate(a_blocks, axis=0)
    if layer.held.transform is not None:
        b_blocks = layer.held.transform(*b_blocks)
    return a, np.concatenate(b_blocks, axis=0)


def _alpha(rank: int, scaling: float, use_rslora: bool) -> float:
    return scaling * (math.sqrt(rank) if use_rslora else rank)


def _target_modules(layers: Sequence[LoraLayer]) -> list[str]:
    """PEFT's ``target_modules``: the projections' leaf names when every layer adapts the same ones, else their full
    module names, so PEFT adapts exactly the modules the adapter has weights for."""
    names = [t.name for layer in layers for t, has in zip(layer.held.tensors, layer.adapted) if has]
    modules = sorted({name.removesuffix(".weight") for name in names})
    leaves = sorted({_leaf(name) for name in names})
    # The leaf names say the same exactly when every module with one of those leaf names has an adapter.
    every = {t.name.removesuffix(".weight") for layer in layers for t in layer.held.tensors if _leaf(t.name) in leaves}
    return leaves if every == set(modules) else modules


def adapter_config(
    layers: Sequence[LoraLayer],
    base_model_name_or_path: str,
    use_rslora: bool = False,
    lora_dropout: float = 0.0,
    revision: str | None = None,
    task_type: str = "CAUSAL_LM",
) -> dict[str, Any]:
    """The ``adapter_config.json`` ``PeftModel.save_pretrained`` writes for *layers*, which must share a rank and a
    scaling (PEFT's per-module ``rank_pattern`` / ``alpha_pattern`` are not supported)."""
    ranks = {layer.rank for layer in layers}
    scalings = {round(layer.scaling, 9) for layer in layers}
    if len(ranks) != 1 or len(scalings) != 1:
        raise ValueError(f"the LoRA layers mix ranks {sorted(ranks)} or scalings {sorted(scalings)}")
    rank, scaling = ranks.pop(), layers[0].scaling
    alpha = _alpha(rank, scaling, use_rslora)
    return {
        "peft_type": "LORA",
        "task_type": task_type,
        "base_model_name_or_path": base_model_name_or_path,
        "revision": revision,
        "r": rank,
        "lora_alpha": int(alpha) if float(alpha).is_integer() else alpha,
        "lora_dropout": lora_dropout,
        "target_modules": _target_modules(layers),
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


def export_peft(
    model: Any,
    layout: Mapping[str, HfTensors],
    out_dir: str | os.PathLike,
    base_model_name_or_path: str,
    use_rslora: bool = False,
    lora_dropout: float = 0.0,
    revision: str | None = None,
    dtype: np.dtype | type = np.float32,
) -> Path:
    """Write the LoRA adapters of the live *model* as a PEFT adapter directory, which ``PeftModel.from_pretrained``
    loads onto the HF model *base_model_name_or_path*. Each adapter is gathered in canonical layout first, so any
    DP/FSDP/TP layout writes the same files. *use_rslora* says how the layers' scaling was computed, so that
    ``lora_alpha`` comes out as the run configured it. A ``B`` whose row order disagrees with the layout is refused
    before anything is written (``check_fused_layout``)."""
    from ttml.distributed_checkpointing import canonical_parameters
    from ttml.distributed_checkpointing._state_dict import collect_model

    if not base_model_name_or_path:
        raise ValueError("base_model_name_or_path is required: PEFT loads an adapter onto that model")
    layers = lora_layers(model, layout)
    infos = {live.key[len("model/") :]: live.info for live in collect_model(model) if live.info.role == "param"}
    for layer in layers:
        check_fused_layout(layer.b, layer.held, infos[layer.b].transform, infos[layer.b].tp_split)
    config = adapter_config(layers, base_model_name_or_path, use_rslora, lora_dropout, revision)
    arrays = dict(canonical_parameters(model, names=[name for layer in layers for name in (layer.a, layer.b)]))
    return _write_adapter(layers, arrays, config, out_dir, dtype)


def export_peft_from_checkpoint(
    ckpt_dir: str | os.PathLike,
    layout: Mapping[str, HfTensors],
    out_dir: str | os.PathLike,
    base_model_name_or_path: str,
    target_modules: Iterable[str],
    lora_alpha: float,
    use_rslora: bool = False,
    lora_dropout: float = 0.0,
    revision: str | None = None,
    dtype: np.dtype | type = np.float32,
) -> Path:
    """Write the LoRA adapters in the dcp checkpoint at *ckpt_dir* as a PEFT adapter directory, on the host with no
    device: the offline counterpart of ``export_peft``, for a LoRA run's checkpoint (a ``trainable_only`` save holds
    just its adapters). *layout* is the base model's HF layout, built from its config.

    A checkpoint holds the adapters' weights but not what they adapt, so the caller names the HF projections the run
    targeted (*target_modules*: ``q_proj``, ``v_proj``, ..., as ``lora_targets`` takes them) and its *lora_alpha*. A
    fused layer's ``lora_A`` rows tell whether it had an adapter per projection (``LoraBlocks``) or one ``A`` they
    share. Every check runs, and every name is matched, before any tensor is read."""
    from ttml.distributed_checkpointing import iter_canonical, read_index

    if not base_model_name_or_path:
        raise ValueError("base_model_name_or_path is required: PEFT loads an adapter onto that model")
    entries = {
        key[len("model/") :]: entry
        for key, entry in read_index(str(ckpt_dir)).entries.items()
        if key.startswith("model/") and entry.role == "param"
    }
    wanted = set(target_modules)
    layers: list[LoraLayer] = []
    seen: set[str] = set()
    for name in sorted(entries):
        if not name.endswith("/lora_A"):
            continue
        prefix = name[: -len("/lora_A")]
        b_name = f"{prefix}/lora_B"
        if b_name not in entries:
            raise ValueError(f"{prefix}: the checkpoint holds its lora_A but no lora_B")
        key, held = _adapted_weight(prefix, layout)
        adapted = tuple(_leaf(t.name) in wanted for t in held.tensors)
        projections = [_leaf(t.name) for t in held.tensors]
        rank = int(entries[b_name].canonical_shape[-1])
        slots, rest = divmod(int(entries[name].canonical_shape[-2]), rank)
        if not rest and slots == 1 and all(adapted):
            shared = True  # one adapter over every row: a single projection, or a fused layer's shared A
        elif not rest and len(held.tensors) > 1 and slots == sum(adapted):
            shared = False  # an adapter per adapted projection (LoraBlocks)
        else:
            raise ValueError(
                f"{prefix}: lora_A has {entries[name].canonical_shape[-2]} rows for adapters of rank {rank} on "
                f"{projections}, which target_modules {sorted(wanted)} do not match"
            )
        check_fused_layout(b_name, held, entries[b_name].transform, entries[b_name].tp_split)
        seen.update(p for p, has in zip(projections, adapted) if has)
        scaling = lora_alpha / (math.sqrt(rank) if use_rslora else rank)
        layers.append(LoraLayer(name, b_name, held, adapted, shared, rank, scaling))
    if not layers:
        raise ValueError(f"{ckpt_dir} holds no LoRA adapters")
    if unknown := sorted(wanted - seen):
        raise ValueError(f"target_modules names {unknown}, which no adapter in the checkpoint adapts")
    config = adapter_config(layers, base_model_name_or_path, use_rslora, lora_dropout, revision)
    arrays = dict(iter_canonical(str(ckpt_dir), names=[name for layer in layers for name in (layer.a, layer.b)]))
    return _write_adapter(layers, arrays, config, out_dir, dtype)


def _write_adapter(
    layers: Sequence[LoraLayer], arrays: Mapping[str, np.ndarray], config: Mapping[str, Any], out_dir, dtype
) -> Path:
    """``adapter_model.safetensors`` and ``adapter_config.json`` in *out_dir*, from canonical ``(lora_A, lora_B)``."""
    from safetensors.numpy import save_file

    tensors: dict[str, np.ndarray] = {}
    for layer in layers:
        for key, value in lora_to_peft(arrays[layer.a], arrays[layer.b], layer).items():
            tensors[key] = value.astype(np.dtype(dtype))
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_path / ADAPTER_WEIGHTS_NAME), metadata={"format": "pt"})
    (out_path / ADAPTER_CONFIG_NAME).write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    return out_path


def with_peft_prefix(tensors: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """*tensors* named as ``save_pretrained`` names them: some tools leave off the ``base_model.model.`` prefix."""
    return {key if key.startswith(PEFT_PREFIX) else PEFT_PREFIX + key: value for key, value in tensors.items()}


def _check_config(config: Mapping[str, Any], layers: Sequence[LoraLayer], base_model: str | None) -> None:
    if config.get("peft_type", "LORA") != "LORA":
        raise ValueError(f"not a LoRA adapter: peft_type {config.get('peft_type')!r}")
    for key in ("rank_pattern", "alpha_pattern"):
        if config.get(key):
            raise ValueError(f"the adapter sets {key}; per-module ranks and alphas are not supported")
    if config.get("fan_in_fan_out") or config.get("use_dora") or config.get("bias", "none") != "none":
        raise ValueError("the adapter uses fan_in_fan_out, DoRA or trained biases, which these layers don't have")
    if base_model is not None and config.get("base_model_name_or_path") != base_model:
        raise ValueError(
            f"the adapter is for {config.get('base_model_name_or_path')!r}, not the model it is loaded onto "
            f"({base_model!r})"
        )
    rank, use_rslora = int(config["r"]), bool(config.get("use_rslora", False))
    scaling = float(config["lora_alpha"]) / (math.sqrt(rank) if use_rslora else rank)
    for layer in layers:
        if layer.rank != rank or not math.isclose(layer.scaling, scaling, rel_tol=1e-6):
            raise ValueError(
                f"{layer.a}: rank {layer.rank} and scaling {layer.scaling}; the adapter has rank {rank} and "
                f"scaling {scaling}"
            )


def load_peft(
    model: Any,
    layout: Mapping[str, HfTensors],
    adapter_dir: str | os.PathLike,
    base_model_name_or_path: str | None = None,
) -> None:
    """Load the PEFT adapter in *adapter_dir* into the LoRA layers of the live *model*, the inverse of
    ``export_peft``. The adapter's rank and scaling must be the layers', its tensors exactly theirs, and with
    *base_model_name_or_path* it must be for that base model. Every check runs before any parameter is written."""
    from safetensors.numpy import load_file

    from ttml.distributed_checkpointing import assign_canonical

    adapter_path = Path(adapter_dir)
    config = json.loads((adapter_path / ADAPTER_CONFIG_NAME).read_text())
    layers = lora_layers(model, layout)
    _check_config(config, layers, base_model_name_or_path)
    tensors = with_peft_prefix(load_file(str(adapter_path / ADAPTER_WEIGHTS_NAME)))
    expected = {
        key
        for layer in layers
        for tensor, has_adapter in zip(layer.held.tensors, layer.adapted)
        if has_adapter
        for key in peft_keys(tensor.name)
    }
    missing, unexpected = sorted(expected - tensors.keys()), sorted(tensors.keys() - expected)
    if missing or unexpected:
        raise ValueError(
            f"the adapter's tensors are not the model's LoRA layers' (missing {missing[:4]}, "
            f"unexpected {unexpected[:4]})"
        )
    arrays = {}
    for layer in layers:
        arrays[layer.a], arrays[layer.b] = peft_to_lora(tensors, layer)
    assign_canonical(model, arrays)


def lora_targets(
    layout: Mapping[str, HfTensors], hf_modules: Iterable[str], per_projection: bool = True
) -> tuple[list[str], dict[str, Any]]:
    """``(target_modules, target_blocks)`` for ``ttml.modules.LoraConfig`` that adapt the HF projections named
    *hf_modules* (``q_proj``, ``v_proj``, ...) of a model with HF layout *layout*.

    A fused layer gets ``LoraBlocks``, an adapter per projection as PEFT has, when *per_projection* (the default: a
    single-device ``LinearLayer`` or a tensor-parallel ``ColumnParallelLinear``); otherwise one adapter over all its
    rows, which then needs every projection it holds named. Module names are relative to the model ``LoraModel``
    wraps."""
    from ttml.modules import LoraBlocks

    wanted = set(hf_modules)
    targets, blocks, seen = [], {}, set()
    for key, held in layout.items():
        adapted = tuple(_leaf(t.name) in wanted for t in held.tensors)
        if not any(adapted):
            continue
        seen.update(_leaf(t.name) for t, has in zip(held.tensors, adapted) if has)
        module = key.split("/", 1)[1].removesuffix("/weight").replace("/", ".")
        pattern = rf"^{re.escape(module)}$"
        targets.append(pattern)
        if len(held.tensors) > 1:
            if per_projection:
                blocks[pattern] = LoraBlocks(tuple(t.rows for t in held.tensors), adapted)
            elif not all(adapted):
                names = [_leaf(t.name) for t in held.tensors]
                raise ValueError(f"{key} fuses {names}: without an adapter per projection, name all of them or none")
    if unknown := sorted(wanted - seen):
        raise ValueError(f"the model has no HF projections named {unknown}")
    return targets, blocks

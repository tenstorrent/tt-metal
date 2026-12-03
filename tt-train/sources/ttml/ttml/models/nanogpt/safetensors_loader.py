# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""HuggingFace GPT-2 safetensors I/O for the Python NanoGPT model, through one HF <-> ttml table (``hf_layout``).

GPT-2 uses Conv1D layers, which store a weight as ``[in, out]`` where a linear layer holds ``[out, in]``, so those
weights are held transposed. The table names tensors as the GPT-2 hub files do (``h.0.attn.c_attn.weight``);
``save_pretrained`` adds a ``transformer.`` prefix, which the loader drops.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable

import numpy as np

import ttml

from .. import WeightTyingType
from ..hf import HfCheckpoint, HfTensor, HfTensors, LoadResult, export_hf, export_hf_from_checkpoint, load_hf

_PREFIX = "transformer."


def _canonical_name(name: str) -> str:
    return name.removeprefix(_PREFIX)


def hf_layout(config, parameter_names: Iterable[str] | None = None, vocab_size: int | None = None, root="NanoGPT"):
    """Map each parameter of a ``NanoGPT`` built from *config* to the HF GPT-2 tensor it holds.

    Conv1D weights (``c_attn``, ``c_proj``, ``c_fc``) are held transposed. A tied model's one embedding parameter
    goes by the name *parameter_names* gives it (``fc``, which the model walks first, by default) and holds
    ``wte.weight``; an untied model's ``fc`` holds ``lm_head.weight``. *vocab_size* overrides ``config.vocab_size``
    for a checkpoint whose vocab the model rounds up. A model with ``positional_embedding_type="fixed"`` has no
    ``wpe`` to hold, and one with ``bias=False`` no biases.
    """
    names = set(parameter_names) if parameter_names is not None else None
    n, vocab = config.n_embd, vocab_size or config.vocab_size

    def held(name: str, shape: tuple[int, ...], transposed: bool = False) -> HfTensors:
        return HfTensors((HfTensor(name, shape, transposed=transposed),))

    layout: dict[str, HfTensors] = {}
    if config.weight_tying == WeightTyingType.Enabled:
        tied = next(
            (f"{root}/{p}" for p in ("fc/weight", "tok_emb/weight") if names and f"{root}/{p}" in names),
            f"{root}/fc/weight",
        )
        layout[tied] = held("wte.weight", (vocab, n))
    else:
        layout[f"{root}/tok_emb/weight"] = held("wte.weight", (vocab, n))
        layout[f"{root}/fc/weight"] = held("lm_head.weight", (vocab, n))
    if config.positional_embedding_type == "trainable":
        layout[f"{root}/pos_emb/weight"] = held("wpe.weight", (config.block_size, n))
    layout[f"{root}/ln_f_gamma"] = held("ln_f.weight", (n,))
    if config.bias:
        layout[f"{root}/ln_f_beta"] = held("ln_f.bias", (n,))
    for i in range(config.n_layer):
        p, hf = f"{root}/blocks/{i}", f"h.{i}"
        layout[f"{p}/ln1/gamma"] = held(f"{hf}.ln_1.weight", (n,))
        layout[f"{p}/ln2/gamma"] = held(f"{hf}.ln_2.weight", (n,))
        layout[f"{p}/attention/qkv_linear/weight"] = held(f"{hf}.attn.c_attn.weight", (n, 3 * n), transposed=True)
        layout[f"{p}/attention/out_linear/weight"] = held(f"{hf}.attn.c_proj.weight", (n, n), transposed=True)
        layout[f"{p}/mlp/fc1/weight"] = held(f"{hf}.mlp.c_fc.weight", (n, 4 * n), transposed=True)
        layout[f"{p}/mlp/fc2/weight"] = held(f"{hf}.mlp.c_proj.weight", (4 * n, n), transposed=True)
        if config.bias:
            layout[f"{p}/ln1/beta"] = held(f"{hf}.ln_1.bias", (n,))
            layout[f"{p}/ln2/beta"] = held(f"{hf}.ln_2.bias", (n,))
            layout[f"{p}/attention/qkv_linear/bias"] = held(f"{hf}.attn.c_attn.bias", (3 * n,))
            layout[f"{p}/attention/out_linear/bias"] = held(f"{hf}.attn.c_proj.bias", (n,))
            layout[f"{p}/mlp/fc1/bias"] = held(f"{hf}.mlp.c_fc.bias", (4 * n,))
            layout[f"{p}/mlp/fc2/bias"] = held(f"{hf}.mlp.c_proj.bias", (n,))
    return layout


def load_gpt2_from_safetensors(
    model: ttml.modules.AbstractModuleBase,
    safetensors_path: str | os.PathLike,
    config: "NanoGPTConfig",
) -> LoadResult:
    """Load HuggingFace GPT-2 ``.safetensors`` weights into a Python NanoGPT model, through ``hf_layout``.

    Conv1D weights are transposed; a vocab the model rounds up to a tile (or past the checkpoint's) gets zero rows;
    ``wpe`` is cut to the model's ``block_size``. GPT-2 checkpoints are tied and ship no ``lm_head.weight``, so an
    untied model's ``fc`` starts from ``wte``, as the tied model computes. Every check runs before any parameter is
    written: a missing tensor, or one whose shape the config does not imply, raises.
    """
    with HfCheckpoint(safetensors_path, _canonical_name) as checkpoint:
        if "wte.weight" not in checkpoint.names:
            raise RuntimeError(f"{Path(safetensors_path)}: no wte.weight; is this a GPT-2 checkpoint?")
        vocab = checkpoint.shape("wte.weight")[0]
        positions = checkpoint.shape("wpe.weight")[0] if "wpe.weight" in checkpoint.names else None
    if vocab > config.vocab_size:
        raise RuntimeError(f"the checkpoint's vocab of {vocab} does not fit the model's vocab_size {config.vocab_size}")
    layout = hf_layout(config, model.parameters(), vocab_size=vocab)
    # The hub's wpe covers n_positions; the model keeps the first block_size of them.
    cut = {}
    if positions is not None and positions != config.block_size and "NanoGPT/pos_emb/weight" in layout:
        if positions < config.block_size:
            raise RuntimeError(f"wpe.weight has {positions} positions, fewer than the model's block_size")
        cut["NanoGPT/pos_emb/weight"] = layout.pop("NanoGPT/pos_emb/weight")
    aliases = {"lm_head.weight": "wte.weight"}
    result = load_hf(model, layout, safetensors_path, canonical_name=_canonical_name, aliases=aliases)
    if cut:
        with HfCheckpoint(safetensors_path, _canonical_name) as checkpoint:
            param = model.parameters()["NanoGPT/pos_emb/weight"]
            ttml.autograd.assign_numpy(param, checkpoint["wpe.weight"][: config.block_size].reshape(param.shape()))
        result = LoadResult(
            result.loaded + tuple(cut),
            tuple(name for name in result.left_at_init if name not in cut),
            tuple(name for name in result.unused if name != "wpe.weight"),
        )
    print(result)
    return result


def export_hf_model(
    model,
    out_dir: str | os.PathLike,
    hf_source_dir: str | os.PathLike | None = None,
    max_shard_size: int | str = "5GB",
    dtype: np.dtype | type | None = None,
) -> Path:
    """Write a NanoGPT as a HuggingFace GPT-2 directory, the inverse of ``load_gpt2_from_safetensors``.

    Conv1D weights are transposed back and the vocab padding is cut (``config.vocab_size`` rows are written, so build
    the model with GPT-2's own vocab, 50257, to export a hub-compatible ``wte``); ``wpe`` holds ``block_size``
    positions. Tensors are named as the hub files name them. The files are laid out by ``ttml.models.hf.export_hf``.
    An untied model's copied ``config.json`` says it is untied (``_mark_untied``).
    """
    path = export_hf(model, hf_layout(model.config, model.parameters()), out_dir, hf_source_dir, max_shard_size, dtype)
    return _mark_untied(model.config, path)


def _mark_untied(config, out_dir: Path) -> Path:
    """GPT-2's config ties the head to ``wte`` unless it says otherwise, and a GPT-2 checkpoint ships no head. An
    untied model writes its own ``lm_head.weight``, so the ``config.json`` copied next to it gets
    ``tie_word_embeddings: false``; otherwise a loader that follows the flag would put ``wte`` in place of the head the
    run trained. A tied model's config, and an export without one, are left as they are."""
    path = Path(out_dir) / "config.json"
    if config.weight_tying != WeightTyingType.Enabled and path.is_file():
        hf_config = json.loads(path.read_text())
        hf_config["tie_word_embeddings"] = False
        path.write_text(json.dumps(hf_config, indent=2, sort_keys=True) + "\n")
    return Path(out_dir)


def export_hf_checkpoint(
    ckpt_dir: str | os.PathLike,
    config,
    out_dir: str | os.PathLike,
    hf_source_dir: str | os.PathLike | None = None,
    max_shard_size: int | str = "5GB",
    dtype: np.dtype | type | None = None,
) -> Path:
    """Write the NanoGPT in the dcp checkpoint at *ckpt_dir* as a HuggingFace GPT-2 directory, with no device. An
    untied model's copied ``config.json`` says it is untied, as ``export_hf_model``'s does."""
    from ttml.distributed_checkpointing import read_index

    names = [key[len("model/") :] for key in read_index(str(ckpt_dir)).entries if key.startswith("model/")]
    path = export_hf_from_checkpoint(ckpt_dir, hf_layout(config, names), out_dir, hf_source_dir, max_shard_size, dtype)
    return _mark_untied(config, path)

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""HuggingFace GPT-2 safetensors I/O for the Python NanoGPT model, through one HF <-> ttml table (``hf_layout``).

GPT-2 uses Conv1D layers, which store a weight as ``[in, out]`` where a linear layer holds ``[out, in]``, so those
weights are held transposed. The table names base weights with ``GPT2LMHeadModel.save_pretrained``'s ``transformer.``
prefix (``transformer.h.0.attn.c_attn.weight``) so both tied and untied exports load cleanly in ``transformers`` v4
and v5; the loader also accepts unprefixed hub checkpoints (``h.0.attn.c_attn.weight``).
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

import numpy as np

import ttml

from .. import WeightTyingType
from ..hf_layout import HfCheckpoint, HfTensor, HfTensors, LoadResult, load_hf

if TYPE_CHECKING:
    from . import NanoGPT, NanoGPTConfig

_PREFIX = "transformer."


def _canonical_name(name: str) -> str:
    if name == "lm_head.weight" or name.startswith(_PREFIX):
        return name
    return f"{_PREFIX}{name}"


def hf_layout(
    config: NanoGPTConfig,
    parameter_names: Iterable[str] | None = None,
    vocab_size: int | None = None,
    root: str = "NanoGPT",
) -> dict[str, HfTensors]:
    """Map each parameter of a ``NanoGPT`` built from *config* to the HF GPT-2 tensor it holds.

    Conv1D weights (``c_attn``, ``c_proj``, ``c_fc``) are held transposed. A tied model's one embedding parameter
    goes by the name *parameter_names* gives it (``fc``, which the model walks first, by default) and holds
    ``transformer.wte.weight``; an untied model's ``fc`` holds ``lm_head.weight``. *vocab_size* overrides
    ``config.vocab_size`` for a checkpoint whose vocab the model rounds up. A model with
    ``positional_embedding_type="fixed"`` has no ``wpe`` to hold; ``bias=False`` omits LayerNorm betas
    (``ln_f_beta``, ``ln1/beta``, ``ln2/beta``) while linear biases remain present on ``MultiHeadAttention`` and
    ``GPTMLP``.
    """
    names = set(parameter_names) if parameter_names is not None else None
    if names:
        root = min(names).split("/", 1)[0]
    n, vocab = config.n_embd, vocab_size or config.vocab_size

    def held(name: str, shape: tuple[int, ...], transposed: bool = False) -> HfTensors:
        return HfTensors((HfTensor(name, shape, transposed=transposed),))

    layout: dict[str, HfTensors] = {}
    if config.weight_tying == WeightTyingType.Enabled:
        tied = next(
            (f"{root}/{p}" for p in ("fc/weight", "tok_emb/weight") if names and f"{root}/{p}" in names),
            f"{root}/fc/weight",
        )
        layout[tied] = held(f"{_PREFIX}wte.weight", (vocab, n))
    else:
        layout[f"{root}/tok_emb/weight"] = held(f"{_PREFIX}wte.weight", (vocab, n))
        layout[f"{root}/fc/weight"] = held("lm_head.weight", (vocab, n))
    if config.positional_embedding_type == "trainable":
        layout[f"{root}/pos_emb/weight"] = held(f"{_PREFIX}wpe.weight", (config.block_size, n))
    layout[f"{root}/ln_f_gamma"] = held(f"{_PREFIX}ln_f.weight", (n,))
    if config.bias:
        layout[f"{root}/ln_f_beta"] = held(f"{_PREFIX}ln_f.bias", (n,))
    for i in range(config.n_layer):
        p, hf = f"{root}/blocks/{i}", f"{_PREFIX}h.{i}"
        layout[f"{p}/ln1/gamma"] = held(f"{hf}.ln_1.weight", (n,))
        layout[f"{p}/ln2/gamma"] = held(f"{hf}.ln_2.weight", (n,))
        layout[f"{p}/attention/qkv_linear/weight"] = held(f"{hf}.attn.c_attn.weight", (n, 3 * n), transposed=True)
        layout[f"{p}/attention/out_linear/weight"] = held(f"{hf}.attn.c_proj.weight", (n, n), transposed=True)
        layout[f"{p}/mlp/fc1/weight"] = held(f"{hf}.mlp.c_fc.weight", (n, 4 * n), transposed=True)
        layout[f"{p}/mlp/fc2/weight"] = held(f"{hf}.mlp.c_proj.weight", (4 * n, n), transposed=True)
        layout[f"{p}/attention/qkv_linear/bias"] = held(f"{hf}.attn.c_attn.bias", (3 * n,))
        layout[f"{p}/attention/out_linear/bias"] = held(f"{hf}.attn.c_proj.bias", (n,))
        layout[f"{p}/mlp/fc1/bias"] = held(f"{hf}.mlp.c_fc.bias", (4 * n,))
        layout[f"{p}/mlp/fc2/bias"] = held(f"{hf}.mlp.c_proj.bias", (n,))
        if config.bias:
            layout[f"{p}/ln1/beta"] = held(f"{hf}.ln_1.bias", (n,))
            layout[f"{p}/ln2/beta"] = held(f"{hf}.ln_2.bias", (n,))
    return layout


def load_gpt2_from_safetensors(
    model: ttml.modules.AbstractModuleBase,
    safetensors_path: str | os.PathLike,
    config: NanoGPTConfig,
) -> LoadResult:
    """Load HuggingFace GPT-2 ``.safetensors`` weights into a Python NanoGPT model, through ``hf_layout``.

    Conv1D weights are transposed; a vocab the model rounds up to a tile (or past the checkpoint's) gets zero rows;
    ``wpe`` is cut to the model's ``block_size``. GPT-2 checkpoints are tied and ship no ``lm_head.weight``, so an
    untied model's ``fc`` starts from ``wte``, as the tied model computes. Every check runs before any parameter is
    written: a missing tensor, or one whose shape the config does not imply, raises.
    """
    from ttml.distributed_checkpointing import assign_canonical

    parameters = model.parameters()
    if not parameters:
        raise RuntimeError("model has no parameters; cannot infer root prefix")
    root = min(parameters).split("/", 1)[0]
    pos_key = f"{root}/pos_emb/weight"

    wte_name = f"{_PREFIX}wte.weight"
    wpe_name = f"{_PREFIX}wpe.weight"

    with HfCheckpoint(safetensors_path, _canonical_name) as checkpoint:
        if wte_name not in checkpoint.names:
            raise RuntimeError(f"{Path(safetensors_path)}: no wte.weight; is this a GPT-2 checkpoint?")
        wte_shape = checkpoint.shape(wte_name)
        if len(wte_shape) != 2:
            raise RuntimeError(f"wte.weight: expected a 2-D tensor, got shape {list(wte_shape)}")
        vocab = wte_shape[0]
        if vocab > config.vocab_size:
            raise RuntimeError(
                f"the checkpoint's vocab of {vocab} does not fit the model's vocab_size {config.vocab_size}"
            )
        if config.weight_tying == WeightTyingType.Enabled and "lm_head.weight" in checkpoint.names:
            if not np.array_equal(checkpoint["lm_head.weight"], checkpoint[wte_name]):
                raise RuntimeError(
                    "the checkpoint ships an lm_head.weight that differs from wte.weight, which a weight-tied "
                    "model has no parameter for; load it with weight_tying=Disabled."
                )

        layout = hf_layout(config, parameters, vocab_size=vocab)
        # The hub's wpe covers n_positions; the model keeps the first block_size of them.
        wpe_cut: np.ndarray | None = None
        if pos_key in layout and wpe_name in checkpoint.names:
            wpe_shape = checkpoint.shape(wpe_name)
            if len(wpe_shape) != 2 or wpe_shape[1] != config.n_embd:
                raise RuntimeError(
                    f"wpe.weight: has shape {list(wpe_shape)}; the model's config implies [>= {config.block_size}, {config.n_embd}]"
                )
            positions = wpe_shape[0]
            if positions < config.block_size:
                raise RuntimeError(f"wpe.weight has {positions} positions, fewer than the model's block_size")
            if positions > config.block_size:
                from ttml.distributed_checkpointing._canonical import _ASSIGN_DTYPES
                from ttml.distributed_checkpointing._state_dict import MODEL_PREFIX, collect_model, reshard_fsdp_modules

                reshard_fsdp_modules(model)
                live = {lt.key[len(MODEL_PREFIX) :]: lt for lt in collect_model(model) if lt.info.role == "param"}
                if pos_key not in live:
                    raise RuntimeError(f"the layout maps parameters the model does not have: [{pos_key!r}]")
                pos_lt = live[pos_key]
                if pos_lt.info.dtype not in _ASSIGN_DTYPES:
                    supported = ", ".join(sorted(_ASSIGN_DTYPES))
                    raise ValueError(f"{pos_key}: load_hf supports {supported} parameters, not {pos_lt.info.dtype}")
                pos_shape = tuple(int(n) for n in pos_lt.info.canonical_shape)
                if (
                    len(pos_shape) < 2
                    or any(d != 1 for d in pos_shape[:-2])
                    or pos_shape[-2:] != (config.block_size, config.n_embd)
                ):
                    raise RuntimeError(
                        f"{pos_key}: checkpoint gives shape [{config.block_size}, {config.n_embd}], "
                        f"which does not fit canonical shape {list(pos_shape)}"
                    )
                layout.pop(pos_key)
                wpe_cut = checkpoint[wpe_name][: config.block_size]

    aliases = {"lm_head.weight": wte_name}
    result = load_hf(model, layout, safetensors_path, canonical_name=_canonical_name, aliases=aliases)
    if wpe_cut is not None:
        assign_canonical(model, {pos_key: wpe_cut})
        result = LoadResult(
            result.loaded + (pos_key,),
            tuple(name for name in result.left_at_init if name != pos_key),
            tuple(name for name in result.unused if name != wpe_name),
        )
    if result.left_at_init or result.unused:
        print(result)
    return result


def export_hf_model(
    model: NanoGPT,
    out_dir: str | os.PathLike,
    hf_source_dir: str | os.PathLike | None = None,
    max_shard_size: int | str = "5GB",
    dtype: np.dtype | type | None = None,
) -> Path:
    """Write a NanoGPT as a HuggingFace GPT-2 directory, the inverse of ``load_gpt2_from_safetensors``.

    Conv1D weights are transposed back and the vocab padding is cut (``config.vocab_size`` rows are written, so build
    the model with GPT-2's own vocab, 50257, to export a hub-compatible ``wte``); ``wpe`` holds ``block_size``
    positions. Base weights use ``GPT2LMHeadModel.save_pretrained``'s ``transformer.`` prefix so both tied and untied
    exports reload cleanly in ``transformers`` v4 and v5. The files are laid out by ``ttml.export.export_hf``.
    The copied ``config.json`` is updated when the exported weights differ in weight tying or ``n_positions``.
    """
    from ttml.export import export_hf

    path = export_hf(model, hf_layout(model.config, model.parameters()), out_dir, hf_source_dir, max_shard_size, dtype)
    return _update_config_json(model.config, path)


def _update_config_json(config: NanoGPTConfig, out_dir: Path) -> Path:
    """Keep the copied ``config.json`` consistent with the exported weights.

    GPT-2's config ties the head to ``wte`` unless it says otherwise, and a GPT-2 checkpoint ships no head. An untied
    model writes its own ``lm_head.weight``, so ``config.json`` gets ``tie_word_embeddings: false``; conversely, a tied
    model omits ``lm_head.weight`` and requires ``tie_word_embeddings: true``. When ``wpe`` was exported with a
    different ``block_size`` than the source config's ``n_positions``, update ``n_positions`` (and ``n_ctx`` if
    present). A config that already matches is left untouched byte for byte; rewrites are staged atomically.
    """
    path = Path(out_dir) / "config.json"
    if not path.is_file():
        return Path(out_dir)
    hf_config = json.loads(path.read_text())
    changed = False
    tied = config.weight_tying == WeightTyingType.Enabled
    if not tied and hf_config.get("tie_word_embeddings", True) is not False:
        hf_config["tie_word_embeddings"] = False
        changed = True
    elif tied and hf_config.get("tie_word_embeddings") is False:
        hf_config["tie_word_embeddings"] = True
        changed = True
    if config.positional_embedding_type == "trainable" and hf_config.get("n_positions") != config.block_size:
        hf_config["n_positions"] = config.block_size
        if "n_ctx" in hf_config:
            hf_config["n_ctx"] = config.block_size
        changed = True
    if changed:
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".config_", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
                tmp_file.write(json.dumps(hf_config, indent=2, sort_keys=True) + "\n")
            os.replace(tmp_name, path)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise
    return Path(out_dir)


def export_hf_checkpoint(
    ckpt_dir: str | os.PathLike,
    config: NanoGPTConfig,
    out_dir: str | os.PathLike,
    hf_source_dir: str | os.PathLike | None = None,
    max_shard_size: int | str = "5GB",
    dtype: np.dtype | type | None = None,
) -> Path:
    """Write the NanoGPT in the dcp checkpoint at *ckpt_dir* as a HuggingFace GPT-2 directory, with no device. The
    copied ``config.json`` is updated for weight tying and ``n_positions`` as ``export_hf_model`` does."""
    from ttml.export import export_hf_from_checkpoint

    path = export_hf_from_checkpoint(
        ckpt_dir, lambda names: hf_layout(config, names), out_dir, hf_source_dir, max_shard_size, dtype
    )
    return _update_config_json(config, path)

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""HuggingFace Qwen3 conversion spec (backing ``Qwen3.hf_spec``) and safetensors loader wrapper."""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence, Set as AbstractSet
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .. import WeightTyingType

if TYPE_CHECKING:
    from ttml.formats.hf import HfCheckpoint, HfSpec, LoadResult
    from ttml.modules import AbstractModuleBase

    from . import Qwen3Config

__all__ = [
    "LoadResult",
    "load_from_safetensors",
    "patch_hf_config",
]

# The model walks fc before tok_emb, so a tied model's one embedding parameter goes by fc's name.
_TIED_NAMES = ("fc/weight", "tok_emb/weight")


def _hf_shapes(config: Qwen3Config) -> dict[str, tuple[int, ...]]:
    """Every tensor of an HF ``Qwen3ForCausalLM`` checkpoint built from *config*, as HF names and shapes it."""
    q_dim = config.num_attention_heads * config.head_dim
    kv_dim = config.num_key_value_heads * config.head_dim
    hidden, vocab = config.hidden_size, config.vocab_size
    shapes: dict[str, tuple[int, ...]] = {
        "model.embed_tokens.weight": (vocab, hidden),
        "lm_head.weight": (vocab, hidden),
        "model.norm.weight": (hidden,),
    }
    for i in range(config.num_hidden_layers):
        p = f"model.layers.{i}"
        shapes[f"{p}.self_attn.q_proj.weight"] = (q_dim, hidden)
        shapes[f"{p}.self_attn.k_proj.weight"] = (kv_dim, hidden)
        shapes[f"{p}.self_attn.v_proj.weight"] = (kv_dim, hidden)
        shapes[f"{p}.self_attn.o_proj.weight"] = (hidden, q_dim)
        shapes[f"{p}.self_attn.q_proj.bias"] = (q_dim,)
        shapes[f"{p}.self_attn.k_proj.bias"] = (kv_dim,)
        shapes[f"{p}.self_attn.v_proj.bias"] = (kv_dim,)
        shapes[f"{p}.self_attn.o_proj.bias"] = (hidden,)
        shapes[f"{p}.self_attn.q_norm.weight"] = (config.head_dim,)
        shapes[f"{p}.self_attn.k_norm.weight"] = (config.head_dim,)
        shapes[f"{p}.input_layernorm.weight"] = (hidden,)
        shapes[f"{p}.post_attention_layernorm.weight"] = (hidden,)
        shapes[f"{p}.mlp.gate_proj.weight"] = (config.intermediate_size, hidden)
        shapes[f"{p}.mlp.up_proj.weight"] = (config.intermediate_size, hidden)
        shapes[f"{p}.mlp.down_proj.weight"] = (hidden, config.intermediate_size)
    return shapes


def _check_checkpoint(checkpoint: HfCheckpoint, config: Qwen3Config) -> None:
    """Fail with actionable diagnostics when the checkpoint disagrees with *config* on attention dims or head_dim."""
    for suffix, heads, what in (
        (".self_attn.q_proj.weight", config.num_attention_heads, "num_attention_heads"),
        (".self_attn.k_proj.weight", config.num_key_value_heads, "num_key_value_heads"),
    ):
        name = next((n for n in sorted(checkpoint.names) if n.endswith(suffix)), None)
        if name is None:
            continue
        shape = checkpoint.shape(name)
        if len(shape) != 2:
            continue
        rows = shape[0]
        if rows != heads * config.head_dim:
            hint = (
                f"Likely fix: set head_dim={rows // heads} (or adjust {what}) so they multiply to {rows}."
                if heads > 0 and rows % heads == 0
                else f"Adjust {what} and head_dim so they multiply to {rows}."
            )
            raise RuntimeError(
                f"Qwen3Config does not match the HF checkpoint: {name} has {rows} output rows, but config implies "
                f"{what} * head_dim = {heads} * {config.head_dim} = {heads * config.head_dim}. {hint}"
            )
    for suffix in (".self_attn.q_norm.weight", ".self_attn.k_norm.weight"):
        name = next((n for n in sorted(checkpoint.names) if n.endswith(suffix)), None)
        if name is None:
            continue
        shape = checkpoint.shape(name)
        if len(shape) == 1 and shape[0] != config.head_dim:
            raise RuntimeError(
                f"Qwen3Config does not match the HF checkpoint: {name} has shape {shape}, but "
                f"config.head_dim = {config.head_dim}. Set head_dim={shape[0]}."
            )


def patch_hf_config(config: Qwen3Config, hf_config: dict[str, Any]) -> None:
    """Keep a copied Qwen3 ``config.json`` consistent with the exported model weights."""
    from ttml.formats.hf import sync_rope_config, sync_tie_word_embeddings

    sync_tie_word_embeddings(config.weight_tying == WeightTyingType.Enabled, hf_config)
    for key, value in (
        ("vocab_size", config.vocab_size),
        ("hidden_size", config.hidden_size),
        ("intermediate_size", config.intermediate_size),
        ("num_hidden_layers", config.num_hidden_layers),
        ("num_attention_heads", config.num_attention_heads),
        ("num_key_value_heads", config.num_key_value_heads),
        ("head_dim", config.head_dim),
    ):
        if hf_config.get(key) != value:
            hf_config[key] = value
    if hf_config.get("attention_bias", False) != config.attention_bias:
        hf_config["attention_bias"] = config.attention_bias
    if isinstance(hf_config.get("layer_types"), list) and len(hf_config["layer_types"]) != config.num_hidden_layers:
        del hf_config["layer_types"]
    if hf_config.get("rms_norm_eps", 1e-6) != config.rms_norm_eps:
        hf_config["rms_norm_eps"] = config.rms_norm_eps
    sync_rope_config(config, hf_config)


def _build_hf_spec(
    config: Qwen3Config,
    parameter_names: Iterable[str] | None = None,
    root: str | None = None,
) -> HfSpec:
    """Build the declarative HuggingFace conversion spec for a Qwen3 configured by *config*."""
    from ttml.formats import RopePermute, TensorRef, WeightRule, resolve_root
    from ttml.formats.hf import HfSpec

    resolved_root, names = resolve_root(parameter_names, root, anchor="/ln_fc/weight", default="Qwen3")
    shapes = _hf_shapes(config)
    q_rope = RopePermute(config.num_attention_heads)
    k_rope = RopePermute(config.num_key_value_heads)
    norm_rope = RopePermute(1)

    rules: list[WeightRule] = []
    if config.weight_tying == WeightTyingType.Enabled:
        tied = next(
            (f"{resolved_root}/{n}" for n in _TIED_NAMES if names and f"{resolved_root}/{n}" in names),
            f"{resolved_root}/{_TIED_NAMES[0]}",
        )
        rules.append(WeightRule.one_to_one(tied, "model.embed_tokens.weight", shapes["model.embed_tokens.weight"]))
    else:
        rules.append(WeightRule.one_to_one(f"{resolved_root}/fc/weight", "lm_head.weight", shapes["lm_head.weight"]))
        rules.append(
            WeightRule.one_to_one(
                f"{resolved_root}/tok_emb/weight", "model.embed_tokens.weight", shapes["model.embed_tokens.weight"]
            )
        )
    rules.append(
        WeightRule.one_to_one(f"{resolved_root}/ln_fc/weight", "model.norm.weight", shapes["model.norm.weight"])
    )

    kinds = ("weight", "bias") if config.attention_bias else ("weight",)
    for i in range(config.num_hidden_layers):
        p, hf = f"{resolved_root}/blocks/{i}", f"model.layers.{i}"
        for kind in kinds:
            q_name = f"{hf}.self_attn.q_proj.{kind}"
            k_name = f"{hf}.self_attn.k_proj.{kind}"
            v_name = f"{hf}.self_attn.v_proj.{kind}"
            o_name = f"{hf}.self_attn.o_proj.{kind}"
            rules.append(
                WeightRule.one_to_one(f"{p}/self_attn/q_proj/{kind}", q_name, shapes[q_name], transforms=(q_rope,))
            )
            rules.append(
                WeightRule.fuse(
                    f"{p}/self_attn/kv_proj/{kind}",
                    (
                        TensorRef(k_name, shapes[k_name], transforms=(k_rope,)),
                        TensorRef(v_name, shapes[v_name]),
                    ),
                )
            )
            rules.append(WeightRule.one_to_one(f"{p}/self_attn/o_proj/{kind}", o_name, shapes[o_name]))
        for norm in ("q_norm", "k_norm"):
            n_name = f"{hf}.self_attn.{norm}.weight"
            rules.append(
                WeightRule.one_to_one(f"{p}/self_attn/{norm}/weight", n_name, shapes[n_name], transforms=(norm_rope,))
            )
        for norm in ("input_layernorm", "post_attention_layernorm"):
            n_name = f"{hf}.{norm}.weight"
            rules.append(WeightRule.one_to_one(f"{p}/{norm}/weight", n_name, shapes[n_name]))
        for proj in ("gate_proj", "up_proj", "down_proj"):
            m_name = f"{hf}.mlp.{proj}.weight"
            rules.append(WeightRule.one_to_one(f"{p}/mlp/{proj}/weight", m_name, shapes[m_name]))

    def _prepare_load(checkpoint: HfCheckpoint, parameter_names: AbstractSet[str], spec: HfSpec) -> None:
        from ttml.formats.hf import check_parameter_coverage

        _check_checkpoint(checkpoint, config)
        check_parameter_coverage(parameter_names, spec.rules, model_name="Qwen3", source_file=Path(__file__).name)

    return HfSpec(
        rules=tuple(rules),
        patch_hf_config=partial(patch_hf_config, config),
        tied_embeddings=("model.embed_tokens.weight", "lm_head.weight"),
        prepare_load=_prepare_load,
    )


def load_from_safetensors(
    model: AbstractModuleBase,
    safetensors_path: str | os.PathLike[str],
    config: Qwen3Config | None = None,
    *,
    ranks: Sequence[int] | None = None,
) -> LoadResult:
    """Load HuggingFace ``Qwen3ForCausalLM`` safetensors into a Python Qwen3 model, through ``ttml.formats.hf.load``.

    Collective under ``tt-run`` unless *ranks* scopes the call (e.g. ``ranks=[0]`` when only rank 0 owns the model).
    """
    from ttml.formats import hf as hf_format

    if config is None:
        return hf_format.load(model, safetensors_path, ranks=ranks)
    return hf_format.load(model, safetensors_path, spec=(type(model), config), ranks=ranks)


def __getattr__(name: str) -> Any:
    if name == "LoadResult":
        from ttml.formats.hf import LoadResult

        return LoadResult
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})

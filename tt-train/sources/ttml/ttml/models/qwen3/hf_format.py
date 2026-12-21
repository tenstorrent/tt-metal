# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""HuggingFace Qwen3 conversion spec (backing ``Qwen3.hf_spec``) and safetensors loader wrapper."""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence, Set as AbstractSet
from functools import partial
from typing import TYPE_CHECKING, Any

from .. import WeightTyingType

if TYPE_CHECKING:
    from ttml.formats.hf import HfCheckpoint, HfSpec, LoadResult
    from ttml.modules import AbstractModuleBase

    from . import Qwen3Config

__all__ = [
    "load_from_safetensors",
    "patch_hf_config",
]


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


def _prepare_load(
    config: Qwen3Config,
    checkpoint: HfCheckpoint,
    parameter_names: AbstractSet[str],
    spec: HfSpec,
) -> None:
    from ttml.formats.hf import check_parameter_coverage

    _check_checkpoint(checkpoint, config)
    if not config.attention_bias:
        shipped_attn_biases = sorted(
            name
            for name in checkpoint.names
            if name.endswith(
                (
                    ".self_attn.q_proj.bias",
                    ".self_attn.k_proj.bias",
                    ".self_attn.v_proj.bias",
                    ".self_attn.o_proj.bias",
                )
            )
        )
        if shipped_attn_biases:
            raise RuntimeError(
                f"Qwen3 has attention_bias=False, but the checkpoint ships {len(shipped_attn_biases)} "
                f"attention bias tensor(s) (e.g. {shipped_attn_biases[0]}); set attention_bias=True to load it."
            )
    check_parameter_coverage(parameter_names, spec.rules, model_name="Qwen3")


def patch_hf_config(config: Qwen3Config, hf_config: dict[str, Any]) -> None:
    """Keep a copied Qwen3 ``config.json`` consistent with the exported model weights."""
    from ttml.formats.hf import sync_hf_fields, sync_rope_config, sync_tie_word_embeddings

    sync_tie_word_embeddings(config.weight_tying == WeightTyingType.Enabled, hf_config)
    sync_hf_fields(
        hf_config,
        {
            "vocab_size": config.vocab_size,
            "hidden_size": config.hidden_size,
            "intermediate_size": config.intermediate_size,
            "num_hidden_layers": config.num_hidden_layers,
            "num_attention_heads": config.num_attention_heads,
            "num_key_value_heads": config.num_key_value_heads,
            "head_dim": config.head_dim,
            "attention_bias": config.attention_bias,
            "rms_norm_eps": config.rms_norm_eps,
        },
        defaults={"attention_bias": False, "rms_norm_eps": 1e-6},
    )
    if "hidden_act" in hf_config and hf_config["hidden_act"] != "silu":
        hf_config["hidden_act"] = "silu"
    if hf_config.get("use_sliding_window"):
        hf_config["use_sliding_window"] = False
    if isinstance(hf_config.get("layer_types"), list) and (
        len(hf_config["layer_types"]) != config.num_hidden_layers
        or any(lt != "full_attention" for lt in hf_config["layer_types"])
    ):
        del hf_config["layer_types"]
    sync_rope_config(config, hf_config)
    # transformers' Qwen3Config defaults rope_theta to 10_000.0 (both v4 and v5), whereas TTML's Qwen3Config defaults
    # to 1_000_000.0 (matching released checkpoints); write rope_theta explicitly under the legacy schema.
    if (
        not isinstance(hf_config.get("rope_parameters"), dict) or isinstance(hf_config.get("rope_scaling"), dict)
    ) and hf_config.get("rope_theta") != config.rope_theta:
        hf_config["rope_theta"] = config.rope_theta


def _build_hf_spec(
    config: Qwen3Config,
    parameter_names: Iterable[str] | None = None,
    root: str | None = None,
) -> HfSpec:
    """Build the declarative HuggingFace conversion spec for a Qwen3 configured by *config*."""
    from ttml.formats import RopePermute, TensorRef, WeightRule, resolve_root
    from ttml.formats.hf import HfSpec, embedding_rules

    resolved_root, names = resolve_root(parameter_names, root, anchor="/ln_fc/weight", default="Qwen3")
    hidden = config.hidden_size
    vocab = config.vocab_size
    inter = config.intermediate_size
    q_dim = config.num_attention_heads * config.head_dim
    kv_dim = config.num_key_value_heads * config.head_dim
    q_rope = RopePermute(config.num_attention_heads)
    k_rope = RopePermute(config.num_key_value_heads)
    norm_rope = RopePermute(1)

    rules: list[WeightRule] = embedding_rules(
        resolved_root,
        names,
        vocab_size=vocab,
        hidden_size=hidden,
        tied=config.weight_tying == WeightTyingType.Enabled,
        head_first=True,
    )
    rules.append(WeightRule.one_to_one(f"{resolved_root}/ln_fc/weight", "model.norm.weight", (hidden,)))

    proj_specs = [("weight", (q_dim, hidden), (kv_dim, hidden), (hidden, q_dim))]
    if config.attention_bias:
        proj_specs.append(("bias", (q_dim,), (kv_dim,), (hidden,)))

    for i in range(config.num_hidden_layers):
        p, hf = f"{resolved_root}/blocks/{i}", f"model.layers.{i}"
        for kind, q_shape, kv_shape, o_shape in proj_specs:
            rules.append(
                WeightRule.one_to_one(
                    f"{p}/self_attn/q_proj/{kind}",
                    f"{hf}.self_attn.q_proj.{kind}",
                    q_shape,
                    transforms=(q_rope,),
                )
            )
            rules.append(
                WeightRule.fuse(
                    f"{p}/self_attn/kv_proj/{kind}",
                    (
                        TensorRef(f"{hf}.self_attn.k_proj.{kind}", kv_shape, transforms=(k_rope,)),
                        TensorRef(f"{hf}.self_attn.v_proj.{kind}", kv_shape),
                    ),
                )
            )
            rules.append(
                WeightRule.one_to_one(f"{p}/self_attn/o_proj/{kind}", f"{hf}.self_attn.o_proj.{kind}", o_shape)
            )
        for norm in ("q_norm", "k_norm"):
            rules.append(
                WeightRule.one_to_one(
                    f"{p}/self_attn/{norm}/weight",
                    f"{hf}.self_attn.{norm}.weight",
                    (config.head_dim,),
                    transforms=(norm_rope,),
                )
            )
        for norm in ("input_layernorm", "post_attention_layernorm"):
            rules.append(WeightRule.one_to_one(f"{p}/{norm}/weight", f"{hf}.{norm}.weight", (hidden,)))
        rules.append(WeightRule.one_to_one(f"{p}/mlp/gate_proj/weight", f"{hf}.mlp.gate_proj.weight", (inter, hidden)))
        rules.append(WeightRule.one_to_one(f"{p}/mlp/up_proj/weight", f"{hf}.mlp.up_proj.weight", (inter, hidden)))
        rules.append(WeightRule.one_to_one(f"{p}/mlp/down_proj/weight", f"{hf}.mlp.down_proj.weight", (hidden, inter)))

    return HfSpec(
        rules=tuple(rules),
        patch_hf_config=partial(patch_hf_config, config),
        tied_embeddings=("model.embed_tokens.weight", "lm_head.weight"),
        prepare_load=partial(_prepare_load, config),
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
    from ttml.formats import hf

    if config is None:
        return hf.load(model, safetensors_path, ranks=ranks)
    return hf.load(model, safetensors_path, spec=partial(_build_hf_spec, config), ranks=ranks)

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""HuggingFace ``DeepseekV3ForCausalLM`` conversion spec (backing ``DeepSeek.hf_spec``) for Python DeepSeek."""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence, Set as AbstractSet
from functools import partial
from typing import TYPE_CHECKING, Any

from .transformer import resolve_moe_ep_axis

if TYPE_CHECKING:
    from ttml.formats.hf import HfCheckpoint, HfSpec, LoadResult
    from ttml.modules import AbstractModuleBase

    from . import DeepSeekConfig

__all__ = [
    "load_from_safetensors",
    "patch_hf_config",
]


def _resolve_moe_layout(
    config: DeepSeekConfig,
    names: set[str] | None,
    root: str,
) -> tuple[str, int, int]:
    """Return ``(mode, ep_size, e_local)`` for MoE layers.

    When *names* is given (live model or offline DCP checkpoint), infers dense vs ``sparse_ep`` and ``e_local``
    directly from the parameter names so offline ``export_from_checkpoint`` works without a device or mesh.
    """
    n_dense = config.n_dense_layers
    if isinstance(n_dense, bool) or not isinstance(n_dense, int) or n_dense < 0:
        raise ValueError(f"DeepSeekConfig.n_dense_layers must be a non-negative int, got {n_dense!r}")
    n_experts = config.n_routed_experts
    if n_dense >= config.n_layers:
        return "dense", 1, n_experts
    if isinstance(n_experts, bool) or not isinstance(n_experts, int) or n_experts <= 0:
        raise ValueError(f"DeepSeekConfig.n_routed_experts must be a positive int, got {n_experts!r}")

    if names:
        for layer_idx in range(n_dense, config.n_layers):
            prefix = f"{root}/blocks/{layer_idx}/ffn/"
            gate_prefix = f"{prefix}w_gate_"
            gate_indices = sorted(
                int(tail)
                for n in names
                if n.startswith(gate_prefix) and (tail := n[len(gate_prefix) :]).isascii() and tail.isdigit()
            )
            if gate_indices:
                e_local = len(gate_indices)
                if gate_indices != list(range(e_local)):
                    raise ValueError(
                        f"expected contiguous sparse_ep gate indices 0..{e_local - 1} in layer {layer_idx}, "
                        f"got {gate_indices}"
                    )
                if n_experts % e_local != 0:
                    raise ValueError(
                        f"DeepSeekConfig.n_routed_experts ({n_experts}) is not divisible by "
                        f"local sparse_ep expert count ({e_local})"
                    )
                return "sparse_ep", n_experts // e_local, e_local
            if any(n.startswith(f"{prefix}experts/") for n in names):
                return "dense", 1, n_experts

    moe_type = str(getattr(config, "moe_type", "sparse_ep")).lower()
    if moe_type == "dense":
        return "dense", 1, n_experts
    if moe_type != "sparse_ep":
        raise ValueError(f"DeepSeekConfig.moe_type must be 'dense' or 'sparse_ep', got {moe_type!r}")

    import ttml as _ttml

    ep_axis = resolve_moe_ep_axis(config) or getattr(config, "moe_axis_name", None) or "tp"
    mesh = _ttml.maybe_mesh()
    if mesh is None and (getattr(config, "use_tp", False) or getattr(config, "moe_axis_name", None)):
        raise ValueError(
            f"cannot infer EP size for sparse_ep DeepSeek (use_tp={config.use_tp}, "
            f"moe_axis_name={config.moe_axis_name!r}) without parameter_names or an open device mesh"
        )
    ep_size = mesh.axis_size(ep_axis) if (mesh is not None and mesh.has_axis(ep_axis)) else 1
    if n_experts % ep_size != 0:
        raise ValueError(f"DeepSeekConfig.n_routed_experts ({n_experts}) must be divisible by EP axis size ({ep_size})")
    return "sparse_ep", ep_size, n_experts // ep_size


def _prepare_load(_checkpoint: HfCheckpoint, parameter_names: AbstractSet[str], spec: HfSpec) -> None:
    from ttml.formats.hf import check_parameter_coverage

    check_parameter_coverage(parameter_names, spec.rules, model_name="DeepSeek")


def _reject_non_sigmoid_export(score_func: str) -> None:
    raise ValueError(f"HF DeepseekV3ForCausalLM only supports sigmoid routing, cannot export score_func={score_func!r}")


def patch_hf_config(config: DeepSeekConfig, hf_config: dict[str, Any]) -> None:
    """Keep a copied DeepSeek-V3 ``config.json`` consistent with the exported weights."""
    from ttml.formats.hf import sync_rope_config, sync_tie_word_embeddings

    if not hf_config.get("rope_interleave", True):
        raise ValueError(
            "DeepSeek hf_format assumes rope_interleave=True and does not permute half-split RoPE weights; "
            f"cannot export with rope_interleave={hf_config.get('rope_interleave')!r}"
        )
    if config.score_func != "sigmoid":
        _reject_non_sigmoid_export(config.score_func)
    if hf_config.get("attention_bias") is True:
        raise ValueError("TTML DeepSeek has no attention biases; cannot export with attention_bias=True in config.json")
    sync_tie_word_embeddings(False, hf_config)
    for key, value in (
        ("vocab_size", config.vocab_size),
        ("hidden_size", config.dim),
        ("intermediate_size", config.inter_dim),
        ("moe_intermediate_size", config.moe_inter_dim),
        ("num_hidden_layers", config.n_layers),
        ("first_k_dense_replace", config.n_dense_layers),
        ("num_attention_heads", config.n_heads),
        ("num_key_value_heads", config.n_heads),
        ("n_routed_experts", config.n_routed_experts),
        ("n_shared_experts", config.n_shared_experts),
        ("num_experts_per_tok", config.n_activated_experts),
        ("n_group", config.n_expert_groups),
        ("topk_group", config.n_limited_groups),
        ("routed_scaling_factor", config.route_scale),
        ("kv_lora_rank", config.kv_lora_rank),
        ("qk_nope_head_dim", config.qk_nope_head_dim),
        ("qk_rope_head_dim", config.qk_rope_head_dim),
        ("v_head_dim", config.v_head_dim),
    ):
        if hf_config.get(key) != value:
            hf_config[key] = value
    q_lora_rank = config.q_lora_rank if config.q_lora_rank > 0 else None
    if hf_config.get("q_lora_rank", 1536) != q_lora_rank:
        hf_config["q_lora_rank"] = q_lora_rank
    qk_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
    if "qk_head_dim" in hf_config and hf_config["qk_head_dim"] != qk_head_dim:
        hf_config["qk_head_dim"] = qk_head_dim
    if "head_dim" in hf_config and hf_config["head_dim"] != config.qk_rope_head_dim:
        hf_config["head_dim"] = config.qk_rope_head_dim
    if hf_config.get("rms_norm_eps", 1e-6) != config.rms_norm_eps:
        hf_config["rms_norm_eps"] = config.rms_norm_eps
    if hf_config.get("norm_topk_prob", True) is not True:
        hf_config["norm_topk_prob"] = True
    if "hidden_act" in hf_config and hf_config["hidden_act"] != "silu":
        hf_config["hidden_act"] = "silu"
    for stale_key, expected_val in (
        ("scoring_func", "sigmoid"),
        ("moe_layer_freq", 1),
        ("topk_method", "noaux_tc"),
    ):
        if stale_key in hf_config and hf_config[stale_key] != expected_val:
            hf_config[stale_key] = expected_val
    sync_rope_config(config, hf_config, clear_scaling=True)


def _build_hf_spec(
    config: DeepSeekConfig,
    parameter_names: Iterable[str] | None = None,
    root: str | None = None,
) -> HfSpec:
    """Build the declarative HuggingFace conversion spec for a DeepSeek configured by *config*."""
    from ttml.formats import TensorRef, WeightRule, resolve_root
    from ttml.formats.hf import HfSpec

    resolved_root, names = resolve_root(parameter_names, root, anchor="/norm/gamma", default="DeepSeek")
    dim = config.dim
    vocab = config.vocab_size
    qk_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
    q_out = config.n_heads * qk_head_dim
    kv_up_out = config.n_heads * (config.qk_nope_head_dim + config.v_head_dim)
    attn_in = config.n_heads * config.v_head_dim
    moe_mode, ep_size, e_local = _resolve_moe_layout(config, names, resolved_root)

    rules: list[WeightRule] = [
        WeightRule.one_to_one(f"{resolved_root}/tok_emb/weight", "model.embed_tokens.weight", (vocab, dim)),
        WeightRule.one_to_one(f"{resolved_root}/head/weight", "lm_head.weight", (vocab, dim)),
        WeightRule.one_to_one(f"{resolved_root}/norm/gamma", "model.norm.weight", (dim,)),
    ]

    for i in range(config.n_layers):
        p, hf = f"{resolved_root}/blocks/{i}", f"model.layers.{i}"
        rules.append(WeightRule.one_to_one(f"{p}/attn_norm/gamma", f"{hf}.input_layernorm.weight", (dim,)))
        rules.append(WeightRule.one_to_one(f"{p}/ffn_norm/gamma", f"{hf}.post_attention_layernorm.weight", (dim,)))

        # MLA
        if config.q_lora_rank == 0:
            rules.append(WeightRule.one_to_one(f"{p}/attn/wq/weight", f"{hf}.self_attn.q_proj.weight", (q_out, dim)))
        else:
            rules.append(
                WeightRule.one_to_one(
                    f"{p}/attn/wq_a/weight", f"{hf}.self_attn.q_a_proj.weight", (config.q_lora_rank, dim)
                )
            )
            rules.append(
                WeightRule.one_to_one(
                    f"{p}/attn/q_norm/gamma", f"{hf}.self_attn.q_a_layernorm.weight", (config.q_lora_rank,)
                )
            )
            rules.append(
                WeightRule.one_to_one(
                    f"{p}/attn/wq_b/weight", f"{hf}.self_attn.q_b_proj.weight", (q_out, config.q_lora_rank)
                )
            )
        rules.append(
            WeightRule.one_to_one(
                f"{p}/attn/wkv_a/weight",
                f"{hf}.self_attn.kv_a_proj_with_mqa.weight",
                (config.kv_lora_rank + config.qk_rope_head_dim, dim),
            )
        )
        rules.append(
            WeightRule.one_to_one(
                f"{p}/attn/kv_norm/gamma", f"{hf}.self_attn.kv_a_layernorm.weight", (config.kv_lora_rank,)
            )
        )
        rules.append(
            WeightRule.one_to_one(
                f"{p}/attn/wkv_b/weight", f"{hf}.self_attn.kv_b_proj.weight", (kv_up_out, config.kv_lora_rank)
            )
        )
        rules.append(WeightRule.one_to_one(f"{p}/attn/wo/weight", f"{hf}.self_attn.o_proj.weight", (dim, attn_in)))

        # FFN: dense SwiGLU MLP for the first n_dense_layers, MoE for the rest
        if i < config.n_dense_layers:
            rules.append(
                WeightRule.one_to_one(f"{p}/ffn/w1/weight", f"{hf}.mlp.gate_proj.weight", (config.inter_dim, dim))
            )
            rules.append(
                WeightRule.one_to_one(f"{p}/ffn/w3/weight", f"{hf}.mlp.up_proj.weight", (config.inter_dim, dim))
            )
            rules.append(
                WeightRule.one_to_one(f"{p}/ffn/w2/weight", f"{hf}.mlp.down_proj.weight", (dim, config.inter_dim))
            )
        else:
            rules.append(
                WeightRule.one_to_one(f"{p}/ffn/gate/weight", f"{hf}.mlp.gate.weight", (config.n_routed_experts, dim))
            )
            rules.append(
                WeightRule.one_to_one(
                    f"{p}/ffn/_expert_bias", f"{hf}.mlp.gate.e_score_correction_bias", (config.n_routed_experts,)
                )
            )
            # Note: with n_shared_experts == 0, transformers' DeepseekV3MoE still creates 0-element shared_experts
            # weights, so omitting them logs harmless 0-element MISSING keys on from_pretrained reload.
            if config.n_shared_experts > 0:
                shared_inter = config.n_shared_experts * config.moe_inter_dim
                rules.append(
                    WeightRule.one_to_one(
                        f"{p}/ffn/shared_experts/w1/weight",
                        f"{hf}.mlp.shared_experts.gate_proj.weight",
                        (shared_inter, dim),
                    )
                )
                rules.append(
                    WeightRule.one_to_one(
                        f"{p}/ffn/shared_experts/w3/weight",
                        f"{hf}.mlp.shared_experts.up_proj.weight",
                        (shared_inter, dim),
                    )
                )
                rules.append(
                    WeightRule.one_to_one(
                        f"{p}/ffn/shared_experts/w2/weight",
                        f"{hf}.mlp.shared_experts.down_proj.weight",
                        (dim, shared_inter),
                    )
                )

            if moe_mode == "dense":
                for e in range(config.n_routed_experts):
                    rules.append(
                        WeightRule.one_to_one(
                            f"{p}/ffn/experts/{e}/w1/weight",
                            f"{hf}.mlp.experts.{e}.gate_proj.weight",
                            (config.moe_inter_dim, dim),
                        )
                    )
                    rules.append(
                        WeightRule.one_to_one(
                            f"{p}/ffn/experts/{e}/w3/weight",
                            f"{hf}.mlp.experts.{e}.up_proj.weight",
                            (config.moe_inter_dim, dim),
                        )
                    )
                    rules.append(
                        WeightRule.one_to_one(
                            f"{p}/ffn/experts/{e}/w2/weight",
                            f"{hf}.mlp.experts.{e}.down_proj.weight",
                            (dim, config.moe_inter_dim),
                        )
                    )
            else:
                combine = "stack_dim0" if ep_size > 1 else "single"
                for j in range(e_local):
                    global_experts = [r * e_local + j for r in range(ep_size)]
                    rules.append(
                        WeightRule.fuse(
                            f"{p}/ffn/w_gate_{j}",
                            tuple(
                                TensorRef(f"{hf}.mlp.experts.{e}.gate_proj.weight", (config.moe_inter_dim, dim))
                                for e in global_experts
                            ),
                            combine=combine,
                        )
                    )
                    rules.append(
                        WeightRule.fuse(
                            f"{p}/ffn/w_up_{j}",
                            tuple(
                                TensorRef(f"{hf}.mlp.experts.{e}.up_proj.weight", (config.moe_inter_dim, dim))
                                for e in global_experts
                            ),
                            combine=combine,
                        )
                    )
                    rules.append(
                        WeightRule.fuse(
                            f"{p}/ffn/w_down_{j}",
                            tuple(
                                TensorRef(f"{hf}.mlp.experts.{e}.down_proj.weight", (dim, config.moe_inter_dim))
                                for e in global_experts
                            ),
                            combine=combine,
                        )
                    )

    return HfSpec(
        rules=tuple(rules),
        patch_hf_config=partial(patch_hf_config, config),
        prepare_load=_prepare_load,
        check_export=(
            partial(_reject_non_sigmoid_export, config.score_func) if config.score_func != "sigmoid" else None
        ),
    )


def load_from_safetensors(
    model: AbstractModuleBase,
    safetensors_path: str | os.PathLike[str],
    config: DeepSeekConfig | None = None,
    *,
    ranks: Sequence[int] | None = None,
) -> LoadResult:
    """Load HuggingFace ``DeepseekV3ForCausalLM`` safetensors into a Python DeepSeek model, via ``ttml.formats.hf.load``.

    Requires interleaved RoPE (``rope_interleave=True``), unscaled RoPE (official DeepSeek-V3 ships YaRN scaling with
    factor 40, which TTML DeepSeek does not implement yet), and normalized top-k sigmoid routing
    (``norm_topk_prob=True``). Use :meth:`DeepSeekConfig.from_hf` to validate a checkpoint's ``config.json``.

    Collective under ``tt-run`` unless *ranks* scopes the call (e.g. ``ranks=[0]`` when only rank 0 owns the model).
    """
    from ttml.formats import hf

    if config is None:
        return hf.load(model, safetensors_path, ranks=ranks)
    return hf.load(model, safetensors_path, spec=partial(_build_hf_spec, config), ranks=ranks)

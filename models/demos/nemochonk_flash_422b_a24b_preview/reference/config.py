# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Translate Mistral's native sublayer pattern into the Flash text decoder graph."""

from __future__ import annotations

import json
import re
from pathlib import Path

PATTERN = "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-"


def _schedule():
    blocks = list(re.finditer(r"[M*][-E]?", PATTERN))
    ix = ["none" if b[0][0] == "M" else "full" for b in blocks]
    return dict(
        num_hidden_layers=len(blocks),
        num_sublayers=len(PATTERN),
        layer_types=["linear_attention" if k == "none" else "deepseek_sparse_attention" for k in ix],
        indexer_types=ix,
        ffn_layer_types=[{"": "none", "-": "dense", "E": "moe"}[b[0][1:]] for b in blocks],
        block_sublayer_indices=[[b.start(), b.start() + 1 if len(b[0]) > 1 else None] for b in blocks],
    )


# Both checkpoint formats must match the same kernel geometry and math.
def _checked(cfg):
    expected = dict(
        **_schedule(),
        hidden_size=5632,
        intermediate_size=22528,
        vocab_size=262144,
        max_position_embeddings=1048576,
        num_residual_streams=3,
        wide_residual_max_forget=0.1,
        activation_tanh_clamp_scale=16.0,
        rms_norm_eps=1e-5,
        linear_num_key_heads=40,
        linear_num_value_heads=40,
        linear_key_head_dim=128,
        linear_value_head_dim=64,
        linear_num_householder=3,
        linear_conv_kernel_dim=4,
        linear_decay_lower_bound=-20.0,
        linear_l2norm_eps=1e-6,
        num_attention_heads=32,
        num_key_value_heads=1,
        head_dim=256,
        v_head_dim=256,
        index_topk=2048,
        index_n_heads=8,
        index_head_dim=128,
        indexer_norm_eps=1e-6,
        dsa_fp8_indexer=True,
        dsa_fp8_kv_cache=True,
        n_routed_experts=512,
        num_experts_per_tok=10,
        routed_scaling_factor=3.16,
        router_bias_space="logit",
        scoring_func="sigmoid",
        norm_topk_prob=True,
        moe_intermediate_size=7168,
        moe_latent_size=1536,
        moe_shortcut_position="block_input",
    )
    for name, value in expected.items():
        if cfg.get(name) != value:
            raise ValueError(f"Flash requires {name}={value}, got {cfg.get(name)}")
    return cfg


def normalize(p: dict) -> dict:
    if p["hybrid_layer_pattern"] != PATTERN or p["n_layers"] != len(PATTERN):
        raise ValueError("Unexpected Flash sublayer schedule")
    d, g, m, r = p["dsa"], p["gdp"], p["moe"], p["residual"]["wide_residual"]
    if d["sharing"].split(",") != ["full" if c == "*" else "off" for c in PATTERN]:
        raise ValueError("Unsupported index sharing")
    if not (
        d["rope_head_dim"] == 0
        and p["nope"] == "nope"
        and g["output_gate"] == "mamba2"
        and g["decay"]["activation"] == "softplus"
        and m["num_shared_experts"] == 1
        and m["shortcut_moe_pos1"]
        and m["expert_latent_rms_norm"]
        and m["use_load_balancing_bias"]
        and m["renorm_strategy"] == "NORMALIZED_SIGMOID"
        and m["experts_fake_quant"] == "mxfp4"
        and p["ffn_type"] == "squared_relu"
    ):
        raise ValueError("Unsupported Flash attention, router or expert configuration")
    return _checked(
        dict(
            **_schedule(),
            hidden_size=p["dim"],
            intermediate_size=p["hidden_dim"],
            vocab_size=p["vocab_size"],
            max_position_embeddings=p["max_position_embeddings"],
            num_residual_streams=r["num_residuals"],
            wide_residual_max_forget=r["retention"]["max_forget"],
            activation_tanh_clamp_scale=p["squared_relu_tanh_clamp_scale"],
            rms_norm_eps=p["norm_eps"],
            linear_num_key_heads=g["n_qk_heads"],
            linear_num_value_heads=g["n_v_heads"],
            linear_key_head_dim=g["qk_head_dim"],
            linear_value_head_dim=g["v_head_dim"],
            linear_num_householder=g["num_householder"],
            linear_conv_kernel_dim=g["conv_kernel_size"],
            linear_decay_lower_bound=g["decay"]["lower_bound"],
            linear_l2norm_eps=1e-6,
            num_attention_heads=p["n_heads"],
            num_key_value_heads=p["n_kv_heads"],
            head_dim=p["head_dim"],
            v_head_dim=p["v_head_dim"] or p["head_dim"],
            index_topk=d["topk"],
            index_n_heads=d["n_heads"],
            index_head_dim=d["head_dim"],
            indexer_norm_eps=d["norm_eps"],
            dsa_fp8_indexer=d["fp8_indexer"],
            dsa_fp8_kv_cache=d["fp8_kv_cache"],
            n_routed_experts=m["num_experts"],
            num_experts_per_tok=m["num_experts_per_tok"],
            routed_scaling_factor=m["routed_scale"],
            router_bias_space=m["router_bias_space"],
            scoring_func="sigmoid",
            norm_topk_prob=True,
            moe_intermediate_size=m["expert_hidden_dim"],
            moe_latent_size=m["expert_latent_dim"],
            moe_shortcut_position="block_input",
        )
    )


def load_config(path: Path):
    config = path / "config.json"
    native = path / "params.json"
    saved = json.loads(config.read_text()) if config.exists() else {}
    if not native.exists():
        if not saved:
            raise FileNotFoundError("Missing params.json and config.json")
        return _checked(saved)
    derived = normalize(json.loads(native.read_text()))
    for k in derived.keys() & saved.keys():
        if derived[k] != saved[k]:
            raise ValueError(f"Native and converted configs disagree on {k}")
    return {**saved, **derived}


def moe_layers(cfg, rank=None):
    """Return the checkpoint's routed layers in execution order on either or both stages."""
    if rank not in (None, 0, 1) or len(cfg["ffn_layer_types"]) != 52:
        raise ValueError("Expected a two-stage Flash schedule")
    return [i for i, kind in enumerate(cfg["ffn_layer_types"]) if kind == "moe" and (rank is None or i // 26 == rank)]

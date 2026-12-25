# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Translate Mistral's native sublayer pattern into the Flash text decoder graph."""

from __future__ import annotations

import json
import re
from pathlib import Path

PATTERN = "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-"


def normalize(p: dict) -> dict:
    pattern = p["hybrid_layer_pattern"]
    if pattern != PATTERN or p["n_layers"] != len(pattern):
        raise ValueError("Unexpected Flash sublayer schedule")
    blocks = list(re.finditer(r"[M*][-E]?", pattern))
    if len(blocks) != 52 or "".join(m.group() for m in blocks) != pattern:
        raise ValueError("Invalid decoder pattern")
    d, g, m, r = p["dsa"], p["gdp"], p["moe"], p["residual"]["wide_residual"]
    if (p["dim"], p["head_dim"], p["n_heads"], p["n_kv_heads"], p["vocab_size"], p["max_position_embeddings"]) != (
        5632,
        256,
        32,
        1,
        262144,
        1048576,
    ):
        raise ValueError("Unsupported Flash text dimensions")
    if (d["topk"], d["n_heads"], d["head_dim"], d["rope_head_dim"], p["nope"]) != (2048, 8, 128, 0, "nope"):
        raise ValueError("Unsupported indexer")
    if (
        g["n_qk_heads"],
        g["n_v_heads"],
        g["num_householder"],
        g["qk_head_dim"],
        g["v_head_dim"],
        g["conv_kernel_size"],
        g["output_gate"],
        g["decay"]["activation"],
    ) != (40, 40, 3, 128, 64, 4, "mamba2", "softplus"):
        raise ValueError("Unsupported GDP geometry")
    if (
        m["num_experts"],
        m["num_experts_per_tok"],
        m["expert_latent_dim"],
        m["expert_hidden_dim"],
        m["num_shared_experts"],
    ) != (512, 10, 1536, 7168, 1):
        raise ValueError("Unsupported experts")
    if not (
        m["shortcut_moe_pos1"]
        and m["expert_latent_rms_norm"]
        and m["use_load_balancing_bias"]
        and m["renorm_strategy"] == "NORMALIZED_SIGMOID"
        and m["router_bias_space"] == "logit"
        and m["experts_fake_quant"] == "mxfp4"
        and p["ffn_type"] == "squared_relu"
        and r["num_residuals"] == 3
    ):
        raise ValueError("Unsupported router or residual contract")
    if (g["decay"]["lower_bound"], m["routed_scale"], p["hidden_dim"], p["squared_relu_tanh_clamp_scale"]) != (
        -20.0,
        3.16,
        22528,
        16.0,
    ):
        raise ValueError("Unsupported decay, routing scale or dense projection")
    ix = ["none" if b[0][0] == "M" else "full" for b in blocks]
    if d["sharing"].split(",") != ["full" if c == "*" else "off" for c in pattern]:
        raise ValueError("Unsupported index sharing")
    return dict(
        num_hidden_layers=len(blocks),
        num_sublayers=len(pattern),
        hidden_size=p["dim"],
        intermediate_size=p["hidden_dim"],
        vocab_size=p["vocab_size"],
        max_position_embeddings=p["max_position_embeddings"],
        layer_types=["linear_attention" if k == "none" else "deepseek_sparse_attention" for k in ix],
        indexer_types=ix,
        ffn_layer_types=[{"": "none", "-": "dense", "E": "moe"}[b[0][1:]] for b in blocks],
        block_sublayer_indices=[[b.start(), b.start() + 1 if len(b[0]) > 1 else None] for b in blocks],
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


def load_config(path: Path):
    config = path / "config.json"
    native = path / "params.json"
    saved = json.loads(config.read_text()) if config.exists() else {}
    if not native.exists():
        if not saved:
            raise FileNotFoundError("Missing params.json and config.json")
        return saved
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

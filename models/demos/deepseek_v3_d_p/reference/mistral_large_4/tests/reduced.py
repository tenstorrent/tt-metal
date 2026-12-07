# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reduced Mistral Large 4 configuration and random weights for the oracle's own tests.

The reduced model keeps every structural case of the real one in eight layers: a dense first layer,
MoE after it, NoPE on every 4th layer, a NoPE layer (7) that attends to an earlier NoPE layer's (3)
latent KV while running its own indexer, and layers (2, 5) that reuse the previous layer's top-k.
"""

from __future__ import annotations

import torch

from models.demos.deepseek_v3_d_p.reference.mistral_large_4.config import ML4Dims

NUM_LAYERS = 8
KV_SOURCE_LAYER = 3
KV_SHARING_LAYER = 7


def reduced_text_config(index_topk: int) -> dict:
    """An HF ``MistralLarge4TextConfig`` field dict. ``index_topk`` below the sequence length makes attention sparse."""
    return {
        "vocab_size": 97,
        "hidden_size": 64,
        "num_hidden_layers": NUM_LAYERS,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 8,
        "v_head_dim": 12,
        "kv_lora_rank": 16,
        "rms_norm_eps": 1e-5,
        "attention_bias": False,
        "hidden_act": "silu",
        "max_position_embeddings": 4096,
        "rope_parameters": {
            "rope_type": "yarn",
            "rope_theta": 10000.0,
            "factor": 256.0,
            "original_max_position_embeddings": 16,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "attention_factor": 1.0,
        },
        # 16 index heads: a query/key pair scores exactly zero only when every head's ReLU clips, so
        # exact ties, which top-k breaks by position in the tensor, do not decide a selection.
        "index_n_heads": 16,
        "index_head_dim": 16,
        "index_topk": index_topk,
        "intermediate_size": 96,
        "moe_intermediate_size": 48,
        "n_routed_experts": 8,
        "n_shared_experts": 1,
        "num_experts_per_tok": 4,
        "n_group": 1,
        "topk_group": 1,
        "routed_scaling_factor": 1.0,
        "final_logit_softcapping": 30.0,
        # Large enough that attention and routing are far from uniform, so a wrong scale shows.
        "initializer_range": 0.2,
        "no_rope_layers": [1, 1, 1, 0, 1, 1, 1, 0],
        "kv_source_layers": [0, 1, 2, 3, 4, 5, 6, KV_SOURCE_LAYER],
        "indexer_types": ["full", "full", "shared", "full", "full", "shared", "full", "full"],
        "mlp_layer_types": ["dense"] + ["sparse"] * (NUM_LAYERS - 1),
    }


def reduced_dims(index_topk: int) -> ML4Dims:
    return ML4Dims.from_text_config(reduced_text_config(index_topk))


def random_alpha(dims: ML4Dims, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(dims.qk_rope_head_dim // 2, generator=generator) * 0.3


def random_layer_weights(dims: ML4Dims, layer: int, seed: int = 0) -> dict:
    """Random float32 weights of one layer in the layout ``ML4Checkpoint.layer`` returns."""
    generator = torch.Generator().manual_seed(seed * 1000 + layer)

    def normal(*shape: int, std: float = 0.2, mean: float = 0.0) -> torch.Tensor:
        return torch.randn(*shape, generator=generator) * std + mean

    def ffn(intermediate: int) -> dict[str, torch.Tensor]:
        return {
            "gate_proj": normal(intermediate, hidden),
            "up_proj": normal(intermediate, hidden),
            "down_proj": normal(hidden, intermediate),
        }

    hidden, heads = dims.hidden_size, dims.num_heads
    nope_width = dims.qk_head_dim - dims.rope_dim(layer)
    attention = {
        "q_proj.weight": normal(heads * dims.qk_head_dim, hidden),
        "kv_b_proj.weight": normal(heads * (nope_width + dims.v_head_dim), dims.kv_lora_rank),
        "o_proj.weight": normal(hidden, heads * dims.v_head_dim),
        "softmax_scaling.scale": normal(heads, std=0.05),
        "softmax_scaling.bias": normal(heads, std=0.1, mean=1.0),
    }
    if not dims.shares_kv(layer):
        attention["kv_a_proj_with_mqa.weight"] = normal(dims.kv_lora_rank + dims.rope_dim(layer), hidden)
        attention["kv_a_layernorm.weight"] = normal(dims.kv_lora_rank, std=0.1, mean=1.0)
    if dims.runs_indexer[layer]:
        index_heads, index_width = dims.index_n_heads, dims.index_head_dim
        attention.update(
            {
                "indexer.q_input_norm.weight": normal(hidden, std=0.1, mean=1.0),
                "indexer.q_input_norm.bias": normal(hidden, std=0.1),
                "indexer.wq_b.weight": normal(index_heads * index_width, hidden),
                "indexer.softmax_scaling.scale": normal(index_heads, std=0.05),
                "indexer.softmax_scaling.bias": normal(index_heads, std=0.1, mean=1.0),
                "indexer.wk.weight": normal(index_width, hidden),
                "indexer.k_norm.weight": normal(index_width, std=0.1, mean=1.0),
                "indexer.k_norm.bias": normal(index_width, std=0.1),
                "indexer.weights_proj.weight": normal(index_heads, hidden),
            }
        )
    weights = {
        "input_layernorm": normal(hidden, std=0.1, mean=1.0),
        "post_attention_layernorm": normal(hidden, std=0.1, mean=1.0),
        "attention": attention,
    }
    if dims.is_moe[layer]:
        weights["moe"] = {
            "gate_weights": {"weight": normal(dims.n_routed_experts, hidden)},
            "routed_expert_weights": [ffn(dims.moe_intermediate_size) for _ in range(dims.n_routed_experts)],
            "shared_expert_weights": ffn(dims.moe_intermediate_size),
        }
    else:
        weights["ffn"] = ffn(dims.intermediate_size)
    return weights


def max_relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """Largest absolute difference relative to the expected tensor's RMS; sensitive to scale and to single elements."""
    assert actual.shape == expected.shape, f"shape {tuple(actual.shape)} != {tuple(expected.shape)}"
    return ((actual - expected).abs().max() / expected.pow(2).mean().sqrt()).item()


def same_selection(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    """True when two top-k index tensors select the same key set in every row (order and -1 padding aside)."""
    return torch.equal(actual.sort(dim=-1).values, expected.to(actual.dtype).sort(dim=-1).values)

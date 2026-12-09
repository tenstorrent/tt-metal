# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reduced Mistral Large 4 HF text config for the checkpoint reader's tests.

The reduced model keeps every structural case of the real one in eight layers: a dense first layer,
MoE after it, NoPE on every 4th layer, a NoPE layer (7) that attends to an earlier NoPE layer's (3)
latent KV, and layers (2, 5) that reuse the previous layer's top-k.
"""

from __future__ import annotations

NUM_LAYERS = 8
KV_SOURCE_LAYER = 3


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

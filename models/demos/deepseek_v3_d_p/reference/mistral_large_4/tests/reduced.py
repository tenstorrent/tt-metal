# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reduced Mistral Large 4 config for the checkpoint reader's tests: the model's HF-attribute config
(``mistral_large_4_hf_config``) at test size, as the GLM-5.4 tests reduce theirs.

The reduced model keeps every structural case of the real one in eight layers: a dense first layer,
MoE after it, NoPE on every 4th layer, a NoPE layer (7) that attends to an earlier NoPE layer's (3)
latent KV, and layers (2, 5) that reuse the previous layer's top-k.
"""

from __future__ import annotations

from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import mistral_large_4_hf_config

NUM_LAYERS = 8
KV_SOURCE_LAYER = 3


def reduced_hf_config(index_topk: int):
    """``mistral_large_4_hf_config`` at test size. ``index_topk`` below the sequence length makes attention sparse."""
    c = mistral_large_4_hf_config()
    c.vocab_size = 97
    c.hidden_size = 64
    c.num_hidden_layers = NUM_LAYERS
    c.num_attention_heads = c.num_key_value_heads = 4
    c.qk_nope_head_dim = c.qk_rope_head_dim = 8
    c.qk_head_dim = c.qk_nope_head_dim + c.qk_rope_head_dim
    c.v_head_dim = 12
    c.kv_lora_rank = 16
    c.rms_norm_eps = 1e-5
    c.rope_theta = 10000.0
    c.rope_scaling = {**c.rope_scaling, "factor": 256.0, "original_max_position_embeddings": 16}
    # 16 index heads: a query/key pair scores exactly zero only when every head's ReLU clips, so
    # exact ties, which top-k breaks by position in the tensor, do not decide a selection.
    c.index_n_heads = 16
    c.index_head_dim = 16
    c.index_topk = index_topk
    c.intermediate_size = 96
    c.moe_intermediate_size = 48
    c.n_routed_experts = 8
    c.num_experts_per_tok = 4
    c.first_k_dense_replace = 1
    c.no_rope_layers = [1, 1, 1, 0, 1, 1, 1, 0]
    c.kv_source_layers = [0, 1, 2, 3, 4, 5, 6, KV_SOURCE_LAYER]
    c.indexer_types = ["full", "full", "shared", "full", "full", "shared", "full", "full"]
    return c

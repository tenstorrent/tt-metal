# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Random MiniMax-M3.1 attention weights in the HF layout, and the layer's RoPE params, for the M3.1 attention tests."""

from __future__ import annotations

import ml_dtypes
import numpy as np

import ttml
from ttml.models.minimax_m3 import MiniMaxM3Config


def bf16(array: np.ndarray) -> np.ndarray:
    """``array`` rounded to bf16, as fp32."""
    return np.asarray(array, dtype=np.float32).astype(ml_dtypes.bfloat16).astype(np.float32)


def hf_attention_weights(cfg: MiniMaxM3Config, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Random bf16 weights of one layer's ``self_attn`` under their HF names."""
    q_out, kv_out = cfg.num_attention_heads * cfg.head_dim, cfg.num_key_value_heads * cfg.head_dim

    def normal(shape, std):
        return bf16(rng.standard_normal(shape, dtype=np.float32) * std)

    def norm_weight():
        # w such that 1 + w is a bf16 value, the value the folded device weight holds.
        return bf16(1.0 + normal((cfg.head_dim,), 0.3)) - 1.0

    return {
        "q_proj.weight": normal((q_out, cfg.hidden_size), 0.02),
        "k_proj.weight": normal((kv_out, cfg.hidden_size), 0.02),
        "v_proj.weight": normal((kv_out, cfg.hidden_size), 0.02),
        "o_proj.weight": normal((cfg.hidden_size, q_out), 0.02),
        "q_norm.weight": norm_weight(),
        "k_norm.weight": norm_weight(),
    }


def rope_params(cfg: MiniMaxM3Config) -> ttml.ops.rope.RotaryEmbeddingParams:
    """The RoPE params the layer takes: ``cfg``'s tables, rotating ``rotary_dim`` channels of each head."""
    return ttml.ops.rope.build_rope_params(
        cfg.max_position_embeddings, cfg.head_dim, cfg.rope_theta, rotary_dim=cfg.rotary_dim
    )

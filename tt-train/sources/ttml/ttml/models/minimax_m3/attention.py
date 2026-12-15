# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-M3.1 attention: Qwen3's attention layer with RoPE on part of each head.

Differences from Qwen3:
  - RoPE turns only the first ``rotary_dim`` channels of each head (64 of 128) and passes the rest through. The layer
    takes RoPE params built with ``rotary_dim``, and only the turned rows of each Q and K head are reordered into
    ttml's RoPE pairs (:func:`weights_from_hf`).
  - The per-head QK-norm scales by ``1 + w``. The 1 is folded into the norm weight at load, so a new layer, whose
    norm weights are ones, is M3.1 with ``w = 0``.
  - No projection biases.
  - M3.1's sparse attention keeps every key block up to ``sparse_topk_blocks * sparse_block_size`` tokens (2,048),
    where it is exactly causal attention. A config with longer RoPE tables (``max_position_embeddings``) is refused,
    and the layer checks that the RoPE tables it gets match the config.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

import ttml
from ttml.common.utils import unpermute_proj_rows
from ttml.models.qwen3.attention import Qwen3Attention


def weights_from_hf(config, hf: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """One layer's attention weights, from the HF checkpoint layout to this layer's parameters.

    Reorders the rows of each Q and K head that RoPE turns into ttml's pair order, reorders the QK-norm weights the
    same way and adds 1 to them in fp32, and stacks K over V into ``kv_proj``. The sparse attention's index weights
    (``index_*``) are not used: up to 2,048 tokens every key block is kept.

    Args:
        config: Needs ``num_attention_heads``, ``num_key_value_heads`` and ``rotary_dim``.
        hf: Arrays under the HF names of one layer's ``self_attn``: ``q_proj.weight``
            ``[num_attention_heads * head_dim, hidden_size]``, ``k_proj.weight`` and ``v_proj.weight``
            ``[num_key_value_heads * head_dim, hidden_size]``, ``o_proj.weight``
            ``[hidden_size, num_attention_heads * head_dim]``, ``q_norm.weight`` and ``k_norm.weight`` ``[head_dim]``.

    Returns:
        Arrays under this layer's parameter names (``named_parameters()``): ``q_proj.weight``, ``kv_proj.weight``,
        ``o_proj.weight``, ``q_norm.weight``, ``k_norm.weight``.
    """
    rotary_dim = config.rotary_dim

    def qk_rows(name, heads):
        return unpermute_proj_rows(np.asarray(hf[name]), heads, rotary_dim)

    def qk_norm(name):
        return unpermute_proj_rows(1.0 + np.asarray(hf[name], dtype=np.float32), 1, rotary_dim)

    k_proj = qk_rows("k_proj.weight", config.num_key_value_heads)
    return {
        "q_proj.weight": qk_rows("q_proj.weight", config.num_attention_heads),
        "kv_proj.weight": np.concatenate([k_proj, np.asarray(hf["v_proj.weight"])], axis=0),
        "o_proj.weight": np.asarray(hf["o_proj.weight"]),
        "q_norm.weight": qk_norm("q_norm.weight"),
        "k_norm.weight": qk_norm("k_norm.weight"),
    }


class MiniMaxM3Attention(Qwen3Attention):
    """Attention of one MiniMax-M3.1 layer, for sequences of up to 2,048 tokens.

    Qwen3Attention on weights in the layout of :func:`weights_from_hf`, on one device. Inputs must not be longer than
    ``max_position_embeddings`` tokens.

    Args:
        config: A ``MiniMaxM3Config``.
        layer_idx: The layer's index, used by the KV cache.
        rope_params: ``ttml.common.utils.build_rope_params_from_config(config, config.head_dim)``, shared by all
            layers.

    Raises:
        NotImplementedError: ``max_position_embeddings`` is above 2,048.
        ValueError: ``rope_params`` don't match ``config``: their length, rotary_dim, theta or RoPE scaling differ.
    """

    def __init__(self, config, layer_idx: int, rope_params: ttml.ops.rope.RotaryEmbeddingParams) -> None:
        dense_tokens = config.sparse_topk_blocks * config.sparse_block_size
        if config.max_position_embeddings > dense_tokens:
            raise NotImplementedError(
                f"max_position_embeddings {config.max_position_embeddings} is above {dense_tokens}: M3.1's sparse "
                "attention drops key blocks past sparse_topk_blocks * sparse_block_size tokens, and this layer "
                "computes causal attention over all of them"
            )
        tables = (
            rope_params.sequence_length,
            rope_params.head_dim,
            rope_params.rotary_dim,
            rope_params.theta,
            rope_params.rope_scaling_params.scaling_factor,
        )
        # build_rope_params keeps theta as an fp32 value. M3.1 doesn't scale RoPE, which is scaling_factor 1.
        wanted = (
            config.max_position_embeddings,
            config.head_dim,
            config.rotary_dim,
            float(np.float32(config.rope_theta)),
            1.0,
        )
        if tables != wanted:
            raise ValueError(
                f"rope_params have (positions, head_dim, rotary_dim, theta, scaling_factor) = {tables}, the config "
                f"needs {wanted}: build them with build_rope_params_from_config(config, config.head_dim)"
            )
        super().__init__(config, layer_idx, rope_params)

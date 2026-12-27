# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-M3.1 in ttml: the attention layer and its configuration.

The layer handles sequences of up to 2,048 tokens: there M3.1's sparse attention keeps every key block, so it is
exactly causal attention.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ttml.parallel import TPStrategy

from .attention import MiniMaxM3Attention, query_head_order, weights_from_hf

# sparse_attention_config switches for variants of M3's sparse attention that this layer does not implement.
_SPARSE_VARIANT_SWITCHES = (
    "sparse_enable_kv_share",
    "sparse_enable_vo_rope",
    "sparse_enable_estimate_lse",
    "sparse_kvshare_value_drop_rope_dim",
)


@dataclass(frozen=True)
class MiniMaxM3Config:
    """The MiniMax-M3.1 fields the attention layer reads; the defaults are M3.1's.

    ``max_position_embeddings`` is the length of the RoPE tables, so the longest sequence a run uses, not the
    model's trained context. ``sparse_block_size`` and ``sparse_topk_blocks`` come from the checkpoint's
    ``sparse_attention_config``: up to their product, sparse attention keeps every key block. ``tp_strategy`` is how
    a run splits the layer across the mesh's ``tp`` axis.
    """

    hidden_size: int = 6144
    num_attention_heads: int = 64
    num_key_value_heads: int = 4
    head_dim: int = 128
    rotary_dim: int = 64
    rope_theta: float = 10_000_000.0
    rms_norm_eps: float = 1e-6
    max_position_embeddings: int = 2048
    sparse_block_size: int = 128
    sparse_topk_blocks: int = 16
    tp_strategy: TPStrategy = TPStrategy.NONE

    @property
    def attention_bias(self) -> bool:
        """M3.1's attention projections have no bias."""
        return False

    @classmethod
    def from_hf_config(
        cls,
        text_config: Mapping,
        *,
        max_position_embeddings: int = 2048,
        tp_strategy: TPStrategy = TPStrategy.NONE,
    ) -> MiniMaxM3Config:
        """The attention configuration of a checkpoint's text model.

        Args:
            text_config: The checkpoint's ``text_config`` (the whole ``config.json`` of a text-only checkpoint).
            max_position_embeddings: The length of the RoPE tables, the longest sequence a run uses.
            tp_strategy: How a run splits the layer across the mesh's ``tp`` axis.

        Raises:
            NotImplementedError: The checkpoint's attention uses an option this layer does not implement.
        """
        get = text_config.get
        sparse = get("sparse_attention_config") or {}
        head_dim, rotary_dim, rotary_factor = get("head_dim"), get("rotary_dim"), get("partial_rotary_factor")
        # The index value branch exists on the sparse-attention layers whose sparse_disable_index_value entry is 0. A
        # layer without an entry, because the key is missing or its list is shorter, counts as having the branch.
        sparse_layers = sparse.get("sparse_attention_freq") or []
        no_index_value = list(sparse.get("sparse_disable_index_value") or [])
        no_index_value += [0] * (len(sparse_layers) - len(no_index_value))
        index_value_layers = [
            layer
            for layer, (sparse_layer, disabled) in enumerate(zip(sparse_layers, no_index_value))
            if sparse_layer and not disabled
        ]
        unsupported = [
            what
            for what, ok in (
                ("use_qk_norm false", get("use_qk_norm") is True),
                (f"qk_norm_type={get('qk_norm_type')!r}", get("qk_norm_type", "per_head") == "per_head"),
                ("use_gemma_norm false: the norms scale by w, not 1 + w", get("use_gemma_norm") is True),
                ("attention_output_gate", not get("attention_output_gate")),
                (f"rope_scaling={get('rope_scaling')!r}", not get("rope_scaling")),
                (
                    f"partial_rotary_factor={rotary_factor} with rotary_dim={rotary_dim}, head_dim={head_dim}",
                    rotary_factor is None or rotary_factor * head_dim == rotary_dim,
                ),
                (f"sliding_window={get('sliding_window')!r}", not get("sliding_window")),
                *((f"sparse_attention_config.{switch}", not sparse.get(switch)) for switch in _SPARSE_VARIANT_SWITCHES),
                (f"the sparse attention's index value branch on layers {index_value_layers}", not index_value_layers),
            )
            if not ok
        ]
        if unsupported:
            raise NotImplementedError(f"MiniMax-M3 attention options this layer does not implement: {unsupported}")
        return cls(
            hidden_size=get("hidden_size"),
            num_attention_heads=get("num_attention_heads"),
            num_key_value_heads=get("num_key_value_heads"),
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            rope_theta=float(get("rope_theta")),
            rms_norm_eps=get("rms_norm_eps"),
            max_position_embeddings=max_position_embeddings,
            sparse_block_size=sparse["sparse_block_size"],
            sparse_topk_blocks=sparse["sparse_topk_blocks"],
            tp_strategy=tp_strategy,
        )


__all__ = [
    "MiniMaxM3Attention",
    "MiniMaxM3Config",
    "query_head_order",
    "weights_from_hf",
]

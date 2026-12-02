# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-M3.1 model package, for sequences of up to 2,048 tokens: there M3.1's sparse attention keeps every key
block, so it is exactly causal attention.

The attention layer runs; the decoder layers refuse to until ttml's MLP kernels have M3.1's swigluoai activation. The
loader fills the model from a checkpoint already.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ttml.parallel import TPStrategy

from .. import RunnerType, WeightTyingType
from .attention import MiniMaxM3Attention, query_head_order, weights_from_hf
from .loader import CheckpointReader, load_block, load_hf_checkpoint, load_router
from .model import MiniMaxM3, MiniMaxM3Block

# The first three of M3.1's 60 layers have a dense MLP, the others a mixture of experts.
_M31_MOE_LAYER_FREQ = (0, 0, 0) + (1,) * 57


@dataclass(frozen=True)
class MiniMaxM3Config:
    """A MiniMax-M3.1 text model's configuration; the defaults are M3.1's.

    ``max_position_embeddings`` is the length of the RoPE tables, so the longest sequence a run uses, not the
    model's trained context. ``sparse_block_size`` and ``sparse_topk_blocks`` come from the checkpoint's
    ``sparse_attention_config``: up to their product, sparse attention keeps every key block. ``tp_strategy`` is how
    a run splits the layers across the mesh's ``tp`` axis. ``moe_layer_freq`` has one entry per layer: 1 for a
    mixture of experts, 0 for a dense MLP. ``intermediate_size`` is a routed expert's width.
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
    vocab_size: int = 200064
    num_hidden_layers: int = 60
    moe_layer_freq: tuple[int, ...] = _M31_MOE_LAYER_FREQ
    dense_intermediate_size: int = 12288
    intermediate_size: int = 3072
    shared_intermediate_size: int = 3072
    num_local_experts: int = 128
    num_experts_per_tok: int = 4
    n_shared_experts: int = 1
    routed_scaling_factor: float = 2.0
    swiglu_alpha: float = 1.702
    swiglu_limit: float = 7.0
    runner_type: RunnerType = RunnerType.Default

    @property
    def attention_bias(self) -> bool:
        """M3.1's attention projections have no bias."""
        return False

    @property
    def weight_tying(self) -> WeightTyingType:
        """M3.1's LM head has its own weight."""
        return WeightTyingType.Disabled

    @classmethod
    def from_hf_config(
        cls,
        text_config: Mapping,
        *,
        layers: Sequence[int] | None = None,
        max_position_embeddings: int = 2048,
        tp_strategy: TPStrategy = TPStrategy.NONE,
    ) -> MiniMaxM3Config:
        """The configuration of a checkpoint's text model.

        Args:
            text_config: The checkpoint's ``text_config`` (the whole ``config.json`` of a text-only checkpoint).
            layers: The checkpoint layer each block loads, in block order; all of them by default.
            max_position_embeddings: The length of the RoPE tables, the longest sequence a run uses.
            tp_strategy: How a run splits the layers across the mesh's ``tp`` axis.

        Raises:
            NotImplementedError: The checkpoint uses a feature this model does not implement.
        """
        get = text_config.get
        unsupported = [
            what
            for what, ok in (
                (f"hidden_act={get('hidden_act')!r}", get("hidden_act") == "swigluoai"),
                (f"scoring_func={get('scoring_func')!r}", get("scoring_func") == "sigmoid"),
                ("use_routing_bias false", get("use_routing_bias") is True),
                ("use_gemma_norm false: the norms scale by w, not 1 + w", get("use_gemma_norm") is True),
                ("use_qk_norm false", get("use_qk_norm") is True),
                (f"qk_norm_type={get('qk_norm_type')!r}", get("qk_norm_type", "per_head") == "per_head"),
                ("attention_output_gate", not get("attention_output_gate")),
                (f"rope_scaling={get('rope_scaling')!r}", not get("rope_scaling")),
                ("tie_word_embeddings", not get("tie_word_embeddings")),
                (
                    "a shared expert width other than n_shared_experts * intermediate_size",
                    get("shared_intermediate_size") == get("n_shared_experts") * get("intermediate_size"),
                ),
            )
            if not ok
        ]
        if unsupported:
            raise NotImplementedError(f"MiniMax-M3 checkpoint options this model does not implement: {unsupported}")
        moe_layer_freq = list(get("moe_layer_freq"))
        layers = range(get("num_hidden_layers")) if layers is None else layers
        sparse = get("sparse_attention_config")
        return cls(
            hidden_size=get("hidden_size"),
            num_attention_heads=get("num_attention_heads"),
            num_key_value_heads=get("num_key_value_heads"),
            head_dim=get("head_dim"),
            rotary_dim=get("rotary_dim"),
            rope_theta=float(get("rope_theta")),
            rms_norm_eps=get("rms_norm_eps"),
            max_position_embeddings=max_position_embeddings,
            sparse_block_size=sparse["sparse_block_size"],
            sparse_topk_blocks=sparse["sparse_topk_blocks"],
            tp_strategy=tp_strategy,
            vocab_size=get("vocab_size"),
            num_hidden_layers=len(layers),
            moe_layer_freq=tuple(int(moe_layer_freq[layer]) for layer in layers),
            dense_intermediate_size=get("dense_intermediate_size"),
            intermediate_size=get("intermediate_size"),
            shared_intermediate_size=get("shared_intermediate_size"),
            num_local_experts=get("num_local_experts"),
            num_experts_per_tok=get("num_experts_per_tok"),
            n_shared_experts=get("n_shared_experts"),
            routed_scaling_factor=float(get("routed_scaling_factor")),
            swiglu_alpha=float(get("swiglu_alpha")),
            swiglu_limit=float(get("swiglu_limit")),
        )


__all__ = [
    "CheckpointReader",
    "MiniMaxM3",
    "MiniMaxM3Attention",
    "MiniMaxM3Block",
    "MiniMaxM3Config",
    "load_block",
    "load_hf_checkpoint",
    "load_router",
    "query_head_order",
    "weights_from_hf",
]

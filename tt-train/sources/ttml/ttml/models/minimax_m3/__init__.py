# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-M3.1's text model in ttml: its configuration, attention layer, decoder layers and checkpoint loader.

The model handles sequences of up to 2,048 tokens: there M3.1's sparse attention keeps every key block, so it is
exactly causal attention. Every MLP (the dense ones, the routed experts and the shared expert) uses swigluoai, M3.1's
clamped SwiGLU.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ttml.parallel import TPStrategy

from .. import RunnerType, WeightTyingType
from .attention import MiniMaxM3Attention, query_head_order, weights_from_hf
from .loader import checkpoint_reader, load_block, load_hf_checkpoint, load_router
from .model import MiniMaxM3, MiniMaxM3Block

# The first three of M3.1's 60 layers have a dense MLP, the others a mixture of experts.
_M31_MOE_LAYER_FREQ = (0, 0, 0) + (1,) * 57

# sparse_attention_config switches for variants of M3's sparse attention that this layer does not implement.
_SPARSE_VARIANT_SWITCHES = (
    "sparse_enable_kv_share",
    "sparse_enable_vo_rope",
    "sparse_enable_estimate_lse",
    "sparse_kvshare_value_drop_rope_dim",
)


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

    def __post_init__(self) -> None:
        # ttml's DeepSeek MoE builds the shared expert n_shared_experts * intermediate_size wide, so another width
        # would be ignored.
        if self.shared_intermediate_size != self.n_shared_experts * self.intermediate_size:
            raise NotImplementedError(
                f"a shared expert width other than n_shared_experts * intermediate_size: shared_intermediate_size="
                f"{self.shared_intermediate_size}, n_shared_experts={self.n_shared_experts}, "
                f"intermediate_size={self.intermediate_size}"
            )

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
            NotImplementedError: The checkpoint uses an option this model does not implement.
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
                (f"hidden_act={get('hidden_act')!r}", get("hidden_act") == "swigluoai"),
                (f"scoring_func={get('scoring_func')!r}", get("scoring_func") == "sigmoid"),
                ("use_routing_bias false", get("use_routing_bias") is True),
                ("tie_word_embeddings", not get("tie_word_embeddings")),
            )
            if not ok
        ]
        if unsupported:
            raise NotImplementedError(f"MiniMax-M3 checkpoint options this model does not implement: {unsupported}")
        moe_layer_freq = list(get("moe_layer_freq"))
        layers = range(get("num_hidden_layers")) if layers is None else layers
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
    "MiniMaxM3",
    "MiniMaxM3Attention",
    "MiniMaxM3Block",
    "MiniMaxM3Config",
    "checkpoint_reader",
    "load_block",
    "load_hf_checkpoint",
    "load_router",
    "query_head_order",
    "weights_from_hf",
]

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Dimensions and per-layer schedules the Mistral Large 4 CPU oracle reads.

``ML4Dims`` is the only configuration input of this package. It is built from the checkpoint's
``config.json`` (``text_config``, the HF ``MistralLarge4TextConfig`` field names) or from the in-tree
HF-attribute config (``reference/mistral_large_4_config.py``); both must describe the same model.

This module imports neither torch nor the oracle, so production code may read it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

# HF hard-codes this epsilon for both indexer LayerNorms (``q_input_norm`` and ``k_norm``); the
# checkpoint's params.json states the same value as ``dsa.norm_eps``.
INDEX_NORM_EPS = 1e-6


@dataclass(frozen=True)
class ML4Dims:
    hidden_size: int
    num_layers: int
    vocab_size: int
    # Attention
    num_heads: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    kv_lora_rank: int
    rms_norm_eps: float
    # RoPE (YaRN frequencies; the softmax scale carries no YaRN factor)
    rope_theta: float
    yarn_factor: float
    yarn_original_max_position_embeddings: int
    yarn_beta_fast: float
    yarn_beta_slow: float
    # Indexer
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    # Feed-forward
    intermediate_size: int
    moe_intermediate_size: int
    n_routed_experts: int
    num_experts_per_tok: int
    routed_scaling_factor: float
    final_logit_softcapping: float
    # Per-layer schedules, one entry per layer
    uses_rope: tuple[bool, ...]
    kv_source_layers: tuple[int, ...]
    runs_indexer: tuple[bool, ...]
    is_moe: tuple[bool, ...]

    def __post_init__(self) -> None:
        for name in ("uses_rope", "kv_source_layers", "runs_indexer", "is_moe"):
            if len(getattr(self, name)) != self.num_layers:
                raise ValueError(f"{name} needs one entry per layer ({self.num_layers})")
        for layer, source in enumerate(self.kv_source_layers):
            if source > layer or self.kv_source_layers[source] != source:
                raise ValueError(f"layer {layer} must read the KV of an earlier layer that owns it, got {source}")
            if self.uses_rope[source] != self.uses_rope[layer]:
                raise ValueError(f"layer {layer} and its KV source {source} differ in RoPE use")
        if not self.runs_indexer[0]:
            raise ValueError("layer 0 must run the indexer: no earlier layer provides a top-k")

    @property
    def qk_head_dim(self) -> int:
        """Query/key width of every layer; also the width the softmax scale is derived from."""
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    def rope_dim(self, layer: int) -> int:
        """Rotated width of the layer's queries and keys: 0 on a NoPE layer."""
        return self.qk_rope_head_dim if self.uses_rope[layer] else 0

    def shares_kv(self, layer: int) -> bool:
        """True when the layer attends to another layer's latent KV and owns none."""
        return self.kv_source_layers[layer] != layer

    @classmethod
    def from_text_config(cls, text_config: Mapping[str, Any]) -> "ML4Dims":
        """From the checkpoint's ``config.json`` ``text_config`` (or ``MistralLarge4TextConfig.to_dict()``)."""
        tc = text_config
        rope = tc["rope_parameters"]
        if rope["rope_type"] != "yarn":
            raise ValueError(f"unsupported rope_type {rope['rope_type']!r}")
        # The oracle applies cos/sin unscaled and a plain qk_head_dim ** -0.5 softmax scale.
        if rope.get("attention_factor") != 1.0 or rope.get("mscale_all_dim"):
            raise ValueError("the oracle supports attention_factor 1.0 and no mscale_all_dim only")
        if tc["n_group"] != 1 or tc["topk_group"] != 1:
            raise ValueError("the oracle supports a single expert group only")
        if tc["num_key_value_heads"] != tc["num_attention_heads"]:
            raise ValueError("the oracle supports num_key_value_heads == num_attention_heads only")
        if tc["attention_bias"] or tc["hidden_act"] != "silu":
            raise ValueError("the oracle supports bias-free attention and silu only")
        if tc["n_shared_experts"] != 1:
            raise ValueError("the oracle supports one shared expert only")
        return cls(
            hidden_size=tc["hidden_size"],
            num_layers=tc["num_hidden_layers"],
            vocab_size=tc["vocab_size"],
            num_heads=tc["num_attention_heads"],
            qk_nope_head_dim=tc["qk_nope_head_dim"],
            qk_rope_head_dim=tc["qk_rope_head_dim"],
            v_head_dim=tc["v_head_dim"],
            kv_lora_rank=tc["kv_lora_rank"],
            rms_norm_eps=tc["rms_norm_eps"],
            rope_theta=float(rope["rope_theta"]),
            yarn_factor=float(rope["factor"]),
            yarn_original_max_position_embeddings=rope["original_max_position_embeddings"],
            yarn_beta_fast=float(rope["beta_fast"]),
            yarn_beta_slow=float(rope["beta_slow"]),
            index_n_heads=tc["index_n_heads"],
            index_head_dim=tc["index_head_dim"],
            index_topk=tc["index_topk"],
            intermediate_size=tc["intermediate_size"],
            moe_intermediate_size=tc["moe_intermediate_size"],
            n_routed_experts=tc["n_routed_experts"],
            num_experts_per_tok=tc["num_experts_per_tok"],
            routed_scaling_factor=tc["routed_scaling_factor"],
            final_logit_softcapping=tc["final_logit_softcapping"],
            uses_rope=tuple(bool(flag) for flag in tc["no_rope_layers"]),
            kv_source_layers=tuple(tc["kv_source_layers"]),
            runs_indexer=tuple(mode == "full" for mode in tc["indexer_types"]),
            is_moe=tuple(kind == "sparse" for kind in tc["mlp_layer_types"]),
        )

    @classmethod
    def from_checkpoint(cls, checkpoint_dir: str | Path) -> "ML4Dims":
        config = json.loads((Path(checkpoint_dir) / "config.json").read_text())
        return cls.from_text_config(config["text_config"])

    @classmethod
    def from_hf_attr_config(cls, config: Any) -> "ML4Dims":
        """From the in-tree HF-attribute config (``mistral_large_4_hf_config()``).

        That config renames ``rope_parameters`` to a DeepSeek-shaped ``rope_scaling`` with a top-level
        ``rope_theta``, and states the dense prefix as ``first_k_dense_replace``.
        """
        rope = config.rope_scaling
        if rope["type"] != "yarn" or not config.mla_disable_yarn_mscale:
            raise ValueError("the oracle supports YaRN frequencies without a softmax mscale only")
        if config.n_group != 1 or config.topk_group != 1 or config.n_shared_experts != 1:
            raise ValueError("the oracle supports a single expert group and one shared expert only")
        if config.index_k_norm_eps != INDEX_NORM_EPS:
            raise ValueError(f"indexer norm eps {config.index_k_norm_eps} differs from HF's {INDEX_NORM_EPS}")
        num_layers = config.num_hidden_layers
        return cls(
            hidden_size=config.hidden_size,
            num_layers=num_layers,
            vocab_size=config.vocab_size,
            num_heads=config.num_attention_heads,
            qk_nope_head_dim=config.qk_nope_head_dim,
            qk_rope_head_dim=config.qk_rope_head_dim,
            v_head_dim=config.v_head_dim,
            kv_lora_rank=config.kv_lora_rank,
            rms_norm_eps=config.rms_norm_eps,
            rope_theta=float(config.rope_theta),
            yarn_factor=float(rope["factor"]),
            yarn_original_max_position_embeddings=rope["original_max_position_embeddings"],
            yarn_beta_fast=float(rope["beta_fast"]),
            yarn_beta_slow=float(rope["beta_slow"]),
            index_n_heads=config.index_n_heads,
            index_head_dim=config.index_head_dim,
            index_topk=config.index_topk,
            intermediate_size=config.intermediate_size,
            moe_intermediate_size=config.moe_intermediate_size,
            n_routed_experts=config.n_routed_experts,
            num_experts_per_tok=config.num_experts_per_tok,
            routed_scaling_factor=config.routed_scaling_factor,
            final_logit_softcapping=config.final_logit_softcapping,
            uses_rope=tuple(bool(flag) for flag in config.no_rope_layers),
            kv_source_layers=tuple(config.kv_source_layers),
            runs_indexer=tuple(mode == "full" for mode in config.indexer_types),
            is_moe=tuple(layer >= config.first_k_dense_replace for layer in range(num_layers)),
        )

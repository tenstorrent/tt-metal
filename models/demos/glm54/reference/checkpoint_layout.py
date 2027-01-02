# SPDX-FileCopyrightText: © 2027 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Names and shapes of the GLM-5.4 text tensors, derived from the config.

The BF16 checkpoint stores every tensor as bf16 except ``e_score_correction_bias`` (fp32). A loader can compare this table
with ``model.safetensors.index.json`` before it reads any weight.
"""

from __future__ import annotations

import math
from collections.abc import Iterator

from models.demos.glm54.tt.config import GLM54Config

PREFIX = "model.language_model."
FP32_SUFFIX = "e_score_correction_bias"


def _attention(cfg: GLM54Config, indexer: bool) -> dict[str, tuple[int, ...]]:
    h, heads = cfg.hidden_size, cfg.num_attention_heads
    shapes = {
        "q_a_proj.weight": (cfg.q_lora_rank, h),
        "q_a_layernorm.weight": (cfg.q_lora_rank,),
        "q_b_proj.weight": (heads * (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim), cfg.q_lora_rank),
        "kv_a_proj_with_mqa.weight": (cfg.kvpe_dim, h),
        "kv_a_layernorm.weight": (cfg.kv_lora_rank,),
        "kv_b_proj.weight": (heads * (cfg.qk_nope_head_dim + cfg.v_head_dim), cfg.kv_lora_rank),
        "o_proj.weight": (h, heads * cfg.v_head_dim),
    }
    if indexer:
        shapes |= {
            "indexer.wq_b.weight": (cfg.index_n_heads * cfg.index_head_dim, cfg.q_lora_rank),
            "indexer.wk.weight": (cfg.index_head_dim, h),
            "indexer.weights_proj.weight": (cfg.index_n_heads, h),
            "indexer.k_norm.weight": (cfg.index_head_dim,),
            "indexer.k_norm.bias": (cfg.index_head_dim,),
        }
    return shapes


def _mlp(hidden: int, intermediate: int) -> dict[str, tuple[int, ...]]:
    return {
        "gate_proj.weight": (intermediate, hidden),
        "up_proj.weight": (intermediate, hidden),
        "down_proj.weight": (hidden, intermediate),
    }


def text_tensors(cfg: GLM54Config) -> Iterator[tuple[str, tuple[int, ...]]]:
    """Yield (name, shape) of every text tensor: embeddings, decoder layers, MTP layer, damp gates and head."""
    h = cfg.hidden_size
    yield PREFIX + "embed_tokens.weight", (cfg.vocab_size, h)
    yield PREFIX + "norm.weight", (h,)
    yield "lm_head.weight", (cfg.vocab_size, h)
    for cycle in range(cfg.loop_cycles):
        yield f"loop_region_gate_1_{cycle}.weight", (1, h)
        yield f"loop_region_gate_1_{cycle}.bias", (1,)
    for layer in range(cfg.num_hidden_layers + cfg.num_nextn_predict_layers):
        at = f"{PREFIX}layers.{layer}."
        yield at + "input_layernorm.weight", (h,)
        yield at + "post_attention_layernorm.weight", (h,)
        for name, shape in _attention(cfg, cfg.has_indexer(layer)).items():
            yield f"{at}self_attn.{name}", shape
        if cfg.is_sparse(layer):
            yield at + "mlp.gate.weight", (cfg.n_routed_experts, h)
            yield at + "mlp.gate." + FP32_SUFFIX, (cfg.n_routed_experts,)
            for name, shape in _mlp(h, cfg.moe_intermediate_size * cfg.n_shared_experts).items():
                yield f"{at}mlp.shared_experts.{name}", shape
            for expert in range(cfg.n_routed_experts):
                for name, shape in _mlp(h, cfg.moe_intermediate_size).items():
                    yield f"{at}mlp.experts.{expert}.{name}", shape
        else:
            for name, shape in _mlp(h, cfg.intermediate_size).items():
                yield f"{at}mlp.{name}", shape
        if layer >= cfg.num_hidden_layers:
            yield at + "enorm.weight", (h,)
            yield at + "hnorm.weight", (h,)
            yield at + "eh_proj.weight", (h, 2 * h)
            yield at + "shared_head.norm.weight", (h,)


def is_expert(name: str) -> bool:
    """True for a routed expert's weight."""
    return ".mlp.experts." in name


def parameter_counts(cfg: GLM54Config) -> tuple[int, int]:
    """(routed expert, other text) parameters, the MTP layer included."""
    experts = other = 0
    for name, shape in text_tensors(cfg):
        if is_expert(name):
            experts += math.prod(shape)
        else:
            other += math.prod(shape)
    return experts, other


def checkpoint_bytes(cfg: GLM54Config) -> int:
    """Size of the text tensors in the BF16 checkpoint."""
    return sum(math.prod(shape) * (4 if name.endswith(FP32_SUFFIX) else 2) for name, shape in text_tensors(cfg))

# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Tiny synthetic Qwen4-family config and random weights for the CPU oracle tests (no checkpoint needed).

``tiny_config`` is a real ``Qwen4Config`` (hidden 128, 4 layers = 3 GDN + 1 QSA, PLE on layer 1, 16 experts, a small
n-gram table) built through the same ``from_dict`` path as the real ``config.json``; ``synthetic_source`` fills EVERY
tensor of ``checkpoint.expected_shapes`` (same names, same shapes) so the oracles load it exactly like the checkpoint.
"""

from __future__ import annotations

import zlib

import torch

from models.demos.blackhole.qwen4_35b_a3b.checkpoint import DictSource, expected_dtype, expected_shapes
from models.demos.blackhole.qwen4_35b_a3b.config import Qwen4Config
from models.demos.blackhole.qwen4_35b_a3b.tt.ple import derive_hash_spec

TINY_TEXT_CONFIG = {
    "hidden_size": 128,
    "hc_count": 4,
    "hc_lowrank": 32,
    "vocab_size": 512,
    "num_hidden_layers": 4,
    "layer_types": ["linear_attention"] * 3 + ["full_attention"],
    "rms_norm_eps": 1e-6,
    "max_position_embeddings": 4096,
    "hidden_act": "silu",
    "linear_num_key_heads": 4,
    "linear_num_value_heads": 8,
    "linear_key_head_dim": 32,
    "linear_value_head_dim": 32,
    "linear_conv_kernel_dim": 4,
    "output_gate_type": "sigmoid",
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "indexer_n_heads": 4,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 32,
    "indexer_budget": 16,
    "indexer_compress_ratio": 4,
    "num_experts": 16,
    "num_experts_per_tok": 4,
    "moe_intermediate_size": 64,
    "shared_expert_intermediate_size": 64,
    "ple_layer_ids": [2],
    "ple_embed_dim": 64,
    "ngram_size": 3,
    "heads_per_ngram": 8,
    "ngram_vocab_size_base": 1000,
    "split_ngram_parts": 4,
    "make_ngram_vocab_size_divisible_by": 8,
    "ple_conv_kernel_size": 4,
    "mtp_num_hidden_layers": 1,
    "mtp": {"layer_types": ["full_attention"]},
    "eos_token_id": 2,
    "rope_parameters": {
        "rope_theta": 10000.0,
        "partial_rotary_factor": 0.5,
        "mrope_section": [3, 3, 2],
        "mrope_interleaved": True,
        "rope_type": "default",
    },
}


def tiny_config(**overrides) -> Qwen4Config:
    return Qwen4Config.from_dict({**TINY_TEXT_CONFIG, **overrides})


def synthetic_source(cfg: Qwen4Config, seed: int = 0, dtype: torch.dtype = torch.float32) -> DictSource:
    """Random weights for every text/MTP tensor name; deterministic per (seed, name), independent of dict order."""

    spec = derive_hash_spec(cfg) if cfg.ple_layers else None
    tensors = {}
    for name, shape in expected_shapes(cfg).items():
        generator = torch.Generator().manual_seed(seed * 1_000_003 + zlib.crc32(name.encode()))
        leaf = name.rsplit(".", 1)
        last = leaf[-1] if leaf[-1] != "weight" else name.rsplit(".", 2)[-2]
        normal = lambda std: torch.randn(shape, generator=generator) * std  # noqa: E731
        if expected_dtype(name) == "I64":
            tensors[name] = {
                "layer_multipliers": spec.layer_multipliers if spec else None,
                "ngram_heads_vocab_sizes": spec.head_vocab_sizes if spec else None,
                "ngram_heads_offsets": spec.head_offsets if spec else None,
            }[leaf[-1]].clone()
            continue
        if name.endswith("A_log"):
            value = torch.log(0.5 + 3.5 * torch.rand(shape, generator=generator))
        elif name.endswith("dt_bias"):
            value = normal(0.5)
        elif name.endswith("conv1d.weight"):
            value = normal(0.35)
        elif name.endswith("linear_attn.norm.weight"):
            value = 1.0 + normal(0.05)  # plain scale
        elif last in (
            "hc_norm",
            "norm_key",
            "norm_query",
            "norm_conv",
            "q_norm",
            "k_norm",
            "q_layernorm",
            "k_layernorm",
        ) or ("pre_fc_norm" in name):
            value = normal(0.1)  # zero-centered: effective scale 1 + w
        elif name == "model.language_model.embed_tokens.weight" or "ngram_embedding" in name:
            value = normal(1.0)
        else:
            value = normal(shape[-1] ** -0.5)  # nn.Linear-like fan-in scaling (also [E, out, in] expert stacks)
        tensors[name] = value.to(dtype)
    return DictSource(tensors)

# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""PLE oracle: host n-gram hash + table lookup, then the key/value/gate/dilated-conv mix into the 4-stream residual.

The PLE sits in the decoder layer ``cfg.ple_layers[0]`` (1 for Qwen4-35B-A3B: ``ple_layer_ids = [2]`` is 1-indexed)
and is added to the residual BEFORE that layer's attention hyper-connection read. The hash multipliers, head vocab
sizes and offsets are derived from the config (SplitMix64 + next primes) and cross-checked against the three small
tensors stored in the checkpoint; the hash ``ple_layer_index`` is the position in ``ple_layer_ids`` (0), not the layer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from models.demos.blackhole.qwen4_35b_a3b.config import Qwen4Config
from models.demos.blackhole.qwen4_35b_a3b.reference import (
    NGramHashSpec,
    build_ngram_hash_spec,
    causal_depthwise_conv1d,
    ngram_token_ids,
    zero_centered_rms_norm,
)


def ple_prefix(layer: int) -> str:
    return f"model.language_model.layers.{layer}.ple"


def derive_hash_spec(cfg: Qwen4Config, layer: int | None = None) -> NGramHashSpec:
    layer = cfg.ple_layers[0] if layer is None else layer
    return build_ngram_hash_spec(
        cfg.vocab_size,
        cfg.ngram_size,
        cfg.heads_per_ngram,
        cfg.ngram_vocab_size_base,
        cfg.ple_layers.index(layer),
        cfg.ple_seed,
        cfg.ngram_divisible_by,
    )


class HostPLEEmbedding:
    """Sparse lookup over the ``ngram_shards`` table parts of any source with ``tensor``/``tensor_rows``."""

    def __init__(self, source, cfg: Qwen4Config, layer: int | None = None):
        self.source, self.cfg = source, cfg
        self.layer = cfg.ple_layers[0] if layer is None else layer
        prefix = f"{ple_prefix(self.layer)}.ple_embedding"
        self.table_names = tuple(f"{prefix}.ngram_embedding.shard_{k}.weight" for k in range(cfg.ngram_shards))
        computed = derive_hash_spec(cfg, self.layer)
        stored = {
            name: source.tensor(f"{prefix}.{name}").long()
            for name in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")
        }
        for name, derived in (
            ("layer_multipliers", computed.layer_multipliers),
            ("ngram_heads_vocab_sizes", computed.head_vocab_sizes),
            ("ngram_heads_offsets", computed.head_offsets),
        ):
            if not torch.equal(stored[name], derived):
                raise ValueError(f"checkpoint PLE {name} disagrees with the hash derived from the config")
        self.spec = computed
        self.rows_per_shard = computed.padded_vocab_size // cfg.ngram_shards
        if self.rows_per_shard * cfg.ngram_shards != computed.padded_vocab_size:
            raise ValueError("padded n-gram rows do not split evenly over the table shards")

    def lookup(self, input_ids: torch.Tensor, previous_context: torch.Tensor | None = None):
        """(``[B,S,ple_embedding_width]`` embeddings, next token context ``[B,ngram_size-1]``)."""

        ids, next_context = ngram_token_ids(input_ids, previous_context, self.cfg.eos_token_id, self.spec)
        flat = ids.contiguous().view(-1)
        shard_of = torch.div(flat, self.rows_per_shard, rounding_mode="floor")
        rows = None
        for shard in torch.unique(shard_of).tolist():
            positions = torch.nonzero(shard_of == shard).flatten()
            part = self.source.tensor_rows(self.table_names[shard], flat[positions] - shard * self.rows_per_shard)
            rows = torch.empty((flat.numel(), part.shape[-1]), dtype=part.dtype) if rows is None else rows
            rows.index_copy_(0, positions, part)
        return rows.reshape(*ids.shape, -1).flatten(-2), next_context


@dataclass(frozen=True)
class PleWeights:
    hidden_size: int
    branches: int
    conv_kernel: int
    conv_dilation: int
    eps: float
    key: torch.Tensor  # [S*H, Pe]
    value: torch.Tensor  # [H, Pe]
    norm_key: torch.Tensor
    norm_query: torch.Tensor
    norm_conv: torch.Tensor
    conv: torch.Tensor  # [S*H, 1, K]

    @classmethod
    def load(cls, source, cfg: Qwen4Config, layer: int | None = None) -> "PleWeights":
        layer = cfg.ple_layers[0] if layer is None else layer
        prefix = ple_prefix(layer)
        names = {
            "key": "key_proj.weight",
            "value": "value_proj.weight",
            "norm_key": "norm_key.weight",
            "norm_query": "norm_query.weight",
            "norm_conv": "norm_conv.weight",
            "conv": "conv1d.weight",
        }
        tensors = {field: source.tensor(f"{prefix}.{name}") for field, name in names.items()}
        width = cfg.residual_width
        expected = {
            "key": (width, cfg.ple_embedding_width),
            "value": (cfg.hidden_size, cfg.ple_embedding_width),
            "norm_key": (width,),
            "norm_query": (width,),
            "norm_conv": (width,),
            "conv": (width, 1, cfg.ple_conv_kernel),
        }
        for name, shape in expected.items():
            if tuple(tensors[name].shape) != shape:
                raise ValueError(f"PLE {name} must be {shape}, got {tuple(tensors[name].shape)}")
        return cls(
            cfg.hidden_size,
            cfg.residual_branches,
            cfg.ple_conv_kernel,
            cfg.ple_conv_dilation,
            cfg.rms_norm_eps,
            **tensors,
        )


@dataclass(frozen=True)
class PleState:
    token_context: torch.Tensor  # [B, ngram_size - 1] int64 (EOS at sequence start)
    conv: torch.Tensor  # [B, S*H, (K-1)*dilation] last NORMALIZED inputs


class Ple:
    def __init__(self, embedding: HostPLEEmbedding, weights: PleWeights):
        self.embedding, self.weights = embedding, weights

    def forward(
        self, hidden_states: torch.Tensor, input_ids: torch.Tensor, state: PleState | None = None
    ) -> tuple[torch.Tensor, PleState]:
        """``hidden_states [B,T,S*H]`` (residual entering the PLE layer) -> (PLE term ``[B,T,S*H]``, next state)."""

        w = self.weights
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != w.branches * w.hidden_size:
            raise ValueError(f"PLE hidden_states must be [batch, sequence, {w.branches * w.hidden_size}]")
        if input_ids.shape != hidden_states.shape[:2] or input_ids.dtype != torch.long:
            raise ValueError("PLE input_ids must be int64 [batch, sequence] aligned with hidden_states")
        embeddings, next_context = self.embedding.lookup(input_ids, None if state is None else state.token_context)
        embeddings = embeddings.to(hidden_states.dtype)
        key = zero_centered_rms_norm(F.linear(embeddings, w.key), w.norm_key, w.eps, group_size=w.hidden_size)
        key = key.unflatten(-1, (w.branches, w.hidden_size))
        value = F.linear(embeddings, w.value)
        query = zero_centered_rms_norm(hidden_states, w.norm_query, w.eps, group_size=w.hidden_size)
        query = query.unflatten(-1, (w.branches, w.hidden_size))
        gate = (key * query).sum(dim=-1, keepdim=True) / math.sqrt(w.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_value = (torch.sigmoid(gate) * value.unsqueeze(-2)).flatten(-2)
        normalized = zero_centered_rms_norm(gated_value, w.norm_conv, w.eps, group_size=w.hidden_size)
        convolution, conv_state = causal_depthwise_conv1d(
            normalized.transpose(1, 2),
            w.conv.squeeze(1),
            None if state is None else state.conv,
            dilation=w.conv_dilation,
            activation="silu",
        )
        return gated_value + convolution.transpose(1, 2), PleState(next_context, conv_state)

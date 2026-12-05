# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Qwen Sparse Attention oracle: gated GQA attention over the tokens the indexer selects.

Exact semantics: ``q_proj`` rows are per-head ``[q(D) | gate(D)]``; q/k are zero-centered RMS-normed then partial RoPE;
query head h uses KV head ``h // gqa`` (HF ``repeat_kv`` order); the indexer pools raw index keys in groups of
``compress_ratio``, scores them with ``sum_h relu(q_h . k)`` and keeps the best ``budget / ratio`` groups plus the
incomplete causal tail (``reference.qsa_selected_token_mask``). The cache keeps RAW per-token index keys and re-pools
(simple, 4x the bytes of the compressed layout; selection results are identical).

``QsaWeights.chip_shard(geometry, chip)`` gives one chip of the TP-over-KV-heads layout: its query heads, its KV head and
the matching ``o_proj`` columns; the indexer is replicated (every chip scores all index heads). ``forward`` on a
shard returns that chip's PARTIAL output; the sum over the ``kv_tp`` chips of a DP group is the full output.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F

from models.demos.blackhole.qwen4_35b_a3b.config import QsaGeometry, Qwen4Config
from models.demos.blackhole.qwen4_35b_a3b.reference import (
    apply_partial_rope,
    qsa_selected_token_mask,
    zero_centered_rms_norm,
)


def causal_mask(batch: int, sequence: int, previous: int = 0) -> torch.Tensor:
    """Bool visibility mask ``[B,1,S,previous+S]`` for ``sequence`` new tokens after ``previous`` cached ones."""

    query = torch.arange(previous, previous + sequence).view(sequence, 1)
    key = torch.arange(previous + sequence).view(1, -1)
    return (key <= query).view(1, 1, sequence, -1).expand(batch, -1, -1, -1)


@dataclass(frozen=True)
class QsaDims:
    hidden_size: int
    query_heads: int
    kv_heads: int
    head_dim: int
    rope_dim: int
    index_query_heads: int
    index_kv_heads: int
    index_head_dim: int
    token_budget: int
    compress_ratio: int

    @classmethod
    def from_config(cls, cfg: Qwen4Config) -> "QsaDims":
        return cls(
            cfg.hidden_size,
            cfg.qsa_query_heads,
            cfg.qsa_kv_heads,
            cfg.qsa_head_dim,
            cfg.qsa_rope_dim,
            cfg.index_query_heads,
            cfg.index_kv_heads,
            cfg.index_head_dim,
            cfg.index_budget,
            cfg.index_compress_ratio,
        )

    @property
    def gqa(self) -> int:
        return self.query_heads // self.kv_heads

    @property
    def query_width(self) -> int:
        return self.query_heads * self.head_dim

    @property
    def kv_width(self) -> int:
        return self.kv_heads * self.head_dim


@dataclass(frozen=True)
class QsaState:
    """Append-only cache: raw index keys ``[B,S,Dk]`` and post-RoPE keys / values ``[B,kv_heads,S,D]``."""

    raw_index_keys: torch.Tensor
    keys: torch.Tensor
    values: torch.Tensor

    @property
    def length(self) -> int:
        return self.raw_index_keys.shape[1]


@dataclass(frozen=True)
class QsaWeights:
    dims: QsaDims
    eps: float
    qg: torch.Tensor  # q_proj [2*query_width, H], per-head [q | gate]
    k: torch.Tensor
    v: torch.Tensor
    out: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    index_qk: torch.Tensor  # [(index_heads + 1) * index_dim, H]
    index_q_norm: torch.Tensor
    index_k_norm: torch.Tensor

    @classmethod
    def load(cls, source, cfg: Qwen4Config, prefix: str) -> "QsaWeights":
        """``prefix`` is the decoder layer prefix, e.g. ``model.language_model.layers.3`` or ``mtp.layers.0``."""

        dims = QsaDims.from_config(cfg)
        names = {
            "qg": "q_proj.weight",
            "k": "k_proj.weight",
            "v": "v_proj.weight",
            "out": "o_proj.weight",
            "q_norm": "q_norm.weight",
            "k_norm": "k_norm.weight",
            "index_qk": "indexer.index_qk_proj.weight",
            "index_q_norm": "indexer.q_layernorm.weight",
            "index_k_norm": "indexer.k_layernorm.weight",
        }
        tensors = {field: source.tensor(f"{prefix}.self_attn.{name}") for field, name in names.items()}
        expected = {
            "qg": (2 * dims.query_width, dims.hidden_size),
            "k": (dims.kv_width, dims.hidden_size),
            "v": (dims.kv_width, dims.hidden_size),
            "out": (dims.hidden_size, dims.query_width),
            "q_norm": (dims.head_dim,),
            "k_norm": (dims.head_dim,),
            "index_qk": ((dims.index_query_heads + dims.index_kv_heads) * dims.index_head_dim, dims.hidden_size),
            "index_q_norm": (dims.index_head_dim,),
            "index_k_norm": (dims.index_head_dim,),
        }
        for name, shape in expected.items():
            if tuple(tensors[name].shape) != shape:
                raise ValueError(f"{prefix} QSA {name} must be {shape}, got {tuple(tensors[name].shape)}")
        return cls(dims=dims, eps=cfg.rms_norm_eps, **tensors)

    def chip_shard(self, geometry: QsaGeometry, chip: int) -> "QsaWeights":
        d = self.dims
        if not 0 <= chip < geometry.tp:
            raise IndexError(f"chip {chip} is outside [0, {geometry.tp})")
        kv_index = chip % geometry.kv_tp
        q_per, kv_per = geometry.q_heads_per_chip, geometry.kv_heads_per_chip
        if (q_per, kv_per) != (d.query_heads // geometry.kv_tp, d.kv_heads // geometry.kv_tp):
            raise ValueError("geometry does not match these weights")
        q0, q1 = kv_index * q_per, (kv_index + 1) * q_per
        k0, k1 = kv_index * kv_per, (kv_index + 1) * kv_per
        qg = self.qg.reshape(d.query_heads, 2 * d.head_dim, d.hidden_size)[q0:q1].reshape(-1, d.hidden_size)
        return replace(
            self,
            dims=replace(d, query_heads=q_per, kv_heads=kv_per),
            qg=qg.contiguous(),
            k=self.k[k0 * d.head_dim : k1 * d.head_dim].contiguous(),
            v=self.v[k0 * d.head_dim : k1 * d.head_dim].contiguous(),
            out=self.out[:, q0 * d.head_dim : q1 * d.head_dim].contiguous(),
        )


class Qsa:
    def __init__(self, weights: QsaWeights):
        self.weights = weights

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor,
        state: QsaState | None = None,
    ) -> tuple[torch.Tensor, QsaState, torch.Tensor]:
        """``hidden_states [B,S,H]`` -> (output ``[B,S,H]``, next state, selected-token mask ``[B,1,S,K]``).

        ``position_embeddings`` = (cos, sin) ``[B,K,rope_dim]`` covering cache + new tokens; ``attention_mask``
        ``[B,1,S,K]`` (bool visible or float 0/-inf).
        """

        w, d = self.weights, self.weights.dims
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != d.hidden_size:
            raise ValueError(f"hidden_states must be [batch, sequence, {d.hidden_size}]")
        batch, sequence, _ = hidden_states.shape
        previous = 0 if state is None else state.length
        key_length = previous + sequence
        if attention_mask.shape != (batch, 1, sequence, key_length):
            raise ValueError(f"QSA mask must be [B,1,{sequence},{key_length}]")
        cos, sin = position_embeddings
        if cos.shape != (batch, key_length, d.rope_dim) or sin.shape != cos.shape:
            raise ValueError(f"position embeddings must cover the whole cache as [B,{key_length},{d.rope_dim}]")
        current_cos, current_sin = cos[:, -sequence:].unsqueeze(1), sin[:, -sequence:].unsqueeze(1)

        index_query, current_raw = torch.split(
            F.linear(hidden_states, w.index_qk),
            (d.index_query_heads * d.index_head_dim, d.index_kv_heads * d.index_head_dim),
            dim=-1,
        )
        index_query = index_query.reshape(batch, sequence, d.index_query_heads, d.index_head_dim)
        raw_keys = current_raw if state is None else torch.cat([state.raw_index_keys, current_raw], dim=1)
        selected = qsa_selected_token_mask(
            index_query,
            raw_keys,
            cos,
            sin,
            attention_mask,
            q_norm_weight=w.index_q_norm,
            k_norm_weight=w.index_k_norm,
            token_budget=d.token_budget,
            compress_ratio=d.compress_ratio,
            eps=w.eps,
        )
        visible = attention_mask if attention_mask.dtype == torch.bool else attention_mask == 0
        selected_visible = selected if selected.dtype == torch.bool else selected == 0
        combined = visible & selected_visible

        qg = F.linear(hidden_states, w.qg).view(batch, sequence, d.query_heads, 2 * d.head_dim)
        query, gate = torch.chunk(qg, 2, dim=-1)
        gate = gate.reshape(batch, sequence, d.query_width)
        query = zero_centered_rms_norm(query, w.q_norm, w.eps).transpose(1, 2)
        key = zero_centered_rms_norm(
            F.linear(hidden_states, w.k).view(batch, sequence, d.kv_heads, d.head_dim), w.k_norm, w.eps
        )
        value = F.linear(hidden_states, w.v).view(batch, sequence, d.kv_heads, d.head_dim).transpose(1, 2)
        query = apply_partial_rope(query, current_cos, current_sin)
        key = apply_partial_rope(key.transpose(1, 2), current_cos, current_sin)
        if state is not None:
            key, value = torch.cat([state.keys, key], dim=-2), torch.cat([state.values, value], dim=-2)

        scores = torch.matmul(query, key.repeat_interleave(d.gqa, dim=1).transpose(2, 3)) * (d.head_dim**-0.5)
        scores = scores.masked_fill(~combined, torch.finfo(scores.dtype).min)
        probabilities = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
        output = torch.matmul(probabilities, value.repeat_interleave(d.gqa, dim=1))
        output = output.transpose(1, 2).contiguous().reshape(batch, sequence, d.query_width) * torch.sigmoid(gate)
        return F.linear(output, w.out), QsaState(raw_keys, key, value), selected_visible

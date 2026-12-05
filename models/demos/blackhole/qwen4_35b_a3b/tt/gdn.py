# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Gated DeltaNet oracle: conv + gated delta rule (decode step and chunked prefill) + sigmoid-gated RMSNorm.

Layout facts (checked against the checkpoint): ``in_proj_qkv`` rows are the plain concatenation ``[q | k | v]``
(not head-interleaved), q/k head i feeds value heads ``i*gqa .. (i+1)*gqa-1`` (``repeat_interleave``), the output gate
is ``config.gdn_output_gate`` (sigmoid for Qwen4), the recurrent state is FP32 ``[Hv, Dk, Dv]`` per user.

``GdnWeights.chip_shard(tp, chip)`` returns the weights of one TP chip (contiguous q/k heads and their value heads);
running the same ``forward`` on a shard gives that chip's PARTIAL ``out_proj`` result, and the sum over chips is the
full output (the single all-reduce of the block).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F

from models.demos.blackhole.qwen4_35b_a3b.config import Qwen4Config
from models.demos.blackhole.qwen4_35b_a3b.reference import (
    causal_depthwise_conv1d,
    gated_delta_chunked,
    gated_delta_recurrent,
    gated_rms_norm,
)


@dataclass(frozen=True)
class GdnDims:
    hidden_size: int
    qk_heads: int
    value_heads: int
    key_dim: int
    value_dim: int
    conv_kernel: int

    @classmethod
    def from_config(cls, cfg: Qwen4Config) -> "GdnDims":
        return cls(
            cfg.hidden_size,
            cfg.gdn_qk_heads,
            cfg.gdn_value_heads,
            cfg.gdn_key_head_dim,
            cfg.gdn_value_head_dim,
            cfg.gdn_conv_kernel,
        )

    @property
    def gqa(self) -> int:
        return self.value_heads // self.qk_heads

    @property
    def qk_width(self) -> int:
        return self.qk_heads * self.key_dim

    @property
    def value_width(self) -> int:
        return self.value_heads * self.value_dim

    @property
    def qkv_width(self) -> int:
        return 2 * self.qk_width + self.value_width


@dataclass(frozen=True)
class GdnState:
    conv: torch.Tensor  # [B, qkv_width, conv_kernel - 1]
    recurrent: torch.Tensor  # [B, value_heads, key_dim, value_dim] FP32


@dataclass(frozen=True)
class GdnWeights:
    dims: GdnDims
    eps: float
    output_gate: str
    qkv: torch.Tensor
    z: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor
    out: torch.Tensor
    conv: torch.Tensor  # [qkv_width, 1, K]
    dt_bias: torch.Tensor
    A_log: torch.Tensor
    norm: torch.Tensor  # [value_dim], plain scale (no 1 + w)

    @classmethod
    def load(cls, source, cfg: Qwen4Config, prefix: str) -> "GdnWeights":
        """``prefix`` is the decoder layer prefix, e.g. ``model.language_model.layers.0``."""

        dims = GdnDims.from_config(cfg)
        names = {
            "qkv": "in_proj_qkv.weight",
            "z": "in_proj_z.weight",
            "a": "in_proj_a.weight",
            "b": "in_proj_b.weight",
            "out": "out_proj.weight",
            "conv": "conv1d.weight",
            "dt_bias": "dt_bias",
            "A_log": "A_log",
            "norm": "norm.weight",
        }
        tensors = {field: source.tensor(f"{prefix}.linear_attn.{name}") for field, name in names.items()}
        expected = {
            "qkv": (dims.qkv_width, dims.hidden_size),
            "z": (dims.value_width, dims.hidden_size),
            "a": (dims.value_heads, dims.hidden_size),
            "b": (dims.value_heads, dims.hidden_size),
            "out": (dims.hidden_size, dims.value_width),
            "conv": (dims.qkv_width, 1, dims.conv_kernel),
            "dt_bias": (dims.value_heads,),
            "A_log": (dims.value_heads,),
            "norm": (dims.value_dim,),
        }
        for name, shape in expected.items():
            if tuple(tensors[name].shape) != shape:
                raise ValueError(f"{prefix} GDN {name} must be {shape}, got {tuple(tensors[name].shape)}")
        return cls(dims=dims, eps=cfg.rms_norm_eps, output_gate=cfg.gdn_output_gate, **tensors)

    def chip_shard(self, tp: int, chip: int) -> "GdnWeights":
        d = self.dims
        if not 0 <= chip < tp or d.qk_heads % tp or d.value_heads % tp:
            raise ValueError(
                f"cannot give chip {chip} of {tp} an equal head share ({d.qk_heads}/{d.value_heads} heads)"
            )
        qk, v = d.qk_heads // tp, d.value_heads // tp
        q0, q1 = chip * qk * d.key_dim, (chip + 1) * qk * d.key_dim
        v0, v1 = chip * v * d.value_dim, (chip + 1) * v * d.value_dim
        h0, h1 = chip * v, (chip + 1) * v

        def rows(t: torch.Tensor) -> torch.Tensor:
            k0 = d.qk_width
            return torch.cat([t[q0:q1], t[k0 + q0 : k0 + q1], t[2 * k0 + v0 : 2 * k0 + v1]]).contiguous()

        return replace(
            self,
            dims=replace(d, qk_heads=qk, value_heads=v),
            qkv=rows(self.qkv),
            conv=rows(self.conv),
            z=self.z[v0:v1].contiguous(),
            a=self.a[h0:h1].contiguous(),
            b=self.b[h0:h1].contiguous(),
            out=self.out[:, v0:v1].contiguous(),
            dt_bias=self.dt_bias[h0:h1].contiguous(),
            A_log=self.A_log[h0:h1].contiguous(),
        )


class Gdn:
    def __init__(self, weights: GdnWeights):
        self.weights = weights

    def initial_state(self, batch: int, dtype: torch.dtype) -> GdnState:
        d = self.weights.dims
        return GdnState(
            conv=torch.zeros(batch, d.qkv_width, d.conv_kernel - 1, dtype=dtype),
            recurrent=torch.zeros(batch, d.value_heads, d.key_dim, d.value_dim, dtype=torch.float32),
        )

    def forward(
        self, hidden_states: torch.Tensor, state: GdnState | None = None, *, mode: str = "auto", chunk_size: int = 64
    ) -> tuple[torch.Tensor, GdnState]:
        """``hidden_states [B,S,H]`` -> (``[B,S,H]``, next state).

        ``mode``: "recurrent" (serial scan; the decode step), "chunked" (prefill form), or "auto" (chunked for S > 1,
        like HF). All modes are the same math.
        """

        w, d = self.weights, self.weights.dims
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != d.hidden_size:
            raise ValueError(f"hidden_states must be [batch, sequence, {d.hidden_size}]")
        batch, sequence, _ = hidden_states.shape
        state = state or self.initial_state(batch, hidden_states.dtype)
        if tuple(state.conv.shape) != (batch, d.qkv_width, d.conv_kernel - 1):
            raise ValueError(f"GDN conv state must be {(batch, d.qkv_width, d.conv_kernel - 1)}")
        if tuple(state.recurrent.shape) != (batch, d.value_heads, d.key_dim, d.value_dim) or (
            state.recurrent.dtype != torch.float32
        ):
            raise ValueError("GDN recurrent state shape/dtype does not match the FP32 contract")

        qkv, conv_state = causal_depthwise_conv1d(
            F.linear(hidden_states, w.qkv).transpose(1, 2), w.conv.squeeze(1), state.conv, activation="silu"
        )
        query, key, value = torch.split(qkv.transpose(1, 2), (d.qk_width, d.qk_width, d.value_width), dim=-1)
        query = query.reshape(batch, sequence, d.qk_heads, d.key_dim).repeat_interleave(d.gqa, dim=2)
        key = key.reshape(batch, sequence, d.qk_heads, d.key_dim).repeat_interleave(d.gqa, dim=2)
        value = value.reshape(batch, sequence, d.value_heads, d.value_dim)

        beta = F.linear(hidden_states, w.b).sigmoid()
        log_decay = -w.A_log.float().exp() * F.softplus(F.linear(hidden_states, w.a).float() + w.dt_bias.float())
        scan = (
            gated_delta_recurrent if mode == "recurrent" or (mode == "auto" and sequence == 1) else gated_delta_chunked
        )
        if mode not in ("auto", "recurrent", "chunked"):
            raise ValueError(f"unknown GDN mode {mode!r}")
        kwargs = {"chunk_size": chunk_size} if scan is gated_delta_chunked else {}
        core, recurrent = scan(query, key, value, log_decay, beta, state.recurrent, **kwargs)

        z = F.linear(hidden_states, w.z).reshape(batch, sequence, d.value_heads, d.value_dim)
        gated = gated_rms_norm(core, z, w.norm, w.eps, w.output_gate)
        return F.linear(gated.flatten(-2), w.out), GdnState(conv=conv_state, recurrent=recurrent)

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Gated full attention, bidirectional (HF `Qwen3_5Attention` with config.is_causal=False).

  q, gate = split_per_head(q_proj(x))         8 heads x 256, gate is the 2nd half of each head's 512
  q = q_norm(q); k = k_norm(k_proj(x))        zero-centered RMSNorm over head_dim
  q, k = partial rotate-half RoPE (64 of 256 channels, interleaved MRoPE cos/sin)
  o = softmax(q k^T / sqrt(256)) v            GQA 8:2, NON-causal, key padding excluded
  out = o_proj(o * sigmoid(gate))

Padding / batching: every text module works on the packed layout [1, 1, N, hidden] with
N = B * S_pad (row b*S_pad + t = token t of sequence b). Attention runs ONE windowed SDPA over the
packed sequence: `cu_window_seqlens` = [0, L_0, S_pad, S_pad + L_1, 2*S_pad, ...] (a boundary is
dropped when L_b == S_pad) makes the attention block-diagonal, so each valid token sees exactly
the valid tokens of its own sequence (HF's bidirectional mask with key padding), and padded rows only
see padded rows (their outputs are don't-care). No dense [S, S] mask is ever materialized.

Contract
  forward(x, cos, sin, cu_window_seqlens)
  x     : [1, 1, N, hidden] TILE bfloat16 (input_layernorm output).
  cos/sin: [1, 1, N, rotary_dim] TILE bfloat16 (RotaryEmbedding.forward).
  cu_window_seqlens: ttnn uint32 [W] ROW_MAJOR on device, as above (at most 1024 entries).
  output: [1, 1, N, hidden] TILE, `out_dtype` (default: residual dtype).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

import ttnn
from models.common.lazy_weight import LazyWeight
from models.common.lightweightmodule import LightweightModule
from models.demos.pplx_embed_v2_context.tt.config import PrecisionConfig, TextConfig
from models.demos.pplx_embed_v2_context.tt.rms_norm import RMSNorm
from models.demos.pplx_embed_v2_context.tt.rope import apply_rotary
from models.demos.pplx_embed_v2_context.tt.weights import linear_weight, require


def split_q_gate(q_proj_weight: torch.Tensor, num_heads: int, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """HF q_proj rows are [head0: q(256) gate(256), head1: ...]; return (q rows, gate rows)."""
    w = q_proj_weight.reshape(num_heads, 2, head_dim, -1)
    return (
        w[:, 0].reshape(num_heads * head_dim, -1).contiguous(),
        w[:, 1].reshape(num_heads * head_dim, -1).contiguous(),
    )


@dataclass
class AttentionConfig:
    w_qkv: LazyWeight  # [hidden, (nq + 2 nkv) * head_dim]  q | k | v
    w_gate: LazyWeight  # [hidden, nq * head_dim]
    w_o: LazyWeight  # [nq * head_dim, hidden]
    q_norm: RMSNorm
    k_norm: RMSNorm
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rotary_dim: int
    hidden_size: int
    precision: PrecisionConfig


class GatedAttention(LightweightModule):
    def __init__(self, config: AttentionConfig):
        super().__init__()
        self.config = config
        self._loaded = False

    @classmethod
    def from_state_dict(
        cls,
        state: dict[str, torch.Tensor],
        cfg: TextConfig,
        device,
        precision: PrecisionConfig,
        cache_dir=None,
        prefix="",
    ) -> "GatedAttention":
        """state: the layer's `self_attn.` substate."""
        dt = precision.weight_dtype
        q_w, g_w = split_q_gate(require(state, "q_proj.weight", prefix), cfg.num_attention_heads, cfg.head_dim)
        qkv_w = torch.cat([q_w, require(state, "k_proj.weight", prefix), require(state, "v_proj.weight", prefix)], 0)

        def norm(name):
            return RMSNorm.from_weight(
                require(state, f"{name}.weight", prefix),
                eps=cfg.rms_norm_eps,
                zero_centered=True,
                device=device,
                precision=precision,
                cache_dir=cache_dir,
                name=f"{prefix}{name}",
            )

        return cls(
            AttentionConfig(
                w_qkv=linear_weight(qkv_w, device, dt, cache_dir, f"{prefix}qkv"),
                w_gate=linear_weight(g_w, device, dt, cache_dir, f"{prefix}gate"),
                w_o=linear_weight(require(state, "o_proj.weight", prefix), device, dt, cache_dir, f"{prefix}o_proj"),
                q_norm=norm("q_norm"),
                k_norm=norm("k_norm"),
                num_heads=cfg.num_attention_heads,
                num_kv_heads=cfg.num_key_value_heads,
                head_dim=cfg.head_dim,
                rotary_dim=cfg.rotary_dim,
                hidden_size=cfg.hidden_size,
                precision=precision,
            )
        )

    def load_device_weights(self) -> None:
        if not self._loaded:
            self.w_qkv = self.config.w_qkv.get_device_weight()
            self.w_gate = self.config.w_gate.get_device_weight()
            self.w_o = self.config.w_o.get_device_weight()
            self.config.q_norm.load_device_weights()
            self.config.k_norm.load_device_weights()
            self._loaded = True

    def forward(
        self,
        x: ttnn.Tensor,
        cos: ttnn.Tensor,
        sin: ttnn.Tensor,
        cu_window_seqlens: ttnn.Tensor,
        out_dtype: ttnn.DataType | None = None,
    ) -> ttnn.Tensor:
        self.load_device_weights()
        c = self.config
        p = c.precision
        dram = ttnn.DRAM_MEMORY_CONFIG

        # q/k/v are bfloat16: the SDPA kernel accepts only bf16/bfp8/bfp4 inputs.
        qkv = ttnn.linear(x, self.w_qkv, compute_kernel_config=p.matmul_ckc, memory_config=dram, dtype=ttnn.bfloat16)
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            qkv, num_heads=c.num_heads, num_kv_heads=c.num_kv_heads, transpose_k_heads=False, memory_config=dram
        )  # q [1, nq, N, D], k/v [1, nkv, N, D]
        ttnn.deallocate(qkv)

        qn = c.q_norm(q)
        ttnn.deallocate(q)
        kn = c.k_norm(k)
        ttnn.deallocate(k)
        q = apply_rotary(qn, cos, sin, c.rotary_dim)
        ttnn.deallocate(qn)
        k = apply_rotary(kn, cos, sin, c.rotary_dim)
        ttnn.deallocate(kn)

        attn = ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=False,
            cu_window_seqlens=cu_window_seqlens,
            scale=c.head_dim**-0.5,
            program_config=ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=q.device().compute_with_storage_grid_size(),
                q_chunk_size=p.sdpa_q_chunk,
                k_chunk_size=p.sdpa_k_chunk,
                exp_approx_mode=False,
            ),
            compute_kernel_config=p.sdpa_ckc,
            memory_config=dram,
        )
        ttnn.deallocate(q)
        ttnn.deallocate(k)
        ttnn.deallocate(v)
        o = ttnn.experimental.nlp_concat_heads(attn, memory_config=dram)  # [1, 1, N, nq * D]
        ttnn.deallocate(attn)

        gate = ttnn.linear(x, self.w_gate, compute_kernel_config=p.matmul_ckc, memory_config=dram, dtype=ttnn.float32)
        gate_s = ttnn.sigmoid(gate, memory_config=dram)
        ttnn.deallocate(gate)
        gated = ttnn.multiply(o, gate_s, memory_config=dram, dtype=p.activation_dtype)
        ttnn.deallocate(o)
        ttnn.deallocate(gate_s)

        out = ttnn.linear(
            gated, self.w_o, compute_kernel_config=p.matmul_ckc, memory_config=dram, dtype=out_dtype or p.residual_dtype
        )
        ttnn.deallocate(gated)
        return out

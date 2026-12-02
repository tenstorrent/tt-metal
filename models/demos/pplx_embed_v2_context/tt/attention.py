# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Gated full attention, bidirectional (HF `Qwen3_5Attention` with config.is_causal=False).

  q, gate = split_per_head(q_proj(x))         8 heads x 256, gate is the 2nd half of each head's 512
  q = q_norm(q); k = k_norm(k_proj(x))        zero-centered RMSNorm over head_dim
  q, k = partial rotate-half RoPE (64 of 256 channels, interleaved MRoPE cos/sin)
  o = softmax(q k^T / sqrt(256)) v            GQA 8:2, NON-causal, key padding excluded
  out = o_proj(o * sigmoid(gate))

Padding / batching: every text module works on the packed layout [1, 1, N, hidden] with
N = B * S_pad (row b*S_pad + t = token t of sequence b). Each valid token sees exactly the valid
tokens of its own sequence (HF's bidirectional mask with key padding); padded rows' outputs are
don't-care. No dense [S, S] mask is ever materialized. Two implementations (PrecisionConfig.attention_impl):
  "matmul" (default): per sequence and query block, fp32 scores from a matmul, a -1e9 key-padding
      bias row (TextInputs.key_bias), exp(s - rowmax), and one fp32-accumulating matmul against
      [v | 1] that yields the softmax numerator and denominator (`_attention_matmul`). Precise at
      262144 keys; DRAM per step bounded by attn_score_budget_bytes.
  "sdpa": ONE windowed SDPA over the packed sequence, `cu_window_seqlens` = [0, L_0, S_pad,
      S_pad + L_1, 2*S_pad, ...] (block diagonal). Its bf16 running statistics lose precision as the
      number of key chunks grows (rel 1.26e-1 at 262144 keys on random inputs).

Contract
  forward(x, cos, sin, cu_window_seqlens, out_dtype=None, inputs=None)
  x     : [1, 1, N, hidden] TILE bfloat16 (input_layernorm output).
  cos/sin: [1, 1, N, rotary_dim] TILE bfloat16 (RotaryEmbedding.forward).
  cu_window_seqlens: ttnn uint32 [W] ROW_MAJOR on device, as above (at most 1024 entries; "sdpa").
  inputs: TextInputs (batch_size, s_pad, seq_lens, key_bias; "matmul").
  output: [1, 1, N, hidden] TILE, `out_dtype` (default: residual dtype).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

import ttnn
from models.common.lazy_weight import LazyWeight
from models.common.lightweightmodule import LightweightModule
from models.demos.pplx_embed_v2_context.tt.chunking import concat_many
from models.demos.pplx_embed_v2_context.tt.config import TILE, PrecisionConfig, TextConfig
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
    max_positions: int  # longest sequence (row) the matmul attention path is sized for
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
                max_positions=cfg.max_position_embeddings,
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
            if self.config.precision.attention_impl == "matmul":
                # ones column block appended to V so one matmul yields the softmax numerator and denominator
                c = self.config
                self.ones_col = ttnn.from_torch(
                    torch.ones(1, c.num_kv_heads, c.max_positions, TILE),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.w_o.device(),
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            self._loaded = True

    def forward(
        self,
        x: ttnn.Tensor,
        cos: ttnn.Tensor,
        sin: ttnn.Tensor,
        cu_window_seqlens: ttnn.Tensor,
        out_dtype: ttnn.DataType | None = None,
        inputs=None,
    ) -> ttnn.Tensor:
        """inputs: the TextInputs of the call (batch_size, s_pad, seq_lens, key_bias); required by
        attention_impl 'matmul', unused by 'sdpa' (which reads cu_window_seqlens)."""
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

        if p.attention_impl == "matmul":
            if inputs is None:
                raise ValueError("attention_impl='matmul' needs the TextInputs (row lengths, key bias)")
            attn = self._attention_matmul(q, k, v, inputs)
        elif p.attention_impl == "sdpa":
            attn = self._attention_sdpa(q, k, v, cu_window_seqlens)
        else:
            raise ValueError(f"unknown attention_impl {p.attention_impl}")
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

    def _attention_matmul(self, q: ttnn.Tensor, k: ttnn.Tensor, v: ttnn.Tensor, inputs) -> ttnn.Tensor:
        """Exact-softmax attention from matmuls, fp32 scores and fp32 normalization, per query block.

        For each sequence b and block of Qc queries (the 4 query heads sharing a KV head stacked as rows):
          s   = (q * scale) k^T            fp32 [1, nkv, 4 Qc, S_pad] (scale = 1/16 is exact in bf16)
          s  += key_bias[b]                -1e9 on the key padding of row b (only when b is padded)
          e   = exp(s - rowmax(s))         fp32
          [num | den] = e @ [v | 1]        fp32 accumulation; den is the softmax denominator
          o   = num / den
        Unlike ttnn.softmax (row-sum error up to 3e-2 at 262144 keys, probe_attn2) and the SDPA kernel
        (bf16 running statistics), every reduction over keys is an fp32-accumulating matmul or an exact
        max. Qc is chosen so a score block stays under attn_score_budget_bytes. Host loop of device ops.
        q [1, nq, N, D], k/v [1, nkv, N, D] bf16 -> [1, nq, N, D] bf16.
        """
        c = self.config
        p = c.precision
        dram = ttnn.DRAM_MEMORY_CONFIG
        nq, nkv, d = c.num_heads, c.num_kv_heads, c.head_dim
        grp = nq // nkv
        s_pad = inputs.s_pad
        scale = d**-0.5
        qs = ttnn.multiply(q, scale, memory_config=dram)  # exact: scale is a power of two for d = 256
        qc_max = max(32, (p.attn_score_budget_bytes // (4 * nq * s_pad)) // 32 * 32)
        outs = []
        for b in range(inputs.batch_size):
            r0 = b * s_pad
            if inputs.batch_size == 1:
                kb, vb = k, v
            else:
                kb = ttnn.slice(k, (0, 0, r0, 0), (1, nkv, r0 + s_pad, d))
                vb = ttnn.slice(v, (0, 0, r0, 0), (1, nkv, r0 + s_pad, d))
            # (a full-extent ttnn.slice may return its input, so slices of persistent tensors are only
            # taken, and deallocated, when they are proper sub-ranges)
            full_ones = s_pad == self.ones_col.shape[-2]
            ones = self.ones_col if full_ones else ttnn.slice(self.ones_col, (0, 0, 0, 0), (1, nkv, s_pad, TILE))
            v_aug = ttnn.concat([vb, ones], dim=-1, memory_config=dram)  # [1, nkv, S_pad, D + 32]
            if not full_ones:
                ttnn.deallocate(ones)
            if vb is not v:
                ttnn.deallocate(vb)
            bias = None
            if inputs.key_bias is not None and inputs.seq_lens[b] < s_pad:
                bias = (
                    inputs.key_bias
                    if inputs.batch_size == 1
                    else ttnn.slice(inputs.key_bias, (b, 0, 0, 0), (b + 1, 1, 1, s_pad))
                )
            for q0 in range(0, s_pad, qc_max):
                q1 = min(q0 + qc_max, s_pad)
                whole = inputs.batch_size == 1 and q1 - q0 == s_pad
                qb = qs if whole else ttnn.slice(qs, (0, 0, r0 + q0, 0), (1, nq, r0 + q1, d))
                qg = ttnn.reshape(qb, (1, nkv, grp * (q1 - q0), d))
                sc = ttnn.matmul(
                    qg, kb, transpose_b=True, dtype=ttnn.float32, compute_kernel_config=p.sdpa_ckc, memory_config=dram
                )
                if not whole:
                    ttnn.deallocate(qb)
                if bias is not None:
                    sc_b = ttnn.add(sc, bias, memory_config=dram)
                    ttnn.deallocate(sc)
                    sc = sc_b
                m = ttnn.max(sc, dim=-1, keepdim=True, memory_config=dram)
                # exp fused into the subtract (bit-identical to subtract then exp, one pass fewer)
                e = ttnn.subtract(sc, m, activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.EXP)], memory_config=dram)
                ttnn.deallocate(sc)
                ttnn.deallocate(m)
                nd = ttnn.matmul(e, v_aug, dtype=ttnn.float32, compute_kernel_config=p.sdpa_ckc, memory_config=dram)
                ttnn.deallocate(e)
                rows = grp * (q1 - q0)
                num = ttnn.slice(nd, (0, 0, 0, 0), (1, nkv, rows, d))
                den = ttnn.slice(nd, (0, 0, 0, d), (1, nkv, rows, d + 1))
                ttnn.deallocate(nd)
                inv = ttnn.reciprocal(den, memory_config=dram)
                ttnn.deallocate(den)
                o = ttnn.multiply(num, inv, memory_config=dram, dtype=ttnn.bfloat16)
                ttnn.deallocate(num)
                ttnn.deallocate(inv)
                outs.append(ttnn.reshape(o, (1, nq, q1 - q0, d)))
            if bias is not None and bias is not inputs.key_bias:
                ttnn.deallocate(bias)
            ttnn.deallocate(v_aug)
            if kb is not k:
                ttnn.deallocate(kb)
        ttnn.deallocate(qs)
        return concat_many(outs, dim=2)

    def _attention_sdpa(self, q, k, v, cu_window_seqlens) -> ttnn.Tensor:
        c = self.config
        p = c.precision
        return ttnn.transformer.scaled_dot_product_attention(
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
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

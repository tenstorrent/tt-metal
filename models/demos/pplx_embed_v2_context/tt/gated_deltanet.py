# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Gated DeltaNet linear attention, full-sequence prefill (HF `Qwen3_5GatedDeltaNet`, no cache).

  x = x * token_mask                              (HF apply_mask_to_padding_states; batch>1 only)
  qkv, z = in_proj_qkv(x), in_proj_z(x)            conv channels q(2048) | k(2048) | v(2048)
  qkv = silu(causal_depthwise_conv1d(qkv, K=4))    zero history, per sequence
  beta = sigmoid(in_proj_b(x)); g = -exp(A_log) * softplus(in_proj_a(x) + dt_bias)
  o = chunked gated delta rule(l2norm(q), l2norm(k), v, g, beta, scale=128^-0.5)   causal recurrence
  out = out_proj(rmsnorm(o) * weight * silu(z))    gated norm per 128-wide value head

This is the encoder path: each call starts from a zero recurrent/conv state, no state is returned or
kept. The recurrence runs on device in `ttnn.transformer.chunk_gated_delta_rule` (fp32 math and fp32
output): kernel chunk 64 by default (rank-4 q/k/v, q/k L2-normalized with ttnn.rms_norm before the
call), or chunk 32 (flat token-major q/k/v, in-kernel L2 norm), `PrecisionConfig.gdn_chunk`. The
causal conv is a 4-tap FIR in fp32 over the sequence extended in front by K-1 rows.

Token chunking (long context): `token_chunk` tokens per sequence per step; the recurrent state
(fp32 [B, nv, dk, dv], `initial_state` / `output_final_state`) and the last K-1 conv inputs carry
from one step to the next, so DRAM scales with the step and the output is bit-identical to the
one-step run (measured at 8192, P1b work_log).

Padding: the recurrence and conv are causal, so right padding (tokenizer pads right; the stack pads
each row to S_pad) never reaches a valid token. Padded rows produce don't-care outputs.

Contract
  forward(x, batch_size, token_mask=None, out_dtype=None, token_chunk=None)
  x         : [1, 1, N, hidden] TILE bfloat16, N = B * S_pad, S_pad a multiple of 32.
  token_mask: optional [1, 1, N, 1] TILE bfloat16 of {0, 1}; pass it when B > 1 and some row is padded.
  output    : [1, 1, N, hidden] TILE, `out_dtype` (default: residual dtype).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

import ttnn
from models.common.lazy_weight import LazyWeight
from models.common.lightweightmodule import LightweightModule
from models.demos.pplx_embed_v2_context.tt.chunking import concat_many
from models.demos.pplx_embed_v2_context.tt.config import PrecisionConfig, TextConfig
from models.demos.pplx_embed_v2_context.tt.custom_ops.causal_conv1d_silu import op as conv_kernel
from models.demos.pplx_embed_v2_context.tt.rms_norm import RMSNorm
from models.demos.pplx_embed_v2_context.tt.weights import linear_weight, require, row_vector

GDN_CHUNK = 32  # S_pad granularity; the flat-q/k/v (in-kernel L2 norm) path runs chunk 32 only


def gdn_const_tiles(device, c: int) -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]:
    """(eye, tril, ones, quadrant masks) fp32 TILE constants of chunk_gated_delta_rule for chunk c,
    uploaded once at setup. Without them the op builds and uploads them from the host on every call
    (chunk_gated_delta_rule.cpp build_const_tiles); the values here are the same."""
    ii = torch.arange(32).unsqueeze(1)
    jj = torch.arange(32).unsqueeze(0)
    lo_i, lo_j = ii < 16, jj < 16
    masks = torch.cat([(lo_i & lo_j).float(), (~lo_i & ~lo_j).float(), (~lo_i & lo_j).float()], dim=1)
    consts = (torch.eye(c), torch.tril(torch.ones(c, c)), torch.ones(c, c), masks)
    return tuple(
        ttnn.from_torch(
            t.reshape(1, 1, *t.shape).float(),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        for t in consts
    )


@dataclass
class GatedDeltaNetConfig:
    w_qkvz: LazyWeight  # [hidden, conv_dim + value_dim]  q | k | v | z
    w_ba: LazyWeight  # [hidden, 2 * nv]  b | a
    w_out: LazyWeight  # [value_dim, hidden]
    conv_taps: list[LazyWeight]  # K x [1, 1, 1, conv_dim] fp32; tap j multiplies x[t - (K-1) + j]
    neg_exp_a: LazyWeight  # [1, 1, 1, nv] fp32  = -exp(A_log)
    dt_bias: LazyWeight  # [1, 1, 1, nv] fp32
    norm: RMSNorm  # gated norm, raw weight, over head_v_dim
    num_k_heads: int
    num_v_heads: int
    head_k_dim: int
    head_v_dim: int
    conv_kernel: int
    hidden_size: int
    precision: PrecisionConfig

    @property
    def key_dim(self) -> int:
        return self.num_k_heads * self.head_k_dim

    @property
    def value_dim(self) -> int:
        return self.num_v_heads * self.head_v_dim

    @property
    def conv_dim(self) -> int:
        return 2 * self.key_dim + self.value_dim


class GatedDeltaNet(LightweightModule):
    def __init__(self, config: GatedDeltaNetConfig):
        super().__init__()
        self.config = config
        self.chunk = config.precision.gdn_chunk  # chunk_gated_delta_rule chunk size (32 or 64)
        if self.chunk not in (32, 64):
            raise ValueError(f"gdn_chunk must be 32 or 64, got {self.chunk}")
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
    ) -> "GatedDeltaNet":
        """state: the layer's `linear_attn.` substate."""
        dt = precision.weight_dtype
        qkvz = torch.cat([require(state, "in_proj_qkv.weight", prefix), require(state, "in_proj_z.weight", prefix)], 0)
        ba = torch.cat([require(state, "in_proj_b.weight", prefix), require(state, "in_proj_a.weight", prefix)], 0)
        conv_w = require(state, "conv1d.weight", prefix)  # [conv_dim, 1, K]
        if conv_w.shape != (cfg.linear_conv_dim, 1, cfg.linear_conv_kernel_dim):
            raise ValueError(f"unexpected conv1d weight shape {tuple(conv_w.shape)}")
        taps = [
            row_vector(conv_w[:, 0, j], device, ttnn.float32, cache_dir, f"{prefix}conv_tap{j}")
            for j in range(cfg.linear_conv_kernel_dim)
        ]
        neg_exp_a = -require(state, "A_log", prefix).float().exp()
        return cls(
            GatedDeltaNetConfig(
                w_qkvz=linear_weight(qkvz, device, dt, cache_dir, f"{prefix}qkvz"),
                w_ba=linear_weight(ba, device, dt, cache_dir, f"{prefix}ba"),
                w_out=linear_weight(require(state, "out_proj.weight", prefix), device, dt, cache_dir, f"{prefix}out"),
                conv_taps=taps,
                neg_exp_a=row_vector(neg_exp_a, device, ttnn.float32, cache_dir, f"{prefix}neg_exp_a"),
                dt_bias=row_vector(
                    require(state, "dt_bias", prefix), device, ttnn.float32, cache_dir, f"{prefix}dt_bias"
                ),
                norm=RMSNorm.from_weight(
                    require(state, "norm.weight", prefix),
                    eps=cfg.rms_norm_eps,
                    zero_centered=False,
                    device=device,
                    precision=precision,
                    cache_dir=cache_dir,
                    name=f"{prefix}norm",
                ),
                num_k_heads=cfg.linear_num_key_heads,
                num_v_heads=cfg.linear_num_value_heads,
                head_k_dim=cfg.linear_key_head_dim,
                head_v_dim=cfg.linear_value_head_dim,
                conv_kernel=cfg.linear_conv_kernel_dim,
                hidden_size=cfg.hidden_size,
                precision=precision,
            )
        )

    def load_device_weights(self) -> None:
        if not self._loaded:
            c = self.config
            self.w_qkvz = c.w_qkvz.get_device_weight()
            self.w_ba = c.w_ba.get_device_weight()
            self.w_out = c.w_out.get_device_weight()
            self.conv_taps = [t.get_device_weight() for t in c.conv_taps]
            self.neg_exp_a = c.neg_exp_a.get_device_weight()
            self.dt_bias = c.dt_bias.get_device_weight()
            c.norm.load_device_weights()
            self.const_tiles = gdn_const_tiles(self.neg_exp_a.device(), self.chunk)
            if c.precision.gdn_conv_kernel:
                self.conv_tap_tiles = conv_kernel.tap_tiles(self.conv_taps)
            self._loaded = True

    def causal_conv_silu(
        self, x: ttnn.Tensor, history: ttnn.Tensor | None = None, keep_history: bool = False
    ) -> tuple[ttnn.Tensor, ttnn.Tensor | None]:
        """silu(depthwise causal conv1d) along dim 2 of x [1, B, S, C] fp32 TILE.

        history: None (zero history: the sequence starts here) or the previous token chunk's last K-1
        conv inputs, [1, B, K-1, C] fp32 ROW_MAJOR. The chunk is extended in front by the history (or
        K-1 zero rows, a row-major pad), then the K shifted slices times their per-channel taps are
        accumulated in fp32. Returns (silu(conv), this chunk's last K-1 inputs if keep_history else None).
        PrecisionConfig.gdn_conv_kernel: a zero-history step that keeps no history runs the model-local
        causal_conv1d_silu op instead (bit-identical result, one pass in TILE layout).
        """
        if self.config.precision.gdn_conv_kernel and history is None and not keep_history and conv_kernel.supported(x):
            return conv_kernel.causal_conv1d_silu(x, self.conv_tap_tiles), None
        _, b, s, ch = x.shape
        k = self.config.conv_kernel
        dram = ttnn.DRAM_MEMORY_CONFIG
        x_rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
        if history is None:
            x_pad = ttnn.pad(x_rm, padding=[(0, 0), (0, 0), (k - 1, 0), (0, 0)], value=0.0)
        else:
            x_pad = ttnn.concat([history, x_rm], dim=2, memory_config=dram)
        ttnn.deallocate(x_rm)
        new_history = ttnn.slice(x_pad, (0, 0, s, 0), (1, b, s + k - 1, ch)) if keep_history else None
        acc = None
        for j in range(k):
            shifted = ttnn.slice(x_pad, (0, 0, j, 0), (1, b, j + s, ch))
            shifted_t = ttnn.to_layout(shifted, ttnn.TILE_LAYOUT, memory_config=dram)
            ttnn.deallocate(shifted)
            term = ttnn.multiply(shifted_t, self.conv_taps[j], memory_config=dram)
            ttnn.deallocate(shifted_t)
            if acc is None:
                acc = term
            else:
                acc_new = ttnn.add(acc, term, memory_config=dram)
                ttnn.deallocate(acc)
                ttnn.deallocate(term)
                acc = acc_new
        ttnn.deallocate(x_pad)
        out = ttnn.silu(acc, memory_config=dram)
        ttnn.deallocate(acc)
        return out, new_history

    def forward(
        self,
        x: ttnn.Tensor,
        batch_size: int,
        token_mask: ttnn.Tensor | None = None,
        out_dtype: ttnn.DataType | None = None,
        token_chunk: int | None = None,
    ) -> ttnn.Tensor:
        """token_chunk: tokens per sequence processed per step (a multiple of 32; None = the whole
        sequence in one step). Chunks run in order; the recurrent state (fp32 [B, nv, dk, dv]) and the
        last K-1 conv inputs carry from one chunk to the next, so the result equals the one-step run
        while DRAM use scales with the chunk instead of the sequence. Host loop of device ops only."""
        self.load_device_weights()
        c = self.config
        n = x.shape[-2]
        b = batch_size
        s = n // b
        if s * b != n or s % GDN_CHUNK:
            raise ValueError(f"N={n} must be batch_size x S_pad with S_pad a multiple of {GDN_CHUNK}")
        step = s if token_chunk is None else min(token_chunk, s)
        if step < s and step % self.chunk:
            raise ValueError(f"token_chunk {token_chunk} must be a multiple of the GDN chunk {self.chunk}")
        starts = list(range(0, s, step))
        if len(starts) == 1:
            return self._forward_chunk(x, b, token_mask, None, None, True, out_dtype)[0]

        x4 = ttnn.reshape(x, (1, b, s, c.hidden_size))
        m4 = None if token_mask is None else ttnn.reshape(token_mask, (1, b, s, 1))
        state = history = None
        outs = []
        for start in starts:
            end = min(start + step, s)
            rows = b * (end - start)
            xc = ttnn.reshape(ttnn.slice(x4, (0, 0, start, 0), (1, b, end, c.hidden_size)), (1, 1, rows, c.hidden_size))
            mc = None if m4 is None else ttnn.reshape(ttnn.slice(m4, (0, 0, start, 0), (1, b, end, 1)), (1, 1, rows, 1))
            last = end == s
            out_c, new_state, new_history = self._forward_chunk(xc, b, mc, state, history, last, out_dtype)
            for t in (xc, mc, state, history):
                if t is not None:
                    ttnn.deallocate(t)
            state, history = new_state, new_history
            outs.append(ttnn.reshape(out_c, (1, b, end - start, c.hidden_size)))
        return ttnn.reshape(concat_many(outs, dim=2), (1, 1, n, c.hidden_size))

    def _forward_chunk(
        self,
        x: ttnn.Tensor,
        b: int,
        token_mask: ttnn.Tensor | None,
        state: ttnn.Tensor | None,
        history: ttnn.Tensor | None,
        last: bool,
        out_dtype: ttnn.DataType | None,
    ):
        """One token chunk: x [1, 1, B*Sc, hidden] (B rows of Sc consecutive tokens, packed).
        state / history: carried from the previous chunk (None for the first). Returns
        (out [1, 1, B*Sc, hidden], final state or None if last, conv history or None if last)."""
        c = self.config
        p = c.precision
        dram = ttnn.DRAM_MEMORY_CONFIG
        n = x.shape[-2]
        s = n // b
        nv, kd, vd = c.num_v_heads, c.key_dim, c.value_dim

        if token_mask is not None:
            x = ttnn.multiply(x, token_mask, memory_config=dram)

        qkvz = ttnn.linear(x, self.w_qkvz, compute_kernel_config=p.matmul_ckc, memory_config=dram, dtype=ttnn.float32)
        ba = ttnn.linear(x, self.w_ba, compute_kernel_config=p.matmul_ckc, memory_config=dram, dtype=ttnn.float32)
        if token_mask is not None:
            ttnn.deallocate(x)

        qkv = ttnn.slice(qkvz, (0, 0, 0, 0), (1, 1, n, c.conv_dim))
        z = ttnn.slice(qkvz, (0, 0, 0, c.conv_dim), (1, 1, n, c.conv_dim + vd))
        ttnn.deallocate(qkvz)

        conv, new_history = self.causal_conv_silu(
            ttnn.reshape(qkv, (1, b, s, c.conv_dim)), history=history, keep_history=not last
        )
        ttnn.deallocate(qkv)
        q = ttnn.slice(conv, (0, 0, 0, 0), (1, b, s, kd))
        k = ttnn.slice(conv, (0, 0, 0, kd), (1, b, s, 2 * kd))
        v = ttnn.slice(conv, (0, 0, 0, 2 * kd), (1, b, s, c.conv_dim))
        ttnn.deallocate(conv)
        if self.chunk == 32:
            # flat token-major q/k/v, L2 norm and scale inside the kernel
            heads_in = []
            for t in (q, k, v):
                t16 = ttnn.typecast(t, ttnn.bfloat16)  # the kernel reads q/k/v as bfloat16
                ttnn.deallocate(t)
                heads_in.append(ttnn.reshape(t16, (b, s, t16.shape[-1])))
        else:
            # rank-4 [B, S, heads, d] q/k/v; q/k L2-normalized here (HF l2norm, eps 1e-6):
            # x * rsqrt(sum x^2 + eps) = rms_norm(x, eps / d) / sqrt(d). The kernel applies `scale` to q.
            heads_in = []
            for t, heads, d, norm in ((q, c.num_k_heads, c.head_k_dim, True), (k, c.num_k_heads, c.head_k_dim, True)):
                t4 = ttnn.reshape(t, (b, s, heads, d))
                tn = ttnn.rms_norm(t4, epsilon=1e-6 / d, compute_kernel_config=p.norm_ckc, memory_config=dram)
                ttnn.deallocate(t)
                tn16 = ttnn.multiply(tn, d**-0.5, memory_config=dram, dtype=ttnn.bfloat16)
                ttnn.deallocate(tn)
                heads_in.append(tn16)
            v16 = ttnn.typecast(v, ttnn.bfloat16)
            ttnn.deallocate(v)
            heads_in.append(ttnn.reshape(v16, (b, s, c.num_v_heads, c.head_v_dim)))
        q, k, v = heads_in

        b_raw = ttnn.slice(ba, (0, 0, 0, 0), (1, 1, n, nv))
        a_raw = ttnn.slice(ba, (0, 0, 0, nv), (1, 1, n, 2 * nv))
        ttnn.deallocate(ba)
        beta = ttnn.sigmoid(b_raw, memory_config=dram)
        ttnn.deallocate(b_raw)
        a_dt = ttnn.add(a_raw, self.dt_bias, memory_config=dram)
        ttnn.deallocate(a_raw)
        sp = ttnn.softplus(a_dt, beta=1.0, threshold=20.0, memory_config=dram)
        ttnn.deallocate(a_dt)
        g = ttnn.multiply(sp, self.neg_exp_a, memory_config=dram)
        ttnn.deallocate(sp)
        beta = ttnn.reshape(beta, (b, s, nv))
        g = ttnn.reshape(g, (b, s, nv))

        eye, tril, ones, masks = self.const_tiles
        o, final_state = ttnn.transformer.chunk_gated_delta_rule(
            q,
            k,
            v,
            g,
            beta,
            scale=c.head_k_dim**-0.5,
            initial_state=state,
            output_final_state=not last,
            chunk_size=self.chunk,
            eye=eye,
            tril=tril,
            ones=ones,
            masks=masks,
            **({"num_key_heads": c.num_k_heads} if self.chunk == 32 and c.head_k_dim != c.head_v_dim else {}),
        )  # o [B, S, nv, dv] fp32 ROW_MAJOR, token-major; final_state [B, nv, dk, dv] fp32 or None
        for t in (q, k, v, g, beta):
            ttnn.deallocate(t)

        o = ttnn.reshape(o, (1, 1, n * nv, c.head_v_dim))
        o_t = ttnn.to_layout(o, ttnn.TILE_LAYOUT, memory_config=dram)
        ttnn.deallocate(o)
        on = c.norm(o_t)  # fp32, per value head
        ttnn.deallocate(o_t)

        z_heads = ttnn.reshape(z, (1, 1, n * nv, c.head_v_dim))
        z_act = ttnn.silu(z_heads, memory_config=dram)
        ttnn.deallocate(z)
        gated = ttnn.multiply(on, z_act, memory_config=dram, dtype=p.activation_dtype)
        ttnn.deallocate(on)
        ttnn.deallocate(z_act)
        gated = ttnn.reshape(gated, (1, 1, n, vd))

        out = ttnn.linear(
            gated,
            self.w_out,
            compute_kernel_config=p.matmul_ckc,
            memory_config=dram,
            dtype=out_dtype or p.residual_dtype,
        )
        ttnn.deallocate(gated)
        return out, final_state, new_history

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
kept. Two paths:

  fused path (batch prefill, S_pad <= 8192, one step): gates generic_op (tt/gdn/gates.py), qkv + z
  projections (one row-owning matmul), conv + SiLU + q/k L2 norm generic_op (tt/gdn/conv2.py), the
  chunked recurrence (tt/gdn/rec.py, or `chunk_gated_delta_rule` for shapes the port does not cover),
  fused gated norm (tt/gdn/gated_norm.py), out projection.
  reference path (longer rows and token-chunked calls): ttnn ops in fp32 around
  `ttnn.transformer.chunk_gated_delta_rule` (chunk 64: rank-4 q/k/v with q/k L2-normalized by
  ttnn.rms_norm; chunk 32: flat q/k/v, in-kernel L2 norm; `PrecisionConfig.gdn_chunk`). The causal
  conv is a 4-tap FIR in fp32 over the sequence extended in front by K-1 rows.

Token chunking (long context, reference path): `token_chunk` tokens per sequence per step; the
recurrent state (fp32 [B, nv, dk, dv], `initial_state` / `output_final_state`) and the last K-1 conv
inputs carry from one step to the next, so DRAM scales with the step and the output is bit-identical
to the one-step run.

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
from models.demos.pplx_embed_v2_context.tt.gdn.conv2 import GdnConv2
from models.demos.pplx_embed_v2_context.tt.gdn.rec import GdnRec
from models.demos.pplx_embed_v2_context.tt.gdn.gated_norm import GatedNorm
from models.demos.pplx_embed_v2_context.tt.gdn.gates import GdnGates
from models.demos.pplx_embed_v2_context.tt import mm_config as mc
from models.demos.pplx_embed_v2_context.tt.config import PrecisionConfig, TextConfig
from models.demos.pplx_embed_v2_context.tt.policy import PRECISE
from models.demos.pplx_embed_v2_context.tt.rms_norm import RMSNorm
from models.demos.pplx_embed_v2_context.tt.weights import linear_weight, require, row_vector

GDN_CHUNK = 32  # S_pad granularity; the flat-q/k/v (in-kernel L2 norm) path runs chunk 32 only


V2_MAX_S = 8192  # longer rows (and token-chunked calls) take the reference path
# heads per launch of the fused recurrence (the op's default is <= 24 per wave above 32 heads)
V2_WAVE_HEADS = 32
_PRIM = ttnn._ttnn.operations.transformer

# Recurrence row folding: f consecutive rows run as one sequence of f*S tokens (g = -20 at each sequence's first token,
# set by the gates kernel, resets the state there): fewer, longer heads fill chunk_gated_delta_rule's producer/receiver
# pipelines better. f = the smallest fold with f*S <= V2_FOLD_LEN whose recurrence still fits one wave of the
# recurrence port ((B / f) * HV <= V2_FOLD_HEADS heads), else the largest fold with f*S <= V2_FOLD_LEN.
V2_FOLD_LEN = 8192
V2_FOLD_HEADS = 32


def gdn_fold(b: int, s: int, hv: int = 16) -> int:
    if s >= V2_FOLD_LEN:
        return 1
    fits = [f for f in range(1, b + 1) if b % f == 0 and f * s <= V2_FOLD_LEN]
    one_wave = [f for f in fits if (b // f) * hv <= V2_FOLD_HEADS]
    return min(one_wave) if one_wave else max(fits)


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
    norm_eps: float = 1e-6
    norm_w_torch: torch.Tensor | None = None  # raw gated-norm weight (host), for the fused generic_op norm
    # host (w_ba [2*nv, hidden], dt_bias [nv], -exp(A_log) [nv]) for the fused gates generic_op (tt/gdn/gates.py)
    gates_torch: tuple | None = None
    conv_w_torch: torch.Tensor | None = None  # depthwise conv weight [conv_dim, 1, K] (host), for conv2 (tt/gdn/conv2.py)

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
                norm_eps=cfg.rms_norm_eps,
                norm_w_torch=require(state, "norm.weight", prefix).float().reshape(-1).clone(),
                conv_w_torch=conv_w.float().clone(),
                gates_torch=(ba.float().clone(), require(state, "dt_bias", prefix).float().reshape(-1).clone(),
                             neg_exp_a.reshape(-1).clone()),
            )
        )

    def load_device_weights(self) -> None:
        if not self._loaded:
            c = self.config
            self.w_qkvz = c.w_qkvz.get_device_weight()
            # separate qkv [hidden, conv_dim] and z [hidden, value_dim] projection weights (device slices of w_qkvz,
            # once at setup) so z is its own tensor (no slice copy for the gate / multiply)
            self.w_qkv_only = ttnn.slice(self.w_qkvz, (0, 0, 0, 0), (1, 1, c.hidden_size, c.conv_dim))
            self.w_z_only = ttnn.slice(self.w_qkvz, (0, 0, 0, c.conv_dim), (1, 1, c.hidden_size, c.conv_dim + c.value_dim))
            self.w_ba = c.w_ba.get_device_weight()
            self.w_out = c.w_out.get_device_weight()
            self.conv_taps = [t.get_device_weight() for t in c.conv_taps]
            self.neg_exp_a = c.neg_exp_a.get_device_weight()
            self.dt_bias = c.dt_bias.get_device_weight()
            c.norm.load_device_weights()
            dev = self.neg_exp_a.device()
            self.const_tiles = gdn_const_tiles(dev, self.chunk)
            self.const_tiles32 = self.const_tiles if self.chunk == 32 else gdn_const_tiles(dev, 32)
            # fused-path ops; the precise policy runs the reference path only
            fused = not PRECISE
            self.gnorm = (
                GatedNorm(dev, c.norm_w_torch, c.norm_eps, c.num_v_heads)
                if fused and c.norm_w_torch is not None
                else None
            )
            self.gates = GdnGates(dev, *c.gates_torch, c.num_v_heads) if fused and c.gates_torch is not None else None
            self.conv2 = (
                GdnConv2(dev, c.conv_w_torch, c.num_k_heads, c.head_k_dim, c.head_k_dim**-0.5)
                if fused and c.conv_w_torch is not None and c.num_k_heads == c.num_v_heads
                and c.head_k_dim == c.head_v_dim == 128 and c.conv_kernel == 4
                else None
            )
            self.rec = GdnRec(dev) if self.conv2 is not None else None
            self._loaded = True

    def causal_conv_silu(
        self, x: ttnn.Tensor, history: ttnn.Tensor | None = None, keep_history: bool = False
    ) -> tuple[ttnn.Tensor, ttnn.Tensor | None]:
        """silu(depthwise causal conv1d) along dim 2 of x [1, B, S, C] fp32 TILE.

        history: None (zero history: the sequence starts here) or the previous token chunk's last K-1
        conv inputs, [1, B, K-1, C] fp32 ROW_MAJOR. The chunk is extended in front by the history (or
        K-1 zero rows, a row-major pad), then the K shifted slices times their per-channel taps are
        accumulated in fp32. Returns (silu(conv), this chunk's last K-1 inputs if keep_history else None).
        """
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

    def dual_spec(self, x_dtype, b: int, s: int, token_chunk: int | None):
        """The DUAL qkv + z row_matmul arguments (w, w2, out_dtype, fidelity) that forward() would run for this call,
        or None when it would not (other path / dtypes). tt/decoder_layer.py runs DUAL with the residual add + input
        RMSNorm in its prologue and passes the result as forward(pre=...)."""
        self.load_device_weights()
        p = self.config.precision
        if not (token_chunk is None or token_chunk >= s) or not self._fused_ok(x_dtype, s):
            return None
        fq = fz = p.matmul_fidelity
        if fq != fz or self.w_z_only.dtype != self.w_qkv_only.dtype:
            return None
        return dict(w=self.w_qkv_only, w2=self.w_z_only, out_dtype=ttnn.bfloat8_b, fidelity=fq)

    def _fused_ok(self, x_dtype, s: int) -> bool:
        return (
            s <= V2_MAX_S and s % 32 == 0 and self.conv2 is not None and self.gnorm is not None
            and self.gates is not None and x_dtype in (ttnn.bfloat16, ttnn.bfloat8_b)
        )

    def forward(
        self,
        x: ttnn.Tensor,
        batch_size: int,
        token_mask: ttnn.Tensor | None = None,
        out_dtype: ttnn.DataType | None = None,
        token_chunk: int | None = None,
        seq_lens: tuple[int, ...] | None = None,
        pre=None,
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
        if len(starts) == 1 and self._fused_ok(x.dtype, s):
            return self._forward_fused(x, b, token_mask, out_dtype, pre=pre)
        assert pre is None, "pre (DUAL qkv/z from decoder_layer) needs the fused path (dual_spec)"
        if x.dtype == ttnn.bfloat8_b:  # the reference path reads bf16
            x = ttnn.typecast(x, ttnn.bfloat16)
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
            mk = None if m4 is None else ttnn.reshape(ttnn.slice(m4, (0, 0, start, 0), (1, b, end, 1)), (1, 1, rows, 1))
            last = end == s
            out_c, new_state, new_history = self._forward_chunk(xc, b, mk, state, history, last, out_dtype)
            for t in (xc, mk, state, history):
                if t is not None:
                    ttnn.deallocate(t)
            state, history = new_state, new_history
            outs.append(ttnn.reshape(out_c, (1, b, end - start, c.hidden_size)))
        return ttnn.reshape(concat_many(outs, dim=2), (1, 1, n, c.hidden_size))

    def _forward_fused(self, x, b, token_mask, out_dtype, pre=None):
        """Batch prefill, everything TILE, no fp32 row-major glue: gates (beta, g, masked x) -> qkv + z projections
        (bfp8 out) -> conv2 (conv + SiLU + q/k norm, head-major q/k) -> chunked recurrence -> gated norm -> out_proj.
        Row padding never reaches a valid token: conv2 resets its history at every sequence start and the folded
        rows' g reset cuts the recurrence state."""
        p = self.config.precision
        n = x.shape[-2]
        s = n // b
        # the padded rows of x are zeroed in x itself (only row tiles with padding are rewritten); x is the decoder's
        # normed input, deallocated right after the mixer (tt/decoder_layer.py), so nobody else reads it
        fold = gdn_fold(b, s, self.config.num_v_heads)
        # when the recurrence port resets the state exactly at folded-in row starts (reset_chunks), the gates add no g
        # reset (fold 1 to the gates), so a folded row is computed exactly like an unfolded one
        beta, g, _ = self.gates(x, b, s, token_mask, inplace=True, fold=1 if self._hard_reset(b, s, fold) else fold)
        fq = fz = p.matmul_fidelity
        if pre is not None:
            # qkv, z already computed by DUAL with the add+norm prologue (tt/decoder_layer.py); x here is that op's
            # normed (and pad-masked) output, read only by the gates kernel
            qkvz, zt = pre
        elif fq == fz and mc.mm_row.use_dual(
            x.device(), x.shape[-2], x.shape[-1], self.w_qkv_only.shape[-1], self.w_z_only.shape[-1], x.dtype,
            self.w_qkv_only.dtype, True, fidelity=fq) and self.w_z_only.dtype == self.w_qkv_only.dtype:
            # qkv + z in ONE row-owning matmul: x read once, one weight stream
            qkvz, zt = mc.mm_row.row_matmul(x, self.w_qkv_only, w2=self.w_z_only, out_dtype=ttnn.bfloat8_b, fidelity=fq)
        else:
            # bfp8 qkv halves the write-bound projection's bytes and conv2's read; z only feeds the gated norm's gate
            qkvz = mc.prefill_matmul(x, self.w_qkv_only, out_dtype=ttnn.bfloat8_b, fidelity=fq)
            zt = mc.prefill_matmul(x, self.w_z_only, out_dtype=ttnn.bfloat8_b, fidelity=fz)
        # q/k head-major [b/f*nv, f*s/32, 32, dk] (normed), v [b/f, f*s, vd]; bfp8_b for the recurrence port (halves
        # conv2's write and the port's q/k/v read; the generic prim reads bf16)
        q, k, v = self.conv2(qkvz, b, s, fold,
                             out_dtype=ttnn.bfloat8_b if self._port_ok(b, s, fold) else ttnn.bfloat16)
        return self._fused_tail(q, k, v, beta, g, qkvz, zt, b, s, fold, out_dtype)

    def _rec_waves(self, bh, sr):
        """(wave heads, producer pool, heads per wave) of the recurrence launch."""
        wave, pool = V2_WAVE_HEADS, None
        if sr <= 512:  # few chunks per head: per-wave fill dominates -> bigger waves + a producer pool
            wave, pool = 40, True
        nw = -(-bh // wave)
        return wave, pool, [bh // nw + (1 if i < bh % nw else 0) for i in range(nw)]

    def _port_ok(self, b, s, fold):
        """True when _fused_tail runs the recurrence through the generic_op port (one wave, at most 32 heads)."""
        bh, sr = (b // fold) * self.config.num_v_heads, s * fold
        return (len(self._rec_waves(bh, sr)[2]) == 1 and bh <= 32 and self.rec is not None
                and self.rec.fits(bh, sr // 32))

    def _hard_reset(self, b, s, fold):
        """The port zeroes the state at folded-in row starts (GdnRec reset_chunks)."""
        return fold > 1 and self._port_ok(b, s, fold)

    def _fused_tail(self, q, k, v, beta, g, qkvz, zt, b, s, fold, out_dtype):
        """After conv2: recurrence (qk_norm off; waves as the public op splits them with the same program config),
        the fused gated norm and the out projection."""
        c = self.config
        nv, dk, dv = c.num_v_heads, c.head_k_dim, c.head_v_dim
        br, sr = b // fold, s * fold
        g, beta = (ttnn.reshape(t, (br, sr, nv)) for t in (g, beta))
        bh, nc = br * nv, sr // 32
        eye, tril, ones, masks = self.const_tiles32
        wave, pool, waves = self._rec_waves(bh, sr)
        cfg = ttnn.ChunkGdnFusedProgramConfig(wave_heads=wave, producer_pool=pool)
        dram = ttnn.DRAM_MEMORY_CONFIG
        port = self._port_ok(b, s, fold)
        # the port forms its zero initial state in the scan compute (no ttnn.zeros program per layer, no s0 read)
        s0 = None if port else ttnn.zeros((bh, dk, dv), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                          device=q.device(), memory_config=dram)
        kw = dict(
            chunk_size=32, output_final_state=False, program_config=cfg, v_flat=True, HV=nv, qk_norm=False, scale=1.0,
            qk_flat=False, Hk=0,
        )
        if port:
            # o in bfp8; rows of at most 2048 tokens run prep + scan at HiFi2 (the fold keeps each row's state
            # separate, so a row's recurrence length is its S_pad)
            o, fs = self.rec(q, k, v, g, beta, eye, tril, ones, masks, s0, nv,
                             reset_chunks=(s // 32) if self._hard_reset(b, s, fold) else 0, short=s <= 2048)
        elif len(waves) == 1:
            o, fs = _PRIM.chunk_gdn_fused(q, k, v, g, beta, eye, tril, ones, masks, s0, **kw)
        else:
            o = ttnn.empty((bh, nc, 32, dv), ttnn.float32, ttnn.TILE_LAYOUT, q.device(), dram)
            fs = ttnn.empty((bh, dk, dv), ttnn.float32, ttnn.TILE_LAYOUT, q.device(), dram)
            off = 0
            for w in waves:
                _PRIM.chunk_gdn_fused(
                    q, k, v, g, beta, eye, tril, ones, masks, s0, num_heads=w, head_offset=off, o_out=o,
                    final_state_out=fs, **kw,
                )
                off += w
        ttnn.deallocate(fs)
        if s0 is not None:
            ttnn.deallocate(s0)
        for t in (q, k, v, g, beta):
            ttnn.deallocate(t)
        o = ttnn.reshape(o, (bh, sr, dv))
        gated = self.gnorm(o, zt, b, s, 0, ttnn.bfloat8_b, fold=fold)
        ttnn.deallocate(o)
        ttnn.deallocate(qkvz)
        ttnn.deallocate(zt)
        return self._out_proj(gated, out_dtype)

    def _out_proj(self, gated, out_dtype):
        p = self.config.precision
        from models.demos.pplx_embed_v2_context.tt import mlp as _mlp

        odt = out_dtype or p.residual_dtype
        out = mc.prefill_matmul(
            gated, self.w_out, out_dtype=odt, fidelity=p.matmul_fidelity,
            memory_config=_mlp.delta_l1_config(gated.device(), gated.shape[-2], self.w_out.shape[-1], odt),
        )
        ttnn.deallocate(gated)
        return out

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

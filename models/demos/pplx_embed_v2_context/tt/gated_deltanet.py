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
one-step run (measured at 8192 tokens).

Padding: the recurrence and conv are causal, so right padding (tokenizer pads right; the stack pads
each row to S_pad) never reaches a valid token. Padded rows produce don't-care outputs.

Contract
  forward(x, batch_size, token_mask=None, out_dtype=None, token_chunk=None)
  x         : [1, 1, N, hidden] TILE bfloat16, N = B * S_pad, S_pad a multiple of 32.
  token_mask: optional [1, 1, N, 1] TILE bfloat16 of {0, 1}; pass it when B > 1 and some row is padded.
  output    : [1, 1, N, hidden] TILE, `out_dtype` (default: residual dtype).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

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
from models.demos.pplx_embed_v2_context.tt import placement
from models.demos.pplx_embed_v2_context.tt.config import PrecisionConfig, TextConfig
from models.demos.pplx_embed_v2_context.tt.rms_norm import RMSNorm
from models.demos.pplx_embed_v2_context.tt.weights import linear_weight, require, row_vector

GDN_CHUNK = 32  # S_pad granularity; the flat-q/k/v (in-kernel L2 norm) path runs chunk 32 only


def _mark(label: str) -> None:
    """Sub-op boundary: calls _MARK_HOOK if one is set (device-time attribution); a no-op otherwise."""
    if _MARK_HOOK is not None:
        _MARK_HOOK(label)


_MARK_HOOK = None

# GDN implementation switch: "v2" = stock fused-op batch path (_forward_v2), "base" = the bring-up path.
V2_MAX_S = 8192  # longer rows (and token-chunked calls) take the bring-up path
V2_CONV_CHANNELS = int(os.environ.get("PPLX_GDN_CONV_CH", "256"))
# fused-program heads per launch (op default: <= 24 per wave above 32 heads). 32 measured best at
# 8x512 / 8x2048 / 32x2048; 0 = op default
V2_WAVE_HEADS = int(os.environ.get("PPLX_GDN_WAVE", "32"))
# conv2 (tt/gdn/conv2.py): conv + SiLU + q/k L2 norm in one generic_op, head-major q/k, then the fused recurrence prim
# without its in-kernel q/k norm (flags conv2 / noconv2 override)
V2_CONV2 = os.environ.get("PPLX_GDN_CONV2", "1") == "1"
V2_QKV_BFP8 = os.environ.get("PPLX_GDN_QKV_BFP8", "1")  # 0 = bf16 qkv
# the gates' math inside conv2 (tt/gdn/conv2.py GATES: x read on conv2's reader thread, matmuls on its
# idle math thread, SFPU on its pack thread; no separate gates op, no x masking). PPLX_GDN_CONV2_GATES=0 reverts
V2_CONV2_GATES = os.environ.get("PPLX_GDN_CONV2_GATES", "0") == "1"
# the conv2 path's recurrence through tt/gdn/rec.py (generic_op port of the fused prim, bit-exact with fp32
# o) writing o in bf16 (halves the gated norm's o read). Single-program (one wave) shapes only;
# PPLX_GDN_REC_PORT=0 -> the prim, PPLX_GDN_O_BF16=0 -> port with fp32 o.
# Other shapes run the prim, e.g. 16 rows of 2048 tokens (fold 4 -> bh 64 -> 2 waves): a hang was seen at that shape.
V2_REC_PORT = os.environ.get("PPLX_GDN_REC_PORT", "1") == "1"
V2_O_BF16 = os.environ.get("PPLX_GDN_O_BF16", "1") == "1"  # 0 = fp32 o
# o in bfp8, accuracy-safe: default ON once the gated norm stopped being compute-bound (its SiLU change):
# full model, B8 11.427 -> 11.373, B16
# 20.887 -> 20.722 ms. PPLX_GDN_O_BFP8=0 reverts.
V2_O_BFP8 = os.environ.get("PPLX_GDN_O_BFP8", "1") == "1"  # A/B: port writes o in bfp8 (gnorm reads half)
_PRIM = ttnn._ttnn.operations.transformer
V2_SCAN_ROWS = int(os.environ.get("PPLX_GDN_SCAN_ROWS", "0"))  # batch rows per chunk_gated_delta_rule call (0 = all)


def gdn_impl() -> str:
    return os.environ.get("PPLX_GDN_IMPL", "v2").split("+")[0]


# Recurrence row folding: f consecutive rows run as one sequence of f*S tokens (g = -60 at each sequence's first token,
# set by the gates kernel, resets the state there), f = the largest divisor of B with f*S <= V2_FOLD_LEN: fewer, longer
# heads fill chunk_gated_delta_rule's producer/receiver pipelines better (isolated: 32x512 2.5 ms vs 8x2048 1.73 ms).
# Layer ms at fold length 2048 / 4096 / 8192 / 16384: 32x512
# 5.81 / 5.66 / 5.53 / 5.81, 16x1024 5.75 / 5.58 / 5.57 / 5.76, 8x2048 5.80 (unfolded) / 5.63 / 5.56 / 5.77.
V2_FOLD_LEN = int(os.environ.get("PPLX_GDN_FOLD_LEN", "8192"))


# fold policy. "len" (-3) = the largest fold with f*S <= V2_FOLD_LEN: at 8x512 / 16x512 that is ONE folded
# sequence of 4096 / 8192 tokens per head -> only 16 recurrence heads (half the port's 32 single-wave heads) and a serial
# chain of 128 / 256 chunks. "bh" = the smallest fold that still fits the port's single wave (B/f * HV <= V2_FOLD_BH):
# 2x as many heads, half the chain.
# Default bh; PPLX_GDN_FOLD_MODE=len reverts.
V2_FOLD_MODE = os.environ.get("PPLX_GDN_FOLD_MODE", "bh")
# 1 = one persistent zero s0 for the port instead of a ttnn.zeros per layer (only used with PPLX_GDN_S0_ZERO=0)
V2_S0_CONST = os.environ.get("PPLX_GDN_S0_CONST", "0") == "1"  # default off: a run with it failed, not validated
_S0_ZERO = {}
V2_FOLD_BH = int(os.environ.get("PPLX_GDN_FOLD_BH", "32"))
# exact state reset at folded-in row starts in the recurrence port's receivers (rec.py reset_chunks), replacing
# the gates kernel's g reset (G_RESET = -20 scaled the previous row's state, padding included, by only ~2e-9, so
# padding ids changed the next row's valid outputs). With it the port path computes each folded row
# exactly as an unfolded row (zero initial state, no g offset). PPLX_GDN_HARD_RESET=0 reverts.
V2_HARD_RESET = os.environ.get("PPLX_GDN_HARD_RESET", "1") == "1"
# conv2 writes q / k / v in bfp8_b for the recurrence port (halves conv2's 2/3-of-traffic write and the port's
# q/k/v read). Port path only (the prim reads bf16). Default ON: the end-to-end accuracy checks pass, although
# the per-layer GDN token error is 2-5x. PPLX_GDN_QKV_OUT_BFP8=0 / flag "noqkvo8" reverts.
V2_QKV_OUT_BFP8 = os.environ.get("PPLX_GDN_QKV_OUT_BFP8", "1") == "1"
# recurrence prep + scan fidelity for rows of S_pad <= REC_FID_SHORT_MAX tokens (the
# fold keeps each row's state separate, so a row's recurrence length is its S_pad). HiFi2 at every length
# did not pass at 1x8192; for rows <= 2048 only it gives +0.6 % throughput at 512 tokens per row.
# Longer rows keep PPLX_REC_PREP_FID / PPLX_REC_SCAN_FID (HiFi3). "" = off.
REC_FID_SHORT = os.environ.get("PPLX_REC_FID_SHORT", "2")
REC_FID_SHORT_MAX = int(os.environ.get("PPLX_REC_FID_SHORT_MAX", "2048"))
# the port forms its zero initial state in the scan compute (no ttnn.zeros program per layer, ~15 us at B=8,
# and no s0 read). PPLX_GDN_S0_ZERO=0 reverts.
V2_S0_ZERO = os.environ.get("PPLX_GDN_S0_ZERO", "1") == "1"
# the gates op also computes the recurrence's per-token decay columns for all heads (tt/gdn/gates.py decay=True,
# kernels GATES_DECAY / GDN_DECAY_PRE): the port's producers skip decay_all. Bit-identical. Port shapes only.
# default ON together with rec.ORD (receiver step reorder): see the note at rec.ORD.
V2_DECAY_PRE = os.environ.get("PPLX_GDN_DECAY_PRE", "1") == "1"


def gdn_fold(b: int, s: int, hv: int = 16) -> int:
    if "nofold" in gdn_flags() or s >= V2_FOLD_LEN:
        return 1
    if V2_FOLD_MODE == "bh":
        fs = [f for f in range(1, b + 1) if b % f == 0 and f * s <= V2_FOLD_LEN and (b // f) * hv <= V2_FOLD_BH]
        if fs:
            return min(fs)
    return max(f for f in range(1, b + 1) if b % f == 0 and f * s <= V2_FOLD_LEN)


def _proj_fid(name, p, hifi2_names=()):
    """Projection fidelity: the policy's (p.matmul_fidelity), except the out projection is at least HiFi2 -- it writes
    straight into the residual stream: HiFi2 there raised the worst gate mean cosine 0.99762 -> 0.99801 at no speed
    cost. A/B flags (PPLX_GDN_FLAGS=a:b): <name>hifi2 for
    name in qkv / z / out, outlofi = the policy's fidelity for out too."""
    flags = gdn_flags()
    if f"{name}hifi2" in flags or name in hifi2_names:  # hifi2_names: per-layer setting (from DecoderLayer)
        return ttnn.MathFidelity.HiFi2
    if name == "out" and p.matmul_fidelity == ttnn.MathFidelity.LoFi and "outlofi" not in flags:
        return ttnn.MathFidelity.HiFi2
    return p.matmul_fidelity


def gdn_flags() -> set[str]:
    """Experiment flags after the impl name, e.g. PPLX_GDN_IMPL=v2+mm+rows7, plus PPLX_GDN_FLAGS=a:b."""
    extra = [f for f in os.environ.get("PPLX_GDN_FLAGS", "").split(":") if f]
    # Default flags: outlofi (out projection at the LoFi setting) + gatedbf8 (gated
    # norm output bfp8), ON with GNORM_FID 2 and GATES_FID hifi2: +0.9 % throughput at 512 tokens per row (bfp8
    # q / k / v); the accuracy checks pass. PPLX_GDN_DEFAULT_FLAGS="" = off (the precise twin sets it empty).
    extra += [f for f in os.environ.get("PPLX_GDN_DEFAULT_FLAGS", "outlofi:gatedbf8").split(":") if f]
    return set(os.environ.get("PPLX_GDN_IMPL", "v2").split("+")[1:] + extra)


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
    # v2 path (stock fused ops): bf16 conv taps [1, 1, conv_dim] TILE, raw gated-norm weight [head_v_dim] TILE bf16
    conv_taps_bf16: list[LazyWeight] = field(default_factory=list)
    norm_w_raw: LazyWeight | None = None
    norm_eps: float = 1e-6
    norm_w_torch: torch.Tensor | None = None  # raw gated-norm weight (host), for the fused generic_op norm
    # host (w_ba [2*nv, hidden], dt_bias [nv], -exp(A_log) [nv]) for the fused gates generic_op (tt/gdn/gates.py)
    gates_torch: tuple | None = None
    conv_w_torch: torch.Tensor | None = (
        None  # depthwise conv weight [conv_dim, 1, K] (host), for conv2 (tt/gdn/conv2.py)
    )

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
        bf16_tile = lambda t: LazyWeight(
            source=t.contiguous(),
            dtype=ttnn.bfloat16,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        taps_bf16 = [bf16_tile(conv_w[:, 0, j].float().reshape(1, 1, -1)) for j in range(cfg.linear_conv_kernel_dim)]
        norm_w_raw = bf16_tile(require(state, "norm.weight", prefix).float().reshape(-1))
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
                conv_taps_bf16=taps_bf16,
                norm_w_raw=norm_w_raw,
                norm_eps=cfg.rms_norm_eps,
                norm_w_torch=require(state, "norm.weight", prefix).float().reshape(-1).clone(),
                conv_w_torch=conv_w.float().clone(),
                gates_torch=(
                    ba.float().clone(),
                    require(state, "dt_bias", prefix).float().reshape(-1).clone(),
                    neg_exp_a.reshape(-1).clone(),
                ),
            )
        )

    def load_device_weights(self) -> None:
        if not self._loaded:
            c = self.config
            self.w_qkvz = c.w_qkvz.get_device_weight()
            # v2 "splitz": separate qkv [hidden, conv_dim] and z [hidden, value_dim] projection weights (device
            # slices of w_qkvz, once at setup) so z is its own tensor (no slice copy for the gate / multiply)
            self.w_qkv_only = ttnn.slice(self.w_qkvz, (0, 0, 0, 0), (1, 1, c.hidden_size, c.conv_dim))
            self.w_z_only = ttnn.slice(
                self.w_qkvz, (0, 0, 0, c.conv_dim), (1, 1, c.hidden_size, c.conv_dim + c.value_dim)
            )
            self.w_ba = c.w_ba.get_device_weight()
            self.w_out = c.w_out.get_device_weight()
            self.conv_taps = [t.get_device_weight() for t in c.conv_taps]
            self.neg_exp_a = c.neg_exp_a.get_device_weight()
            self.dt_bias = c.dt_bias.get_device_weight()
            c.norm.load_device_weights()
            dev = self.neg_exp_a.device()
            self.const_tiles = gdn_const_tiles(dev, self.chunk)
            # v2 path constants
            self.conv_taps_bf16 = [t.get_device_weight() for t in c.conv_taps_bf16]
            self.norm_w_raw = c.norm_w_raw.get_device_weight() if c.norm_w_raw is not None else None
            self.const_tiles32 = self.const_tiles if self.chunk == 32 else gdn_const_tiles(dev, 32)
            self.gnorm = (
                GatedNorm(dev, c.norm_w_torch, c.norm_eps, c.num_v_heads) if c.norm_w_torch is not None else None
            )
            self.gates = GdnGates(dev, *c.gates_torch, c.num_v_heads) if c.gates_torch is not None else None
            self.conv2 = (
                GdnConv2(dev, c.conv_w_torch, c.num_k_heads, c.head_k_dim, c.head_k_dim**-0.5)
                if c.conv_w_torch is not None
                and c.num_k_heads == c.num_v_heads
                and c.head_k_dim == c.head_v_dim == 128
                and c.conv_kernel == 4
                else None
            )
            self.rec = GdnRec(dev) if self.conv2 is not None else None
            # one persistent all-zero initial state for the port (<= 32 heads), shared by every GDN layer of the
            # device: no ttnn.zeros program per layer (a constant like the eye / tril tiles; the port only reads it)
            self.s0_zero = None
            if self.rec is not None and V2_S0_CONST:
                key = id(dev)
                if key not in _S0_ZERO:
                    _S0_ZERO[key] = ttnn.zeros(
                        (32, c.head_k_dim, c.head_v_dim),
                        dtype=ttnn.float32,
                        layout=ttnn.TILE_LAYOUT,
                        device=dev,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                self.s0_zero = _S0_ZERO[key]
            self.conv_hist = ttnn.from_torch(
                torch.zeros(1, c.conv_kernel - 1, c.conv_dim),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self.conv_start = ttnn.from_torch(
                torch.zeros(1, dtype=torch.int64), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev
            )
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
        """The DUAL qkv + z row_matmul arguments (w, w2, out_dtype,
        fidelity) that forward would run for this call, or None when it would not (other path / dtypes). Used by
        tt/decoder_layer.py to run DUAL with the residual add + input RMSNorm in its prologue (forward(pre=...))."""
        self.load_device_weights()
        c = self.config
        p = c.precision
        flags = gdn_flags()
        if not (token_chunk is None or token_chunk >= s) or gdn_impl() != "v2" or s > V2_MAX_S:
            return None
        if not c.conv_taps_bf16 or "nosplitz" in flags or self.gates is None or "nogates" in flags or s % 32:
            return None
        if x_dtype not in (ttnn.bfloat16, ttnn.bfloat8_b):
            return None  # the gates kernel (or conv2 GATES) reads the normed x (n_out) in this dtype
        qkv_dt = ttnn.bfloat8_b if V2_QKV_BFP8 in ("sim", "1") and self.conv2 is not None else ttnn.bfloat16
        z_dt = ttnn.bfloat16 if "zbf16" in flags else ttnn.bfloat8_b
        fq = _proj_fid("qkv", p, getattr(self, "proj_hifi2", ()))
        fz = _proj_fid("z", p, getattr(self, "proj_hifi2", ()))
        if qkv_dt != z_dt or V2_QKV_BFP8 == "sim" or fq != fz or self.w_z_only.dtype != self.w_qkv_only.dtype:
            return None
        return dict(w=self.w_qkv_only, w2=self.w_z_only, out_dtype=qkv_dt, fidelity=fq)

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
        if len(starts) == 1 and gdn_impl() == "v2" and s <= V2_MAX_S and self.config.conv_taps_bf16:
            return self._forward_v2(x, b, token_mask, seq_lens, out_dtype, pre=pre)
        assert pre is None, "pre (DUAL qkv/z from decoder_layer) needs the v2 path (dual_spec)"
        if x.dtype == ttnn.bfloat8_b:  # bfp8 mixer input (PPLX_GDN_X_DTYPE); the chunked paths read bf16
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
            mc = None if m4 is None else ttnn.reshape(ttnn.slice(m4, (0, 0, start, 0), (1, b, end, 1)), (1, 1, rows, 1))
            last = end == s
            out_c, new_state, new_history = self._forward_chunk(xc, b, mc, state, history, last, out_dtype)
            for t in (xc, mc, state, history):
                if t is not None:
                    ttnn.deallocate(t)
            state, history = new_state, new_history
            outs.append(ttnn.reshape(out_c, (1, b, end - start, c.hidden_size)))
        return ttnn.reshape(concat_many(outs, dim=2), (1, 1, n, c.hidden_size))

    def _forward_v2(self, x, b, token_mask, seq_lens, out_dtype, pre=None):
        """Batch prefill from stock fused ops, everything TILE, no fp32 row-major glue:
        bf16 qkvz projection -> kda.qkv_causal_conv1d_silu (reads q|k|v columns of qkvz in place, writes
        q, k, v bf16 TILE) -> chunk_gated_delta_rule chunk 32 flat q/k/v (in-kernel L2 norm), head-major
        fp32 output -> kda.sigmoid_gated_rms_norm (norm * w * sigmoid(z), reads z from qkvz in place) * z
        -> out_proj. The conv runs over the packed rows in one call when every row but the last has >= K-1
        padding rows (their qkv are exact zeros: x is masked and the projection has no bias, so the next
        row's causal history is zero as in a fresh sequence); otherwise once per row."""
        c = self.config
        p = c.precision
        dram = ttnn.DRAM_MEMORY_CONFIG
        n = x.shape[-2]
        s = n // b
        nv, kd, vd, cd = c.num_v_heads, c.key_dim, c.value_dim, c.conv_dim
        width = cd + vd
        flags = gdn_flags()

        use_mm = "nomm" not in flags
        splitz = "nosplitz" not in flags
        # fused gates generic_op (tt/gdn/gates.py): beta, g and the masked x in one pass over x
        fused_gates = (
            self.gates is not None
            and "nogates" not in flags
            and x.dtype in (ttnn.bfloat16, ttnn.bfloat8_b)
            and s % 32 == 0
        )
        # conv2 GATES: beta / g come out of conv2; x is read unmasked (conv2 resets its history at every
        # sequence start, g's fold reset cuts the state at folded-in sequence starts: padded rows reach no valid token)
        cg = (
            fused_gates
            and V2_CONV2_GATES
            and getattr(self.gates, "ab", False)
            and self.conv2 is not None
            and splitz
            and "kdanorm" not in flags
            and self.gnorm is not None
            and ("conv2" in flags or V2_CONV2)
            and "noconv2" not in flags
            and V2_QKV_BFP8 == "1"
            and "nocg" not in flags
        )
        dec = None  # the gates' decay columns (V2_DECAY_PRE), consumed by the port
        if cg:
            fold = gdn_fold(b, s, nv)
            inplace = True  # x is the caller's (never deallocated here)
            beta = g = None
        elif fused_gates:
            # inplace: the padded rows of x are zeroed in x itself (only row tiles with padding are rewritten); x is the
            # decoder's normed input, deallocated right after the mixer (tt/decoder_layer.py), so nobody else reads it
            inplace = "noinplace" not in flags
            # recurrence row folding (gdn_fold): the gates kernel resets g at the folded-in sequence starts
            fold = gdn_fold(b, s, nv) if "kdanorm" not in flags and self.gnorm is not None else 1
            # when the port resets the state exactly at folded-in row starts, the gates add no g reset
            # (fold 1 to the gates = no G_RESET), so a folded row is computed exactly like an unfolded one
            gfold = 1 if self._hard_reset(b, s, fold, flags, splitz) else fold
            if V2_DECAY_PRE and "nodecaypre" not in flags and splitz and self._port_ok(b, s, fold, flags):
                beta, g, xm, dec = self.gates(x, b, s, token_mask, inplace=inplace, fold=gfold, decay=True)
            else:
                beta, g, xm = self.gates(x, b, s, token_mask, inplace=inplace, fold=gfold)
            if xm is not None and not inplace:
                x = xm
        elif token_mask is not None:
            x = ttnn.multiply(x, token_mask, memory_config=dram)
        _mark("start")
        if splitz:
            # PPLX_GDN_QKV_BFP8: qkv written in bfp8 (halves the write-bound projection's bytes and conv2's read).
            # "sim" = bfp8 write + typecast back to bf16 (accuracy check only), "1" = conv2 reads bfp8 directly
            qkv_dt = ttnn.bfloat8_b if V2_QKV_BFP8 in ("sim", "1") and self.conv2 is not None else ttnn.bfloat16
            # qkv + z in ONE row-owning matmul (tt/mm_row.py DUAL: x read
            # once, one weight stream) when both outputs share dtype + fidelity; PPLX_MM_ROW_DUAL=0 reverts
            fq, fz = _proj_fid("qkv", p, getattr(self, "proj_hifi2", ())), _proj_fid(
                "z", p, getattr(self, "proj_hifi2", ())
            )
            z_dt = ttnn.bfloat16 if "zbf16" in flags else ttnn.bfloat8_b
            if pre is not None:
                # qkv, z already computed by DUAL with the add+norm prologue (tt/decoder_layer.py); x here is
                # that op's normed (and pad-masked) output, read only by the gates kernel
                qkvz, zt = pre
            elif (
                qkv_dt == z_dt
                and V2_QKV_BFP8 != "sim"
                and fq == fz
                and mc.mm_row.use_dual(
                    x.device(),
                    x.shape[-2],
                    x.shape[-1],
                    self.w_qkv_only.shape[-1],
                    self.w_z_only.shape[-1],
                    x.dtype,
                    self.w_qkv_only.dtype,
                    True,
                    fidelity=fq,
                )
                and self.w_z_only.dtype == self.w_qkv_only.dtype
            ):
                qkvz, zt = mc.mm_row.row_matmul(
                    x, self.w_qkv_only, w2=self.w_z_only, out_dtype=qkv_dt, fidelity=fq, **self._proj_mem(x, cd, qkv_dt)
                )
            else:
                qkvz = mc.prefill_matmul(
                    x, self.w_qkv_only, out_dtype=qkv_dt, fidelity=fq, **self._proj_mem(x, cd, qkv_dt)
                )
                if qkv_dt == ttnn.bfloat8_b and V2_QKV_BFP8 == "sim":
                    qkvz = ttnn.typecast(qkvz, ttnn.bfloat16)
                # z only feeds the gated norm's silu gate: bfp8 halves its write + read (layer time
                # 32x512 7.00 -> 6.65 ms, 8x2048 6.21 -> 5.86, layer cos mean 0.999966 -> 0.999962); flag zbf16 reverts
                zt = mc.prefill_matmul(x, self.w_z_only, out_dtype=z_dt, fidelity=fz, **self._proj_mem(x, vd, z_dt))
            if not fused_gates:
                ba = mc.prefill_matmul(x, self.w_ba, out_dtype=ttnn.float32, fidelity=p.matmul_fidelity)
        elif use_mm:  # measured-best matmul config per shape (tt/mm_config.py), same dtypes / fidelity
            qkvz = mc.prefill_matmul(x, self.w_qkvz, out_dtype=ttnn.bfloat16, fidelity=p.matmul_fidelity)
            if not fused_gates:
                ba = mc.prefill_matmul(x, self.w_ba, out_dtype=ttnn.float32, fidelity=p.matmul_fidelity)
        else:
            qkvz = ttnn.linear(
                x, self.w_qkvz, compute_kernel_config=p.matmul_ckc, memory_config=dram, dtype=ttnn.bfloat16
            )
            if not fused_gates:
                ba = ttnn.linear(
                    x, self.w_ba, compute_kernel_config=p.matmul_ckc, memory_config=dram, dtype=ttnn.float32
                )
        if token_mask is not None and not (fused_gates and inplace):
            ttnn.deallocate(x)
        _mark("in_proj")

        use_conv2 = (
            self.conv2 is not None
            and fused_gates
            and splitz
            and "kdanorm" not in flags
            and self.gnorm is not None
            and ("conv2" in flags or V2_CONV2)
            and "noconv2" not in flags
        )
        if use_conv2:
            if cg:
                q, k, v, beta, g = self.conv2(qkvz, b, s, fold, gates=self.gates, xg=x)
            else:
                o8 = (
                    (V2_QKV_OUT_BFP8 or "qkvo8" in flags)
                    and "noqkvo8" not in flags
                    and self._port_ok(b, s, fold, flags)
                )
                q, k, v = self.conv2(qkvz, b, s, fold, out_dtype=ttnn.bfloat8_b if o8 else ttnn.bfloat16)
                # q/k head-major [b/f*nv, f*s/32, 32, dk] (normed), v [b/f, f*s, vd]
            return self._v2_tail_conv2(q, k, v, beta, g, qkvz, zt, b, s, fold, use_mm, out_dtype, flags, dec=dec)
        if dec is not None:
            ttnn.deallocate(dec)
            dec = None
        if qkvz.dtype == ttnn.bfloat8_b:  # PPLX_GDN_QKV_BFP8=1 but a non-conv2 path (flags): kda conv reads bf16
            qkvz = ttnn.typecast(qkvz, ttnn.bfloat16)
        cfg = ttnn.QkvCausalConv1dSiluProgramConfig(channel_chunk_size=V2_CONV_CHANNELS)
        conv_kw = dict(program_config=cfg, actual_start=self.conv_start, predecessor_carry=self.conv_hist)
        conv_fid = {
            "convhifi2": ttnn.MathFidelity.HiFi2,
            "convlofi": ttnn.MathFidelity.LoFi,
            "convfp32": ttnn.MathFidelity.HiFi4,
        }
        for f in flags:
            if f in conv_fid:  # A/B only: the op's default is HiFi4, bf16 dest
                conv_kw["compute_kernel_config"] = ttnn.WormholeComputeKernelConfig(
                    math_fidelity=conv_fid[f],
                    math_approx_mode=False,
                    fp32_dest_acc_en=f == "convfp32",
                    packer_l1_acc=False,
                )
        km1 = c.conv_kernel - 1
        packed = b == 1 or (seq_lens is not None and all(s - ln >= km1 for ln in list(seq_lens)[:-1]))
        in_w = cd if splitz else width
        if packed:
            qkvz3 = ttnn.reshape(qkvz, (1, n, in_w))
            q, k, v = ttnn.experimental.kda.qkv_causal_conv1d_silu(
                qkvz3, self.conv_hist, *self.conv_taps_bf16, kd, kd, vd, **conv_kw
            )
        else:
            parts = []
            for r in range(b):
                rows = ttnn.slice(qkvz, (0, 0, r * s, 0), (1, 1, (r + 1) * s, in_w))
                parts.append(
                    ttnn.experimental.kda.qkv_causal_conv1d_silu(
                        ttnn.reshape(rows, (1, s, in_w)), self.conv_hist, *self.conv_taps_bf16, kd, kd, vd, **conv_kw
                    )
                )
                ttnn.deallocate(rows)
            q, k, v = (ttnn.concat(list(t), dim=1, memory_config=dram) for t in zip(*parts))
            for t3 in parts:
                for t in t3:
                    ttnn.deallocate(t)
        q, k, v = (ttnn.reshape(t, (b, s, t.shape[-1])) for t in (q, k, v))
        _mark("conv")

        if not fused_gates:
            b_raw = ttnn.slice(ba, (0, 0, 0, 0), (1, 1, n, nv))
            a_raw = ttnn.slice(ba, (0, 0, 0, nv), (1, 1, n, 2 * nv))
            ttnn.deallocate(ba)
            beta = ttnn.sigmoid(b_raw, memory_config=dram)
            ttnn.deallocate(b_raw)
            g = ttnn.multiply(
                self.neg_exp_a,
                ttnn.add(a_raw, self.dt_bias, memory_config=dram),
                input_tensor_b_activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.SOFTPLUS, 1.0, 20.0)],
                memory_config=dram,
            )
            ttnn.deallocate(a_raw)
            beta = ttnn.reshape(beta, (b, s, nv))
            g = ttnn.reshape(g, (b, s, nv))
        _mark("gates")

        eye, tril, ones, masks = self.const_tiles32
        if not fused_gates:
            fold = 1  # the g reset at folded-in sequence starts comes from the gates kernel
        if fold > 1:
            q, k, v, g, beta = (ttnn.reshape(t, (b // fold, s * fold, t.shape[-1])) for t in (q, k, v, g, beta))
        b_rec, s_rec = b // fold, s * fold
        rows = next((int(f[4:]) for f in flags if f.startswith("rows")), V2_SCAN_ROWS) or b_rec
        outs = []
        for r0 in range(0, b_rec, rows):
            r1 = min(b_rec, r0 + rows)
            sl = (lambda t: t) if (r0 == 0 and r1 == b_rec) else (lambda t: t[r0:r1])
            wave = next((int(f[4:]) for f in flags if f.startswith("wave")), V2_WAVE_HEADS)
            pool = None
            if not any(f.startswith("wave") for f in flags) and s_rec <= 512 and V2_WAVE_HEADS:
                # few chunks per head: per-wave fill dominates -> bigger waves + a producer pool
                wave, pool = 40, True
            rec_kw = (
                {"program_config": ttnn.ChunkGdnFusedProgramConfig(wave_heads=wave, producer_pool=pool)} if wave else {}
            )
            o_part, _ = ttnn.transformer.chunk_gated_delta_rule(
                sl(q),
                sl(k),
                sl(v),
                sl(g),
                sl(beta),
                scale=c.head_k_dim**-0.5,
                output_final_state=False,
                output_head_major=True,
                chunk_size=32,
                eye=eye,
                tril=tril,
                ones=ones,
                masks=masks,
                **({"num_key_heads": c.num_k_heads} if c.head_k_dim != c.head_v_dim else {}),
                **rec_kw,
            )  # [rows*nv, S, dv] fp32 TILE
            outs.append(o_part)
        o = outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=0, memory_config=dram)
        for t in (q, k, v, g, beta):
            ttnn.deallocate(t)
        _mark("recurrence")

        if "kdanorm" not in flags and self.gnorm is not None:
            # fused generic_op: rmsnorm(o) * w * silu(z), z read in place (tt/gdn/gated_norm.py)
            zsrc, goff = (zt, 0) if splitz else (qkvz, cd)
            gated = self.gnorm(o, zsrc, b, s, goff, ttnn.bfloat8_b if "gatedbf8" in flags else ttnn.bfloat16, fold=fold)
            ttnn.deallocate(o)
            ttnn.deallocate(qkvz)
            if splitz:
                ttnn.deallocate(zt)
            if gated.dtype != p.activation_dtype and "gatedbf8" not in flags:
                gated = ttnn.typecast(gated, p.activation_dtype)
            _mark("gated_norm")
            return self._out_proj(gated, use_mm, out_dtype)
        if splitz:
            ttnn.deallocate(qkvz)
            gate3, goff, z = ttnn.reshape(zt, (b, s, vd)), 0, zt
        else:
            gate3, goff = ttnn.reshape(qkvz, (b, s, width)), cd
        normed = ttnn.experimental.kda.sigmoid_gated_rms_norm(
            o,
            gate3,
            self.norm_w_raw,
            nv,
            epsilon=c.norm_eps,
            output_dtype=ttnn.bfloat16,
            gate_column_offset=goff,
            memory_config=dram,
        )  # [B, S, vd] = rmsnorm(o) * w * sigmoid(z)
        ttnn.deallocate(o)
        if not splitz:
            z = ttnn.slice(qkvz, (0, 0, 0, cd), (1, 1, n, width))
            ttnn.deallocate(qkvz)
        gated = ttnn.multiply(ttnn.reshape(normed, (1, 1, n, vd)), z, memory_config=dram, dtype=p.activation_dtype)
        ttnn.deallocate(normed)
        ttnn.deallocate(z)
        _mark("gated_norm")
        return self._out_proj(gated, use_mm, out_dtype)

    @staticmethod
    def _proj_mem(x, width, dtype) -> dict:
        """memory_config argument of an input projection: L1 for a few rows (tt/placement.py), else not given."""
        m = placement.mem(x.device(), (x.shape[-2], width), dtype, "proj")
        return dict(memory_config=m) if m.buffer_type == ttnn.BufferType.L1 else {}

    def _rec_waves(self, bh, sr, flags):
        wave = next((int(f[4:]) for f in flags if f.startswith("wave")), V2_WAVE_HEADS)
        pool = None
        if not any(f.startswith("wave") for f in flags) and sr <= 512 and V2_WAVE_HEADS:
            wave, pool = 40, True
        nw = -(-bh // wave)
        return wave, pool, [bh // nw + (1 if i < bh % nw else 0) for i in range(nw)]

    def _port_ok(self, b, s, fold, flags):
        """True when _v2_tail_conv2 runs the recurrence through the generic_op port (one wave, bh <= 32)."""
        nv = self.config.num_v_heads
        bh, sr = (b // fold) * nv, s * fold
        _, _, waves = self._rec_waves(bh, sr, flags)
        return (
            len(waves) == 1
            and bh <= 32
            and self.rec is not None
            and V2_REC_PORT
            and "noport" not in flags
            and self.rec.fits(bh, sr // 32)
        )

    def _hard_reset(self, b, s, fold, flags, splitz=True):
        """The conv2 path's port zeroes the state at folded-in row starts (see V2_HARD_RESET)."""
        if fold <= 1 or not V2_HARD_RESET or "nohardreset" in flags:
            return False
        use_conv2 = (
            self.conv2 is not None
            and self.gates is not None
            and splitz
            and "kdanorm" not in flags
            and self.gnorm is not None
            and ("conv2" in flags or V2_CONV2)
            and "noconv2" not in flags
        )
        return use_conv2 and self._port_ok(b, s, fold, flags)

    def _v2_tail_conv2(self, q, k, v, beta, g, qkvz, zt, b, s, fold, use_mm, out_dtype, flags, dec=None):
        """conv2 path after the conv: fused recurrence prim (qk_norm off; waves as the public op splits them with the
        same program config), then the fused gated norm and the out projection, as _forward_v2."""
        _mark("conv")
        c = self.config
        nv, dk, dv = c.num_v_heads, c.head_k_dim, c.head_v_dim
        br, sr = b // fold, s * fold
        g, beta = (ttnn.reshape(t, (br, sr, nv)) for t in (g, beta))
        _mark("gates")
        bh, nc = br * nv, sr // 32
        eye, tril, ones, masks = self.const_tiles32
        wave, pool, waves = self._rec_waves(bh, sr, flags)
        cfg = ttnn.ChunkGdnFusedProgramConfig(wave_heads=wave, producer_pool=pool)
        dram = ttnn.DRAM_MEMORY_CONFIG
        port = self._port_ok(b, s, fold, flags)
        s0_kern = port and V2_S0_ZERO and "nos0zero" not in flags
        s0_const = port and getattr(self, "s0_zero", None) is not None and V2_S0_CONST and not s0_kern
        if s0_kern:
            s0 = None
        elif s0_const:
            s0 = self.s0_zero  # [32, dk, dv] zeros, heads 0..bh-1 read
        else:
            s0 = ttnn.zeros(
                (bh, dk, dv), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=q.device(), memory_config=dram
            )
        kw = dict(
            chunk_size=32,
            output_final_state=False,
            program_config=cfg,
            v_flat=True,
            HV=nv,
            qk_norm=False,
            scale=1.0,
            qk_flat=False,
            Hk=0,
        )
        if port:
            o, fs = self.rec(
                q,
                k,
                v,
                g,
                beta,
                eye,
                tril,
                ones,
                masks,
                s0,
                nv,
                o_dtype=ttnn.bfloat8_b if V2_O_BFP8 else ttnn.bfloat16 if V2_O_BF16 else ttnn.float32,
                reset_chunks=(s // 32) if self._hard_reset(b, s, fold, flags) else 0,
                fid=REC_FID_SHORT if (REC_FID_SHORT and s <= REC_FID_SHORT_MAX) else "",
                dec=None if dec is None else ttnn.reshape(dec, (br, sr, dec.padded_shape[-1])),
            )
        elif len(waves) == 1:
            o, fs = _PRIM.chunk_gdn_fused(q, k, v, g, beta, eye, tril, ones, masks, s0, **kw)
        else:
            o = ttnn.empty((bh, nc, 32, dv), ttnn.float32, ttnn.TILE_LAYOUT, q.device(), dram)
            fs = ttnn.empty((bh, dk, dv), ttnn.float32, ttnn.TILE_LAYOUT, q.device(), dram)
            off = 0
            for w in waves:
                _PRIM.chunk_gdn_fused(
                    q,
                    k,
                    v,
                    g,
                    beta,
                    eye,
                    tril,
                    ones,
                    masks,
                    s0,
                    num_heads=w,
                    head_offset=off,
                    o_out=o,
                    final_state_out=fs,
                    **kw,
                )
                off += w
        ttnn.deallocate(fs)
        if not s0_const and s0 is not None:
            ttnn.deallocate(s0)
        for t in (q, k, v, g, beta) + (() if dec is None else (dec,)):
            ttnn.deallocate(t)
        o = ttnn.reshape(o, (bh, sr, dv))
        _mark("recurrence")
        gated = self.gnorm(o, zt, b, s, 0, ttnn.bfloat8_b if "gatedbf8" in flags else ttnn.bfloat16, fold=fold)
        ttnn.deallocate(o)
        ttnn.deallocate(qkvz)
        ttnn.deallocate(zt)
        p = c.precision
        if gated.dtype != p.activation_dtype and "gatedbf8" not in flags:
            gated = ttnn.typecast(gated, p.activation_dtype)
        _mark("gated_norm")
        return self._out_proj(gated, use_mm, out_dtype)

    def _out_proj(self, gated, use_mm, out_dtype):
        p = self.config.precision
        if use_mm:
            from models.demos.pplx_embed_v2_context.tt import mlp as _mlp  # PPLX_GDN_OUT_L1 (delta in L1)

            odt = out_dtype or p.residual_dtype
            out = mc.prefill_matmul(
                gated,
                self.w_out,
                out_dtype=odt,
                fidelity=_proj_fid("out", p),
                memory_config=_mlp.delta_l1_config(gated.device(), gated.shape[-2], self.w_out.shape[-1], odt),
            )
        else:
            out = ttnn.linear(
                gated,
                self.w_out,
                compute_kernel_config=p.matmul_ckc,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                dtype=out_dtype or p.residual_dtype,
            )
        ttnn.deallocate(gated)
        _mark("out_proj")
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

        _mark("start")
        qkvz = ttnn.linear(x, self.w_qkvz, compute_kernel_config=p.matmul_ckc, memory_config=dram, dtype=ttnn.float32)
        ba = ttnn.linear(x, self.w_ba, compute_kernel_config=p.matmul_ckc, memory_config=dram, dtype=ttnn.float32)
        if token_mask is not None:
            ttnn.deallocate(x)

        qkv = ttnn.slice(qkvz, (0, 0, 0, 0), (1, 1, n, c.conv_dim))
        z = ttnn.slice(qkvz, (0, 0, 0, c.conv_dim), (1, 1, n, c.conv_dim + vd))
        ttnn.deallocate(qkvz)

        _mark("in_proj")
        conv, new_history = self.causal_conv_silu(
            ttnn.reshape(qkv, (1, b, s, c.conv_dim)), history=history, keep_history=not last
        )
        ttnn.deallocate(qkv)
        _mark("conv")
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

        _mark("qkv_prep")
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

        _mark("gates")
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

        _mark("recurrence")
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

        _mark("gated_norm")
        out = ttnn.linear(
            gated,
            self.w_out,
            compute_kernel_config=p.matmul_ckc,
            memory_config=dram,
            dtype=out_dtype or p.residual_dtype,
        )
        ttnn.deallocate(gated)
        _mark("out_proj")
        return out, final_state, new_history

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""SiLU-gated MLP (HF `Qwen3_5MLP`): down(silu(gate(x)) * up(x)).

Contract
  input: x [1, 1, N, hidden] TILE, activation dtype (bfloat16), N = B * S_pad packed rows.
  output: [1, 1, N, hidden] TILE, `out_dtype` (the residual dtype, default float32).
Token-wise: padded rows produce values that the caller ignores.

Fast path: weights MLP_WEIGHT_DTYPE (bfloat8_b), fidelity MLP_FIDELITY,
explicit 2D-multicast program configs from tt/mm_config.py (the ttnn default is 2-4x slower on these
shapes), bf16 gate/up, silu(gate)*up fused into one binary op (MLP_MODE "linear") or into the gate/up
matmul itself (MLP_MODE "swiglu": ttnn.experimental.minimal_matmul(fuse_swiglu=True) on a
tile-pair-interleaved [gate|up] weight).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

import torch

import ttnn
from models.common.lazy_weight import LazyWeight
from models.common.lightweightmodule import LightweightModule
from models.demos.pplx_embed_v2_context.tt import mm_config as mc
from models.demos.pplx_embed_v2_context.tt import mm_col
from models.demos.pplx_embed_v2_context.tt import mlp_ring
from models.demos.pplx_embed_v2_context.tt import mm_row
from models.demos.pplx_embed_v2_context.tt import placement
from models.demos.pplx_embed_v2_context.tt.config import TILE, PrecisionConfig, TextConfig
from models.demos.pplx_embed_v2_context.tt.weights import linear_weight, require

# MLP sweep (layer-0 weights, MLP-output rel err vs fp32 / FFN block ms at 32x2048):
#   base (bf16, HiFi4, fp32 gate/up)   4.8e-3 / 47.9      bf16 HiFi3         7.1e-3 / 14.8
#   bf16 HiFi4 7.0e-3 / 16.1    bf8 HiFi2 1.95e-2 / 12.5
#   bf16 HiFi2 1.6e-2 / 13.0    bf16 LoFi 7.7e-2 / 13.7
# down-projection weight dtype ("bf8" default; "bf16": accuracy experiment, the down proj writes the residual stream)
# bf16 + LoFi gate/up with down HiFi2: worst mean 0.99791 -> 0.99879, min 0.99703 -> 0.99804, -0.2 %
MLP_DOWN_WDTYPE = os.environ.get("PPLX_MLP_DOWN_WDTYPE", "bf8")
MLP_WEIGHT_DTYPE = (
    ttnn.bfloat16 if os.environ.get("PPLX_WEIGHT_DTYPE", "bf8") == "bf16" else ttnn.bfloat8_b
)  # precision setting
# fused gate/up with fp32 DST accumulation (1) or bf16 (0): bf16 acc lets 8-tile subblocks run, swiglu
# M=16384 1.214 -> 1.081 ms; env override for A/B probes.
MLP_SWIGLU_FP32_ACC = (
    os.environ.get("PPLX_MLP_SWIGLU_FP32ACC", "0") == "1"
)  # bf16 acc: cosine min 0.99789, mean 0.99840
# gate/up fidelity ("" = MLP_FIDELITY). LoFi: no accuracy cost measurable e2e
MLP_SWIGLU_FIDELITY = os.environ.get("PPLX_MLP_SWIGLU_FIDELITY", "")
# fp32 DEST for the SwiGLU row_matmul when it runs the add+RMSNorm prologue (forward_addnorm). With bf16
# DEST the prologue's sum of squares / rstd / x = y * rstd * gamma round to bf16 in DEST: e2e 8x2048 mean cos 0.99791 ->
# 0.99719. fp32 DEST (swiglu pw 4) gives 0.99797 but is slower than the two-op path: 32x512 52.64 (two-op) /
# 50.88 (bf16 DEST) / 54.61 ms (fp32 DEST). The bf16-DEST error was the rstd (row gain std 2.5 %, bias +1.7 %: one
# Kt-long bf16 accumulation of sum(y^2)); mm_row RTREE (8 partial sums + add tree) + a host-rounded bf16 gamma: row
# gain std 0.52 % (two-op 0.49 %), e2e 8x2048 mean 0.99761 vs two-op 0.99777, and 32x512 51.19 -> 49.88,
# 8x2048 57.61 -> 56.03 ms. So: ON with bf16 DEST (PPLX_MLP_ADDNORM=0 reverts to the two-op path).
MLP_NORM_FP32_ACC = os.environ.get("PPLX_MLP_NORM_FP32ACC", "0") == "1"
MLP_ADDNORM = os.environ.get("PPLX_MLP_ADDNORM", "1") == "1"
MLP_FIDELITY = os.environ.get("PPLX_MLP_FIDELITY", "hifi2")  # env override for A/B probes only
# Down projection LoFi (env PPLX_MLP_DOWN_FID): +0.97 % throughput on 32x512 / 16x1024 / 8x2048,
# worst mean cosine 0.99790 -> 0.99801 (no loss). gate/up LoFi in every layer too:
# +1.8 % but worst mean 0.99741 -> not used.
MLP_DOWN_FIDELITY = os.environ.get("PPLX_MLP_DOWN_FID", "lofi")
# Layers with gate/up at LoFi. Lowest mean cosine over 32x512 / 16x1024 / 8x2048 by LoFi layers: 6-11 0.99792,
# 4-11 0.99790, 2-11 0.99784, 1-11 0.99767, 0-11 0.99743, 0-5 0.99750 (layers 0 and 1 are the sensitive ones).
# env PPLX_MLP_LOFI_LAYERS, e.g. "0-5" or "0,1,11" ("" = MLP_FIDELITY everywhere)
# Default "0-11": lowest mean cosine 0.99803 -> 0.99783 with the other settings of this file, short-chunk mean cosines
# within 0.002.
_LOFI_SPEC = os.environ.get("PPLX_MLP_LOFI_LAYERS", "0-11")
MLP_LOFI_LAYERS = {
    i
    for part in _LOFI_SPEC.split(",")
    if part
    for i in (range(int(part.split("-")[0]), int(part.split("-")[1]) + 1) if "-" in part else [int(part)])
}


# Down-projection weights in bf16 in these layers only. Layer 11's
# down_proj has the massive-activation output column 0 (|w| up to 3.39): bfp8 shares one exponent per 16 output channels,
# so channels 1-15 carry 3.5-3.7 % weight error.
# That alone decides the worst 9-16-word-span chunk (HF fp32 below L11: int8 min cosine 0.98233 bfp8 -> 0.99654 bf16
# down). Same spec syntax as PPLX_MLP_LOFI_LAYERS ("" = none).
# These layers keep a SECOND, bf16 copy of down_proj (+7.3 MB each); the forward uses it only while DOWN_HP[0] is set
# (tt/model.py: inputs.hp_down, a batch with a chunk span < PPLX_HP_DOWN_SPAN tokens, tt/precise.py). Long single-span
# rows keep the bfp8 weight (bf16 down costs +8 / +57 / +75 us per call at M = 4096 / 8192 / 16384
# vs bfp8, best block configs each).
_DOWN_BF16_SPEC = os.environ.get("PPLX_MLP_DOWN_BF16_LAYERS", "11")
DOWN_HP = [False]  # set per forward by tt/model.py (inside the trace capture too: the weight choice is baked per trace)
MLP_DOWN_BF16_LAYERS = {
    i
    for part in _DOWN_BF16_SPEC.split(",")
    if part
    for i in (range(int(part.split("-")[0]), int(part.split("-")[1]) + 1) if "-" in part else [int(part)])
}


def _layer_of(prefix: str) -> int | None:
    m = re.search(r"layers\.(\d+)\.", prefix or "")
    return int(m.group(1)) if m else None


# dtype of the SwiGLU output h (written by gate/up, read by down; 117 MB bf16 per layer at 16k rows); env A/B only
MLP_H_DTYPE = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b}[
    os.environ.get("PPLX_MLP_H_DTYPE", "bf8")
]  # bf8: +2.7 %, worst mean -0.00006
MLP_MODE = "swiglu"  # "linear" | "swiglu" | "base" (the functional bring-up path)
# block configs for few rows (512-token rows, B=8 / 16); PPLX_DENSE_SMALLM=0 reverts (also tt/mm_config.py, tt/attention.py)
SMALLM = os.environ.get("PPLX_DENSE_SMALLM", "1") == "1"
SMALLM5 = os.environ.get("PPLX_DENSE_SMALLM5", "1") == "1"  # small-M block configs (see minimal_config)
# the down-proj output (the residual delta d, read once by the next add+norm) in L1 when its per-core share
# fits PPLX_MLP_DOWN_L1_KB (saves the d DRAM write + read: 16.8 MB each at B16). Bit-exact, on one chip:
# B8 14.998 -> 14.857 ms, B16 26.720 -> 26.194, B32 43.100 -> 42.374.
DOWN_L1 = os.environ.get("PPLX_MLP_DOWN_L1", "1") == "1"
DOWN_FP32ACC = os.environ.get("PPLX_MLP_DOWN_FP32ACC", "1") == "1"  # A/B knob: down-proj fp32 DST accumulation
# 300 KB (B32 too) made doc-shape programs (CB region up to 1157056 B at 512x16 docs) clash with the L1 buffers
# -> 160 KB (B8 / B16 only).
DOWN_L1_KB = int(os.environ.get("PPLX_MLP_DOWN_L1_KB", "160"))
DOWN_L1_SMALLCB = (
    os.environ.get("PPLX_MLP_DOWN_L1_SMALLCB", "0") == "1"
)  # probe: smaller-CB down config when d is in L1


def down_memory_config(device, M: int, N: int, dtype) -> ttnn.MemoryConfig:
    if DOWN_L1:
        g = device.compute_with_storage_grid_size()
        bpe = {ttnn.bfloat16: 2, ttnn.float32: 4}.get(dtype, 1.0625)
        if M * N * bpe / (g.x * g.y) <= DOWN_L1_KB * 1024:
            return ttnn.L1_MEMORY_CONFIG
    return ttnn.DRAM_MEMORY_CONFIG


# The GDN out projection (the mixer's residual delta) in L1, like DOWN_L1; PPLX_GDN_OUT_L1=0 reverts.
# delta_l1_config returns None when it does not apply (callers keep their default path, e.g. prefill_matmul's mm_row choice needs memory_config None).
# A/B (on top of DOWN_L1, bit-exact): B8 14.865 -> 14.813 ms, B16 within noise. Own budget (80 KB: B8
# only; at B32 prefill_matmul keeps its mm_row choice).
GDN_OUT_L1 = os.environ.get("PPLX_GDN_OUT_L1", "1") == "1"
GDN_OUT_L1_KB = int(os.environ.get("PPLX_GDN_OUT_L1_KB", "80"))  # B8 only (L1 headroom, see DOWN_L1_KB)


def delta_l1_config(device, M: int, N: int, dtype):
    if not GDN_OUT_L1:
        return None
    g = device.compute_with_storage_grid_size()
    bpe = {ttnn.bfloat16: 2, ttnn.float32: 4}.get(dtype, 1.0625)
    return ttnn.L1_MEMORY_CONFIG if M * N * bpe / (g.x * g.y) <= GDN_OUT_L1_KB * 1024 else None


# the SwiGLU output h (written by gate/up, read once by down) in L1 when it fits PPLX_MLP_H_L1_KB per core.
H_L1 = os.environ.get("PPLX_MLP_H_L1", "0") == "1"
H_L1_KB = int(os.environ.get("PPLX_MLP_H_L1_KB", "140"))


def h_memory_config(device, M: int, N: int, dtype) -> ttnn.MemoryConfig:
    if placement.active():
        return placement.mem(device, (M, N), dtype, "mlp")
    if H_L1:
        g = device.compute_with_storage_grid_size()
        bpe = {ttnn.bfloat16: 2, ttnn.float32: 4}.get(dtype, 1.0625)
        if M * N * bpe / (g.x * g.y) <= H_L1_KB * 1024:
            return ttnn.L1_MEMORY_CONFIG
    return ttnn.DRAM_MEMORY_CONFIG


# the attention o-proj output (residual delta) in L1 (attention._linear(o_delta=True)), PPLX_ATTN_O_L1 (A/B).
# Bit-exact: B8 13.980 -> 13.894 ms, B16 unchanged.
ATTN_O_L1 = os.environ.get("PPLX_ATTN_O_L1", "1") == "1"
ATTN_O_L1_KB = int(os.environ.get("PPLX_ATTN_O_L1_KB", "80"))


def attn_o_l1_config(device, M: int, N: int, dtype):
    if not ATTN_O_L1:
        return None
    g = device.compute_with_storage_grid_size()
    bpe = {ttnn.bfloat16: 2, ttnn.float32: 4}.get(dtype, 1.0625)
    return ttnn.L1_MEMORY_CONFIG if M * N * bpe / (g.x * g.y) <= ATTN_O_L1_KB * 1024 else None


# bf16 down projection (DOWN_HP batches: image calls) via ttnn.linear 2D multicast up to this many rows: 18.47 -> 18.37 ms
# at one 1024x1024 image, 55.59 -> 55.43 at four
DOWN_LIN_MAX_M = int(os.environ.get("PPLX_MLP_DOWN_LIN_MAX_M", "8192"))
MLP_TUNED = True  # tuned minimal_matmul block configs (minimal_config)


def minimal_config(device, M: int, which: str, swiglu_fid: str | None = None, l1_out: bool = False):
    """Tuned ttnn.experimental.minimal_matmul blocks:
    swiglu (K 1024, N 7168): M=4096 0.554 -> 0.441 ms (M4K16N4 1x4), 16384 1.805 -> 1.500 (M8K16N4 2x2),
    65536 6.716 -> 6.032 (M4K16N4 1x4); down (K 3584, N 1024): 4096 0.346 -> 0.241, 16384 0.814 -> 0.780,
    65536 3.028 -> 2.967 (M4K8N4 1x4). ~160 TF/s = 74 % of the HiFi3 peak (5.4 TF/s/core LoFi / 3).
    Re-swept at bf8 HiFi2: swiglu M4K16N4 1x4 is best or within 0.5 % at every M
    (16384: 1.214 ms 198 TF/s vs >= 1.249 for M8K16N4 2x2; 32768 2.389 vs 2.428); down M4K8N4 1x4 still best
    (16384 0.539 ms, 223 TF/s = 69 % of the HiFi2 peak)."""
    grid = device.compute_with_storage_grid_size()
    if (
        SMALLM
        and not DOWN_HP[0]
        and which == "swiglu"
        and M <= 4096
        and (swiglu_fid or MLP_SWIGLU_FIDELITY or MLP_FIDELITY) == "lofi"
    ):
        # M=4096 (B=8, 512-token rows), LoFi bf8: M8K16N4 1x4 0.246 -> M4K16N8 1x2 0.224 ms
        mb, kb, nb, sh, sw = 4, 16, 8, 1, 2
    elif which == "swiglu" and (swiglu_fid or MLP_SWIGLU_FIDELITY or MLP_FIDELITY) == "lofi":
        # LoFi + bf16 acc: M8K16N4 1x4 0.985 ms vs M4K16N4 >= 1.013
        mb, kb, nb, sh, sw = 8, 16, 4, 1, 4
    elif which == "swiglu":
        mb, kb, nb, sh, sw = 4, 16, 4, 1, 4
    elif MLP_DOWN_WDTYPE == "bf16":
        # bf16 down weights: M8K8N4 4x1 0.598 ms (640 KB CBs) vs
        # the bf8-tuned M4K8N4 1x4 >= 0.602
        mb, kb, nb, sh, sw = 8, 8, 4, 4, 1
    elif which == "down" and l1_out and M > 8192 and DOWN_L1_SMALLCB:
        # d in L1 at large M: the M8K16N4 config's ~910 KB of CBs + the L1 residual + d did not fit (CB clash
        # on doc shapes); M4K8N4 1x4 has ~half the CBs
        mb, kb, nb, sh, sw = 4, 8, 4, 1, 4
    elif SMALLM5 and which == "down" and MLP_DOWN_FIDELITY == "lofi" and M <= 8192:
        # M=4096: M8K16N4 1x4 0.134 -> M16K8N4 1x4 0.118 ms; M=8192: 0.208 -> M8K8N4 1x4 0.198.
        # PPLX_DENSE_SMALLM5=0 reverts.
        mb, kb, nb, sh, sw = (16, 8, 4, 1, 4) if M <= 4096 else (8, 8, 4, 1, 4)
    elif MLP_DOWN_FIDELITY == "lofi":
        # LoFi bf8 down: M8K16N4 1x4 0.456 ms vs M4K8N4 1x4 0.485 (~910 KB CBs)
        mb, kb, nb, sh, sw = 8, 16, 4, 1, 4
    else:
        mb, kb, nb, sh, sw = 4, 8, 4, 1, 4
    return ttnn.MinimalMatmulConfig(
        M_block_size=mb,
        K_block_size=kb,
        N_block_size=nb,
        subblock_h=sh,
        subblock_w=sw,
        compute_with_storage_grid_size=grid,
    )


def swiglu_interleave(w_gate: torch.Tensor, w_up: torch.Tensor) -> torch.Tensor:
    """HF gate/up [I, H] -> HF-layout [2I, H] whose transpose has tile-pair interleaved columns
    [g_t0, u_t0, g_t1, u_t1, ...] (the minimal_matmul fuse_swiglu weight layout)."""
    inter, hidden = w_gate.shape
    g = w_gate.reshape(inter // TILE, TILE, hidden)
    u = w_up.reshape(inter // TILE, TILE, hidden)
    return torch.stack([g, u], dim=1).reshape(2 * inter, hidden)


@dataclass
class MLPConfig:
    w_gate: LazyWeight
    w_up: LazyWeight
    w_down: LazyWeight
    w_gate_up: LazyWeight | None
    hidden_size: int
    intermediate_size: int
    precision: PrecisionConfig


class MLP(LightweightModule):
    def __init__(self, config: MLPConfig):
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
    ) -> "MLP":
        """state: the layer's `mlp.` substate (gate_proj/up_proj/down_proj)."""
        dt = precision.weight_dtype if MLP_MODE == "base" else MLP_WEIGHT_DTYPE

        def lw(name):
            return linear_weight(require(state, f"{name}.weight", prefix), device, dt, cache_dir, f"{prefix}{name}")

        w_gate_up = None
        if MLP_MODE == "swiglu":
            fused = swiglu_interleave(
                require(state, "gate_proj.weight", prefix), require(state, "up_proj.weight", prefix)
            )
            w_gate_up = linear_weight(fused, device, dt, cache_dir, f"{prefix}gate_up_swiglu")
        inst = cls(
            MLPConfig(
                w_gate=lw("gate_proj"),
                w_up=lw("up_proj"),
                w_down=lw("down_proj")
                if MLP_DOWN_WDTYPE == "bf8" or MLP_MODE == "base"
                else linear_weight(
                    require(state, "down_proj.weight", prefix),
                    device,
                    ttnn.bfloat16,
                    cache_dir,
                    f"{prefix}down_proj.bf16",
                ),
                w_gate_up=w_gate_up,
                hidden_size=cfg.hidden_size,
                intermediate_size=cfg.intermediate_size,
                precision=precision,
            )
        )
        layer = _layer_of(prefix)
        inst.w_down_hp_lazy = None  # bf16 down copy (MLP_DOWN_BF16_LAYERS), used while DOWN_HP[0]
        if MLP_MODE != "base" and MLP_DOWN_WDTYPE == "bf8" and layer is not None and layer in MLP_DOWN_BF16_LAYERS:
            inst.w_down_hp_lazy = linear_weight(
                require(state, "down_proj.weight", prefix), device, ttnn.bfloat16, cache_dir, f"{prefix}down_proj.bf16"
            )
        inst.gate_up_fidelity = (
            "lofi" if layer is not None and layer in MLP_LOFI_LAYERS else (MLP_SWIGLU_FIDELITY or MLP_FIDELITY)
        )
        return inst

    def _down_w(self):
        """The bf16 down copy while DOWN_HP[0] (short-span batches), else the bfp8 weight."""
        hp = getattr(self, "w_down_hp", None)
        return hp if (DOWN_HP[0] and hp is not None) else self.w_down

    def _gate_up_fid(self) -> str:
        """gate/up (swiglu) fidelity of this layer: the per-layer setting (MLP_LOFI_LAYERS), else MLP_SWIGLU_FIDELITY."""
        return getattr(self, "gate_up_fidelity", None) or MLP_SWIGLU_FIDELITY or MLP_FIDELITY

    def load_device_weights(self) -> None:
        if not self._loaded:
            if self.config.w_gate_up is not None:
                self.w_gate_up = self.config.w_gate_up.get_device_weight()
            else:
                self.w_gate = self.config.w_gate.get_device_weight()
                self.w_up = self.config.w_up.get_device_weight()
            self.w_down = self.config.w_down.get_device_weight()
            self.w_panels = {}  # gate/up once more, stored for mlp_ring
            if MLP_MODE == "swiglu" and self._gate_up_fid() == "lofi" and mlp_ring.ENABLED:
                self.w_panels = {pw: mlp_ring.panels(self.w_gate_up, pw) for pw in (2, 4)}
            hp = getattr(self, "w_down_hp_lazy", None)
            self.w_down_hp = hp.get_device_weight() if hp is not None else None
            self._loaded = True
            self._kw = {}

    def _linear_kwargs(self, device, M, K, N, out_dtype):
        key = (M, K, N, out_dtype)
        if key not in self._kw:
            self._kw[key] = mc.prefill_linear_kwargs(
                device, M, K, N, w_dtype=MLP_WEIGHT_DTYPE, out_dtype=out_dtype, fidelity=MLP_FIDELITY
            )
        return self._kw[key]

    def forward(self, x: ttnn.Tensor, out_dtype: ttnn.DataType | None = None) -> ttnn.Tensor:
        self.load_device_weights()
        p = self.config.precision
        if MLP_MODE == "base":
            return self._forward_base(x, out_dtype)
        out_dtype = out_dtype or p.residual_dtype
        dev = x.device()
        M, H, I = x.shape[-2], self.config.hidden_size, self.config.intermediate_size
        dram = ttnn.DRAM_MEMORY_CONFIG
        if placement.active() and MLP_MODE == "swiglu" and out_dtype == ttnn.bfloat16 and self._gate_up_fid() == "lofi":
            out = mlp_ring.mlp_ring(
                x, self.w_gate_up, self._down_w(), down_memory_config(dev, M, H, out_dtype), self.w_panels
            )
            if out is not None:
                return out
        if MLP_MODE == "swiglu" and mm_col.use_col(
            dev,
            M,
            H,
            2 * I,
            x.dtype,
            self.w_gate_up.dtype,
            MLP_SWIGLU_FP32_ACC,
            swiglu=True,
            site="swiglu",
            out_dtype=MLP_H_DTYPE,
        ):
            # 2D column-group row-owning matmul with the SwiGLU epilogue (tt/mm_col.py, M <= ~4.5k rows)
            h = mm_col.col_matmul(
                x,
                self.w_gate_up,
                out_dtype=MLP_H_DTYPE,
                fidelity=self._gate_up_fid(),
                fp32_acc=MLP_SWIGLU_FP32_ACC,
                swiglu=True,
                memory_config=h_memory_config(dev, M, I, MLP_H_DTYPE),
            )
        elif MLP_MODE == "swiglu" and mm_row.use_row(
            dev, M, H, 2 * I, x.dtype, self.w_gate_up.dtype, MLP_SWIGLU_FP32_ACC, swiglu=True
        ):
            # row-owning generic_op matmul with the SwiGLU epilogue (tt/mm_row.py)
            h = mm_row.row_matmul(
                x,
                self.w_gate_up,
                out_dtype=MLP_H_DTYPE,
                fidelity=self._gate_up_fid(),
                fp32_acc=MLP_SWIGLU_FP32_ACC,
                swiglu=True,
            )
        elif MLP_MODE == "swiglu":
            h = ttnn.experimental.minimal_matmul(
                x,
                self.w_gate_up,
                fuse_swiglu=True,
                config=minimal_config(dev, M, "swiglu", self._gate_up_fid()) if MLP_TUNED else None,
                compute_kernel_config=mc.ckc(self._gate_up_fid(), MLP_SWIGLU_FP32_ACC, True),
                memory_config=h_memory_config(dev, M, I, MLP_H_DTYPE),
                dtype=MLP_H_DTYPE,
            )
        else:
            kgu = self._linear_kwargs(dev, M, H, I, ttnn.bfloat16)
            gate = ttnn.linear(x, self.w_gate, **kgu)
            up = ttnn.linear(x, self.w_up, **kgu)
            h = ttnn.multiply(
                gate, up, input_tensor_a_activations=[ttnn.UnaryOpType.SILU], memory_config=dram, dtype=ttnn.bfloat16
            )
            ttnn.deallocate(gate)
            ttnn.deallocate(up)
        if DOWN_HP[0] and M <= DOWN_LIN_MAX_M:
            w = self._down_w()
            out = ttnn.linear(
                h,
                w,
                **mc.prefill_linear_kwargs(
                    dev,
                    M,
                    I,
                    H,
                    act_dtype=h.dtype,
                    w_dtype=w.dtype,
                    out_dtype=out_dtype,
                    fidelity=MLP_DOWN_FIDELITY,
                    fp32_acc=DOWN_FP32ACC,
                    memory_config=down_memory_config(dev, M, H, out_dtype),
                ),
            )
        elif MLP_TUNED and MLP_MODE == "swiglu":
            out = ttnn.experimental.minimal_matmul(
                h,
                self._down_w(),
                config=minimal_config(
                    dev, M, "down", l1_out=down_memory_config(dev, M, H, out_dtype).buffer_type == ttnn.BufferType.L1
                ),
                compute_kernel_config=mc.ckc(MLP_DOWN_FIDELITY, DOWN_FP32ACC, True),
                memory_config=down_memory_config(dev, M, H, out_dtype),
                dtype=out_dtype,
            )
        else:
            out = mc.prefill_matmul(h, self._down_w(), out_dtype=out_dtype, fidelity=MLP_DOWN_FIDELITY)
        ttnn.deallocate(h)
        return out

    def can_addnorm(self, h: ttnn.Tensor, d: ttnn.Tensor, x_dtype) -> bool:
        """forward_addnorm possible (SwiGLU row_matmul with the add+RMSNorm prologue)."""
        if not MLP_ADDNORM or MLP_MODE != "swiglu" or self.config.precision is None:
            return False
        self.load_device_weights()
        M, H, I = h.shape[-2], self.config.hidden_size, self.config.intermediate_size
        return mm_row.use_norm(
            h.device(), M, H, 2 * I, x_dtype, self.w_gate_up.dtype, MLP_SWIGLU_FP32_ACC or MLP_NORM_FP32_ACC, True, h, d
        )

    def forward_addnorm(
        self, h: ttnn.Tensor, d: ttnn.Tensor, norm, x_dtype, yres: ttnn.Tensor, out_dtype: ttnn.DataType | None = None
    ) -> ttnn.Tensor:
        """yres = h + d and mlp(norm(yres)) with the add + RMSNorm inside the SwiGLU row_matmul's prologue
        (the normed x never goes to DRAM; yres may be h: in-place residual update). Returns the MLP output."""
        self.load_device_weights()
        p = self.config.precision
        out_dtype = out_dtype or p.residual_dtype
        dev = h.device()
        M = h.shape[-2]
        gamma = norm.gamma_for_prologue(mm_row.NORM_GAMMA_DTYPE)
        hh = mm_row.row_matmul(
            None,
            self.w_gate_up,
            out_dtype=MLP_H_DTYPE,
            fidelity=self._gate_up_fid(),
            fp32_acc=MLP_SWIGLU_FP32_ACC or MLP_NORM_FP32_ACC,
            swiglu=True,
            norm=dict(
                h=h,
                d=d,
                gamma=gamma,
                eps=norm.config.eps,
                x_dtype=x_dtype,
                yres=yres,
                gamma_rows=norm.gamma_rows_for_prologue() if mm_row.NORM_GAMMA_ROWS else None,
            ),
        )
        if MLP_TUNED:
            out = ttnn.experimental.minimal_matmul(
                hh,
                self._down_w(),
                config=minimal_config(
                    dev,
                    M,
                    "down",
                    l1_out=down_memory_config(dev, M, self.config.hidden_size, out_dtype).buffer_type
                    == ttnn.BufferType.L1,
                ),
                compute_kernel_config=mc.ckc(MLP_DOWN_FIDELITY, DOWN_FP32ACC, True),
                memory_config=down_memory_config(dev, M, self.config.hidden_size, out_dtype),
                dtype=out_dtype,
            )
        else:
            out = mc.prefill_matmul(hh, self._down_w(), out_dtype=out_dtype, fidelity=MLP_DOWN_FIDELITY)
        ttnn.deallocate(hh)
        return out

    def _forward_base(self, x: ttnn.Tensor, out_dtype: ttnn.DataType | None = None) -> ttnn.Tensor:
        p = self.config.precision
        dram = ttnn.DRAM_MEMORY_CONFIG
        gate = ttnn.linear(x, self.w_gate, compute_kernel_config=p.matmul_ckc, memory_config=dram, dtype=ttnn.float32)
        up = ttnn.linear(x, self.w_up, compute_kernel_config=p.matmul_ckc, memory_config=dram, dtype=ttnn.float32)
        act = ttnn.silu(gate, memory_config=dram)
        ttnn.deallocate(gate)
        h = ttnn.multiply(act, up, memory_config=dram, dtype=p.activation_dtype)
        ttnn.deallocate(act)
        ttnn.deallocate(up)
        out = ttnn.linear(
            h,
            self.w_down,
            compute_kernel_config=p.matmul_ckc,
            memory_config=dram,
            dtype=out_dtype or p.residual_dtype,
        )
        ttnn.deallocate(h)
        return out

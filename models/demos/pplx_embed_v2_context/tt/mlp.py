# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""SiLU-gated MLP (HF `Qwen3_5MLP`): down(silu(gate(x)) * up(x)).

Contract
  input : x [1, 1, N, hidden] TILE, activation dtype (bfloat16), N = B * S_pad packed rows.
  output: [1, 1, N, hidden] TILE, `out_dtype` (the residual dtype, bfloat16 by default).
Token-wise: padded rows produce values that the caller ignores.

gate and up are one tile-pair-interleaved [gate|up] weight (bfloat8_b); silu(gate) * up is fused into that matmul
(tt/mm_col.py col_matmul or tt/mm_row.py row_matmul with the SwiGLU epilogue, or
ttnn.experimental.minimal_matmul(fuse_swiglu=True) for shapes neither takes). Fast policy: bfloat8_b weights and
intermediate, LoFi gate/up and down projections (HiFi2 gate/up outside the LoFi layers); the down projection of
DOWN_BF16_LAYERS also keeps a bf16 copy, used for batches with short chunk spans (DOWN_HP).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch

import ttnn
from models.common.lazy_weight import LazyWeight
from models.common.lightweightmodule import LightweightModule
from models.demos.pplx_embed_v2_context.tt import mm_col, mm_row
from models.demos.pplx_embed_v2_context.tt import mm_config as mc
from models.demos.pplx_embed_v2_context.tt.config import TILE, PrecisionConfig, TextConfig
from models.demos.pplx_embed_v2_context.tt.policy import pick
from models.demos.pplx_embed_v2_context.tt.weights import linear_weight, require

# The fast policy is given first, the precise one (bf16 weights and intermediate, HiFi4, fp32 gate/up accumulation,
# no add+norm prologue) second.
WEIGHT_DTYPE = pick(ttnn.bfloat8_b, ttnn.bfloat16)
H_DTYPE = pick(ttnn.bfloat8_b, ttnn.bfloat16)  # SwiGLU output (written by gate/up, read by down; 117 MB in bf16 per layer at 16k rows)
GATE_UP_FIDELITY = pick("hifi2", "hifi4")
GATE_UP_LOFI_LAYERS = pick(range(12), ())  # gate/up run LoFi in these layers
DOWN_FIDELITY = pick("lofi", "hifi4")
GATE_UP_FP32_ACC = pick(False, True)  # fp32 DST accumulation of the fused gate/up matmul
ADDNORM = pick(True, False)  # add + RMSNorm in the SwiGLU row_matmul's prologue
# Layers whose down projection also has a bf16 copy (fast policy only; +7.3 MB each). Layer 11's down_proj has the
# massive-activation output column 0: bfp8 shares one exponent per 16 output channels, so channels 1-15 carry a few
# percent of weight error, which decides the worst short-span chunks. The copy is used while DOWN_HP[0] is set
# (tt/model.py: inputs.hp_down, a batch with a chunk span shorter than precise.HP_DOWN_SPAN tokens; it is part of
# the trace key). Long-span batches keep the bfp8 weight.
DOWN_BF16_LAYERS = (11,)
DOWN_HP = [False]


def _layer_of(prefix: str) -> int | None:
    m = re.search(r"layers\.(\d+)\.", prefix or "")
    return int(m.group(1)) if m else None


# The down-projection output (the residual delta d, read once by the next add+norm) goes to L1 when its per-core share
# fits the budget (saves the d DRAM write and read). 160 KB covers B8 / B16 at 512 tokens; a larger budget makes
# document-shape programs (CB region up to 1157056 B at 512x16 docs) clash with the L1 buffers.
DOWN_L1_KB = 160


def down_memory_config(device, M: int, N: int, dtype) -> ttnn.MemoryConfig:
    g = device.compute_with_storage_grid_size()
    bpe = {ttnn.bfloat16: 2, ttnn.float32: 4}.get(dtype, 1.0625)
    if M * N * bpe / (g.x * g.y) <= DOWN_L1_KB * 1024:
        return ttnn.L1_MEMORY_CONFIG
    return ttnn.DRAM_MEMORY_CONFIG


# The same for the output of the GDN out projection (the mixer's residual delta). Returns None when it does not apply
# (callers keep their default path, e.g. prefill_matmul's mm_row choice needs memory_config None); 80 KB: B8 only.
DELTA_L1_KB = 80


def delta_l1_config(device, M: int, N: int, dtype):
    g = device.compute_with_storage_grid_size()
    bpe = {ttnn.bfloat16: 2, ttnn.float32: 4}.get(dtype, 1.0625)
    return ttnn.L1_MEMORY_CONFIG if M * N * bpe / (g.x * g.y) <= DELTA_L1_KB * 1024 else None


# The same for the attention o-projection output (attention._linear(o_delta=True)).
ATTN_O_L1_KB = 80


def attn_o_l1_config(device, M: int, N: int, dtype):
    g = device.compute_with_storage_grid_size()
    bpe = {ttnn.bfloat16: 2, ttnn.float32: 4}.get(dtype, 1.0625)
    return ttnn.L1_MEMORY_CONFIG if M * N * bpe / (g.x * g.y) <= ATTN_O_L1_KB * 1024 else None


def minimal_config(device, M: int, which: str, swiglu_fid: str | None = None):
    """Tuned ttnn.experimental.minimal_matmul blocks: swiglu (K 1024, N 7168) and down (K 3584, N 1024). LoFi takes
    larger M blocks (8, 16, 4); small M (at most 4096 rows) takes a wider N block. LoFi down at up to 8192 rows takes
    M blocks of 16 (4096 rows) or 8 (8192 rows) with K blocks of 8."""
    grid = device.compute_with_storage_grid_size()
    if which == "swiglu":
        if (swiglu_fid or GATE_UP_FIDELITY) == "lofi":
            mb, kb, nb, sh, sw = (4, 16, 8, 1, 2) if M <= 4096 else (8, 16, 4, 1, 4)
        else:
            mb, kb, nb, sh, sw = 4, 16, 4, 1, 4
    elif WEIGHT_DTYPE == ttnn.bfloat16:
        mb, kb, nb, sh, sw = 8, 8, 4, 4, 1
    elif which == "down" and DOWN_FIDELITY == "lofi" and M <= 8192:
        mb, kb, nb, sh, sw = (16, 8, 4, 1, 4) if M <= 4096 else (8, 8, 4, 1, 4)
    elif DOWN_FIDELITY == "lofi":
        mb, kb, nb, sh, sw = 8, 16, 4, 1, 4
    else:
        mb, kb, nb, sh, sw = 4, 8, 4, 1, 4
    return ttnn.MinimalMatmulConfig(
        M_block_size=mb, K_block_size=kb, N_block_size=nb, subblock_h=sh, subblock_w=sw,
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
    w_gate_up: LazyWeight
    w_down: LazyWeight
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
        fused = swiglu_interleave(require(state, "gate_proj.weight", prefix), require(state, "up_proj.weight", prefix))
        inst = cls(
            MLPConfig(
                w_gate_up=linear_weight(fused, device, WEIGHT_DTYPE, cache_dir, f"{prefix}gate_up_swiglu"),
                w_down=linear_weight(
                    require(state, "down_proj.weight", prefix), device, WEIGHT_DTYPE, cache_dir, f"{prefix}down_proj"
                ),
                hidden_size=cfg.hidden_size,
                intermediate_size=cfg.intermediate_size,
                precision=precision,
            )
        )
        layer = _layer_of(prefix)
        inst.gate_up_fidelity = "lofi" if layer is not None and layer in GATE_UP_LOFI_LAYERS else GATE_UP_FIDELITY
        inst.w_down_hp_lazy = None
        if WEIGHT_DTYPE == ttnn.bfloat8_b and layer in DOWN_BF16_LAYERS:
            inst.w_down_hp_lazy = linear_weight(require(state, "down_proj.weight", prefix), device, ttnn.bfloat16,
                                                cache_dir, f"{prefix}down_proj.bf16")
        return inst

    def _gate_up_fid(self) -> str:
        """gate/up fidelity of this layer."""
        return getattr(self, "gate_up_fidelity", None) or GATE_UP_FIDELITY

    def load_device_weights(self) -> None:
        if not self._loaded:
            self.w_gate_up = self.config.w_gate_up.get_device_weight()
            self.w_down = self.config.w_down.get_device_weight()
            hp = getattr(self, "w_down_hp_lazy", None)
            self.w_down_hp = hp.get_device_weight() if hp is not None else None
            self._loaded = True

    def _down_w(self):
        """The bf16 down copy while DOWN_HP[0] (short-span batches), else the default weight."""
        hp = getattr(self, "w_down_hp", None)
        return hp if (DOWN_HP[0] and hp is not None) else self.w_down

    def _down(self, h: ttnn.Tensor, M: int, dev, out_dtype) -> ttnn.Tensor:
        return ttnn.experimental.minimal_matmul(
            h,
            self._down_w(),
            config=minimal_config(dev, M, "down"),
            compute_kernel_config=mc.ckc(DOWN_FIDELITY, True, True),
            memory_config=down_memory_config(dev, M, self.config.hidden_size, out_dtype),
            dtype=out_dtype,
        )

    def forward(self, x: ttnn.Tensor, out_dtype: ttnn.DataType | None = None) -> ttnn.Tensor:
        self.load_device_weights()
        p = self.config.precision
        out_dtype = out_dtype or p.residual_dtype
        dev = x.device()
        M, H, I = x.shape[-2], self.config.hidden_size, self.config.intermediate_size
        if mm_col.use_col(dev, M, H, 2 * I, x.dtype, self.w_gate_up.dtype, GATE_UP_FP32_ACC, swiglu=True,
                          out_dtype=H_DTYPE):
            h = mm_col.col_matmul(x, self.w_gate_up, out_dtype=H_DTYPE, fidelity=self._gate_up_fid(),
                                  fp32_acc=GATE_UP_FP32_ACC, swiglu=True)
        elif mm_row.use_row(dev, M, H, 2 * I, x.dtype, self.w_gate_up.dtype, GATE_UP_FP32_ACC, swiglu=True):
            h = mm_row.row_matmul(x, self.w_gate_up, out_dtype=H_DTYPE, fidelity=self._gate_up_fid(),
                                  fp32_acc=GATE_UP_FP32_ACC, swiglu=True)
        else:
            h = ttnn.experimental.minimal_matmul(
                x,
                self.w_gate_up,
                fuse_swiglu=True,
                config=minimal_config(dev, M, "swiglu", self._gate_up_fid()),
                compute_kernel_config=mc.ckc(self._gate_up_fid(), GATE_UP_FP32_ACC, True),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                dtype=H_DTYPE,
            )
        out = self._down(h, M, dev, out_dtype)
        ttnn.deallocate(h)
        return out

    def can_addnorm(self, h: ttnn.Tensor, d: ttnn.Tensor, x_dtype) -> bool:
        """forward_addnorm possible (SwiGLU row_matmul with the add+RMSNorm prologue)."""
        if not ADDNORM or self.config.precision is None:
            return False
        self.load_device_weights()
        M, H, I = h.shape[-2], self.config.hidden_size, self.config.intermediate_size
        return mm_row.use_norm(h.device(), M, H, 2 * I, x_dtype, self.w_gate_up.dtype, GATE_UP_FP32_ACC, True, h, d)

    def forward_addnorm(self, h: ttnn.Tensor, d: ttnn.Tensor, norm, x_dtype, yres: ttnn.Tensor,
                        out_dtype: ttnn.DataType | None = None) -> ttnn.Tensor:
        """yres = h + d and mlp(norm(yres)) with the add + RMSNorm inside the SwiGLU row_matmul's prologue
        (the normed x never goes to DRAM; yres may be h: in-place residual update). Returns the MLP output."""
        self.load_device_weights()
        p = self.config.precision
        out_dtype = out_dtype or p.residual_dtype
        dev = h.device()
        M = h.shape[-2]
        gamma = norm.gamma_for_prologue(mm_row.NORM_GAMMA_DTYPE)
        hh = mm_row.row_matmul(None, self.w_gate_up, out_dtype=H_DTYPE, fidelity=self._gate_up_fid(),
                               fp32_acc=GATE_UP_FP32_ACC, swiglu=True,
                               norm=dict(h=h, d=d, gamma=gamma, eps=norm.config.eps, x_dtype=x_dtype, yres=yres))
        out = self._down(hh, M, dev, out_dtype)
        ttnn.deallocate(hh)
        return out

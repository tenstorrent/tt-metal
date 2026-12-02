# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""SiLU-gated MLP (HF `Qwen3_5MLP`): down(silu(gate(x)) * up(x)).

Contract
  input : x [1, 1, N, hidden] TILE, activation dtype (bfloat16), N = B * S_pad packed rows.
  output: [1, 1, N, hidden] TILE, `out_dtype` (the residual dtype, default float32).
Token-wise: padded rows produce values that the caller ignores.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

import ttnn
from models.common.lazy_weight import LazyWeight
from models.common.lightweightmodule import LightweightModule
from models.demos.pplx_embed_v2_context.tt.config import PrecisionConfig, TextConfig
from models.demos.pplx_embed_v2_context.tt.weights import linear_weight, require


@dataclass
class MLPConfig:
    w_gate: LazyWeight
    w_up: LazyWeight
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
        dt = precision.weight_dtype

        def lw(name):
            return linear_weight(require(state, f"{name}.weight", prefix), device, dt, cache_dir, f"{prefix}{name}")

        return cls(
            MLPConfig(
                w_gate=lw("gate_proj"),
                w_up=lw("up_proj"),
                w_down=lw("down_proj"),
                hidden_size=cfg.hidden_size,
                intermediate_size=cfg.intermediate_size,
                precision=precision,
            )
        )

    def load_device_weights(self) -> None:
        if not self._loaded:
            self.w_gate = self.config.w_gate.get_device_weight()
            self.w_up = self.config.w_up.get_device_weight()
            self.w_down = self.config.w_down.get_device_weight()
            self._loaded = True

    def forward(self, x: ttnn.Tensor, out_dtype: ttnn.DataType | None = None) -> ttnn.Tensor:
        self.load_device_weights()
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

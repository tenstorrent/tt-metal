# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Vision MLP (HF `Qwen3_5VisionMLP`): linear_fc2(gelu_tanh(linear_fc1(x))), both with bias.

Contract
  input : x [1, 1, N, 768] TILE bfloat16 (norm2 output).
  output: [1, 1, N, 768] TILE `out_dtype` (default: residual dtype, float32). Row-wise.
  gelu  : the tanh form (`gelu_pytorch_tanh`), 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))),
          composed from fp32 elementwise ops (ttnn.gelu's accurate mode is the erf form, 4.7e-4 off
          the tanh form; its fast mode is 2.3e-2 off; P2 probe_ops).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.demos.pplx_embed_v2_context.tt.vision.config import VisionConfig, VisionPrecisionConfig
from models.demos.pplx_embed_v2_context.tt.vision.linear import Linear

_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)


def gelu_tanh(x: ttnn.Tensor, out_dtype: ttnn.DataType) -> ttnn.Tensor:
    """0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))) on a float32 tensor; frees nothing."""
    dram = ttnn.DRAM_MEMORY_CONFIG
    x2 = ttnn.multiply(x, x, memory_config=dram)
    x3 = ttnn.multiply(x2, x, memory_config=dram)
    ttnn.deallocate(x2)
    inner = ttnn.multiply(x3, 0.044715, memory_config=dram)
    ttnn.deallocate(x3)
    s = ttnn.add(x, inner, memory_config=dram)
    ttnn.deallocate(inner)
    arg = ttnn.multiply(s, _SQRT_2_OVER_PI, memory_config=dram)
    ttnn.deallocate(s)
    t = ttnn.tanh(arg, memory_config=dram)
    ttnn.deallocate(arg)
    t1 = ttnn.add(t, 1.0, memory_config=dram)
    ttnn.deallocate(t)
    hx = ttnn.multiply(x, 0.5, memory_config=dram)
    out = ttnn.multiply(hx, t1, memory_config=dram, dtype=out_dtype)
    ttnn.deallocate(hx)
    ttnn.deallocate(t1)
    return out


@dataclass
class VisionMLPConfig:
    fc1: Linear
    fc2: Linear
    precision: VisionPrecisionConfig


class VisionMLP(LightweightModule):
    def __init__(self, config: VisionMLPConfig):
        super().__init__()
        self.config = config

    @classmethod
    def from_state_dict(
        cls,
        state: dict[str, torch.Tensor],
        cfg: VisionConfig,
        device,
        precision: VisionPrecisionConfig,
        cache_dir=None,
        prefix: str = "",
    ) -> "VisionMLP":
        """state: the block's `mlp.` substate (linear_fc1 / linear_fc2)."""
        return cls(
            VisionMLPConfig(
                fc1=Linear.from_state_dict(state, "linear_fc1", device, precision, cache_dir, prefix),
                fc2=Linear.from_state_dict(state, "linear_fc2", device, precision, cache_dir, prefix),
                precision=precision,
            )
        )

    def load_device_weights(self) -> None:
        self.config.fc1.load_device_weights()
        self.config.fc2.load_device_weights()

    def forward(self, x: ttnn.Tensor, out_dtype: ttnn.DataType | None = None) -> ttnn.Tensor:
        c = self.config
        h = c.fc1(x)  # fp32
        a = gelu_tanh(h, c.precision.activation_dtype)
        ttnn.deallocate(h)
        out = c.fc2(a, out_dtype=out_dtype or c.precision.residual_dtype)
        ttnn.deallocate(a)
        return out

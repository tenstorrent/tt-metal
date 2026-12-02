# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""RMSNorm (Qwen3.5 zero-centered form and the plain form used by the GDN gated norm).

Contract
  input : ttnn.Tensor [..., dim], TILE, bfloat16 or float32, DRAM interleaved.
  output: same shape, TILE, `out_dtype` (default: input dtype).
  math  : y = x * rsqrt(mean(x^2, -1) + eps) * gamma, computed with fp32 accumulation.
          zero-centered (Qwen3_5RMSNorm): gamma = 1 + weight, folded at setup time in fp32.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

import ttnn
from models.common.lazy_weight import LazyWeight
from models.common.lightweightmodule import LightweightModule
from models.demos.pplx_embed_v2_context.tt.config import PrecisionConfig
from models.demos.pplx_embed_v2_context.tt.weights import norm_weight


@dataclass
class RMSNormConfig:
    weight: LazyWeight
    dim: int
    eps: float
    precision: PrecisionConfig


class RMSNorm(LightweightModule):
    def __init__(self, config: RMSNormConfig):
        super().__init__()
        self.config = config
        self.weight = None

    @classmethod
    def from_weight(
        cls,
        weight: torch.Tensor,
        *,
        eps: float,
        zero_centered: bool,
        device,
        precision: PrecisionConfig,
        cache_dir=None,
        name: str = "",
    ) -> "RMSNorm":
        lazy = norm_weight(
            weight,
            device,
            precision.norm_weight_dtype,
            zero_centered=zero_centered,
            cache_dir=cache_dir,
            name=name,
        )
        return cls(RMSNormConfig(weight=lazy, dim=weight.shape[-1], eps=eps, precision=precision))

    def load_device_weights(self) -> None:
        if self.weight is None:
            self.weight = self.config.weight.get_device_weight()

    def forward(self, x: ttnn.Tensor, out_dtype: ttnn.DataType | None = None) -> ttnn.Tensor:
        self.load_device_weights()
        y = ttnn.rms_norm(
            x,
            weight=self.weight,
            epsilon=self.config.eps,
            compute_kernel_config=self.config.precision.norm_ckc,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        if out_dtype is not None and y.dtype != out_dtype:
            y32 = y
            y = ttnn.typecast(y32, out_dtype)
            ttnn.deallocate(y32)
        return y

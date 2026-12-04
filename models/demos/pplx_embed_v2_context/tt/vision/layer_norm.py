# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nn.LayerNorm(hidden, eps=1e-6) with affine weight and bias (vision norm1 / norm2 / merger norm).

Contract
  input : x [1, 1, N, dim] TILE float32 (the residual stream).
  output: [1, 1, N, dim] TILE, `out_dtype` (default bfloat16: it feeds a matmul).
  math  : (x - mean) / sqrt(var + eps) * weight + bias over the last dim; weight / bias stored fp32
          TILE [1, 1, 1, dim]. VisionPrecisionConfig.layer_norm_impl:
          "composite" (default): two-pass from ttnn.mean row means, rel err ~1e-7 vs fp64 on the real
              residual streams (P2 probe_ln2);
          "ttnn": ttnn.layer_norm, rel err 1.9e-3 to 3.1e-3 on the same inputs (above bf16 rounding).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

import ttnn
from models.common.lazy_weight import LazyWeight
from models.common.lightweightmodule import LightweightModule
from models.demos.pplx_embed_v2_context.tt.vision.config import VisionPrecisionConfig
from models.demos.pplx_embed_v2_context.tt.weights import require, row_vector


@dataclass
class LayerNormConfig:
    weight: LazyWeight
    bias: LazyWeight
    eps: float
    precision: VisionPrecisionConfig


class LayerNorm(LightweightModule):
    def __init__(self, config: LayerNormConfig):
        super().__init__()
        self.config = config
        self._loaded = False

    @classmethod
    def from_state_dict(
        cls,
        state: dict[str, torch.Tensor],
        name: str,
        eps: float,
        device,
        precision: VisionPrecisionConfig,
        cache_dir=None,
        prefix: str = "",
    ) -> "LayerNorm":
        dt = precision.norm_weight_dtype

        def vec(kind):
            return row_vector(
                require(state, f"{name}.{kind}", prefix), device, dt, cache_dir, f"vision.{prefix}{name}.{kind}"
            )

        return cls(LayerNormConfig(weight=vec("weight"), bias=vec("bias"), eps=eps, precision=precision))

    def load_device_weights(self) -> None:
        if not self._loaded:
            self.weight = self.config.weight.get_device_weight()
            self.bias = self.config.bias.get_device_weight()
            self._loaded = True

    def forward(self, x: ttnn.Tensor, out_dtype: ttnn.DataType | None = ttnn.bfloat16) -> ttnn.Tensor:
        self.load_device_weights()
        p = self.config.precision
        if p.layer_norm_impl == "composite":
            y = self._composite(x)
        else:
            y = ttnn.layer_norm(
                x,
                epsilon=self.config.eps,
                weight=self.weight,
                bias=self.bias,
                compute_kernel_config=p.ckc,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        if out_dtype is not None and y.dtype != out_dtype:
            y32 = y
            y = ttnn.typecast(y32, out_dtype)
            ttnn.deallocate(y32)
        return y

    def _composite(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """Two-pass LayerNorm from fp32 row means: mu = mean(x); xc = x - mu; var = mean(xc^2);
        y = xc * rsqrt(var + eps) * weight + bias."""
        ckc = self.config.precision.ckc
        dram = ttnn.DRAM_MEMORY_CONFIG
        mu = ttnn.mean(x, dim=-1, keepdim=True, compute_kernel_config=ckc, memory_config=dram)
        xc = ttnn.subtract(x, mu, memory_config=dram)
        ttnn.deallocate(mu)
        sq = ttnn.multiply(xc, xc, memory_config=dram)
        var = ttnn.mean(sq, dim=-1, keepdim=True, compute_kernel_config=ckc, memory_config=dram)
        ttnn.deallocate(sq)
        ve = ttnn.add(var, self.config.eps, memory_config=dram)
        ttnn.deallocate(var)
        inv = ttnn.rsqrt(ve, fast_and_approximate_mode=False, memory_config=dram)
        ttnn.deallocate(ve)
        xn = ttnn.multiply(xc, inv, memory_config=dram)
        ttnn.deallocate(xc)
        ttnn.deallocate(inv)
        xw = ttnn.multiply(xn, self.weight, memory_config=dram)
        ttnn.deallocate(xn)
        y = ttnn.add(xw, self.bias, memory_config=dram)
        ttnn.deallocate(xw)
        return y

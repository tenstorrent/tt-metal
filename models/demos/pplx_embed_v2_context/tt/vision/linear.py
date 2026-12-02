# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nn.Linear with bias (every vision projection has one), plus the bf16 hi/lo split helpers.

Contract
  input : x [1, 1, N, in] TILE (bfloat16 activations, or float32 for the patch embed).
  output: [1, 1, N, out] TILE float32 = x @ W^T (fp32 accumulation) + b (fp32 bias row, exact add),
          then cast to `out_dtype` if given.
  weight precision (VisionPrecisionConfig): "bf16" one bf16 weight; "fp32" one fp32 weight (the
  matmul truncates it); "bf16xN" (N = 2, 3) W = W_0 + ... + W_{N-1} (bf16 parts, RNE); a bf16 x gives
  sum_j x @ W_j; an fp32 x is split the same way and the products x_i @ W_j with i + j < N are summed
  (N = 2: ~16-bit operands, 3 products; N = 3: full fp32 operands, 6 products).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

import ttnn
from models.common.lazy_weight import LazyWeight
from models.common.lightweightmodule import LightweightModule
from models.demos.pplx_embed_v2_context.tt.vision.config import VisionPrecisionConfig
from models.demos.pplx_embed_v2_context.tt.weights import linear_weight, require, row_vector


def split_bf16(x: ttnn.Tensor, n: int = 2) -> list[ttnn.Tensor]:
    """fp32 device tensor -> n bf16 parts p_0 = rne(x), p_i = rne(x - p_0 - ... - p_{i-1}).
    Two parts carry ~16 mantissa bits, three carry the full fp32 mantissa. Frees nothing."""
    parts, r = [], x
    for i in range(n):
        p = ttnn.typecast(r, ttnn.bfloat16)
        parts.append(p)
        if i < n - 1:
            p32 = ttnn.typecast(p, ttnn.float32)
            r_next = ttnn.subtract(r, p32, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(p32)
            if r is not x:
                ttnn.deallocate(r)
            r = r_next
    if r is not x:
        ttnn.deallocate(r)
    return parts


def add_into(acc: ttnn.Tensor, t: ttnn.Tensor) -> ttnn.Tensor:
    """acc + t, deallocating both inputs."""
    s = ttnn.add(acc, t, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(acc)
    ttnn.deallocate(t)
    return s


@dataclass
class LinearConfig:
    weights: tuple[LazyWeight, ...]  # [1, 1, in, out]: (w,) or (w_hi, w_lo)
    bias: LazyWeight  # [1, 1, 1, out] fp32
    precision: VisionPrecisionConfig


class Linear(LightweightModule):
    def __init__(self, config: LinearConfig):
        super().__init__()
        self.config = config
        self._loaded = False

    @classmethod
    def from_state_dict(
        cls,
        state: dict[str, torch.Tensor],
        name: str,
        device,
        precision: VisionPrecisionConfig,
        cache_dir=None,
        prefix: str = "",
        weight: torch.Tensor | None = None,
        mode: str | None = None,
    ) -> "Linear":
        """state[f'{name}.weight'] ([out, in]) and state[f'{name}.bias']; `weight` overrides the
        stored weight with an equivalent [out, in] matrix (the patch embed's flattened Conv3d).
        mode: weight precision for this projection (default precision.weight_precision)."""
        w = (weight if weight is not None else require(state, f"{name}.weight", prefix)).float()
        b = require(state, f"{name}.bias", prefix)
        key = f"vision.{prefix}{name}"
        mode = mode or precision.weight_precision
        if mode in ("bf16x2", "bf16x3"):
            parts, r = [], w
            for i in range(int(mode[-1])):
                p = r.to(torch.bfloat16).float()
                parts.append(linear_weight(p, device, ttnn.bfloat16, cache_dir, f"{key}.{mode}.{i}"))
                r = r - p
            ws = tuple(parts)
        else:
            dt = ttnn.float32 if mode == "fp32" else ttnn.bfloat16
            ws = (linear_weight(w, device, dt, cache_dir, f"{key}.{mode}"),)
        return cls(
            LinearConfig(
                weights=ws,
                bias=row_vector(b, device, precision.bias_dtype, cache_dir, f"{key}.bias"),
                precision=precision,
            )
        )

    def load_device_weights(self) -> None:
        if not self._loaded:
            self.weights = [w.get_device_weight() for w in self.config.weights]
            self.bias = self.config.bias.get_device_weight()
            self._loaded = True

    @property
    def weight(self) -> ttnn.Tensor:
        self.load_device_weights()
        return self.weights[0]

    def _mm(self, x, w) -> ttnn.Tensor:
        p = self.config.precision
        return ttnn.linear(x, w, compute_kernel_config=p.ckc, memory_config=ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.float32)

    def forward(self, x: ttnn.Tensor, out_dtype: ttnn.DataType | None = None) -> ttnn.Tensor:
        self.load_device_weights()
        n = len(self.weights)
        if n == 1:
            y = self._mm(x, self.weights[0])
        else:
            xs = split_bf16(x, n) if x.dtype == ttnn.float32 else [x]
            y = None
            for i, xp in enumerate(xs):
                for j, wp in enumerate(self.weights):
                    if i + j >= n:  # below the parts' combined precision
                        continue
                    part = self._mm(xp, wp)
                    y = part if y is None else add_into(y, part)
            if xs[0] is not x:
                for xp in xs:
                    ttnn.deallocate(xp)
        out = ttnn.add(y, self.bias, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(y)
        if out_dtype is not None and out_dtype != out.dtype:
            o32 = out
            out = ttnn.typecast(o32, out_dtype)
            ttnn.deallocate(o32)
        return out

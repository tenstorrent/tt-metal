# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import math

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule


class TtLocalRmsNorm(LightweightModule):
    """V4.1 learned RMSNorm with the entire normalized dimension local to each device."""

    def __init__(self, device, *, weight: torch.Tensor, norm_eps: float):
        if weight.ndim != 1 or not weight.numel() or weight.numel() % 32:
            raise ValueError("Expected a nonempty tile-aligned RMSNorm weight vector")
        if not math.isfinite(norm_eps) or norm_eps <= 0:
            raise ValueError("Expected a finite positive RMSNorm epsilon")
        self.width = weight.numel()
        self.eps = norm_eps
        self.weight = ttnn.from_torch(weight[None, None, None, :].contiguous(), device=device, layout=ttnn.TILE_LAYOUT)

    def forward(self, x: ttnn.Tensor, *, dtype=None) -> ttnn.Tensor:
        """Normalize each row independently over its last axis."""
        if x.shape[-1] != self.width:
            raise ValueError(f"Expected local RMSNorm width {self.width}, got {x.shape[-1]}")
        return ttnn.rms_norm(x, weight=self.weight, epsilon=self.eps, dtype=dtype)

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule


class _TtV41Expert(LightweightModule):
    """Local clamped SwiGLU with decoded matrices in checkpoint orientation."""

    def __init__(
        self, device: ttnn.MeshDevice, *, w1: torch.Tensor, w2: torch.Tensor, w3: torch.Tensor, swiglu_limit: float
    ) -> None:
        if w1.ndim != 2 or not w1.numel() or w1.shape != w3.shape or w2.shape != w1.T.shape:
            raise ValueError("Expected gate and up [intermediate, hidden] and down [hidden, intermediate]")
        if not swiglu_limit > 0:
            raise ValueError("Expected a positive SwiGLU limit")
        self.limit = swiglu_limit
        self.gate, self.up, self.down = (
            ttnn.from_torch(w.T.contiguous(), dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT)
            for w in (w1, w3, w2)
        )
        self.compute = ttnn.types.BlackholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
        )

    def _activate(self, x: ttnn.Tensor) -> ttnn.Tensor:
        if len(x.shape) != 2 or not x.shape[0] or x.shape[1] != self.gate.shape[0] or x.dtype != ttnn.bfloat16:
            raise ValueError("Expected nonempty BF16 expert rows [tokens, hidden]")
        gate = ttnn.matmul(x, self.gate, compute_kernel_config=self.compute)
        up = ttnn.matmul(x, self.up, compute_kernel_config=self.compute)
        return ttnn.clamped_silu_glu(gate, up, self.limit)


class TtV41SharedExpert(_TtV41Expert):
    """Shared expert with decoded FP8 weights and no routing multiplier."""

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        return ttnn.matmul(self._activate(x), self.down, compute_kernel_config=self.compute)


class TtV41RoutedExpert(_TtV41Expert):
    """One local routed expert with decoded FP4 weights."""

    def forward(self, x: ttnn.Tensor, route_weights: ttnn.Tensor) -> ttnn.Tensor:
        """Return weighted [tokens, hidden] rows in supplied order, before expert reduction."""
        if len(x.shape) != 2 or tuple(route_weights.shape) != (x.shape[0], 1) or route_weights.dtype != ttnn.bfloat16:
            raise ValueError("Expected one BF16 routing weight per expert row [tokens, 1]")
        weighted = ttnn.multiply(self._activate(x), route_weights)
        return ttnn.matmul(weighted, self.down, compute_kernel_config=self.compute)

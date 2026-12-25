# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4.1 Engram after row lookup, with full local residual streams."""

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule

from .projection import projection_compute_config, upload_banked_projection, upload_projection


class TtEngram(LightweightModule):
    """Local row projection, followed by one signed square-root gate per token and stream."""

    def __init__(
        self,
        device,
        *,
        wkv: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        norm_eps: float,
        packed: bool = False,
    ):
        self.n, self.dim = q_weight.shape
        self.width = wkv.shape[1]
        if k_weight.shape != q_weight.shape or wkv.shape[0] != (self.n + 1) * self.dim:
            raise ValueError("Expected one key per stream and one shared value")
        self.eps = norm_eps
        if packed and (self.n, self.dim, self.width) != (4, 5120, 6144):
            raise ValueError("Packed Engram requires four 5120-wide streams and 6144-wide rows")
        self.wkv = upload_banked_projection(device, wkv) if packed else upload_projection(device, wkv)
        combined = q_weight.float() * k_weight.float()
        if packed:
            # Every worker consumes the same four channel vectors for all 32 rows of its tile.
            self.gate_weight = ttnn.from_torch(
                combined.reshape(1, 1, 1, -1).expand(1, 1, 32, -1).contiguous(),
                device=device,
                layout=ttnn.TILE_LAYOUT,
                dtype=ttnn.float32,
            )
        else:
            self.weights = [
                ttnn.from_torch(w[None, None, None, :], device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.float32)
                for w in combined
            ]
        self.compute = projection_compute_config()

    def project(self, rows: ttnn.Tensor) -> ttnn.Tensor:
        """Keys then value in [1,1,tokens,(n+1)*dim]. Packed lookup rows yield BF16, ordinary BF16 rows yield FP32."""
        if self.wkv.dtype == ttnn.bfloat8_b:
            if tuple(rows.shape) != (160, self.width) or rows.dtype != ttnn.bfloat8_b:
                raise ValueError("Packed Engram expects 160 BFP8_B lookup rows")
            return ttnn.experimental.deepseek_prefill.banked_projection(ttnn.unsqueeze_to_4D(rows), self.wkv)
        if len(rows.shape) != 2 or rows.shape[-1] != self.width or rows.dtype != ttnn.bfloat16:
            raise ValueError("Expected a BF16 matrix of full Engram rows")
        return ttnn.unsqueeze_to_4D(ttnn.matmul(rows, self.wkv, dtype=ttnn.float32, compute_kernel_config=self.compute))

    def project_and_gate(self, rows: ttnn.Tensor, streams: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Keep the shared value in the packed projection for the mHC residual update."""
        if self.wkv.dtype != ttnn.bfloat8_b:
            raise ValueError("project_and_gate requires packed Engram weights")
        projected = self.project(rows)
        gates = ttnn.experimental.deepseek_prefill.engram_gate(streams, projected, self.gate_weight, self.eps)
        return projected, gates

    def _gate(self, h: ttnn.Tensor, key: ttnn.Tensor, weight: ttnn.Tensor) -> ttnn.Tensor:
        def total(t):
            return ttnn.sum(t, dim=-1, keepdim=True, compute_kernel_config=self.compute)

        def inv_rms(t):
            return ttnn.rsqrt(total(t * t) * (1 / self.dim) + self.eps, fast_and_approximate_mode=False)

        dot = total(h * weight * key) * inv_rms(h) * inv_rms(key) * (self.dim**-0.5)
        root = ttnn.sqrt(ttnn.clamp(ttnn.abs(dot), min=1e-6))
        return ttnn.sigmoid(ttnn.where(ttnn.ltz(dot), ttnn.neg(root), root))

    def forward(self, rows: ttnn.Tensor, x: ttnn.Tensor, pre: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Update packed FP32 [1,1,T,n*dim] streams. The pending mHC pre passes through unchanged."""
        if self.wkv.dtype == ttnn.bfloat8_b:
            raise ValueError("Use project_and_gate for packed Engram weights")
        shape = (1, 1, rows.shape[0])
        if tuple(x.shape) != (*shape, self.n * self.dim) or tuple(pre.shape) != (*shape, self.n):
            raise ValueError("Expected matching Engram tokens, packed streams and pending pre")
        if x.dtype != ttnn.float32 or pre.dtype != ttnn.float32:
            raise ValueError("Expected FP32 mHC streams and pre")
        kv = self.project(rows)
        value = kv[..., self.n * self.dim :]
        updated = []
        for i, weight in enumerate(self.weights):
            cols = slice(i * self.dim, (i + 1) * self.dim)
            h = x[..., cols]
            gate = self._gate(h, kv[..., cols], weight)
            updated.append(h + gate * value)
        return ttnn.concat(updated, dim=-1), pre

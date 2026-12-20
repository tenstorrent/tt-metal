# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4.1 Engram after row lookup, with full local residual streams."""

from pathlib import Path

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.weights import load_checkpoint_tensors


def load_engram_weights(checkpoint_dir: Path, layer: int) -> dict[str, torch.Tensor]:
    """Decode the native 32x32 FP8 blocks before device placement."""
    prefix = f"layers.{layer}.engram."
    names = ("wkv.weight", "wkv.scale", "q_weight", "k_weight")
    tensors = load_checkpoint_tensors(checkpoint_dir, [prefix + name for name in names])
    w, scale, q, k = (tensors[prefix + name] for name in names)
    out, width = w.shape
    if out % 32 or width % 32 or scale.shape != (out // 32, width // 32):
        raise ValueError("Expected one Engram scale per 32x32 block")
    blocks = w.to(torch.bfloat16).view(out // 32, 32, width // 32, 32)
    blocks.mul_(scale.to(torch.bfloat16)[:, None, :, None])
    return dict(wkv=blocks.view(out, width), q_weight=q, k_weight=k)


class TtEngram(LightweightModule):
    """Local row projection, followed by one signed square-root gate per token and stream."""

    def __init__(self, device, *, wkv: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor, norm_eps: float):
        self.n, self.dim = q_weight.shape
        self.width = wkv.shape[1]
        if k_weight.shape != q_weight.shape or wkv.shape[0] != (self.n + 1) * self.dim:
            raise ValueError("Expected one key per stream and one shared value")
        self.eps = norm_eps
        self.wkv = ttnn.from_torch(wkv.T.contiguous(), device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        self.weights = [
            ttnn.from_torch(w[None, None, None, :], device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.float32)
            for w in (q_weight.float() * k_weight.float())
        ]
        self.compute = ttnn.types.BlackholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
        )

    def project(self, rows: ttnn.Tensor) -> ttnn.Tensor:
        """BF16 [tokens, width] to FP32 [1,1,tokens,(n+1)*dim], keys first."""
        if len(rows.shape) != 2 or rows.shape[-1] != self.width or rows.dtype != ttnn.bfloat16:
            raise ValueError("Expected a BF16 matrix of full Engram rows")
        return ttnn.unsqueeze_to_4D(ttnn.matmul(rows, self.wkv, dtype=ttnn.float32, compute_kernel_config=self.compute))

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

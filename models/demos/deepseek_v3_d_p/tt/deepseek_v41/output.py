# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.rope import TtV41RoPE


class TtV41Output(LightweightModule):
    """Local Flash attention output with decoded checkpoint matrices in [out, in] order."""

    def __init__(self, device: ttnn.MeshDevice, *, wo_a: torch.Tensor, wo_b: torch.Tensor, o_groups: int) -> None:
        if (
            wo_a.ndim != 2
            or wo_b.ndim != 2
            or not wo_a.numel()
            or not wo_b.numel()
            or o_groups <= 0
            or wo_a.shape[0] % o_groups
            or wo_a.shape[1] % 512
            or wo_a.shape[0] != wo_b.shape[1]
        ):
            raise ValueError("Expected wo_a [groups * rank, heads_per_group * 512] and wo_b [hidden, groups * rank]")
        self.groups = o_groups
        self.heads = o_groups * (wo_a.shape[1] // 512)

        def upload(weight: torch.Tensor) -> ttnn.Tensor:
            return ttnn.from_torch(weight.mT.contiguous(), dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT)

        self.wo_a = upload(wo_a.unflatten(0, (o_groups, -1))[None])
        self.wo_b = upload(wo_b)
        self.compute = ttnn.types.BlackholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
        )

    def forward(self, x: ttnn.Tensor, rope: TtV41RoPE) -> ttnn.Tensor:
        """Project [1, heads, tokens, 512] SDPA output to [1, 1, tokens, hidden]."""
        if len(x.shape) != 4 or tuple(x.shape)[:2] != (1, self.heads) or x.shape[-1] != 512 or x.dtype != ttnn.bfloat16:
            raise ValueError(f"Expected BF16 [1, {self.heads}, tokens, 512] SDPA output")
        rows = x.shape[2]
        tokens = ttnn.transpose(rope.inverse(x), 1, 2)
        grouped = ttnn.reshape(tokens, (1, rows, self.groups, self.wo_a.shape[-2]))
        latent = ttnn.matmul(ttnn.transpose(grouped, 1, 2), self.wo_a, compute_kernel_config=self.compute)
        merged = ttnn.reshape(ttnn.transpose(latent, 1, 2), (1, 1, rows, self.wo_b.shape[0]))
        return ttnn.matmul(merged, self.wo_b, compute_kernel_config=self.compute)

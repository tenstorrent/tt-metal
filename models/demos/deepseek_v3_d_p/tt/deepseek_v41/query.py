# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.norm import TtLocalRmsNorm
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.rope import TtV41RoPE


class TtV41Query(LightweightModule):
    """Local Flash attention projections from decoded checkpoint matrices in [out, in] order."""

    def __init__(
        self, device: ttnn.MeshDevice, *, wq_a: torch.Tensor, q_norm: torch.Tensor, wq_b: torch.Tensor, norm_eps: float
    ) -> None:
        if wq_a.ndim != 2 or wq_b.ndim != 2 or wq_b.shape[1] != wq_a.shape[0] or q_norm.shape != (wq_a.shape[0],):
            raise ValueError("Expected a common latent width for both projections and query normalization")
        if not wq_b.shape[0] or wq_b.shape[0] % 512:
            raise ValueError("Expected whole 512-channel Flash attention heads")
        self.heads = wq_b.shape[0] // 512
        self.norm = TtLocalRmsNorm(device, weight=q_norm.bfloat16(), norm_eps=norm_eps)

        def upload(weight: torch.Tensor) -> ttnn.Tensor:
            return ttnn.from_torch(weight.T.contiguous(), dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT)

        self.wq_a = upload(wq_a)
        self.wq_b = upload(wq_b)
        self.compute = ttnn.types.BlackholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
        )

    def forward(self, x: ttnn.Tensor, rope: TtV41RoPE) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Return the indexer's [1,1,S,rank] latent and rotated [1,heads,S,512] attention queries."""
        if (
            len(x.shape) != 4
            or tuple(x.shape)[:2] != (1, 1)
            or x.shape[-1] != self.wq_a.shape[0]
            or x.dtype != ttnn.bfloat16
        ):
            raise ValueError("Expected BF16 attention input [1,1,tokens,hidden]")
        latent = self.norm(ttnn.matmul(x, self.wq_a, compute_kernel_config=self.compute))
        q = ttnn.matmul(latent, self.wq_b, compute_kernel_config=self.compute)
        q = ttnn.transpose(ttnn.reshape(q, (1, x.shape[2], self.heads, 512)), 1, 2)
        return latent, rope.forward(q)

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule

from .dsv41_bfp4 import bfp4_round_trip
from .rope import TtV41RoPE


class TtV41IndexQuery(LightweightModule):
    """Flash index queries and signed score weights from decoded [out, in] projections."""

    def __init__(self, device: ttnn.MeshDevice, *, wq_b: torch.Tensor, weights_proj: torch.Tensor) -> None:
        if wq_b.ndim != 2 or wq_b.shape[0] != 32 * 128 or weights_proj.ndim != 2 or weights_proj.shape[0] != 32:
            raise ValueError("Expected 32 index heads with 128 query channels and one weight per head")

        def upload(weight: torch.Tensor) -> ttnn.Tensor:
            return ttnn.from_torch(weight.T.contiguous(), dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT)

        self.wq_b = upload(wq_b)
        self.weights_proj = upload(weights_proj)
        self.compute = ttnn.types.BlackholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
        )

    def forward(self, latent: ttnn.Tensor, x: ttnn.Tensor, rope: TtV41RoPE) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Return decoded BFP4 queries [1,32,S,128] and scaled BF16 weights [1,1,S,32]."""
        if len(x.shape) != 4 or not x.shape[2]:
            raise ValueError("Expected a nonempty sequence of attention inputs")
        tokens = x.shape[2]
        for tensor, projection in ((latent, self.wq_b), (x, self.weights_proj)):
            if (
                tensor.shape != (1, 1, tokens, projection.shape[0])
                or tensor.dtype != ttnn.bfloat16
                or tensor.layout != ttnn.TILE_LAYOUT
            ):
                raise ValueError("Expected aligned tiled BF16 query latent and attn_norm [1,1,tokens,width]")
        q = ttnn.matmul(latent, self.wq_b, compute_kernel_config=self.compute)
        q = ttnn.transpose(ttnn.reshape(q, (1, tokens, 32, 128)), 1, 2)
        queries = bfp4_round_trip(rope.forward(q))
        weights = ttnn.matmul(x, self.weights_proj, compute_kernel_config=self.compute)
        return queries, ttnn.multiply(weights, (128 * 32) ** -0.5)

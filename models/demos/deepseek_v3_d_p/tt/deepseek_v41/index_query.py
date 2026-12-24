# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule

from .bfp4 import rounded_index_rows
from .projection import projection_compute_config, upload_projection
from .rope import TtV41RoPE


class TtV41IndexQuery(LightweightModule):
    """Flash index queries and signed score weights from decoded [out, in] projections."""

    def __init__(self, device: ttnn.MeshDevice, *, wq_b: torch.Tensor, weights_proj: torch.Tensor) -> None:
        if wq_b.ndim != 2 or wq_b.shape[0] != 32 * 128 or weights_proj.ndim != 2 or weights_proj.shape[0] != 32:
            raise ValueError("Expected 32 index heads with 128 query channels and one weight per head")

        self.wq_b = upload_projection(device, wq_b, dtype=ttnn.bfloat8_b)
        self.weights_proj = upload_projection(device, weights_proj.float() * (128 * 32) ** -0.5)
        self.direct_pack = device.arch() == ttnn.Arch.BLACKHOLE
        self.compute = projection_compute_config(ttnn.MathFidelity.HiFi2)

    def forward(self, latent: ttnn.Tensor, x: ttnn.Tensor, rope: TtV41RoPE) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Return packed BFP4 queries [1,32,S,128] and scaled BF16 weights [1,1,S,32]."""
        if len(x.shape) != 4 or not x.shape[2]:
            raise ValueError("Expected a nonempty sequence of attention inputs")
        tokens = x.shape[2]
        for tensor, projection, dtype in ((latent, self.wq_b, ttnn.bfloat8_b), (x, self.weights_proj, ttnn.bfloat16)):
            if (
                tensor.shape != (1, 1, tokens, projection.shape[0])
                or tensor.dtype != dtype
                or tensor.layout != ttnn.TILE_LAYOUT
            ):
                raise ValueError("Expected aligned tiled BFP8 query latent and BF16 attn_norm [1,1,tokens,width]")
        q = ttnn.matmul(latent, self.wq_b, dtype=ttnn.bfloat16, compute_kernel_config=self.compute)
        if self.direct_pack and tokens % 32 == 0:
            queries = rope.forward(q, input_heads_per_group=32, round_bfp4=True)
        else:
            q, _, _ = ttnn.experimental.nlp_create_qkv_heads(q, num_heads=32, num_kv_heads=0, transpose_k_heads=False)
            queries = ttnn.typecast(rounded_index_rows(rope.forward(q), magnitude_bits=3), ttnn.bfloat4_b)
        weights = ttnn.matmul(x, self.weights_proj, compute_kernel_config=self.compute)
        return queries, weights

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Stage-zero input and validation-only readout for the Flash text decoder."""
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.tt_parallel_embedding import TtParallelEmbedding

from .norm import TtWideRead, compute_config


class FlashEmbedding(TtParallelEmbedding):
    """Expand the TP-local hidden slice into three independent residual streams."""

    def forward(self, token_ids):
        x = super().forward(token_ids)
        x = ttnn.reshape(x, (1, 1, token_ids.shape[-1], self.emb_dim // self.mesh_device.shape[self.tp_axis]))
        return ttnn.concat([x, x, x], dim=3)


class ValidationHead:
    """Score the selected vocabulary rows in FP32. Exclude this head from serving budgets."""

    def __init__(self, mesh, read_logit, gamma, eps, weight: torch.Tensor):
        if weight.dtype != torch.bfloat16 or weight.shape[1] != gamma.numel() or weight.shape[0] % (32 * mesh.shape[1]):
            raise ValueError("Expected a TP-aligned BF16 vocabulary matrix")
        self.read = TtWideRead(mesh, read_logit, gamma, eps)
        self.compute = compute_config(mesh)
        self.weight = ttnn.from_torch(
            weight.T.contiguous(),
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            device=mesh,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(None, 1)),
        )

    def __call__(self, streams):
        return ttnn.linear(self.read(streams), self.weight, dtype=ttnn.float32, compute_kernel_config=self.compute)

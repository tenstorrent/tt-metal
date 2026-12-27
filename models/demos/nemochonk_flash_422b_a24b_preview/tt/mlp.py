# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""TP4 dense FFN for Flash layers 0, 1, 50 and 51."""

import torch

import ttnn

from .norm import compute_config
from .projections import GatheredProjection640, dense_projection_program, output_projection


class TtDenseMlp:
    def __init__(self, mesh, w1: torch.Tensor, w2: torch.Tensor, clamp: float):
        shape = tuple(mesh.shape)
        if shape != (4, 4) or w1.shape != (22528, 5632) or w2.shape != (5632, 22528) or clamp <= 0:
            raise ValueError("Expected Flash dense projections and a positive soft cap on a 4x4 stage")

        def shard(t, dim):
            return ttnn.from_torch(
                t.contiguous(),
                dtype=ttnn.bfloat8_b,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=shape, dims=(None, dim)),
            )

        # Column-parallel W1 and row-parallel W2 share the same intermediate slice.
        self.w1 = shard(w1.T[None, None], 3)
        self.w2 = ttnn.reshape(shard(w2.T[None, None], 2), (5632, 5632))
        self.mm_cfg = compute_config(mesh)
        self.project = GatheredProjection640(mesh, self.w1, dense_projection_program(), self.mm_cfg, dtype=ttnn.float32)
        op, unary = ttnn.UnaryOpType, ttnn.UnaryWithParam
        # Round before ReLU² as in the checkpoint. The final cast sets the W2 input dtype.
        bf16 = unary(op.TYPECAST, ttnn.float32.value, ttnn.bfloat16.value)
        self.activation = [
            unary(op.MUL_UNARY_SFPU, 1.0 / clamp),
            unary(op.TANH, 0.0),
            unary(op.MUL_UNARY_SFPU, clamp),
            bf16,
            unary(op.RELU),
            unary(op.SQUARE),
            bf16,
        ]

    def __call__(self, x: ttnn.Tensor) -> ttnn.Tensor:
        rows = x.shape[2]
        if rows == 640:
            return self._rows(x)
        if rows not in (1280, 1920, 2560):
            raise ValueError("Expected one to four Flash chunks")
        # Each 640-row FP32 projection fits in L1.
        parts = [
            self._rows(ttnn.slice(x, [0, 0, start, 0], [1, 1, start + 640, x.shape[-1]]))
            for start in range(0, rows, 640)
        ]
        return ttnn.concat(parts, dim=2)

    def _rows(self, x: ttnn.Tensor) -> ttnn.Tensor:
        h = ttnn.reshape(self.project(x), (1, 1, 640, 5632))
        a = ttnn.unary_chain(h, self.activation, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(h)
        return output_projection(a, self.w2, self.mm_cfg.math_fidelity)

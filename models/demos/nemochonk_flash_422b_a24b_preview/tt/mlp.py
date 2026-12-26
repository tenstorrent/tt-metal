# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Dense clamped-ReLU^2 MLP (layers 0, 1, 50, 51) on the
[SP, TP] = [4, 4] mesh.

    h   = x w1^T                       w1 [I, H] column-parallel: column c holds rows [c I/TP, (c + 1) I/TP); fp32 out
    a   = relu(clamp tanh(h / clamp))^2    the clamp (16) in fp32, accurate tanh, cast to bf16 like the reference,
                                       then relu and square
    out = a w2^T                       w2 [H, I] row-parallel (the same I slice): fused FP32 matmul and
                                       reduce_scatter over axis 1 -> [blk, H/TP], BF16

In: one TP slice of ffn_norm [1, 1, blk, H/TP] in BF16. Out: the column split
[1, 1, blk, H/TP] bf16, as ffn_residual reads it.
"""

from __future__ import annotations

import torch

import ttnn

from .norm import compute_config
from .projections import GatheredProjection640, output_projection, projection_640


class TtDenseMlp:
    def __init__(self, mesh, w1: torch.Tensor, w2: torch.Tensor, clamp: float, sp_axis: int = 0, tp_axis: int = 1):
        assert (sp_axis, tp_axis) == (0, 1), "mesh [SP, TP]"
        self.mesh, self.tp_axis = mesh, tp_axis
        shape = tuple(mesh.shape)
        tp = shape[tp_axis]
        inter, H = w1.shape
        assert w2.shape == (H, inter) and inter % (tp * 32) == 0
        self.clamp = float(clamp)
        dram = ttnn.DRAM_MEMORY_CONFIG

        def shard(t, dim):
            return ttnn.from_torch(
                t.contiguous(),
                dtype=ttnn.bfloat8_b,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=dram,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=shape, dims=(None, dim)),
            )

        # [1, 1, H, I] sharded on I (dim 3) / [1, 1, I, H] sharded on I (dim 2); replicated over the SP rows
        self.w1 = shard(w1.T.reshape(1, 1, H, inter), 3)
        self.w2 = ttnn.reshape(shard(w2.T.reshape(1, 1, inter, H), 2), (inter // tp, H))
        self.mm_cfg = compute_config(mesh)

        # At 640 local rows on a Blackhole 4x4 stage, 11 x 10 workers
        # each produce 2 x 16 tiles. The whole FP32 projection fits in L1.
        # Keep K-block partials in FP32 and use the reference's BF16 round
        # between tanh and ReLU². Packed chunks reuse this exact path.
        self.program = projection_640(5632) if (H, inter // tp) == (5632, 5632) else None
        self.project = (
            GatheredProjection640(mesh, self.w1, self.program, self.mm_cfg, dtype=ttnn.float32)
            if self.program is not None
            else None
        )
        op, unary = ttnn.UnaryOpType, ttnn.UnaryWithParam
        softcap = (
            [
                unary(op.MUL_UNARY_SFPU, 1.0 / self.clamp),
                unary(op.TANH, 0.0),  # accurate tanh
                unary(op.MUL_UNARY_SFPU, self.clamp),
            ]
            if self.clamp > 0
            else []
        )
        # Keep the reference's BF16 rounding point before ReLU². The last
        # cast also tells unary_chain to allocate a BF16 output for W2.
        bf16 = unary(op.TYPECAST, ttnn.float32.value, ttnn.bfloat16.value)
        self.activation = [*softcap, bf16, unary(op.RELU), unary(op.SQUARE), bf16]

    def __call__(self, x: ttnn.Tensor) -> ttnn.Tensor:
        if self.project is not None and x.shape[2] in (2 * 640, 3 * 640, 4 * 640):
            # SP rows store each lane's 640 tokens contiguously. Keep each
            # projection in L1 and preserve the F1 reduction and rounding.
            parts = []
            for start in range(0, x.shape[2], 640):
                part = ttnn.slice(x, [0, 0, start, 0], [1, 1, start + 640, x.shape[-1]])
                parts.append(self._rows(part))
            return ttnn.concat(parts, dim=2)
        return self._rows(x)

    def _rows(self, x: ttnn.Tensor) -> ttnn.Tensor:
        if self.project is not None and x.shape[2] == 640:
            h = ttnn.reshape(self.project(x), (1, 1, 640, self.w1.shape[-1]))
        else:
            # Generic shapes without the 640-row plan use a DRAM intermediate.
            memory = ttnn.DRAM_MEMORY_CONFIG
            full = ttnn.all_gather(x, dim=3, cluster_axis=self.tp_axis, memory_config=memory)
            h = ttnn.linear(full, self.w1, dtype=ttnn.float32, memory_config=memory, compute_kernel_config=self.mm_cfg)
            ttnn.deallocate(full)
        a = ttnn.unary_chain(h, self.activation, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(h)
        return output_projection(a, self.w2, self.mm_cfg.math_fidelity)
